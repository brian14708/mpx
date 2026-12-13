mod codec;
mod ext;
mod graph;
mod raw;

use std::{
    collections::BTreeMap,
    future::Future,
    ops::{Deref, DerefMut},
    path::{Path, PathBuf},
    pin::Pin,
    sync::Arc,
    time::{Duration, Instant},
};

use futures_util::TryStreamExt as _;
use percent_encoding::{NON_ALPHANUMERIC, percent_encode};
use sha2::{Digest as _, Sha256};
use sqlx::{
    AssertSqlSafe, ConnectOptions as _, Connection as _, QueryBuilder, Row as _,
    Sqlite as Database,
    pool::PoolConnection,
    sqlite::{
        SqliteConnectOptions, SqliteConnection as Connection, SqlitePool, SqlitePoolOptions,
        SqliteRow,
    },
};
use tokio::sync::{Mutex, MutexGuard};

use self::graph::{
    collect, exact_call, prune, read_conversation, restore, update_scope, write_transcript,
};
use self::raw::StoredExchange;
use crate::{
    AttemptLog, Bundle, Conversation, ConversationEntry, ConversationKey, CostSummary, Error,
    Event, MAX_INGEST_BUNDLES, MAX_INGEST_BYTES, RawBody, RawExchange, RequestLog, RequestQuery,
    RequestSummary, Result, SCHEMA_VERSION, SessionSummary, StorageStats, StoreBackend,
    UsageSummary, key_part,
};
use mpx_graph::{CallKind, CallRecord, snapshot::Snapshot};
use mpx_protocol::json::digest_counted;

const BUSY_TIMEOUT: Duration = Duration::from_secs(5);
const REQUEST_ORDINAL: i64 = -1;

const READ_BATCH_SIZE: u16 = 256;

const SUMMARY_COLUMNS: &str =
    "id, started, observed, duration_ns, protocol, operation, model, service_tier,
     status, outcome, input_tokens, output_tokens, cache_read_tokens, json(cache_writes),
     reasoning_tokens, has_call,
     (SELECT conversation FROM conversations WHERE conversations.scope = requests.scope),
     (SELECT json_array(payload ->> '$.event.model', payload ->> '$.event.protocol')
      FROM attempts WHERE request_key = requests.key ORDER BY ordinal DESC LIMIT 1),
     cost_summary, diagnostic_count,
     CASE WHEN diagnostic_count = 0 THEN 0 ELSE EXISTS (
         SELECT 1 FROM json_each(requests.payload, '$.diagnostics') AS diagnostic
         WHERE diagnostic.value ->> '$.severity' IS NOT 'info'
     ) END";

/// The predicate selecting the requests that define a listed session and its model.
const GENERATION_REQUEST: &str = "r.operation = 'generate' AND r.call_kind IS NOT 'auxiliary'";

fn session_model() -> String {
    // Prefer the newest upstream attempt model in the scope, then fall back to
    // the newest request's model. Scanning requests in start order lets SQLite
    // stop at the first match instead of joining every request with every
    // attempt.
    format!(
        "coalesce(
             (SELECT (SELECT a.payload ->> '$.event.model'
                      FROM attempts a WHERE a.request_key = r.key
                        AND nullif(a.payload ->> '$.event.model', '') IS NOT NULL
                      ORDER BY a.ordinal DESC LIMIT 1)
              FROM requests r
              WHERE r.scope = c.scope AND {GENERATION_REQUEST}
                AND EXISTS (
                    SELECT 1 FROM attempts a WHERE a.request_key = r.key
                      AND nullif(a.payload ->> '$.event.model', '') IS NOT NULL)
              ORDER BY r.started DESC, r.id DESC LIMIT 1),
             (SELECT nullif(r.model, '') FROM requests r
              WHERE r.scope = c.scope AND {GENERATION_REQUEST}
                AND nullif(r.model, '') IS NOT NULL
              ORDER BY r.started DESC, r.id DESC LIMIT 1))"
    )
}

const SESSION_USER_AGENT: &str = "(SELECT json_extract(r.payload, '$.event.http.user_agent')
  FROM requests r
  WHERE r.scope = c.scope
    AND json_extract(r.payload, '$.event.http.user_agent') IS NOT NULL
  ORDER BY r.started DESC, r.id DESC LIMIT 1)";

fn listed_session() -> String {
    format!(
        "EXISTS (
            SELECT 1 FROM requests r
            WHERE r.scope = c.scope AND {GENERATION_REQUEST}
        )"
    )
}

/// The projected columns shared by single-session and paged session queries.
fn session_columns() -> String {
    format!(
        "conversation, started, (
             SELECT count(*) FROM requests r WHERE r.scope = c.scope AND r.owner = ?1
         ), {}, {SESSION_USER_AGENT}",
        session_model()
    )
}

fn session_summary_row(row: &SqliteRow) -> sqlx::Result<SessionSummary> {
    Ok(SessionSummary {
        id: row.try_get(0)?,
        started_at: time(row.try_get(1)?),
        requests: row.try_get::<i64, _>(2)?.cast_unsigned(),
        model: row.try_get(3)?,
        user_agent: row.try_get(4)?,
    })
}

/// Metadata and captured bodies for one gateway or upstream HTTP exchange.
#[derive(Debug)]
pub struct HttpExchange {
    /// Completion metadata for this exchange.
    pub event: Event,
    /// Bodies observed at this boundary, when any were recorded.
    pub raw: Option<RawExchange>,
    /// Reason capture was omitted, when recorded.
    pub raw_omission: Option<String>,
}

/// Captured bodies available for an HTTP exchange.
#[derive(Debug, Clone, Copy, Default)]
pub struct BodyAvailability {
    /// A request body was captured.
    pub request: bool,
    /// A response body was captured.
    pub response: bool,
}

/// Selects one direction of a captured HTTP exchange.
#[derive(Debug, Clone, Copy)]
pub enum BodyPart {
    /// Bytes sent in the request.
    Request,
    /// Bytes sent in the response.
    Response,
}

/// A captured upstream request whose body can be loaded on demand during a session scan.
#[derive(Debug)]
pub struct CapturedAttemptRequest<'a> {
    /// Gateway request ID.
    pub request_id: &'a str,
    /// Dispatch order within the gateway request.
    pub ordinal: u32,
    db: &'a mut Connection,
    request_key: &'a [u8],
}

impl CapturedAttemptRequest<'_> {
    /// Load the attempt metadata and complete request body from the scan's snapshot.
    ///
    /// # Errors
    /// Returns an error if the metadata or body cannot be read.
    pub async fn read(&mut self) -> Result<(Event, RawBody)> {
        raw::read_attempt_request(self.db, self.request_key, i64::from(self.ordinal)).await
    }
}

/// Reads SQLite's change counter on a dedicated connection.
#[derive(Debug)]
pub struct SqliteChangeReader {
    reader: Mutex<Connection>,
}

impl SqliteChangeReader {
    /// Return a value that changes when another connection commits.
    ///
    /// Compare values from the same reader only.
    /// # Errors
    /// Returns an error if SQLite cannot read the counter.
    pub async fn data_version(&self) -> Result<i64> {
        let mut reader = self.reader.lock().await;
        Ok(sqlx::query_scalar("PRAGMA data_version")
            .fetch_one(&mut *reader)
            .await?)
    }
}

#[derive(Debug, Clone)]
enum Readers {
    File(SqlitePool),
    Memory(Arc<Mutex<Connection>>),
}

enum Reader<'a> {
    File(PoolConnection<Database>),
    Memory(MutexGuard<'a, Connection>),
}

impl Deref for Reader<'_> {
    type Target = Connection;

    fn deref(&self) -> &Connection {
        match self {
            Self::File(connection) => connection,
            Self::Memory(connection) => connection,
        }
    }
}

impl DerefMut for Reader<'_> {
    fn deref_mut(&mut self) -> &mut Connection {
        match self {
            Self::File(connection) => connection,
            Self::Memory(connection) => connection,
        }
    }
}

/// SQLite backend for a local database shared by processes on one host.
#[derive(Debug, Clone)]
pub struct Sqlite {
    writer: Option<Arc<Mutex<Connection>>>,
    readers: Readers,
    path: Option<PathBuf>,
}

impl Sqlite {
    /// Open a local file in WAL mode with a five-second busy timeout.
    /// # Errors
    /// Returns an error if the file, schema, or connections cannot be opened.
    pub async fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = std::path::absolute(path)?;
        let mut writer = file_options(&path)?
            .create_if_missing(true)
            .connect()
            .await?;
        initialize(&mut writer).await?;
        enable_wal(&mut writer).await?;
        let readers = open_readers(&path, false).await?;
        Ok(Self {
            writer: Some(Arc::new(Mutex::new(writer))),
            readers: Readers::File(readers),
            path: Some(path),
        })
    }

    /// Open an existing MPX database for queries without initializing its schema.
    /// # Errors
    /// Returns an error if the file, schema, or connections cannot be opened.
    pub async fn open_read_only(path: impl AsRef<Path>) -> Result<Self> {
        let path = std::path::absolute(path)?;
        let readers = open_readers(&path, true).await?;
        Ok(Self {
            writer: None,
            readers: Readers::File(readers),
            path: Some(path),
        })
    }

    /// Open a dedicated read-only connection to detect commits to this file.
    /// # Errors
    /// Returns an error if the store is in memory or the reader cannot open.
    pub async fn change_reader(&self) -> Result<SqliteChangeReader> {
        let path = self
            .path
            .as_deref()
            .ok_or(Error::Invalid("store has no file"))?;
        let mut reader = reader_options(path, true)?.connect().await?;
        check_schema(schema_version(&mut reader).await?)?;
        Ok(SqliteChangeReader {
            reader: Mutex::new(reader),
        })
    }

    async fn writer(&self) -> Result<MutexGuard<'_, Connection>> {
        let writer = self
            .writer
            .as_deref()
            .ok_or(Error::Invalid("database is read-only"))?;
        Ok(writer.lock().await)
    }

    async fn reader(&self) -> Result<Reader<'_>> {
        Ok(match &self.readers {
            Readers::File(pool) => Reader::File(pool.acquire().await?),
            Readers::Memory(connection) => Reader::Memory(connection.lock().await),
        })
    }

    /// Open an in-memory database.
    /// # Errors
    /// Returns an error if the database or connection cannot be created.
    pub async fn memory() -> Result<Self> {
        let mut db = connection_options().in_memory(true).connect().await?;
        initialize(&mut db).await?;
        let writer = Arc::new(Mutex::new(db));
        Ok(Self {
            readers: Readers::Memory(Arc::clone(&writer)),
            writer: Some(writer),
            path: None,
        })
    }

    /// Read one page of typed request metadata.
    ///
    /// # Errors
    /// Returns an error if filters are invalid or the query fails.
    pub async fn request_summaries(
        &self,
        owner: &str,
        query: RequestQuery,
    ) -> Result<Vec<RequestSummary>> {
        let query = request_query(owner, query, SUMMARY_COLUMNS, Some(PageOrder::Descending))?;
        self.read_summaries(query).await
    }

    /// Read the nearest requests newer than the cursor, in ascending start time and ID order.
    /// # Errors
    /// Returns an error if the cursor is missing, filters are invalid, or the query fails.
    pub async fn newer_request_summaries(
        &self,
        owner: &str,
        query: RequestQuery,
    ) -> Result<Vec<RequestSummary>> {
        if query.cursor.is_none() {
            return Err(Error::Invalid("newer requests require a cursor"));
        }
        let query = request_query(owner, query, SUMMARY_COLUMNS, Some(PageOrder::Ascending))?;
        self.read_summaries(query).await
    }

    /// Read a limited snapshot ordered by completion observation time and ID, newest first.
    /// # Errors
    /// Returns an error if the query uses a start-time cursor, has invalid filters, or fails.
    pub async fn recent_request_summaries(
        &self,
        owner: &str,
        query: RequestQuery,
    ) -> Result<Vec<RequestSummary>> {
        if query.cursor.is_some() {
            return Err(Error::Invalid(
                "recent requests do not use a start-time cursor",
            ));
        }
        let limit = page_limit(query.limit);
        let mut query = request_query(owner, query, SUMMARY_COLUMNS, None)?;
        // Observation times are stored as signed bit patterns for unsigned nanoseconds.
        query
            .push(" ORDER BY (observed < 0) DESC, observed DESC, id DESC LIMIT ")
            .push_bind(limit);
        self.read_summaries(query).await
    }

    async fn read_summaries(
        &self,
        mut query: QueryBuilder<Database>,
    ) -> Result<Vec<RequestSummary>> {
        let mut db = self.reader().await?;
        let mut rows = query.build().fetch(&mut *db);
        let mut result = Vec::new();
        while let Some(row) = rows.try_next().await? {
            result.push(read_summary(&row)?);
        }
        drop(rows);
        drop(db);
        Ok(result)
    }

    /// Read one request and its ordered attempts without loading captured HTTP bodies.
    ///
    /// # Errors
    /// Returns an error if either identifier is invalid or the query fails.
    pub async fn request_metadata(
        &self,
        owner: &str,
        id: &str,
    ) -> Result<Option<(RequestLog, Vec<AttemptLog>)>> {
        self.request_logs(owner, id, false).await
    }

    /// Read one gateway request without loading its attempts or captured HTTP bodies.
    ///
    /// # Errors
    /// Returns an error if either identifier is invalid or the query fails.
    pub async fn gateway_request(&self, owner: &str, id: &str) -> Result<Option<RequestLog>> {
        let (key, owner) = request_lookup(owner, id)?;
        let mut db = self.reader().await?;
        let Some(payload) = request_payload(&mut db, &key, &owner).await? else {
            return Ok(None);
        };
        let mut request: RequestLog = serde_json::from_str(&payload)?;
        request.raw = None;
        Ok(Some(request))
    }

    /// List captured bodies without reading their contents.
    /// The gateway exchange is keyed by `None`; upstream exchanges are keyed by attempt ordinal.
    /// # Errors
    /// Returns an error if either identifier is invalid or the query fails.
    pub async fn request_bodies(
        &self,
        owner: &str,
        id: &str,
    ) -> Result<BTreeMap<Option<u32>, BodyAvailability>> {
        let (key, owner) = request_lookup(owner, id)?;
        let mut db = self.reader().await?;
        let mut rows = sqlx::query!(
            r#"SELECT e.ordinal AS "ordinal!: i64",
                      e.request_complete IS NOT NULL AS "request!: bool",
                      e.response_complete IS NOT NULL AS "response!: bool"
               FROM raw_exchanges e JOIN requests r ON r.key = e.request_key
               WHERE e.request_key = ? AND r.owner = ?"#,
            key,
            owner,
        )
        .fetch(&mut *db);
        let mut result = BTreeMap::new();
        while let Some(row) = rows.try_next().await? {
            let ordinal = match row.ordinal {
                REQUEST_ORDINAL => None,
                ordinal => Some(
                    u32::try_from(ordinal)
                        .map_err(|_| Error::Invalid("stored attempt ordinal out of range"))?,
                ),
            };
            result.insert(
                ordinal,
                BodyAvailability {
                    request: row.request,
                    response: row.response,
                },
            );
        }
        Ok(result)
    }

    /// Read one gateway exchange or upstream attempt, including its captured bodies.
    ///
    /// Pass no attempt ordinal to select the gateway exchange.
    ///
    /// # Errors
    /// Returns an error if either identifier is invalid or the query fails.
    pub async fn request_exchange(
        &self,
        owner: &str,
        id: &str,
        attempt: Option<u32>,
    ) -> Result<Option<HttpExchange>> {
        let (key, owner) = request_lookup(owner, id)?;
        let mut db = self.reader().await?;
        let mut tx = db.begin().await?;
        let (payload, ordinal) = match attempt {
            Some(attempt) => {
                let payload = sqlx::query_scalar!(
                    r#"SELECT json(a.payload) AS "payload!: String" FROM attempts a
                       JOIN requests r ON r.key = a.request_key
                       WHERE a.request_key = ? AND r.owner = ? AND a.ordinal = ?"#,
                    key,
                    owner,
                    attempt,
                )
                .fetch_optional(&mut *tx)
                .await?;
                (payload, i64::from(attempt))
            }
            None => (
                request_payload(&mut tx, &key, &owner).await?,
                REQUEST_ORDINAL,
            ),
        };
        let result = if let Some(payload) = payload {
            let (event, raw_omission) = if attempt.is_some() {
                let log: AttemptLog = serde_json::from_str(&payload)?;
                (log.event, log.raw_omission)
            } else {
                let log: RequestLog = serde_json::from_str(&payload)?;
                (log.event, log.raw_omission)
            };
            let raw = raw::read_exchange(&mut tx, &key, ordinal).await?;
            Some(HttpExchange {
                event,
                raw,
                raw_omission,
            })
        } else {
            None
        };
        tx.commit().await?;
        drop(db);
        Ok(result)
    }

    /// Read one captured body without loading exchange metadata or the opposite body.
    ///
    /// Pass no attempt ordinal to select the gateway exchange.
    ///
    /// # Errors
    /// Returns an error if either identifier is invalid, the query fails, or the body cannot be decoded.
    pub async fn exchange_body(
        &self,
        owner: &str,
        id: &str,
        attempt: Option<u32>,
        part: BodyPart,
    ) -> Result<Option<RawBody>> {
        let (key, owner) = request_lookup(owner, id)?;
        let ordinal = attempt.map_or(REQUEST_ORDINAL, i64::from);
        let mut db = self.reader().await?;
        let mut tx = db.begin().await?;
        let body = raw::read_exchange_body(&mut tx, &key, &owner, ordinal, part).await?;
        tx.commit().await?;
        drop(db);
        Ok(body)
    }

    async fn request_logs(
        &self,
        owner: &str,
        id: &str,
        include_raw: bool,
    ) -> Result<Option<(RequestLog, Vec<AttemptLog>)>> {
        let (key, owner) = request_lookup(owner, id)?;
        let mut db = self.reader().await?;
        let mut tx = db.begin().await?;
        let logs = if let Some(payload) = request_payload(&mut tx, &key, &owner).await? {
            Some(read_logs(&mut tx, &key, &payload, include_raw).await?)
        } else {
            None
        };
        tx.commit().await?;
        drop(db);
        Ok(logs)
    }

    /// Read gateway observation times for calls in the given conversation.
    ///
    /// # Errors
    /// Returns an error if the key is invalid or the query fails.
    pub async fn conversation_call_timestamps(
        &self,
        key: &ConversationKey,
    ) -> Result<Vec<(String, u64)>> {
        key.validate()?;
        let scope = digest_key(key)?;
        let mut db = self.reader().await?;
        let mut rows = sqlx::query!(
            r#"SELECT r.id, r.observed AS "observed!: i64" FROM requests r
               JOIN calls c ON c.scope = r.scope AND c.id = r.id
               WHERE r.scope = ? AND r.owner = ?"#,
            scope,
            key.owner,
        )
        .fetch(&mut *db);
        let mut result = Vec::new();
        while let Some(row) = rows.try_next().await? {
            result.push((row.id, row.observed.cast_unsigned()));
        }
        Ok(result)
    }

    /// Find the conversation if the supplied session has a captured non-side-request transcript.
    ///
    /// # Errors
    /// Returns an error if either identifier is invalid or the query fails.
    pub async fn session_conversation(
        &self,
        owner: &str,
        session_id: &str,
    ) -> Result<Option<ConversationKey>> {
        let key = ConversationKey {
            owner: owner.to_owned(),
            conversation: session_id.to_owned(),
        };
        key.validate()?;
        let scope = digest_key(&key)?;
        let mut db = self.reader().await?;
        let exists = sqlx::query_scalar!(
            r#"SELECT EXISTS (
                   SELECT 1 FROM calls c
                   JOIN requests r ON r.scope = c.scope AND r.id = c.id
                   WHERE c.scope = ? AND r.owner = ? AND r.call_kind IS NOT 'auxiliary'
               ) AS "present!: bool""#,
            scope,
            key.owner,
        )
        .fetch_one(&mut *db)
        .await?;
        Ok(exists.then_some(key))
    }

    /// Read one listed session by identifier.
    ///
    /// # Errors
    /// Returns an error if an identifier is invalid or the query fails.
    pub async fn session_summary(
        &self,
        owner: &str,
        session_id: &str,
    ) -> Result<Option<SessionSummary>> {
        key_part(owner)?;
        key_part(session_id)?;
        let sql = format!(
            "SELECT {} FROM conversations c
             WHERE c.owner = ? AND c.conversation = ?
               AND c.started IS NOT NULL AND {}",
            session_columns(),
            listed_session(),
        );
        let mut db = self.reader().await?;
        Ok(sqlx::query(AssertSqlSafe(sql))
            .bind(owner)
            .bind(session_id)
            .try_map(|row| session_summary_row(&row))
            .fetch_optional(&mut *db)
            .await?)
    }

    /// Read a page of sessions ordered by their latest request start and then by ID.
    /// Each listed session contains a non-auxiliary generation request.
    ///
    /// The cursor contains the last visible session's start time and identifier.
    ///
    /// # Errors
    /// Returns an error if an identifier is invalid or the query fails.
    pub async fn session_summaries(
        &self,
        owner: &str,
        cursor: Option<(u64, String)>,
        limit: usize,
    ) -> Result<Vec<SessionSummary>> {
        self.search_sessions(owner, "", cursor, limit, false).await
    }

    /// Read the nearest listed sessions newer than the cursor in ascending order.
    ///
    /// # Errors
    /// Returns an error if an identifier is invalid or the query fails.
    pub async fn newer_session_summaries(
        &self,
        owner: &str,
        cursor: (u64, String),
        limit: usize,
    ) -> Result<Vec<SessionSummary>> {
        self.search_sessions(owner, "", Some(cursor), limit, true)
            .await
    }

    /// List sessions whose IDs contain `term`, optionally paging toward newer rows.
    ///
    /// # Errors
    /// Returns an error for invalid identifiers or database errors.
    pub async fn search_sessions(
        &self,
        owner: &str,
        term: &str,
        cursor: Option<(u64, String)>,
        limit: usize,
        newer: bool,
    ) -> Result<Vec<SessionSummary>> {
        key_part(owner)?;
        if let Some((_, id)) = &cursor {
            key_part(id)?;
        }
        let (comparison, order) = if newer {
            PageOrder::Ascending
        } else {
            PageOrder::Descending
        }
        .sql();
        // A separate cursor query lets SQLite seek directly to the page boundary.
        let boundary = cursor.as_ref().map_or_else(String::new, |_| {
            format!("AND (started, conversation) {comparison} (?4, ?5)")
        });
        let sql = format!(
            "WITH page AS (
                 SELECT scope, conversation, started
                 FROM conversations c
                 WHERE owner = ?1 AND started IS NOT NULL
                   AND (?3 = '' OR instr(lower(conversation), lower(?3)) > 0)
                   {boundary}
                   AND {}
                 ORDER BY started {order}, conversation {order} LIMIT ?2
             )
             SELECT {} FROM page c ORDER BY started {order}, conversation {order}",
            listed_session(),
            session_columns(),
        );
        let mut query = sqlx::query(AssertSqlSafe(sql))
            .bind(owner)
            .bind(page_limit(limit))
            .bind(term);
        if let Some((started, id)) = cursor {
            query = query.bind(ordered(started)).bind(id);
        }
        let mut db = self.reader().await?;
        Ok(query
            .try_map(|row| session_summary_row(&row))
            .fetch_all(&mut *db)
            .await?)
    }

    /// Aggregate outcomes and token counts for all matching requests.
    ///
    /// # Errors
    /// Returns an error if filters are invalid or the query fails.
    pub async fn usage_summary(&self, owner: &str, query: RequestQuery) -> Result<UsageSummary> {
        let columns = "outcome, input_tokens, output_tokens, cache_read_tokens, cache_write_tokens,
                       reasoning_tokens, cost_summary";
        let mut query = request_query(owner, query, columns, None)?;
        let mut db = self.reader().await?;
        let mut rows = query.build().fetch(&mut *db);
        let mut total = UsageSummary::default();
        while let Some(row) = rows.try_next().await? {
            total.requests += 1;
            if let Some(cost) = read_cost(&row, 6)? {
                total.cost.add(&cost);
            }
            match row.try_get::<&str, _>(0)?.parse()? {
                crate::Outcome::Complete => total.complete += 1,
                crate::Outcome::Error => total.errors += 1,
                crate::Outcome::Interrupted => total.interrupted += 1,
            }
            for (column, sum) in [
                &mut total.input_tokens,
                &mut total.output_tokens,
                &mut total.cache_read_tokens,
                &mut total.cache_write_tokens,
                &mut total.reasoning_tokens,
            ]
            .into_iter()
            .enumerate()
            {
                if let Some(value) = token_count(&row, column + 1)? {
                    *sum.get_or_insert(0) += u128::from(value);
                }
            }
        }
        drop(rows);
        drop(db);
        Ok(total)
    }

    /// Fold a session's upstream attempts with complete captured request bodies in dispatch time order.
    /// Use [`CapturedAttemptRequest::read`] in the callback to load a body from the same
    /// read snapshot. The fold holds a reader until all callbacks complete.
    /// # Errors
    /// Returns an error if an identifier is invalid or the captures cannot be read.
    pub async fn fold_session_attempt_requests<T: Send>(
        &self,
        owner: &str,
        session_id: &str,
        mut state: T,
        mut fold: impl for<'a> FnMut(
            &'a mut T,
            CapturedAttemptRequest<'a>,
        ) -> Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>>
        + Send,
    ) -> Result<T> {
        key_part(owner)?;
        key_part(session_id)?;
        let mut db = self.reader().await?;
        let mut tx = db.begin().await?;
        let mut offset = 0_i64;
        loop {
            let rows = sqlx::query!(
                r#"SELECT r.id, a.request_key, a.ordinal AS "ordinal!: i64"
                   FROM conversations c JOIN requests r ON r.scope = c.scope
                   JOIN attempts a ON a.request_key = r.key
                   JOIN raw_exchanges e ON e.request_key = a.request_key AND e.ordinal = a.ordinal
                   WHERE c.owner = ?1 AND c.conversation = ?2 AND r.owner = ?1
                     AND e.request_complete = 1
                   ORDER BY a.payload ->> '$.event.started_at', r.id, a.ordinal
                   LIMIT ?3 OFFSET ?4"#,
                owner,
                session_id,
                READ_BATCH_SIZE,
                offset,
            )
            .fetch_all(&mut *tx)
            .await?;
            let more = rows.len() == usize::from(READ_BATCH_SIZE);
            for row in rows {
                fold(
                    &mut state,
                    CapturedAttemptRequest {
                        request_id: &row.id,
                        request_key: &row.request_key,
                        ordinal: u32::try_from(row.ordinal)
                            .map_err(|_| Error::Invalid("stored attempt ordinal out of range"))?,
                        db: &mut tx,
                    },
                )
                .await?;
            }
            if !more {
                break;
            }
            offset += i64::from(READ_BATCH_SIZE);
        }
        tx.commit().await?;
        drop(db);
        Ok(state)
    }

    /// Inspect file sizes, reusable database pages, and pending node cleanup.
    ///
    /// # Errors
    /// Returns an error if storage state cannot be read.
    pub async fn storage_stats(&self) -> Result<StorageStats> {
        let wal = self.path.as_ref().map(|path| {
            let mut name = path.as_os_str().to_os_string();
            name.push("-wal");
            PathBuf::from(name)
        });
        let mut db = self.reader().await?;
        let stats = sqlx::query!(
            r#"SELECT (SELECT freelist_count FROM pragma_freelist_count)
                        * (SELECT page_size FROM pragma_page_size) AS "free_bytes!: i64",
                      (SELECT count(*) FROM gc) AS "pending_nodes!: i64""#,
        )
        .fetch_one(&mut *db)
        .await?;
        Ok(StorageStats {
            database_bytes: file_size(self.path.as_deref())?,
            wal_bytes: file_size(wal.as_deref())?,
            free_bytes: stats.free_bytes.cast_unsigned(),
            pending_nodes: stats.pending_nodes.cast_unsigned(),
        })
    }

    /// Drain pending node cleanup and truncate the write-ahead log.
    /// # Errors
    /// Returns an error if maintenance fails or another connection prevents truncation.
    pub async fn checkpoint(&self) -> Result<()> {
        let mut db = self.writer().await?;
        checkpoint_database(&mut db).await
    }

    /// Reclaim free pages, truncate the write-ahead log, and refresh SQLite query statistics.
    ///
    /// This is an offline maintenance operation. It can return `SQLITE_BUSY` while another
    /// connection has an active read transaction.
    /// # Errors
    /// Returns an error if maintenance fails or another connection prevents compaction.
    pub async fn compact(&self) -> Result<()> {
        let mut db = self.writer().await?;
        checkpoint_database(&mut db).await?;
        sqlx::query!("VACUUM").execute(&mut *db).await?;
        sqlx::query("PRAGMA optimize").execute(&mut *db).await?;
        checkpoint_database(&mut db).await?;
        drop(db);
        Ok(())
    }
}

impl From<sqlx::Error> for Error {
    fn from(error: sqlx::Error) -> Self {
        Self::Backend(Box::new(error))
    }
}

async fn checkpoint_database(db: &mut Connection) -> Result<()> {
    loop {
        let mut tx = db.begin_with("BEGIN IMMEDIATE").await?;
        let cleaned = collect(&mut tx).await?;
        tx.commit().await?;
        if !cleaned {
            break;
        }
    }
    let busy = sqlx::query_scalar::<_, i64>("PRAGMA wal_checkpoint(TRUNCATE)")
        .fetch_one(db)
        .await?;
    if busy != 0 {
        return Err(Error::Backend(Box::new(std::io::Error::new(
            std::io::ErrorKind::WouldBlock,
            "SQLITE_BUSY: SQLite WAL checkpoint is busy",
        ))));
    }
    Ok(())
}

fn file_size(path: Option<&Path>) -> Result<u64> {
    let Some(path) = path else {
        return Ok(0);
    };
    match path.metadata() {
        Ok(stat) => Ok(stat.len()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(0),
        Err(error) => Err(error.into()),
    }
}

fn connection_options() -> SqliteConnectOptions {
    SqliteConnectOptions::new()
        .busy_timeout(BUSY_TIMEOUT)
        .foreign_keys(true)
        .row_buffer_size(1)
}

fn file_options(path: &Path) -> Result<SqliteConnectOptions> {
    let bytes = path.as_os_str().as_encoded_bytes();
    if bytes.contains(&0) {
        return Err(Error::Invalid("SQLite path contains a NUL byte"));
    }
    // SQLite decodes URI escapes back into filename bytes. Escaping the whole
    // absolute path also keeps characters such as '?' and '#' literal.
    let uri = format!("file:{}", percent_encode(bytes, NON_ALPHANUMERIC));
    Ok(connection_options().filename(uri))
}

fn reader_options(path: &Path, read_only: bool) -> Result<SqliteConnectOptions> {
    Ok(file_options(path)?
        .read_only(read_only)
        .pragma("query_only", "ON"))
}

async fn open_readers(path: &Path, read_only: bool) -> Result<SqlitePool> {
    let pool = SqlitePoolOptions::new()
        .min_connections(2)
        .max_connections(2)
        .idle_timeout(None)
        .max_lifetime(None)
        .connect_with(reader_options(path, read_only)?)
        .await?;
    let mut reader = pool.acquire().await?;
    check_schema(schema_version(&mut reader).await?)?;
    drop(reader);
    Ok(pool)
}

async fn initialize(db: &mut Connection) -> Result<()> {
    let mut tx = db.begin_with("BEGIN IMMEDIATE").await?;
    let version = schema_version(&mut tx).await?;
    if version == 0
        && sqlx::query_scalar!(
            r#"SELECT NOT EXISTS (SELECT 1 FROM sqlite_schema) AS "empty!: bool""#
        )
        .fetch_one(&mut *tx)
        .await?
    {
        sqlx::raw_sql(include_str!("sqlite/schema.sql"))
            .execute(&mut *tx)
            .await?;
        // PRAGMA assignments cannot take bound parameters.
        sqlx::query(AssertSqlSafe(format!(
            "PRAGMA user_version = {SCHEMA_VERSION}"
        )))
        .execute(&mut *tx)
        .await?;
    } else {
        check_schema(version)?;
    }
    tx.commit().await?;
    sqlx::query("PRAGMA optimize").execute(db).await?;
    Ok(())
}

async fn schema_version(db: &mut Connection) -> Result<i64> {
    Ok(sqlx::query_scalar("PRAGMA user_version")
        .fetch_one(db)
        .await?)
}

fn check_schema(version: i64) -> Result<()> {
    if version != i64::from(SCHEMA_VERSION) {
        return Err(Error::Invalid(
            "SQLite schema version mismatch, open a fresh database",
        ));
    }
    Ok(())
}

async fn enable_wal(db: &mut Connection) -> Result<()> {
    let started = Instant::now();
    loop {
        // Concurrent first opens can hold a lock while SQLite changes journal mode.
        match sqlx::query_scalar::<_, String>("PRAGMA journal_mode = WAL")
            .fetch_one(&mut *db)
            .await
        {
            Ok(mode) if mode.eq_ignore_ascii_case("wal") => return Ok(()),
            Ok(_) => return Err(Error::Invalid("SQLite could not enable WAL mode")),
            Err(error) if sqlite_busy(&error) && started.elapsed() < BUSY_TIMEOUT => {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            Err(error) => return Err(error.into()),
        }
    }
}

fn sqlite_busy(error: &sqlx::Error) -> bool {
    let code = error
        .as_database_error()
        .and_then(sqlx::error::DatabaseError::code);
    matches!(
        code.and_then(|code| code.parse::<i32>().ok())
            .map(|code| code & 0xff),
        Some(5 | 6)
    )
}

fn request_lookup(owner: &str, id: &str) -> Result<(Vec<u8>, String)> {
    key_part(owner)?;
    key_part(id)?;
    Ok((digest_key(&(owner, id))?, owner.to_owned()))
}

fn digest_key(value: &impl serde::Serialize) -> Result<Vec<u8>> {
    Ok(digest_counted(value)?.0.to_vec())
}

fn page_limit(limit: usize) -> i64 {
    i64::try_from(if limit == 0 { 100 } else { limit.min(1000) }).expect("bounded page size")
}

// Flip the sign bit to preserve the order of the entire unsigned time range.
const fn ordered(value: u64) -> i64 {
    value.cast_signed() ^ i64::MIN
}

const fn time(value: i64) -> u64 {
    (value ^ i64::MIN).cast_unsigned()
}

fn token_count(row: &SqliteRow, column: usize) -> sqlx::Result<Option<u64>> {
    Ok(row
        .try_get::<Option<i64>, _>(column)?
        .map(i64::cast_unsigned))
}

fn sql_size(size: usize) -> i64 {
    i64::try_from(size).unwrap_or(i64::MAX)
}

fn read_size(row: &SqliteRow, column: usize) -> Result<usize> {
    let value = row
        .try_get::<Option<i64>, _>(column)?
        .ok_or(Error::Invalid("missing stored size"))?;
    decoded_size(value)
}

fn decoded_size(value: i64) -> Result<usize> {
    usize::try_from(value).map_err(|_| Error::Invalid("stored size out of range"))
}

impl StoreBackend for Sqlite {
    async fn ingest(&self, bundles: Vec<Bundle>) -> Result<()> {
        let mut db = self.writer().await?;
        if bundles.is_empty() {
            return Ok(());
        }
        let prepared = tokio::task::spawn_blocking(move || prepare_bundles(bundles))
            .await
            .map_err(|error| Error::Backend(Box::new(error)))??;
        ingest(&mut db, prepared).await
    }

    async fn requests(&self, owner: &str, query: RequestQuery) -> Result<Vec<RequestLog>> {
        let mut query = request_query(owner, query, "json(payload)", Some(PageOrder::Descending))?;
        let mut db = self.reader().await?;
        let mut rows = query.build().fetch(&mut *db);
        let mut result = Vec::new();
        while let Some(row) = rows.try_next().await? {
            result.push(serde_json::from_str(row.try_get(0)?)?);
        }
        drop(rows);
        drop(db);
        Ok(result)
    }

    async fn conversations(
        &self,
        owner: &str,
        after: Option<ConversationEntry>,
        limit: usize,
    ) -> Result<Vec<ConversationEntry>> {
        key_part(owner)?;
        let mut query = QueryBuilder::new(format!(
            "SELECT owner, conversation, started, {}
             FROM conversations c WHERE owner = ",
            session_model()
        ));
        query
            .push_bind(owner.to_owned())
            .push(" AND started IS NOT NULL");
        if let Some(cursor) = after {
            if cursor.key.owner != owner {
                return Err(Error::Invalid("conversation cursor owner mismatch"));
            }
            query
                .push(" AND (started, conversation) < (")
                .push_bind(ordered(cursor.started_at))
                .push(", ")
                .push_bind(cursor.key.conversation)
                .push(")");
        }
        query
            .push(" ORDER BY started DESC, conversation DESC LIMIT ")
            .push_bind(page_limit(limit));
        let mut db = self.reader().await?;
        Ok(query
            .build()
            .try_map(|row: SqliteRow| {
                Ok(ConversationEntry {
                    key: ConversationKey {
                        owner: row.try_get(0)?,
                        conversation: row.try_get(1)?,
                    },
                    started_at: time(row.try_get(2)?),
                    model: row.try_get(3)?,
                })
            })
            .fetch_all(&mut *db)
            .await?)
    }

    async fn request(
        &self,
        owner: &str,
        id: &str,
    ) -> Result<Option<(RequestLog, Vec<AttemptLog>)>> {
        self.request_logs(owner, id, true).await
    }

    async fn bundles(&self, owner: &str, query: RequestQuery) -> Result<Vec<Bundle>> {
        let query = request_query(
            owner,
            query,
            "key, has_call, json(payload)",
            Some(PageOrder::Descending),
        )?;
        let mut db = self.reader().await?;
        let mut tx = db.begin().await?;
        let bundles = read_bundles(&mut tx, query).await?;
        tx.commit().await?;
        drop(db);
        Ok(bundles)
    }

    async fn restore(&self, conversation: Conversation) -> Result<()> {
        let mut db = self.writer().await?;
        restore(&mut db, &conversation).await
    }

    async fn conversation(&self, key: &ConversationKey) -> Result<Conversation> {
        key.validate()?;
        let mut db = self.reader().await?;
        let mut tx = db.begin().await?;
        let conversation = read_conversation(&mut tx, key.clone()).await?;
        tx.commit().await?;
        drop(db);
        Ok(conversation)
    }

    async fn call(&self, key: &ConversationKey, id: &str) -> Result<Option<CallRecord>> {
        key.validate()?;
        key_part(id)?;
        let mut db = self.reader().await?;
        let mut tx = db.begin().await?;
        let call = exact_call(&mut tx, key, id).await?;
        tx.commit().await?;
        drop(db);
        Ok(call)
    }

    async fn delete_conversation(&self, key: &ConversationKey) -> Result<usize> {
        key.validate()?;
        let scope = digest_key(key)?;
        let mut db = self.writer().await?;
        let mut tx = db.begin_with("BEGIN IMMEDIATE").await?;
        let deleted = sqlx::query_scalar!(
            r#"SELECT count(*) AS "deleted!: i64" FROM requests WHERE scope = ?"#,
            scope,
        )
        .fetch_one(&mut *tx)
        .await?;
        sqlx::query!("DELETE FROM conversations WHERE scope = ?", scope)
            .execute(&mut *tx)
            .await?;
        let deleted = decoded_size(deleted)?;
        tx.commit().await?;
        drop(db);
        Ok(deleted)
    }

    async fn prune(&self, owner: &str, before: u64, limit: usize) -> Result<usize> {
        key_part(owner)?;
        let limit = i64::try_from(limit.min(1024)).expect("bounded limit");
        let mut db = self.writer().await?;
        prune(&mut db, owner, before, limit).await
    }

    async fn put_blob(
        &self,
        bytes: &[u8],
        media_type: &str,
        filename: Option<&str>,
    ) -> Result<mpx_protocol::BlobReference> {
        Self::put_blob(self, bytes, media_type, filename.map(str::to_owned)).await
    }

    async fn get_blob(&self, digest: &str) -> Result<Option<crate::StoredBlob>> {
        Self::get_blob(self, digest).await
    }

    async fn has_blob(&self, digest: &str) -> Result<bool> {
        Self::has_blob(self, digest).await
    }

    async fn append_runtime_events(
        &self,
        key: &ConversationKey,
        events: &[crate::RuntimeEvent],
    ) -> Result<()> {
        Self::append_runtime_events(self, key, events).await
    }

    async fn runtime_events(&self, key: &ConversationKey) -> Result<Vec<crate::RuntimeEvent>> {
        Self::runtime_events(self, key).await
    }

    async fn put_extension(
        &self,
        key: &ConversationKey,
        record: &crate::ExtensionRecord,
    ) -> Result<()> {
        Self::put_extension(self, key, record).await
    }

    async fn extensions(
        &self,
        key: &ConversationKey,
        target: Option<crate::ExtensionTarget>,
        target_id: Option<&str>,
    ) -> Result<Vec<crate::ExtensionRecord>> {
        Self::extensions(self, key, target, target_id).await
    }

    async fn delete_extension(
        &self,
        key: &ConversationKey,
        target: crate::ExtensionTarget,
        target_id: &str,
        namespace: &str,
    ) -> Result<bool> {
        Self::delete_extension(self, key, target, target_id, namespace).await
    }
}

#[derive(Clone, Copy)]
enum PageOrder {
    Ascending,
    Descending,
}

impl PageOrder {
    const fn sql(self) -> (&'static str, &'static str) {
        match self {
            Self::Ascending => (">", "ASC"),
            Self::Descending => ("<", "DESC"),
        }
    }
}

fn request_query(
    owner: &str,
    filters: RequestQuery,
    projection: &str,
    order: Option<PageOrder>,
) -> Result<QueryBuilder<Database>> {
    key_part(owner)?;
    let mut query = QueryBuilder::new(format!("SELECT {projection} FROM requests WHERE owner = "));
    query.push_bind(owner.to_owned());
    if let Some(session_id) = filters.session_id {
        key_part(&session_id)?;
        let session = ConversationKey {
            owner: owner.to_owned(),
            conversation: session_id,
        };
        query.push(" AND scope = ").push_bind(digest_key(&session)?);
    }
    if let Some(scope) = filters.conversation {
        scope.validate()?;
        if scope.owner != owner {
            return Err(Error::Invalid("conversation owner mismatch"));
        }
        query.push(" AND scope = ").push_bind(digest_key(&scope)?);
    }
    if let Some(since) = filters.since {
        query.push(" AND started >= ").push_bind(ordered(since));
    }
    if let Some(before) = filters.before {
        query.push(" AND started < ").push_bind(ordered(before));
    }
    for (predicate, value) in [
        (" AND protocol = ", filters.protocol),
        (" AND operation = ", filters.operation),
        (" AND model = ", filters.model),
        (
            " AND outcome = ",
            filters.outcome.map(|value| value.as_str().to_owned()),
        ),
    ] {
        if let Some(value) = value {
            query.push(predicate).push_bind(value);
        }
    }
    if let Some(status) = filters.status {
        query.push(" AND status = ").push_bind(i64::from(status));
    }
    if let Some(trace_id) = filters.trace_id {
        query.push(" AND trace = ").push_bind(trace_id.to_vec());
    }
    if let Some(order) = order {
        let (comparison, order) = order.sql();
        if let Some(cursor) = filters.cursor {
            query
                .push(format!(" AND (started, id) {comparison} ("))
                .push_bind(ordered(cursor.started_at))
                .push(", ")
                .push_bind(cursor.request_id)
                .push(")");
        }
        query
            .push(format!(" ORDER BY started {order}, id {order} LIMIT "))
            .push_bind(page_limit(filters.limit));
    }
    Ok(query)
}

fn read_cost(row: &SqliteRow, column: usize) -> Result<Option<CostSummary>> {
    let json = row.try_get::<Option<&str>, _>(column)?;
    Ok(json.map(serde_json::from_str).transpose()?)
}

fn read_summary(row: &SqliteRow) -> Result<RequestSummary> {
    let (upstream_model, upstream_protocol) = row
        .try_get::<Option<String>, _>(17)?
        .as_deref()
        .map(serde_json::from_str)
        .transpose()?
        .unwrap_or_default();
    Ok(RequestSummary {
        request_id: row.try_get(0)?,
        session_id: row.try_get(16)?,
        started_at: time(row.try_get(1)?),
        observed_at: row.try_get::<i64, _>(2)?.cast_unsigned(),
        duration_ns: row.try_get::<i64, _>(3)?.cast_unsigned(),
        protocol: row.try_get(4)?,
        operation: row.try_get(5)?,
        model: row.try_get(6)?,
        upstream_model,
        upstream_protocol,
        service_tier: row.try_get(7)?,
        status: row.try_get(8)?,
        outcome: row.try_get::<&str, _>(9)?.parse()?,
        usage: mpx_protocol::Usage::builder()
            .maybe_input_tokens(token_count(row, 10)?)
            .maybe_output_tokens(token_count(row, 11)?)
            .maybe_cached_input_tokens(token_count(row, 12)?)
            .cache_writes(serde_json::from_str(row.try_get(13)?)?)
            .maybe_reasoning_tokens(token_count(row, 14)?)
            .build(),
        cost: read_cost(row, 18)?,
        diagnostic_count: read_size(row, 19)?,
        has_translation_warnings: row.try_get(20)?,
        has_call: row.try_get(15)?,
    })
}

struct PreparedBundle {
    bundle: Bundle,
    key: Vec<u8>,
    digest: Vec<u8>,
    request_raw: Option<StoredExchange>,
    attempt_raw: Vec<Option<StoredExchange>>,
}

fn prepare_bundles(bundles: Vec<Bundle>) -> Result<Vec<PreparedBundle>> {
    if bundles.len() > MAX_INGEST_BUNDLES {
        return Err(Error::Limit("ingest bundles"));
    }
    let mut identities = BTreeMap::new();
    let mut prepared = Vec::with_capacity(bundles.len());
    let mut bytes = 0_usize;
    let mut raw_encoder = raw::BodyEncoder::new()?;
    for mut bundle in bundles {
        bundle.validate()?;
        if let Some(call) = &bundle.call {
            bundle.request.call_kind = Some(call.kind);
        }
        let gateway_raw = bundle.request.raw.take();
        let captured_attempts: Vec<_> = bundle
            .attempts
            .iter_mut()
            .map(|attempt| attempt.raw.take())
            .collect();
        let (metadata_digest, length) = digest_counted(&bundle)?;
        let mut hash = Sha256::new().chain_update(metadata_digest);
        let body_bytes: usize = std::iter::once(&gateway_raw)
            .chain(&captured_attempts)
            .map(|exchange| raw::hash_exchange(&mut hash, exchange.as_ref()))
            .sum();
        bytes = bytes.saturating_add(length).saturating_add(body_bytes);
        if bytes > MAX_INGEST_BYTES {
            return Err(Error::Limit("ingest bytes"));
        }
        let hash = hash.finalize().to_vec();
        let key = digest_key(&(&bundle.request.owner, &bundle.request.request_id))?;
        if let Some(previous) = identities.insert(key.clone(), hash.clone())
            && previous != hash
        {
            return Err(Error::Conflict(bundle.request.request_id.clone()));
        }
        let request_raw =
            StoredExchange::encode(&mut raw_encoder, gateway_raw.as_ref(), None, None)?;
        let mut previous = gateway_raw.as_ref();
        let attempt_raw = captured_attempts
            .iter()
            .map(|current| {
                let stored = StoredExchange::encode(
                    &mut raw_encoder,
                    current.as_ref(),
                    previous,
                    gateway_raw.as_ref(),
                )?;
                previous = current.as_ref();
                Ok(stored)
            })
            .collect::<Result<_>>()?;
        prepared.push(PreparedBundle {
            bundle,
            key,
            digest: hash,
            request_raw,
            attempt_raw,
        });
    }
    Ok(prepared)
}

async fn ingest(db: &mut Connection, prepared: Vec<PreparedBundle>) -> Result<()> {
    let mut tx = db.begin_with("BEGIN IMMEDIATE").await?;
    let mut snapshots = BTreeMap::<_, Snapshot>::new();
    for PreparedBundle {
        bundle,
        key,
        digest,
        request_raw,
        attempt_raw,
    } in prepared
    {
        let previous = sqlx::query_scalar!("SELECT bundle_digest FROM requests WHERE key = ?", key)
            .fetch_optional(&mut *tx)
            .await?;
        if let Some(previous) = previous {
            if digest != previous {
                return Err(Error::Conflict(bundle.request.request_id));
            }
            continue;
        }
        let scope = if let Some(conversation) = &bundle.request.conversation {
            let scope = digest_key(conversation)?;
            update_scope(
                &mut tx,
                &scope,
                conversation,
                bundle.request.event.started_at,
            )
            .await?;
            Some(scope)
        } else {
            None
        };
        write_request(
            &mut tx,
            &key,
            &digest,
            scope.as_deref(),
            &bundle,
            request_raw.as_ref(),
        )
        .await?;
        for (attempt, raw) in bundle.attempts.iter().zip(&attempt_raw) {
            write_attempt(&mut tx, &key, attempt, raw.as_ref()).await?;
        }
        if let (Some(scope), Some(conversation), Some(call)) =
            (scope, bundle.request.conversation, bundle.call)
        {
            snapshots
                .entry(scope)
                .or_insert_with(|| Snapshot::empty(conversation.conversation))
                .push(call)?;
        }
    }
    for (scope, snapshot) in snapshots {
        write_transcript(&mut tx, &scope, &snapshot).await?;
    }
    tx.commit().await?;
    Ok(())
}

async fn write_request(
    db: &mut Connection,
    key: &[u8],
    digest: &[u8],
    scope: Option<&[u8]>,
    bundle: &Bundle,
    raw: Option<&StoredExchange>,
) -> Result<()> {
    let request = &bundle.request;
    let payload = serde_json::to_string(request)?;
    let event = &request.event;
    let usage = &event.usage;
    sqlx::query!(
        "INSERT INTO requests (
            key, owner, id, scope, started, observed, duration_ns, protocol, operation, model,
            status, outcome, call_kind, trace, service_tier, has_call, diagnostic_count, input_tokens, output_tokens,
            cache_read_tokens, cache_write_tokens, reasoning_tokens, cache_writes,
            cost_summary, ttft_ns, tpot_ns, bundle_digest, payload, bytes
         ) VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, jsonb(?), ?, ?, ?, ?, jsonb(?), ?
         )",
        key,
        request.owner,
        request.request_id,
        scope,
        ordered(event.started_at),
        event.observed_at.cast_signed(),
        event.duration_ns.cast_signed(),
        event.protocol,
        event.operation,
        event.model,
        event.http.status,
        event.outcome.as_str(),
        request.call_kind.map(CallKind::as_str),
        event.trace.map(|trace| trace.trace_id.to_vec()),
        event.service_tier,
        bundle.call.is_some(),
        sql_size(request.diagnostics.len()),
        usage.input_tokens.map(u64::cast_signed),
        usage.output_tokens.map(u64::cast_signed),
        usage.cached_input_tokens.map(u64::cast_signed),
        usage.reported_cache_writes().map(u64::cast_signed),
        usage.reasoning_tokens.map(u64::cast_signed),
        serde_json::to_string(&usage.cache_writes)?,
        event.cost.as_ref().map(serde_json::to_string).transpose()?,
        event.time_to_first_token_ns.map(u64::cast_signed),
        event.time_per_output_token_ns.map(u64::cast_signed),
        digest,
        payload,
        sql_size(payload.len() + raw.map_or(0, |raw| raw.json_bytes)),
    ).execute(&mut *db).await?;
    raw::write(db, key, REQUEST_ORDINAL, raw).await
}

async fn write_attempt(
    db: &mut Connection,
    key: &[u8],
    attempt: &AttemptLog,
    raw: Option<&StoredExchange>,
) -> Result<()> {
    let payload = serde_json::to_string(attempt)?;
    sqlx::query!(
        "INSERT INTO attempts (request_key, ordinal, payload, bytes) VALUES (?, ?, jsonb(?), ?)",
        key,
        attempt.ordinal,
        payload,
        sql_size(payload.len() + raw.map_or(0, |raw| raw.json_bytes)),
    )
    .execute(&mut *db)
    .await?;
    raw::write(db, key, i64::from(attempt.ordinal), raw).await
}

async fn request_payload(db: &mut Connection, key: &[u8], owner: &str) -> Result<Option<String>> {
    Ok(sqlx::query_scalar!(
        r#"SELECT json(payload) AS "payload!: String" FROM requests WHERE key = ? AND owner = ?"#,
        key,
        owner,
    )
    .fetch_optional(db)
    .await?)
}

async fn read_logs(
    db: &mut Connection,
    key: &[u8],
    payload: &str,
    include_raw: bool,
) -> Result<(RequestLog, Vec<AttemptLog>)> {
    let mut raw = if include_raw {
        raw::read(db, key).await?
    } else {
        BTreeMap::new()
    };
    let mut request: RequestLog = serde_json::from_str(payload)?;
    request.raw = raw.remove(&REQUEST_ORDINAL);
    let mut rows = sqlx::query_scalar!(
        r#"SELECT json(payload) AS "payload!: String" FROM attempts WHERE request_key = ? ORDER BY ordinal"#,
        key,
    ).fetch(db);
    let mut attempts = Vec::new();
    while let Some(payload) = rows.try_next().await? {
        let mut attempt: AttemptLog = serde_json::from_str(&payload)?;
        attempt.raw = raw.remove(&i64::from(attempt.ordinal));
        attempts.push(attempt);
    }
    if !raw.is_empty() {
        return Err(Error::Invalid(
            "captured exchange without a request or attempt",
        ));
    }
    Ok((request, attempts))
}

async fn read_bundles(
    db: &mut Connection,
    mut query: QueryBuilder<Database>,
) -> Result<Vec<Bundle>> {
    // The request query already caps the page size. Finish it before issuing the
    // per-request queries on this connection.
    let rows = query.build().fetch_all(&mut *db).await?;
    let mut bundles = Vec::with_capacity(rows.len());
    for row in rows {
        let key = row.try_get(0)?;
        let payload = row.try_get(2)?;
        let (request, attempts) = read_logs(db, key, payload, true).await?;
        let call = if row.try_get(1)? {
            let scope = request
                .conversation
                .as_ref()
                .ok_or(Error::Invalid("missing conversation for call"))?;
            exact_call(db, scope, &request.request_id).await?
        } else {
            None
        };
        bundles.push(Bundle {
            request,
            attempts,
            call,
        });
    }
    Ok(bundles)
}
