mod graph;
#[cfg(feature = "parquet")]
mod parquet;
mod raw;

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    thread,
    time::{Duration, Instant},
};

use async_channel::{Receiver, Sender};
use async_trait::async_trait;
use rusqlite::{
    Connection, ErrorCode, OpenFlags, OptionalExtension, Row, TransactionBehavior, params,
    params_from_iter, types::Value,
};
use sha2::{Digest as _, Sha256};

use self::graph::{
    collect, exact_call, prune, read_branch, read_conversation, restore, update_scope, write_call,
    write_node,
};
use self::raw::StoredExchange;
use crate::{
    AttemptLog, Bundle, CallRecord, Conversation, ConversationEntry, ConversationKey, CostSummary,
    Error, Event, HttpHeader, MAX_INGEST_BUNDLES, MAX_INGEST_BYTES, RawBody, RawExchange,
    ReadLimits, RequestLog, RequestQuery, RequestSummary, Result, SCHEMA_VERSION, SessionSummary,
    StorageStats, StoreBackend, UsageSummary,
    graph::{MessageInterner, digest_counted},
    key_part,
};

const BUSY_TIMEOUT: Duration = Duration::from_secs(5);
const REQUEST_ORDINAL: i64 = -1;

type Job = Box<dyn FnOnce(&mut Connection) + Send>;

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

const SESSION_MODEL: &str = "(SELECT coalesce(
    (SELECT json_extract(a.payload, '$.event.model')
     FROM attempts a WHERE a.request_key = r.key
       AND json_extract(a.payload, '$.event.model') IS NOT NULL
     ORDER BY a.ordinal DESC LIMIT 1),
    r.model)
  FROM requests r
  WHERE r.scope = c.scope AND (r.model IS NOT NULL OR EXISTS (
      SELECT 1 FROM attempts a WHERE a.request_key = r.key
      AND json_extract(a.payload, '$.event.model') IS NOT NULL))
  ORDER BY r.started DESC, r.id DESC LIMIT 1)";

const LISTED_SESSION: &str = "EXISTS (
    SELECT 1 FROM requests r WHERE r.scope = c.scope AND r.operation = 'generate'
      AND NOT EXISTS (
        SELECT 1 FROM json_each(r.payload, '$.event.http.request_headers') h
        WHERE h.value ->> '$.name' = 'x-codex-turn-metadata' COLLATE NOCASE
          AND CASE WHEN json_valid(h.value ->> '$.value')
                   THEN (h.value ->> '$.value') ->> '$.thread_source'
              END = 'thread_title'
    )
)";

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
    /// Digest of the immutable request bundle containing this attempt.
    pub bundle_digest: [u8; 32],
    db: &'a Connection,
    request_key: &'a [u8],
}

impl CapturedAttemptRequest<'_> {
    /// Load the attempt metadata and complete request body from the scan's snapshot.
    ///
    /// # Errors
    /// Returns an error if the metadata or body cannot be read.
    pub fn read(&self) -> Result<(Event, RawBody)> {
        raw::read_attempt_request(self.db, self.request_key, i64::from(self.ordinal))
    }
}

/// Reads SQLite's change counter on a dedicated connection.
#[derive(Debug)]
pub struct SqliteChangeReader {
    reader: Sender<Job>,
}

impl SqliteChangeReader {
    /// Return a value that changes when another connection commits.
    ///
    /// Compare values from the same reader only.
    ///
    /// # Errors
    /// Returns an error if SQLite cannot read the counter.
    pub async fn data_version(&self) -> Result<i64> {
        run(&self.reader, |db| {
            Ok(db.query_row("PRAGMA data_version", [], |row| row.get(0))?)
        })
        .await
    }
}

/// SQLite backend for a local database shared by processes on one host.
#[derive(Debug, Clone)]
pub struct Sqlite {
    writer: Option<Sender<Job>>,
    readers: Sender<Job>,
    path: Option<PathBuf>,
}

impl Sqlite {
    /// Open a local file in WAL mode with durable commits and a five-second busy timeout.
    ///
    /// # Errors
    /// Returns an error if the file, schema, or workers cannot be opened.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let mut writer = Connection::open_with_flags(
            &path,
            OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_CREATE,
        )?;
        configure(&writer)?;
        initialize(&mut writer)?;
        enable_wal(&writer)?;
        let readers = open_readers(&path, OpenFlags::SQLITE_OPEN_READ_WRITE)?;
        let writer = Some(start_writer(writer)?);
        Ok(Self {
            writer,
            readers,
            path: Some(path),
        })
    }

    /// Open an existing MPX database for queries without initializing its schema.
    ///
    /// # Errors
    /// Returns an error if the file, schema, or reader workers cannot be opened.
    pub fn open_read_only(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let readers = open_readers(&path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
        Ok(Self {
            writer: None,
            readers,
            path: Some(path),
        })
    }

    /// Open a dedicated read-only connection to detect commits to this file.
    ///
    /// # Errors
    /// Returns an error if the store is in memory or the reader cannot open.
    pub fn change_reader(&self) -> Result<SqliteChangeReader> {
        let path = self
            .path
            .as_deref()
            .ok_or(Error::Invalid("store has no file"))?;
        let connection = open_reader(path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
        let (reader, jobs) = async_channel::bounded(1);
        start_worker(connection, jobs, "mpx-sqlite-changes")?;
        Ok(SqliteChangeReader { reader })
    }

    fn writer(&self) -> Result<&Sender<Job>> {
        self.writer
            .as_ref()
            .ok_or(Error::Invalid("database is read-only"))
    }

    /// Open an in-memory database.
    ///
    /// # Errors
    /// Returns an error if the database or worker cannot be created.
    pub fn memory() -> Result<Self> {
        let mut db = Connection::open_in_memory()?;
        configure(&db)?;
        initialize(&mut db)?;
        let writer = start_writer(db)?;
        Ok(Self {
            readers: writer.clone(),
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
        let (sql, args) =
            request_query(owner, query, SUMMARY_COLUMNS, Some(PageOrder::Descending))?;
        self.read_summaries(sql, args).await
    }

    /// Read the nearest requests newer than the cursor, in ascending start time and ID order.
    ///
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
        let (sql, args) = request_query(owner, query, SUMMARY_COLUMNS, Some(PageOrder::Ascending))?;
        self.read_summaries(sql, args).await
    }

    /// Read a limited snapshot ordered by completion observation time and ID, newest first.
    ///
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
        let (mut sql, mut args) = request_query(owner, query, SUMMARY_COLUMNS, None)?;
        // Observation times are stored as signed bit patterns for unsigned nanoseconds.
        sql.push_str(" ORDER BY (observed < 0) DESC, observed DESC, id DESC LIMIT ?");
        args.push(limit.into());
        self.read_summaries(sql, args).await
    }

    async fn read_summaries(&self, sql: String, args: Vec<Value>) -> Result<Vec<RequestSummary>> {
        run(&self.readers, move |db| {
            let mut statement = db.prepare_cached(&sql)?;
            let mut rows = statement.query(params_from_iter(args))?;
            let mut result = Vec::new();
            while let Some(row) = rows.next()? {
                result.push(read_summary(row)?);
            }
            Ok(result)
        })
        .await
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
        run(&self.readers, move |db| {
            let Some(payload) = request_payload(db, &key, &owner)? else {
                return Ok(None);
            };
            let mut request: RequestLog = serde_json::from_str(&payload)?;
            request.raw = None;
            Ok(Some(request))
        })
        .await
    }

    /// List captured bodies without reading their contents.
    ///
    /// The gateway exchange is keyed by `None`; upstream exchanges are keyed by attempt ordinal.
    ///
    /// # Errors
    /// Returns an error if either identifier is invalid or the query fails.
    pub async fn request_bodies(
        &self,
        owner: &str,
        id: &str,
    ) -> Result<BTreeMap<Option<u32>, BodyAvailability>> {
        let (key, owner) = request_lookup(owner, id)?;
        run(&self.readers, move |db| {
            let mut statement = db.prepare_cached(
                "SELECT e.ordinal, e.request_complete IS NOT NULL, e.response_complete IS NOT NULL
                 FROM raw_exchanges e JOIN requests r ON r.key = e.request_key
                 WHERE e.request_key = ? AND r.owner = ?",
            )?;
            let rows = statement.query_map(params![key, owner], |row| {
                let ordinal = match row.get::<_, i64>(0)? {
                    REQUEST_ORDINAL => None,
                    _ => Some(row.get::<_, u32>(0)?),
                };
                Ok((
                    ordinal,
                    BodyAvailability {
                        request: row.get(1)?,
                        response: row.get(2)?,
                    },
                ))
            })?;
            Ok(rows.collect::<rusqlite::Result<_>>()?)
        })
        .await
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
        run(&self.readers, move |db| {
            let tx = db.transaction()?;
            let (payload, ordinal) = match attempt {
                Some(attempt) => {
                    let payload = tx
                        .prepare_cached(
                            "SELECT json(a.payload) FROM attempts a
                             JOIN requests r ON r.key = a.request_key
                             WHERE a.request_key = ? AND r.owner = ? AND a.ordinal = ?",
                        )?
                        .query_row(params![key, owner, attempt], |row| row.get::<_, String>(0))
                        .optional()?;
                    (payload, i64::from(attempt))
                }
                None => (request_payload(&tx, &key, &owner)?, REQUEST_ORDINAL),
            };
            let Some(payload) = payload else {
                return Ok(None);
            };
            let (event, raw_omission) = if attempt.is_some() {
                let log: AttemptLog = serde_json::from_str(&payload)?;
                (log.event, log.raw_omission)
            } else {
                let log: RequestLog = serde_json::from_str(&payload)?;
                (log.event, log.raw_omission)
            };
            let raw = raw::read_exchange(&tx, &key, ordinal)?;
            Ok(Some(HttpExchange {
                event,
                raw,
                raw_omission,
            }))
        })
        .await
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
        run(&self.readers, move |db| {
            let tx = db.transaction()?;
            raw::read_exchange_body(&tx, &key, &owner, ordinal, part)
        })
        .await
    }

    async fn request_logs(
        &self,
        owner: &str,
        id: &str,
        include_raw: bool,
    ) -> Result<Option<(RequestLog, Vec<AttemptLog>)>> {
        let (key, owner) = request_lookup(owner, id)?;
        run(&self.readers, move |db| {
            let tx = db.transaction()?;
            request_payload(&tx, &key, &owner)?
                .map(|payload| read_logs(&tx, &key, &payload, include_raw))
                .transpose()
        })
        .await
    }

    /// Find the most recent request with a transcript for the supplied session ID.
    ///
    /// # Errors
    /// Returns an error if either identifier is invalid or the query fails.
    pub async fn latest_session_call(
        &self,
        owner: &str,
        session_id: &str,
    ) -> Result<Option<(ConversationKey, String)>> {
        key_part(owner)?;
        key_part(session_id)?;
        let owner = owner.to_owned();
        let session_id = session_id.to_owned();
        run(&self.readers, move |db| {
            Ok(db
                .prepare_cached(
                    "SELECT r.id FROM conversations c
                     JOIN requests r ON r.scope = c.scope
                     WHERE c.owner = ? AND c.conversation = ? AND r.has_call = 1
                     ORDER BY r.started DESC, r.id DESC LIMIT 1",
                )?
                .query_row(params![owner, session_id], |row| row.get::<_, String>(0))
                .optional()?
                .map(|id| {
                    (
                        ConversationKey {
                            owner,
                            conversation: session_id,
                        },
                        id,
                    )
                }))
        })
        .await
    }

    /// Find a preferred captured or restored call, falling back to the latest in the conversation.
    ///
    /// # Errors
    /// Returns an error if the key is invalid or the query fails.
    pub async fn select_conversation_call(
        &self,
        key: &ConversationKey,
        preferred: Option<&str>,
    ) -> Result<Option<String>> {
        key.validate()?;
        if let Some(id) = preferred {
            key_part(id)?;
        }
        let scope = digest_key(key)?;
        let preferred = preferred.map(str::to_owned);
        run(&self.readers, move |db| {
            // Compare the decimal strings so SQLite preserves the full unsigned sequence.
            Ok(db
                .prepare_cached(
                    "SELECT coalesce(
                         (SELECT id FROM calls WHERE scope = ?1 AND id = ?2),
                         (SELECT id FROM calls WHERE scope = ?1
                          ORDER BY length(header -> '$.sequence') DESC,
                                   (header -> '$.sequence') DESC, id DESC
                          LIMIT 1)
                     )",
                )?
                .query_row(params![scope, preferred], |row| row.get(0))?)
        })
        .await
    }

    /// Read call headers and their shared message nodes without decoding call envelopes.
    ///
    /// # Errors
    /// Returns an error if the key is invalid, the read limits are exceeded, or the query fails.
    pub async fn conversation_messages(
        &self,
        key: &ConversationKey,
        limits: ReadLimits,
    ) -> Result<(Vec<crate::CallHeader>, BTreeMap<String, crate::MessageNode>)> {
        key.validate()?;
        let key = key.clone();
        run(&self.readers, move |db| {
            graph::read_messages(db, key, limits)
        })
        .await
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
        let owner = key.owner.clone();
        run(&self.readers, move |db| {
            let mut statement = db.prepare_cached(
                "SELECT r.id, r.observed FROM requests r
                 JOIN calls c ON c.scope = r.scope AND c.id = r.id
                 WHERE r.scope = ? AND r.owner = ?",
            )?;
            let rows = statement.query_map(params![scope, owner], |row| {
                Ok((row.get(0)?, row.get::<_, i64>(1)?.cast_unsigned()))
            })?;
            Ok(rows.collect::<rusqlite::Result<_>>()?)
        })
        .await
    }

    /// Read the named gateway request headers for captured calls in a conversation.
    /// Header names are matched case insensitively and repeated values retain their order.
    ///
    /// # Errors
    /// Returns an error if the key is invalid or the query fails.
    pub async fn conversation_request_headers(
        &self,
        key: &ConversationKey,
        names: &[&str],
    ) -> Result<BTreeMap<String, Vec<HttpHeader>>> {
        key.validate()?;
        let scope = digest_key(key)?;
        let names = serde_json::to_string(names)?;
        run(&self.readers, move |db| {
            let mut statement = db.prepare_cached(
                "SELECT r.id, h.value ->> '$.name', h.value ->> '$.value'
                 FROM requests r, json_each(r.payload, '$.event.http.request_headers') h
                 WHERE r.scope = ?1 AND r.has_call = 1
                   AND h.value ->> '$.name' COLLATE NOCASE IN (SELECT value FROM json_each(?2))
                 ORDER BY r.id, h.key",
            )?;
            let mut rows = statement.query(params![scope, names])?;
            let mut headers = BTreeMap::<_, Vec<_>>::new();
            while let Some(row) = rows.next()? {
                headers.entry(row.get(0)?).or_default().push(HttpHeader {
                    name: row.get(1)?,
                    value: row.get(2)?,
                });
            }
            Ok(headers)
        })
        .await
    }

    /// Find the conversation if the supplied session has a captured transcript.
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
        run(&self.readers, move |db| {
            let exists: bool = db
                .prepare_cached("SELECT EXISTS (SELECT 1 FROM calls WHERE scope = ?)")?
                .query_row([scope], |row| row.get(0))?;
            Ok(exists.then_some(key))
        })
        .await
    }

    /// Read a page of sessions ordered by their latest request start and then by ID.
    /// Each listed session contains a generation request other than title generation.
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
        self.session_page(owner, cursor, limit, PageOrder::Descending)
            .await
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
        self.session_page(owner, Some(cursor), limit, PageOrder::Ascending)
            .await
    }

    async fn session_page(
        &self,
        owner: &str,
        cursor: Option<(u64, String)>,
        limit: usize,
        order: PageOrder,
    ) -> Result<Vec<SessionSummary>> {
        key_part(owner)?;
        if let Some((_, id)) = &cursor {
            key_part(id)?;
        }
        let owner = owner.to_owned();
        run(&self.readers, move |db| {
            let (comparison, order) = order.sql();
            let mut args = vec![Value::Text(owner), page_limit(limit).into()];
            // A separate cursor query lets SQLite seek directly to the page boundary.
            let boundary = if let Some((started, id)) = cursor {
                args.extend([ordered(started).into(), Value::Text(id)]);
                format!("AND (started, conversation) {comparison} (?3, ?4)")
            } else {
                String::new()
            };
            let mut statement = db.prepare_cached(&format!(
                "WITH page AS (
                     SELECT scope, conversation, started
                     FROM conversations c
                     WHERE owner = ?1 AND started IS NOT NULL
                       {boundary}
                       AND {LISTED_SESSION}
                     ORDER BY started {order}, conversation {order} LIMIT ?2
                 )
                 SELECT conversation, started, (
                     SELECT count(*) FROM requests r WHERE r.scope = c.scope AND r.owner = ?1
                 ), {SESSION_MODEL}
                 FROM page c ORDER BY started {order}, conversation {order}",
            ))?;
            let entries = statement.query_map(params_from_iter(args), |row| {
                Ok(SessionSummary {
                    id: row.get(0)?,
                    started_at: time(row.get(1)?),
                    requests: row.get::<_, i64>(2)?.cast_unsigned(),
                    model: row.get(3)?,
                })
            })?;
            Ok(entries.collect::<rusqlite::Result<_>>()?)
        })
        .await
    }

    /// Aggregate outcomes and token counts for all matching requests.
    ///
    /// # Errors
    /// Returns an error if filters are invalid or the query fails.
    pub async fn usage_summary(&self, owner: &str, query: RequestQuery) -> Result<UsageSummary> {
        let columns = "outcome, input_tokens, output_tokens, cache_read_tokens, cache_write_tokens,
                       reasoning_tokens, cost_summary";
        let (sql, args) = request_query(owner, query, columns, None)?;
        run(&self.readers, move |db| {
            let mut statement = db.prepare_cached(&sql)?;
            let mut rows = statement.query(params_from_iter(args))?;
            let mut total = UsageSummary::default();
            while let Some(row) = rows.next()? {
                total.requests += 1;
                if let Some(cost) = read_cost(row, 6)? {
                    total.cost.add(&cost);
                }
                match row
                    .get_ref(0)?
                    .as_str()
                    .map_err(rusqlite::Error::from)?
                    .parse()?
                {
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
                    if let Some(value) = token_count(row, column + 1)? {
                        *sum.get_or_insert(0) += u128::from(value);
                    }
                }
            }
            Ok(total)
        })
        .await
    }

    /// Fold a session's upstream attempts with complete captured request bodies in dispatch time order.
    ///
    /// The callback runs on a SQLite reader and can load each request body on demand.
    ///
    /// # Errors
    /// Returns an error if an identifier is invalid or the captures cannot be read.
    pub async fn fold_session_attempt_requests<T: Send + 'static>(
        &self,
        owner: &str,
        session_id: &str,
        mut state: T,
        mut fold: impl FnMut(&mut T, CapturedAttemptRequest<'_>) -> Result<()> + Send + 'static,
    ) -> Result<T> {
        key_part(owner)?;
        key_part(session_id)?;
        let owner = owner.to_owned();
        let session_id = session_id.to_owned();
        run(&self.readers, move |db| {
            let mut statement = db.prepare_cached(
                "SELECT r.id, a.request_key, a.ordinal, r.bundle_digest
                 FROM conversations c JOIN requests r ON r.scope = c.scope
                 JOIN attempts a ON a.request_key = r.key
                 JOIN raw_exchanges e ON e.request_key = a.request_key AND e.ordinal = a.ordinal
                 WHERE c.owner = ?1 AND c.conversation = ?2 AND r.owner = ?1
                   AND e.request_complete = 1
                 ORDER BY a.payload ->> '$.event.started_at', r.id, a.ordinal",
            )?;
            let mut rows = statement.query(params![owner, session_id])?;
            while let Some(row) = rows.next()? {
                fold(
                    &mut state,
                    CapturedAttemptRequest {
                        request_id: row.get_ref(0)?.as_str().map_err(rusqlite::Error::from)?,
                        request_key: row.get_ref(1)?.as_blob().map_err(rusqlite::Error::from)?,
                        ordinal: row.get(2)?,
                        bundle_digest: row.get(3)?,
                        db,
                    },
                )?;
            }
            Ok(state)
        })
        .await
    }

    /// Inspect file sizes, reusable database pages, and pending node cleanup.
    ///
    /// # Errors
    /// Returns an error if storage state cannot be read.
    pub async fn storage_stats(&self) -> Result<StorageStats> {
        let path = self.path.clone();
        run(&self.readers, move |db| {
            let wal = path.as_ref().map(|path| {
                let mut name = path.as_os_str().to_os_string();
                name.push("-wal");
                PathBuf::from(name)
            });
            let (free_bytes, pending_nodes) = db.query_row(
                "SELECT (SELECT freelist_count FROM pragma_freelist_count)
                      * (SELECT page_size FROM pragma_page_size),
                        (SELECT count(*) FROM gc)",
                [],
                |row| {
                    Ok((
                        row.get::<_, i64>(0)?.cast_unsigned(),
                        row.get::<_, i64>(1)?.cast_unsigned(),
                    ))
                },
            )?;
            Ok(StorageStats {
                database_bytes: file_size(path.as_deref())?,
                wal_bytes: file_size(wal.as_deref())?,
                free_bytes,
                pending_nodes,
            })
        })
        .await
    }

    /// Drain pending node cleanup and truncate the write-ahead log.
    ///
    /// # Errors
    /// Returns an error if maintenance fails or another connection prevents truncation.
    pub async fn checkpoint(&self) -> Result<()> {
        run(self.writer()?, |db| {
            loop {
                let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
                let cleaned = collect(&tx)?;
                tx.commit()?;
                if !cleaned {
                    break;
                }
            }
            let busy: bool =
                db.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |row| row.get(0))?;
            if busy {
                return Err(rusqlite::Error::SqliteFailure(
                    rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_BUSY),
                    Some("SQLite WAL checkpoint is busy".into()),
                )
                .into());
            }
            Ok(())
        })
        .await
    }
}

impl From<rusqlite::Error> for Error {
    fn from(error: rusqlite::Error) -> Self {
        Self::Backend(Box::new(error))
    }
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

fn configure(db: &Connection) -> Result<()> {
    db.busy_timeout(BUSY_TIMEOUT)?;
    db.execute_batch("PRAGMA foreign_keys = ON; PRAGMA synchronous = FULL;")?;
    Ok(())
}

fn initialize(db: &mut Connection) -> Result<()> {
    let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let version = schema_version(&tx)?;
    if version == 0
        && tx.query_row(
            "SELECT NOT EXISTS (SELECT 1 FROM sqlite_schema)",
            [],
            |row| row.get(0),
        )?
    {
        tx.execute_batch(include_str!("sqlite/schema.sql"))?;
        tx.pragma_update(None, "user_version", SCHEMA_VERSION)?;
    } else {
        check_schema_version(version)?;
    }
    tx.commit()?;
    Ok(())
}

fn schema_version(db: &Connection) -> Result<i32> {
    Ok(db.pragma_query_value(None, "user_version", |row| row.get(0))?)
}

const fn check_schema_version(version: i32) -> Result<()> {
    if version != SCHEMA_VERSION {
        return Err(Error::Invalid(
            "SQLite schema version mismatch, open a fresh database",
        ));
    }
    Ok(())
}

fn enable_wal(db: &Connection) -> Result<()> {
    let started = Instant::now();
    loop {
        // A concurrent first open can hold a lock while SQLite changes journal mode.
        match db.query_row("PRAGMA journal_mode = WAL", [], |row| {
            row.get::<_, String>(0)
        }) {
            Ok(mode) if mode.eq_ignore_ascii_case("wal") => return Ok(()),
            Ok(_) => return Err(Error::Invalid("SQLite could not enable WAL mode")),
            Err(error)
                if matches!(
                    error.sqlite_error_code(),
                    Some(ErrorCode::DatabaseBusy | ErrorCode::DatabaseLocked)
                ) && started.elapsed() < BUSY_TIMEOUT =>
            {
                thread::sleep(Duration::from_millis(10));
            }
            Err(error) => return Err(error.into()),
        }
    }
}

fn start_writer(db: Connection) -> Result<Sender<Job>> {
    let (sender, jobs) = async_channel::bounded(16);
    start_worker(db, jobs, "mpx-sqlite-writer")?;
    Ok(sender)
}

fn open_readers(path: &Path, flags: OpenFlags) -> Result<Sender<Job>> {
    let (readers, jobs) = async_channel::bounded(16);
    for _ in 0..2 {
        let reader = open_reader(path, flags)?;
        start_worker(reader, jobs.clone(), "mpx-sqlite-reader")?;
    }
    Ok(readers)
}

fn open_reader(path: &Path, flags: OpenFlags) -> Result<Connection> {
    let reader = Connection::open_with_flags(path, flags)?;
    reader.busy_timeout(BUSY_TIMEOUT)?;
    reader.pragma_update(None, "query_only", true)?;
    check_schema_version(schema_version(&reader)?)?;
    Ok(reader)
}

fn start_worker(mut db: Connection, jobs: Receiver<Job>, name: &str) -> Result<()> {
    thread::Builder::new()
        .name(name.to_owned())
        .spawn(move || {
            while let Ok(job) = jobs.recv_blocking() {
                job(&mut db);
            }
        })?;
    Ok(())
}

async fn run<T: Send + 'static>(
    queue: &Sender<Job>,
    task: impl FnOnce(&mut Connection) -> Result<T> + Send + 'static,
) -> Result<T> {
    let (sender, receiver) = futures_channel::oneshot::channel();
    queue
        .send(Box::new(move |db| {
            let _ = sender.send(task(db));
        }))
        .await
        .map_err(|_| Error::Closed)?;
    receiver.await.map_err(|_| Error::Closed)?
}

fn request_lookup(owner: &str, id: &str) -> Result<(Vec<u8>, String)> {
    key_part(owner)?;
    key_part(id)?;
    Ok((digest_key(&(owner, id))?, owner.to_owned()))
}

fn digest_key(value: &impl serde::Serialize) -> Result<Vec<u8>> {
    digest_counted(value).map(|(digest, _)| digest.to_vec())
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

fn token_count(row: &Row<'_>, column: usize) -> rusqlite::Result<Option<u64>> {
    Ok(row.get::<_, Option<i64>>(column)?.map(i64::cast_unsigned))
}

fn sql_size(size: usize) -> i64 {
    i64::try_from(size).unwrap_or(i64::MAX)
}

fn read_size(row: &Row<'_>, column: usize) -> rusqlite::Result<usize> {
    let value = row.get::<_, i64>(column)?;
    usize::try_from(value).map_err(|_| rusqlite::Error::IntegralValueOutOfRange(column, value))
}

#[async_trait]
impl StoreBackend for Sqlite {
    async fn ingest(&self, bundles: Vec<Bundle>) -> Result<()> {
        run(self.writer()?, move |db| ingest(db, bundles)).await
    }

    async fn requests(&self, owner: &str, query: RequestQuery) -> Result<Vec<RequestLog>> {
        let (sql, args) =
            request_query(owner, query, "json(payload)", Some(PageOrder::Descending))?;
        run(&self.readers, move |db| {
            let mut statement = db.prepare_cached(&sql)?;
            let mut rows = statement.query(params_from_iter(args))?;
            let mut result = Vec::new();
            while let Some(row) = rows.next()? {
                result.push(serde_json::from_str(
                    row.get_ref(0)?.as_str().map_err(rusqlite::Error::from)?,
                )?);
            }
            Ok(result)
        })
        .await
    }

    async fn conversations(
        &self,
        owner: &str,
        after: Option<ConversationEntry>,
        limit: usize,
    ) -> Result<Vec<ConversationEntry>> {
        key_part(owner)?;
        let mut sql = format!(
            "SELECT owner, conversation, started, {SESSION_MODEL}
             FROM conversations c WHERE owner = ? AND started IS NOT NULL"
        );
        let mut args = vec![Value::Text(owner.to_owned())];
        if let Some(cursor) = after {
            if cursor.key.owner != owner {
                return Err(Error::Invalid("conversation cursor owner mismatch"));
            }
            sql.push_str(" AND (started, conversation) < (?, ?)");
            args.extend([
                ordered(cursor.started_at).into(),
                cursor.key.conversation.into(),
            ]);
        }
        sql.push_str(" ORDER BY started DESC, conversation DESC LIMIT ?");
        args.push(page_limit(limit).into());
        run(&self.readers, move |db| {
            let mut statement = db.prepare_cached(&sql)?;
            let entries = statement.query_map(params_from_iter(args), |row| {
                Ok(ConversationEntry {
                    key: ConversationKey {
                        owner: row.get(0)?,
                        conversation: row.get(1)?,
                    },
                    started_at: time(row.get(2)?),
                    model: row.get(3)?,
                })
            })?;
            Ok(entries.collect::<rusqlite::Result<_>>()?)
        })
        .await
    }

    async fn request(
        &self,
        owner: &str,
        id: &str,
    ) -> Result<Option<(RequestLog, Vec<AttemptLog>)>> {
        self.request_logs(owner, id, true).await
    }

    async fn bundles(
        &self,
        owner: &str,
        query: RequestQuery,
        limits: ReadLimits,
    ) -> Result<Vec<Bundle>> {
        let (filter, args) = request_filter(owner, query, Some(PageOrder::Descending))?;
        run(&self.readers, move |db| {
            let tx = db.transaction()?;
            read_bundles(&tx, &filter, &args, limits)
        })
        .await
    }

    async fn restore(&self, conversation: Conversation, limits: ReadLimits) -> Result<()> {
        run(self.writer()?, move |db| restore(db, &conversation, limits)).await
    }

    async fn conversation(
        &self,
        key: &ConversationKey,
        limits: ReadLimits,
    ) -> Result<Conversation> {
        key.validate()?;
        let key = key.clone();
        run(&self.readers, move |db| {
            let tx = db.transaction()?;
            read_conversation(&tx, key, limits)
        })
        .await
    }

    async fn branch(
        &self,
        key: &ConversationKey,
        id: &str,
        limits: ReadLimits,
    ) -> Result<Conversation> {
        key.validate()?;
        key_part(id)?;
        let (key, id) = (key.clone(), id.to_owned());
        run(&self.readers, move |db| {
            let tx = db.transaction()?;
            read_branch(&tx, key, &id, limits)
        })
        .await
    }

    async fn call(
        &self,
        key: &ConversationKey,
        id: &str,
        limits: ReadLimits,
    ) -> Result<Option<CallRecord>> {
        key.validate()?;
        key_part(id)?;
        let (key, id) = (key.clone(), id.to_owned());
        run(&self.readers, move |db| {
            let tx = db.transaction()?;
            exact_call(&tx, &key, &id, limits)
        })
        .await
    }

    async fn delete_conversation(&self, key: &ConversationKey) -> Result<usize> {
        key.validate()?;
        let scope = digest_key(key)?;
        run(self.writer()?, move |db| {
            let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
            let deleted = tx.query_row(
                "SELECT count(*) FROM requests WHERE scope = ?",
                [&scope],
                |row| read_size(row, 0),
            )?;
            tx.execute("DELETE FROM conversations WHERE scope = ?", [&scope])?;
            tx.commit()?;
            Ok(deleted)
        })
        .await
    }

    async fn prune(&self, owner: &str, before: u64, limit: usize) -> Result<usize> {
        key_part(owner)?;
        let owner = owner.to_owned();
        let limit = i64::try_from(limit.min(1024)).expect("bounded limit");
        run(self.writer()?, move |db| prune(db, &owner, before, limit)).await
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
    query: RequestQuery,
    projection: &str,
    order: Option<PageOrder>,
) -> Result<(String, Vec<Value>)> {
    let (filter, args) = request_filter(owner, query, order)?;
    Ok((format!("SELECT {projection} {filter}"), args))
}

fn request_filter(
    owner: &str,
    query: RequestQuery,
    order: Option<PageOrder>,
) -> Result<(String, Vec<Value>)> {
    use std::fmt::Write;
    key_part(owner)?;
    let scope = if let Some(scope) = query.conversation {
        scope.validate()?;
        if scope.owner != owner {
            return Err(Error::Invalid("conversation owner mismatch"));
        }
        Some(digest_key(&scope)?)
    } else {
        None
    };
    let mut sql = "FROM requests WHERE owner = ?".to_owned();
    let mut args = vec![Value::Text(owner.to_owned())];
    if let Some(session_id) = query.session_id {
        key_part(&session_id)?;
        sql.push_str(
            " AND scope IN (SELECT scope FROM conversations WHERE owner = ? AND conversation = ?)",
        );
        args.extend([Value::Text(owner.to_owned()), Value::Text(session_id)]);
    }
    for (filter, value) in [
        (" AND started >= ?", query.since.map(|v| ordered(v).into())),
        (" AND started < ?", query.before.map(|v| ordered(v).into())),
        (" AND scope = ?", scope.map(Value::Blob)),
        (" AND protocol = ?", query.protocol.map(Value::Text)),
        (" AND operation = ?", query.operation.map(Value::Text)),
        (" AND model = ?", query.model.map(Value::Text)),
        (
            " AND outcome = ?",
            query.outcome.map(|v| Value::Text(v.as_str().into())),
        ),
        (" AND status = ?", query.status.map(|v| i64::from(v).into())),
        (
            " AND trace = ?",
            query.trace_id.map(|v| Value::Blob(v.to_vec())),
        ),
    ] {
        if let Some(value) = value {
            sql.push_str(filter);
            args.push(value);
        }
    }
    if let Some(order) = order {
        let (comparison, order) = order.sql();
        if let Some(cursor) = query.cursor {
            write!(sql, " AND (started, id) {comparison} (?, ?)").expect("write to String");
            args.extend([ordered(cursor.started_at).into(), cursor.request_id.into()]);
        }
        write!(sql, " ORDER BY started {order}, id {order} LIMIT ?").expect("write to String");
        args.push(page_limit(query.limit).into());
    }
    Ok((sql, args))
}

fn read_cost(row: &Row<'_>, column: usize) -> Result<Option<CostSummary>> {
    let json = row
        .get_ref(column)?
        .as_str_or_null()
        .map_err(rusqlite::Error::from)?;
    Ok(json.map(serde_json::from_str).transpose()?)
}

fn read_summary(row: &Row<'_>) -> Result<RequestSummary> {
    let (upstream_model, upstream_protocol) = row
        .get::<_, Option<String>>(17)?
        .as_deref()
        .map(serde_json::from_str)
        .transpose()?
        .unwrap_or_default();
    Ok(RequestSummary {
        request_id: row.get(0)?,
        session_id: row.get(16)?,
        started_at: time(row.get(1)?),
        observed_at: row.get::<_, i64>(2)?.cast_unsigned(),
        duration_ns: row.get::<_, i64>(3)?.cast_unsigned(),
        protocol: row.get(4)?,
        operation: row.get(5)?,
        model: row.get(6)?,
        upstream_model,
        upstream_protocol,
        service_tier: row.get(7)?,
        status: row.get(8)?,
        outcome: row
            .get_ref(9)?
            .as_str()
            .map_err(rusqlite::Error::from)?
            .parse()?,
        usage: mpx_protocol::Usage::builder()
            .maybe_input_tokens(token_count(row, 10)?)
            .maybe_output_tokens(token_count(row, 11)?)
            .maybe_cached_input_tokens(token_count(row, 12)?)
            .cache_writes(serde_json::from_str(
                row.get_ref(13)?.as_str().map_err(rusqlite::Error::from)?,
            )?)
            .maybe_reasoning_tokens(token_count(row, 14)?)
            .build(),
        cost: read_cost(row, 18)?,
        diagnostic_count: read_size(row, 19)?,
        has_translation_warnings: row.get(20)?,
        has_call: row.get(15)?,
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

fn ingest(db: &mut Connection, bundles: Vec<Bundle>) -> Result<()> {
    if bundles.is_empty() {
        return Ok(());
    }
    let prepared = prepare_bundles(bundles)?;
    let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    {
        let mut known = tx.prepare_cached("SELECT bundle_digest FROM requests WHERE key = ?")?;
        let mut interners = BTreeMap::<Vec<u8>, MessageInterner>::new();
        for PreparedBundle {
            bundle,
            key,
            digest,
            request_raw,
            attempt_raw,
        } in prepared
        {
            let previous: Option<Vec<u8>> = known.query_row([&key], |row| row.get(0)).optional()?;
            if let Some(previous) = previous {
                if digest != previous {
                    return Err(Error::Conflict(bundle.request.request_id));
                }
                continue;
            }
            let scope = bundle
                .request
                .conversation
                .as_ref()
                .map(|conversation| {
                    let scope = digest_key(conversation)?;
                    update_scope(&tx, &scope, conversation, bundle.request.event.started_at)?;
                    Ok::<_, Error>(scope)
                })
                .transpose()?;
            write_request(
                &tx,
                &key,
                &digest,
                scope.as_deref(),
                &bundle,
                request_raw.as_ref(),
            )?;
            for (attempt, raw) in bundle.attempts.iter().zip(&attempt_raw) {
                write_attempt(&tx, &key, attempt, raw.as_ref())?;
            }
            if let (Some(scope), Some(call)) = (scope, bundle.call) {
                let compact = interners.entry(scope.clone()).or_default().split(call)?;
                write_call(&tx, &scope, &compact)?;
            }
        }
        for (scope, messages) in interners {
            for node in messages.nodes() {
                write_node(&tx, &scope, &node)?;
            }
        }
    }
    tx.commit()?;
    Ok(())
}

fn write_request(
    db: &Connection,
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
    db.prepare_cached(
        "INSERT INTO requests (
            key, owner, id, scope, started, observed, duration_ns, protocol, operation, model,
            status, outcome, trace, service_tier, has_call, diagnostic_count, input_tokens, output_tokens,
            cache_read_tokens, cache_write_tokens, reasoning_tokens, cache_writes,
            cost_summary, ttft_ns, tpot_ns, bundle_digest, payload, bytes
         ) VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, jsonb(?), ?, ?, ?, ?, jsonb(?), ?
         )",
    )?
    .execute(params![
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
    ])?;
    raw::write(db, key, REQUEST_ORDINAL, raw)
}

fn write_attempt(
    db: &Connection,
    key: &[u8],
    attempt: &AttemptLog,
    raw: Option<&StoredExchange>,
) -> Result<()> {
    let payload = serde_json::to_string(attempt)?;
    db.prepare_cached(
        "INSERT INTO attempts (request_key, ordinal, payload, bytes) VALUES (?, ?, jsonb(?), ?)",
    )?
    .execute(params![
        key,
        attempt.ordinal,
        payload,
        sql_size(payload.len() + raw.map_or(0, |raw| raw.json_bytes)),
    ])?;
    raw::write(db, key, i64::from(attempt.ordinal), raw)
}

fn request_payload(db: &Connection, key: &[u8], owner: &str) -> Result<Option<String>> {
    Ok(db
        .prepare_cached("SELECT json(payload) FROM requests WHERE key = ? AND owner = ?")?
        .query_row(params![key, owner], |row| row.get(0))
        .optional()?)
}

fn read_logs(
    db: &Connection,
    key: &[u8],
    payload: &str,
    include_raw: bool,
) -> Result<(RequestLog, Vec<AttemptLog>)> {
    let mut raw = if include_raw {
        raw::read(db, key)?
    } else {
        BTreeMap::new()
    };
    let mut request: RequestLog = serde_json::from_str(payload)?;
    request.raw = raw.remove(&REQUEST_ORDINAL);
    let mut statement = db.prepare_cached(
        "SELECT json(payload) FROM attempts WHERE request_key = ? ORDER BY ordinal",
    )?;
    let mut rows = statement.query([key])?;
    let mut attempts = Vec::new();
    while let Some(row) = rows.next()? {
        let mut attempt: AttemptLog =
            serde_json::from_str(row.get_ref(0)?.as_str().map_err(rusqlite::Error::from)?)?;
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

fn read_bundles(
    db: &Connection,
    filter: &str,
    args: &[Value],
    limits: ReadLimits,
) -> Result<Vec<Bundle>> {
    let totals = format!(
        "WITH page AS (SELECT key, bytes {filter})
         SELECT count(*), coalesce(sum(bytes + coalesce(
           (SELECT sum(bytes) FROM attempts WHERE request_key = page.key), 0
         )), 0) FROM page"
    );
    let (rows, bytes): (usize, usize) = db.query_row(&totals, params_from_iter(args), |row| {
        Ok((read_size(row, 0)?, read_size(row, 1)?))
    })?;
    if rows > limits.rows {
        return Err(Error::Limit("export rows"));
    }
    if bytes > limits.bytes {
        return Err(Error::Limit("export bytes"));
    }

    let sql = format!("SELECT key, has_call, json(payload) {filter}");
    let mut statement = db.prepare_cached(&sql)?;
    let mut rows = statement.query(params_from_iter(args))?;
    let mut bundles = Vec::new();
    let mut remaining = limits.bytes;
    while let Some(row) = rows.next()? {
        let key = row.get_ref(0)?.as_blob().map_err(rusqlite::Error::from)?;
        let payload = row.get_ref(2)?.as_str().map_err(rusqlite::Error::from)?;
        let (request, attempts) = read_logs(db, key, payload, true)?;
        let call = if row.get(1)? {
            let scope = request
                .conversation
                .as_ref()
                .ok_or(Error::Invalid("missing conversation for call"))?;
            exact_call(
                db,
                scope,
                &request.request_id,
                ReadLimits {
                    bytes: remaining,
                    ..limits
                },
            )?
        } else {
            None
        };
        let mut bundle = Bundle {
            request,
            attempts,
            call,
        };
        remaining = remaining
            .checked_sub(bundle.json_size()?)
            .ok_or(Error::Limit("export bytes"))?;
        bundles.push(bundle);
    }
    Ok(bundles)
}
