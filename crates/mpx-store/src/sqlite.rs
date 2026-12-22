mod annotations;
mod archive;
mod blobs;
mod compression;
mod connection;
mod events;
mod graph;
mod ingest;
mod maintenance;
mod metadata;
mod requests;
mod sessions;
mod warc;
mod warc_export;

use std::{
    collections::BTreeMap,
    ops::{Deref, DerefMut},
    path::{Path, PathBuf},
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

use crate::{
    AttemptLog, Bundle, Conversation, ConversationEntry, ConversationKey, CostSummary, Error,
    MAX_INGEST_BUNDLES, MAX_INGEST_BYTES, RawBody, RawExchange, RequestCompletion, RequestLog,
    RequestQuery, RequestSummary, Result, SCHEMA_VERSION, SessionSummary, StorageStats,
    StoreBackend, UsageSummary, key_part,
};
use connection::{
    check_schema, connection_options, enable_wal, file_options, initialize, open_readers,
    reader_options, schema_version,
};
use graph::{exact_call, read_conversation};
use maintenance::prune;
use mpx_graph::{CallKind, CallRecord, MessageGraph};
use mpx_model::json::digest_counted;
use requests::read_bundles;
use sessions::{request_query, session_model};

const BUSY_TIMEOUT: Duration = Duration::from_secs(5);
const READ_BATCH_SIZE: u16 = 256;
/// Metadata and captured bodies for one gateway or upstream HTTP exchange.
#[derive(Debug)]
pub struct HttpExchange {
    /// Completion metadata for this exchange.
    pub event: RequestCompletion,
    /// Bodies observed at this boundary, when any were recorded.
    pub raw: Option<RawExchange>,
    /// Reason capture was omitted, when recorded.
    pub raw_omission: Option<String>,
}

/// Counts from one WARC 1.1 session export.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WarcExportStats {
    /// Gateway requests visited in the session.
    pub requests: u64,
    /// Captured HTTP WARC records written, excluding the opening `warcinfo`.
    pub records: u64,
}

/// Captured bodies available for an HTTP exchange.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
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
    request_key: i64,
}

/// Read-only inputs for estimating missing costs while aggregating request usage.
#[derive(Debug)]
pub struct UnpricedRequest<'a> {
    /// Gateway request ID.
    pub request_id: &'a str,
    /// Content digest of this request and all of its attempts.
    pub bundle_sha256: [u8; 32],
    attempts: &'a str,
}

impl UnpricedRequest<'_> {
    /// Decode only attempts marked unavailable, without loading captured bodies.
    ///
    /// # Errors
    /// Returns an error if stored attempt metadata cannot be decoded.
    pub fn attempts(&self) -> Result<Vec<AttemptLog>> {
        Ok(serde_json::from_str(self.attempts)?)
    }
}

impl CapturedAttemptRequest<'_> {
    /// Load the attempt metadata and complete request body from the scan's snapshot.
    ///
    /// # Errors
    /// Returns an error if the metadata or body cannot be read.
    pub async fn read(&mut self) -> Result<(RequestCompletion, RawBody)> {
        requests::read_attempt_request(self.db, self.request_key, i64::from(self.ordinal)).await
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
    // Limit prepared batches without blocking unrelated stores.
    preparation: Arc<Mutex<()>>,
    immutable: bool,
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
        let readers = open_readers(reader_options(&path, false)?).await?;
        Ok(Self {
            preparation: Arc::default(),
            immutable: false,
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
        Self::open_reader(path, false).await
    }

    /// Open a finalized standalone snapshot without locks or change detection.
    /// The caller must keep the file unchanged until all readers close.
    /// Use [`Self::open_read_only`] for live files.
    /// # Errors
    /// Fails for WAL or rollback journal sidecars, incompatible schemas or I/O errors.
    pub async fn open_immutable(path: impl AsRef<Path>) -> Result<Self> {
        let path = std::path::absolute(path)?;
        for suffix in ["-wal", "-journal"] {
            let mut name = path.as_os_str().to_owned();
            name.push(suffix);
            if Path::new(&name).try_exists()? {
                return Err(Error::Invalid(
                    "immutable snapshots must have no WAL or journal",
                ));
            }
        }
        Self::open_reader(path, true).await
    }

    async fn open_reader(path: PathBuf, immutable: bool) -> Result<Self> {
        let options = if immutable {
            connection::source_options(&path, true)?
                .read_only(true)
                .pragma("query_only", "ON")
                .pragma("mmap_size", "268435456")
        } else {
            reader_options(&path, true)?
        };
        let readers = open_readers(options).await?;
        Ok(Self {
            preparation: Arc::default(),
            immutable,
            writer: None,
            readers: Readers::File(readers),
            path: Some(path),
        })
    }

    /// Open a dedicated read-only connection to detect commits to this file.
    /// # Errors
    /// Returns an error if the store is in memory or the reader cannot open.
    pub async fn change_reader(&self) -> Result<SqliteChangeReader> {
        if self.immutable {
            return Err(Error::Invalid("immutable snapshots cannot track changes"));
        }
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
    ///
    /// ```
    /// use mpx_graph::CallRecord;
    /// use mpx_model::{Message, ModelRequest, ModelResponse};
    /// use mpx_store::{Bundle, ConversationKey, Sqlite, StoreBackend};
    ///
    /// #[tokio::main(flavor = "current_thread")]
    /// async fn main() -> mpx_store::Result<()> {
    ///     let store = Sqlite::memory().await?;
    ///     let key = ConversationKey::new("owner", "chat")?;
    ///     let request = ModelRequest::new("model", [Message::user("Hello")]);
    ///     let call = CallRecord::new("request-1", 1, request, ModelResponse::text("Hi"));
    ///     let start_ns = 1_700_000_000_000_000_000;
    ///     let bundle = Bundle::from_call(key.clone(), call, start_ns, start_ns + 50_000_000)?;
    ///     store.ingest(vec![bundle]).await?;
    ///
    ///     let saved = store.conversation(&key).await?;
    ///     let thread = saved.transcript.main_or_latest().unwrap();
    ///     assert_eq!(thread.tip_id(), "request-1");
    ///     assert_eq!(thread.messages().len(), 2);
    ///     Ok(())
    /// }
    /// ```
    /// # Errors
    /// Returns an error if the database or connection cannot be created.
    pub async fn memory() -> Result<Self> {
        let mut db = connection_options().in_memory(true).connect().await?;
        initialize(&mut db).await?;
        let writer = Arc::new(Mutex::new(db));
        Ok(Self {
            readers: Readers::Memory(Arc::clone(&writer)),
            preparation: Arc::default(),
            immutable: false,
            writer: Some(writer),
            path: None,
        })
    }
}

async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T> + Send + 'static,
) -> Result<T> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|e| Error::Backend(Box::new(e)))?
}
fn number(n: u64) -> Result<i64> {
    i64::try_from(n).map_err(|_| Error::Invalid("number exceeds SQLite integer range"))
}
const fn time(n: i64) -> u64 {
    n.cast_unsigned()
}
async fn scope_id(db: &mut Connection, key: &ConversationKey) -> Result<Option<i64>> {
    key.validate()?;
    Ok(sqlx::query_scalar!(
        "SELECT id FROM conversations WHERE owner=? AND external_id=?",
        key.owner,
        key.conversation
    )
    .fetch_optional(db)
    .await?)
}
async fn ensure_scope(
    db: &mut Connection,
    key: &ConversationKey,
    started: Option<i64>,
) -> Result<i64> {
    key.validate()?;
    Ok(sqlx::query_scalar!(r#"INSERT INTO conversations(owner,external_id,last_activity_ns) VALUES(?,?,?)
       ON CONFLICT(owner,external_id) DO UPDATE SET last_activity_ns=coalesce(max(last_activity_ns,excluded.last_activity_ns),last_activity_ns,excluded.last_activity_ns)
       RETURNING id AS "id!: i64""#,key.owner,key.conversation,started).fetch_one(db).await?)
}
fn page_limit(limit: usize) -> i64 {
    i64::try_from(if limit == 0 { 100 } else { limit.min(1000) }).expect("bounded page size")
}
fn sql_size(size: usize) -> i64 {
    i64::try_from(size).unwrap_or(i64::MAX)
}

fn decoded_size(value: i64) -> Result<usize> {
    usize::try_from(value).map_err(|_| Error::Invalid("stored size out of range"))
}

impl StoreBackend for Sqlite {
    async fn ingest(&self, bundles: Vec<Bundle>) -> Result<()> {
        ingest::ingest(self, bundles).await
    }
    async fn requests(&self, owner: &str, query: RequestQuery) -> Result<Vec<RequestLog>> {
        let mut query = request_query(owner, query, "json(metadata)", Some(PageOrder::Descending))?;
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
            "SELECT owner, external_id, last_activity_ns, {}
             FROM conversations c WHERE owner = ",
            session_model()
        ));
        query
            .push_bind(owner.to_owned())
            .push(" AND last_activity_ns IS NOT NULL");
        if let Some(cursor) = after {
            if cursor.key.owner != owner {
                return Err(Error::Invalid("conversation cursor owner mismatch"));
            }
            query
                .push(" AND (last_activity_ns, external_id) < (")
                .push_bind(number(cursor.started_at)?)
                .push(", ")
                .push_bind(cursor.key.conversation)
                .push(")");
        }
        query
            .push(" ORDER BY last_activity_ns DESC, external_id DESC LIMIT ")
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
        let query = request_query(owner, query, "id", Some(PageOrder::Descending))?;
        let mut db = self.reader().await?;
        let mut tx = db.begin().await?;
        let bundles = read_bundles(&mut tx, query).await?;
        tx.commit().await?;
        drop(db);
        Ok(bundles)
    }

    async fn restore(&self, conversation: Conversation) -> Result<()> {
        ingest::restore(self, conversation).await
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
        let mut db = self.writer().await?;
        let mut tx = db.begin_with("BEGIN IMMEDIATE").await?;
        let scope = scope_id(&mut tx, key).await?;
        let deleted = sqlx::query_scalar!(
            r#"SELECT count(*) AS "deleted!: i64" FROM requests WHERE conversation_id = ?"#,
            scope,
        )
        .fetch_one(&mut *tx)
        .await?;
        sqlx::query!("DELETE FROM conversations WHERE id = ?", scope)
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
        owner: &str,
        bytes: &[u8],
        media_type: &str,
        filename: Option<&str>,
    ) -> Result<mpx_model::BlobReference> {
        Self::put_blob(self, owner, bytes, media_type, filename).await
    }

    async fn get_blob(&self, owner: &str, digest: &str) -> Result<Option<Vec<u8>>> {
        Self::get_blob(self, owner, digest).await
    }

    async fn has_blob(&self, owner: &str, digest: &str) -> Result<bool> {
        Self::has_blob(self, owner, digest).await
    }

    async fn release_blob(&self, owner: &str, digest: &str) -> Result<bool> {
        Self::release_blob(self, owner, digest).await
    }
    async fn append_events(&self, key: &ConversationKey, events: &[crate::Event]) -> Result<()> {
        Self::append_events(self, key, events).await
    }

    async fn events(&self, key: &ConversationKey) -> Result<Vec<crate::Event>> {
        Self::events(self, key).await
    }

    async fn put_annotation(
        &self,
        key: &ConversationKey,
        record: &crate::AnnotationRecord,
    ) -> Result<()> {
        Self::put_annotation(self, key, record).await
    }

    async fn annotations(
        &self,
        key: &ConversationKey,
        target: Option<crate::AnnotationTarget>,
        target_id: Option<&str>,
    ) -> Result<Vec<crate::AnnotationRecord>> {
        Self::annotations(self, key, target, target_id).await
    }

    async fn delete_annotation(
        &self,
        key: &ConversationKey,
        target: crate::AnnotationTarget,
        target_id: &str,
        namespace: &str,
    ) -> Result<bool> {
        Self::delete_annotation(self, key, target, target_id, namespace).await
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
