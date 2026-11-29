mod graph;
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

use self::graph::{
    collect, exact_call, prune, read_branch, read_conversation, restore, update_scope, write_call,
    write_node,
};
use self::raw::StoredExchange;
use crate::{
    AttemptLog, Bundle, CallRecord, Conversation, ConversationEntry, ConversationKey, Error,
    MAX_INGEST_BUNDLES, MAX_INGEST_BYTES, ReadLimits, RequestLog, RequestQuery, RequestSummary,
    Result, StorageStats, StoreBackend, TokenUsage, UsageSummary,
    graph::{MessageInterner, digest_counted},
    key_part,
};

const BUSY_TIMEOUT: Duration = Duration::from_secs(5);
const REQUEST_ORDINAL: i64 = -1;

type Job = Box<dyn FnOnce(&mut Connection) + Send>;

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
        let (sql, args) = request_query(
            owner,
            query,
            "id, started, observed, duration_ns, protocol, operation, model, service_tier,
             status, outcome, input_tokens, output_tokens, cache_read_tokens, json(cache_writes),
             reasoning_tokens, has_call",
            true,
        )?;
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

    /// Aggregate outcomes and token counts for all matching requests.
    ///
    /// # Errors
    /// Returns an error if filters are invalid or the query fails.
    pub async fn usage_summary(&self, owner: &str, query: RequestQuery) -> Result<UsageSummary> {
        let (sql, args) = request_query(
            owner,
            query,
            "outcome, input_tokens, output_tokens, cache_read_tokens, cache_write_tokens,
             reasoning_tokens",
            false,
        )?;
        run(&self.readers, move |db| {
            let mut statement = db.prepare_cached(&sql)?;
            let mut rows = statement.query(params_from_iter(args))?;
            let mut total = UsageSummary::default();
            while let Some(row) = rows.next()? {
                total.requests += 1;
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
    tx.execute_batch(include_str!("sqlite/schema.sql"))?;
    // Older files also use version 0. A fresh file is required for this layout.
    let supports_raw_repeats: bool = tx.query_row(
        "SELECT instr(sql, 'CONSTRAINT raw_request_capture') > 0
         FROM sqlite_schema WHERE type = 'table' AND name = 'raw_exchanges'",
        [],
        |row| row.get(0),
    )?;
    if !supports_raw_repeats {
        return Err(Error::Invalid(
            "SQLite schema changed, open a fresh database",
        ));
    }
    tx.commit()?;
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
        let reader = Connection::open_with_flags(path, flags)?;
        reader.busy_timeout(BUSY_TIMEOUT)?;
        reader.pragma_update(None, "query_only", true)?;
        reader.prepare("SELECT key, payload FROM requests LIMIT 0")?;
        start_worker(reader, jobs.clone(), "mpx-sqlite-reader")?;
    }
    Ok(readers)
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
        let (sql, args) = request_query(owner, query, "json(payload)", true)?;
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
        let mut sql = "SELECT owner, conversation, namespace, started
                       FROM conversations WHERE owner = ? AND started IS NOT NULL"
            .to_owned();
        let mut args = vec![Value::Text(owner.to_owned())];
        if let Some(cursor) = after {
            if cursor.key.owner != owner {
                return Err(Error::Invalid("conversation cursor owner mismatch"));
            }
            sql.push_str(" AND (started, conversation, namespace) < (?, ?, ?)");
            args.extend([
                ordered(cursor.started_at).into(),
                cursor.key.conversation.into(),
                cursor.key.namespace.into(),
            ]);
        }
        sql.push_str(" ORDER BY started DESC, conversation DESC, namespace DESC LIMIT ?");
        args.push(page_limit(limit).into());
        run(&self.readers, move |db| {
            let mut statement = db.prepare_cached(&sql)?;
            let entries = statement.query_map(params_from_iter(args), |row| {
                Ok(ConversationEntry {
                    key: ConversationKey {
                        owner: row.get(0)?,
                        conversation: row.get(1)?,
                        namespace: row.get(2)?,
                    },
                    started_at: time(row.get(3)?),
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
        key_part(owner)?;
        key_part(id)?;
        let key = digest_key(&(owner, id))?;
        let owner = owner.to_owned();
        run(&self.readers, move |db| {
            let tx = db.transaction()?;
            let payload: Option<String> = tx
                .prepare_cached("SELECT json(payload) FROM requests WHERE key = ? AND owner = ?")?
                .query_row(params![key, owner], |row| row.get(0))
                .optional()?;
            payload
                .map(|payload| read_logs(&tx, &key, &payload))
                .transpose()
        })
        .await
    }

    async fn bundles(
        &self,
        owner: &str,
        query: RequestQuery,
        limits: ReadLimits,
    ) -> Result<Vec<Bundle>> {
        let (filter, args) = request_filter(owner, query, true)?;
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

fn request_query(
    owner: &str,
    query: RequestQuery,
    projection: &str,
    paged: bool,
) -> Result<(String, Vec<Value>)> {
    let (filter, args) = request_filter(owner, query, paged)?;
    Ok((format!("SELECT {projection} {filter}"), args))
}

fn request_filter(owner: &str, query: RequestQuery, paged: bool) -> Result<(String, Vec<Value>)> {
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
    if paged {
        if let Some(cursor) = query.cursor {
            sql.push_str(" AND (started, id) < (?, ?)");
            args.extend([ordered(cursor.started_at).into(), cursor.request_id.into()]);
        }
        sql.push_str(" ORDER BY started DESC, id DESC LIMIT ?");
        args.push(page_limit(query.limit).into());
    }
    Ok((sql, args))
}

fn read_summary(row: &Row<'_>) -> Result<RequestSummary> {
    Ok(RequestSummary {
        request_id: row.get(0)?,
        started_at: time(row.get(1)?),
        observed_at: row.get::<_, i64>(2)?.cast_unsigned(),
        duration_ns: row.get::<_, i64>(3)?.cast_unsigned(),
        protocol: row.get(4)?,
        operation: row.get(5)?,
        model: row.get(6)?,
        service_tier: row.get(7)?,
        status: row.get(8)?,
        outcome: row
            .get_ref(9)?
            .as_str()
            .map_err(rusqlite::Error::from)?
            .parse()?,
        usage: TokenUsage {
            input: token_count(row, 10)?,
            output: token_count(row, 11)?,
            cache_read: token_count(row, 12)?,
            cache_writes: serde_json::from_str(
                row.get_ref(13)?.as_str().map_err(rusqlite::Error::from)?,
            )?,
            reasoning: token_count(row, 14)?,
        },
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
    for mut bundle in bundles {
        bundle.validate()?;
        let (hash, length) = digest_counted(&bundle)?;
        bytes = bytes.saturating_add(length);
        if bytes > MAX_INGEST_BYTES {
            return Err(Error::Limit("ingest bytes"));
        }
        let hash = hash.to_vec();
        let key = digest_key(&(&bundle.request.owner, &bundle.request.request_id))?;
        if let Some(previous) = identities.insert(key.clone(), hash.clone())
            && previous != hash
        {
            return Err(Error::Conflict(bundle.request.request_id.clone()));
        }
        let mut previous_raw = bundle.request.raw.take();
        let request_raw = StoredExchange::encode(previous_raw.as_ref(), None)?;
        let attempt_raw = bundle
            .attempts
            .iter_mut()
            .map(|attempt| {
                let current = attempt.raw.take();
                let stored = StoredExchange::encode(current.as_ref(), previous_raw.as_ref())?;
                previous_raw = current;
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
        let mut known = tx.prepare_cached("SELECT digest FROM requests WHERE key = ?")?;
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
            status, outcome, trace, service_tier, has_call, input_tokens, output_tokens,
            cache_read_tokens, cache_write_tokens, reasoning_tokens, cache_writes, digest, payload, bytes
         ) VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, jsonb(?), ?, jsonb(?), ?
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
        event.status,
        event.outcome.as_str(),
        event.trace.map(|trace| trace.trace_id.to_vec()),
        event.service_tier,
        bundle.call.is_some(),
        usage.input.map(u64::cast_signed),
        usage.output.map(u64::cast_signed),
        usage.cache_read.map(u64::cast_signed),
        usage.cache_write_tokens().map(u64::cast_signed),
        usage.reasoning.map(u64::cast_signed),
        serde_json::to_string(&usage.cache_writes)?,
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

fn read_logs(db: &Connection, key: &[u8], payload: &str) -> Result<(RequestLog, Vec<AttemptLog>)> {
    let mut raw = raw::read(db, key)?;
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
        let (request, attempts) = read_logs(db, key, payload)?;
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
