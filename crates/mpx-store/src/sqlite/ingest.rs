use super::*;
use blobs::{Batch, Hash, Pending};
use graph::Transcript;
use warc::Direction as WarcDirection;

pub(super) fn identity(bundle: &mut Bundle) -> Result<(Hash, usize)> {
    bundle.validate()?;
    if let Some(call) = &bundle.call {
        bundle.request.call_kind = Some(call.kind);
    }
    let raw = bundle.request.raw.take();
    let attempts: Vec<_> = bundle.attempts.iter_mut().map(|a| a.raw.take()).collect();
    let (metadata, mut size) = digest_counted(&bundle)?;
    let mut hash = Sha256::new().chain_update(metadata);
    for capture in std::iter::once(&raw).chain(&attempts) {
        size = size.saturating_add(hash_exchange(&mut hash, capture.as_ref()));
    }
    bundle.request.raw = raw;
    for (a, r) in bundle.attempts.iter_mut().zip(attempts) {
        a.raw = r;
    }
    Ok((hash.finalize().into(), size))
}
// Frame each exchange and direction so absence, empty bodies, and completion affect identity.
fn hash_exchange(hash: &mut Sha256, raw: Option<&RawExchange>) -> usize {
    hash.update([u8::from(raw.is_some())]);
    let Some(raw) = raw else { return 0 };
    for body in [&raw.request, &raw.response] {
        if let Some(body) = body {
            hash.update([1 + u8::from(body.complete)]);
            hash.update((body.bytes.len() as u64).to_le_bytes());
            hash.update(&body.bytes);
        } else {
            hash.update([0]);
        }
    }
    raw.json_field_bytes()
}

struct WarcRecord {
    digest: Hash,
    complete: bool,
    chunks: Vec<Hash>,
}
impl WarcRecord {
    fn prepare(owner: &str, bytes: &[u8], complete: bool, pending: &mut Pending) -> Result<Self> {
        // Keep small records in one blob.
        // Content-defined boundaries re-align after a prefix edit or model rewrite.
        let chunks = if bytes.len() <= 16 * 1024 {
            vec![pending.add(owner, bytes.to_vec())?]
        } else {
            fastcdc::v2020::FastCDC::new(bytes, 2048, 8192, 65536)
                .map(|c| pending.add(owner, &bytes[c.offset..c.offset + c.length]))
                .collect::<Result<_>>()?
        };
        // Each blob is verified separately. Bind their order and multiplicity
        // without hashing the entire WARC record a second time.
        let digest = Sha256::digest(chunks.as_flattened()).into();
        Ok(Self {
            digest,
            complete,
            chunks,
        })
    }
}

struct Capture {
    captured: bool,
    request: Option<WarcRecord>,
    response: Option<WarcRecord>,
}
impl Capture {
    fn prepare(
        owner: &str,
        request_id: &str,
        attempt: Option<u32>,
        event: &RequestCompletion,
        raw: Option<RawExchange>,
        pending: &mut Pending,
    ) -> Result<Self> {
        let captured = raw.is_some();
        let raw = raw.unwrap_or_default();
        let request_present = raw.request.is_some();
        let request = raw
            .request
            .map(|body| {
                let complete = body.complete;
                let bytes = warc::encode_record(
                    owner,
                    request_id,
                    attempt,
                    WarcDirection::Request,
                    event,
                    &body,
                    false,
                )?;
                WarcRecord::prepare(owner, &bytes, complete, pending)
            })
            .transpose()?;
        let response = raw
            .response
            .map(|body| {
                let complete = body.complete;
                let bytes = warc::encode_record(
                    owner,
                    request_id,
                    attempt,
                    WarcDirection::Response,
                    event,
                    &body,
                    request_present,
                )?;
                WarcRecord::prepare(owner, &bytes, complete, pending)
            })
            .transpose()?;
        Ok(Self {
            captured,
            request,
            response,
        })
    }
}
struct Prepared {
    owner: String,
    id: String,
    key: Option<ConversationKey>,
    started: i64,
    trace: Option<[u8; 16]>,
    warnings: bool,
    hash: Hash,
    metadata: String,
    capture: Capture,
    attempts: Vec<(String, Capture)>,
}
fn prepare(bundles: Vec<Bundle>) -> Result<(Pending, Vec<Prepared>, Vec<Transcript>)> {
    let mut pending = Pending::default();
    let mut logs = Vec::new();
    let mut snapshots = BTreeMap::new();
    let mut identities = BTreeMap::new();
    let mut bytes = 0_usize;
    for mut bundle in bundles {
        let (hash, n) = identity(&mut bundle)?;
        bytes = bytes.saturating_add(n);
        if bytes > MAX_INGEST_BYTES {
            return Err(Error::Limit("ingest bytes"));
        }
        let r = &mut bundle.request;
        metadata::validate_time(&r.event)?;
        let owner = r.owner.clone();
        let id = r.request_id.clone();
        if let Some(old) = identities.insert((owner.clone(), id.clone()), hash) {
            if old != hash {
                return Err(Error::Conflict(id));
            }
            continue;
        }
        let raw = r.raw.take();
        let capture = Capture::prepare(&owner, &id, None, &r.event, raw, &mut pending)?;
        let mut attempts = Vec::new();
        for mut a in bundle.attempts {
            metadata::validate_time(&a.event)?;
            let raw = a.raw.take();
            let raw = Capture::prepare(&owner, &id, Some(a.ordinal), &a.event, raw, &mut pending)?;
            attempts.push((serde_json::to_string(&a)?, raw));
        }
        if let (Some(k), Some(call)) = (&r.conversation, bundle.call) {
            snapshots
                .entry(k.clone())
                .or_insert_with(|| MessageGraph::new(k.conversation.clone()))
                .push_call(call)?;
        }
        logs.push(Prepared {
            owner,
            id,
            key: r.conversation.clone(),
            started: number(r.event.started_at)?,
            warnings: r
                .diagnostics
                .iter()
                .any(|d| d.severity != mpx_model::DiagnosticSeverity::Info),
            trace: r.event.trace.map(|t| t.trace_id),
            hash,
            metadata: serde_json::to_string(r)?,
            capture,
            attempts,
        });
    }
    let graphs = snapshots
        .into_iter()
        .map(|(key, s)| Transcript::prepare(key, s, &mut pending))
        .collect::<Result<_>>()?;
    Ok((pending, logs, graphs))
}
type Links = BTreeMap<(String, String), i64>;

async fn write_warcs(
    db: &mut Connection,
    batch: &Batch,
    inserted: &[(i64, &Prepared)],
) -> Result<()> {
    let mut records = Vec::new();
    let mut chunks = Vec::new();
    for &(id, log) in inserted {
        let captures = std::iter::once(&log.capture).chain(log.attempts.iter().map(|(_, c)| c));
        for (index, capture) in captures.enumerate() {
            let attempt = sql_size(index) - 1;
            for (direction, record) in [
                (WarcDirection::Request, capture.request.as_ref()),
                (WarcDirection::Response, capture.response.as_ref()),
            ] {
                let Some(record) = record else {
                    continue;
                };
                records.push((
                    id,
                    attempt,
                    direction.as_str(),
                    &log.owner,
                    record.digest.as_slice(),
                    record.complete,
                ));
                for (position, hash) in record.chunks.iter().enumerate() {
                    chunks.push((
                        id,
                        attempt,
                        direction.as_str(),
                        sql_size(position),
                        &log.owner,
                        batch.id(&log.owner, *hash),
                    ));
                }
            }
        }
    }
    for chunk in records.chunks(128) {
        let mut q = QueryBuilder::new(
            "INSERT INTO http_warcs(request_id,attempt,direction,owner,chunks_sha256,complete) ",
        );
        q.push_values(
            chunk,
            |mut row, &(id, attempt, direction, owner, digest, complete)| {
                row.push_bind(id)
                    .push_bind(attempt)
                    .push_bind(direction)
                    .push_bind(owner)
                    .push_bind(digest)
                    .push_bind(complete);
            },
        );
        q.build().execute(&mut *db).await?;
    }
    for chunk in chunks.chunks(128) {
        let mut q = QueryBuilder::new(
            "INSERT INTO http_warc_chunks(request_id,attempt,direction,position,owner,blob_id) ",
        );
        q.push_values(
            chunk,
            |mut row, &(id, attempt, direction, position, owner, blob)| {
                row.push_bind(id)
                    .push_bind(attempt)
                    .push_bind(direction)
                    .push_bind(position)
                    .push_bind(owner)
                    .push_bind(blob);
            },
        );
        q.build().execute(&mut *db).await?;
    }
    Ok(())
}

async fn write_logs(db: &mut Connection, batch: &Batch, logs: &[Prepared]) -> Result<Links> {
    let latest = latest_activity(logs);
    let mut scopes = BTreeMap::new();
    for (key, time) in latest {
        scopes.insert(key, ensure_scope(db, key, Some(time)).await?);
    }
    let scope = |log: &Prepared| log.key.as_ref().map(|k| scopes[k]);
    let mut links = Links::new();
    for chunk in logs.chunks(64) {
        let mut q = QueryBuilder::new(
            "INSERT INTO requests(owner,conversation_id,bundle_sha256,metadata,trace_id,
                has_warnings,captured)
             VALUES ",
        );
        for (i, log) in chunk.iter().enumerate() {
            if i != 0 {
                q.push(",");
            }
            q.push("(")
                .push_bind(&log.owner)
                .push(",")
                .push_bind(scope(log))
                .push(",")
                .push_bind(log.hash.as_slice())
                .push(",jsonb(")
                .push_bind(&log.metadata)
                .push("),")
                .push_bind(log.trace.as_ref().map(<[u8; 16]>::as_slice))
                .push(",")
                .push_bind(log.warnings)
                .push(",")
                .push_bind(log.capture.captured)
                .push(")");
        }
        q.push(" ON CONFLICT(owner,external_id) DO NOTHING RETURNING id,owner,external_id");
        for row in q.build().fetch_all(&mut *db).await? {
            links.insert(
                (row.try_get("owner")?, row.try_get("external_id")?),
                row.try_get("id")?,
            );
        }
    }
    let mut inserted = Vec::new();
    let mut attempts = Vec::new();
    for log in logs {
        if let Some(&request) = links.get(&(log.owner.clone(), log.id.clone())) {
            inserted.push((request, log));
            attempts.extend(
                log.attempts
                    .iter()
                    .map(|(meta, capture)| (log, request, meta, capture)),
            );
        } else {
            let previous = sqlx::query_scalar!(
                r#"SELECT bundle_sha256 AS "digest!: Vec<u8>" FROM requests
                 WHERE owner=? AND external_id=?"#,
                log.owner,
                log.id
            )
            .fetch_one(&mut *db)
            .await?;
            if previous != log.hash {
                return Err(Error::Conflict(log.id.clone()));
            }
        }
    }
    for chunk in attempts.chunks(64) {
        let mut q = QueryBuilder::new(
            "INSERT INTO attempts(owner,conversation_id,request_id,request_external_id,metadata,
                captured)
             VALUES ",
        );
        for (i, (log, request, meta, capture)) in chunk.iter().enumerate() {
            if i != 0 {
                q.push(",");
            }
            q.push("(")
                .push_bind(&log.owner)
                .push(",")
                .push_bind(scope(log))
                .push(",")
                .push_bind(*request)
                .push(",")
                .push_bind(&log.id)
                .push(",jsonb(")
                .push_bind(*meta)
                .push("),")
                .push_bind(capture.captured)
                .push(")");
        }
        q.build().execute(&mut *db).await?;
    }
    write_warcs(db, batch, &inserted).await?;
    Ok(links)
}

fn latest_activity(logs: &[Prepared]) -> BTreeMap<&ConversationKey, i64> {
    let mut latest = BTreeMap::new();
    for log in logs {
        if let Some(key) = &log.key {
            let time = latest.entry(key).or_insert(log.started);
            *time = (*time).max(log.started);
        }
    }
    latest
}

pub(super) async fn ingest(store: &Sqlite, bundles: Vec<Bundle>) -> Result<()> {
    if bundles.len() > MAX_INGEST_BUNDLES {
        return Err(Error::Limit("ingest bundles"));
    }
    let _permit = store.preparation.lock().await;
    let (pending, logs, graphs) = blocking(move || prepare(bundles)).await?;
    pending
        .commit(store, async |db, batch| {
            let links = write_logs(db, batch, &logs).await?;
            for graph in graphs {
                graph.write(db, batch, Some(&links)).await?;
            }
            Ok(())
        })
        .await
}

pub(super) async fn restore(store: &Sqlite, conversation: Conversation) -> Result<()> {
    let _permit = store.preparation.lock().await;
    let (pending, graph) = blocking(move || {
        conversation.validate()?;
        let mut pending = Pending::default();
        let graph = Transcript::prepare(conversation.key, conversation.transcript, &mut pending)?;
        Ok((pending, graph))
    })
    .await?;
    pending
        .commit(store, async |db, batch| graph.write(db, batch, None).await)
        .await
}
