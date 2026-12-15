use super::*;
use blobs::{Batch, Hash, Pending};
use graph::Transcript;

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

struct Capture {
    captured: bool,
    request: Option<(Hash, bool)>,
    response: Option<(Hash, bool)>,
}
impl Capture {
    fn prepare(owner: &str, raw: Option<RawExchange>, pending: &mut Pending) -> Result<Self> {
        let captured = raw.is_some();
        let raw = raw.unwrap_or_default();
        let mut add = |body: RawBody| pending.add(owner, body.bytes).map(|h| (h, body.complete));
        Ok(Self {
            captured,
            request: raw.request.map(&mut add).transpose()?,
            response: raw.response.map(add).transpose()?,
        })
    }
    fn ids(
        &self,
        owner: &str,
        batch: &Batch,
    ) -> (Option<i64>, Option<i64>, Option<bool>, Option<bool>) {
        let id = |(h, _)| batch.id(owner, h);
        (
            self.request.map(id),
            self.response.map(id),
            self.request.map(|v| v.1),
            self.response.map(|v| v.1),
        )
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
        let capture = Capture::prepare(&owner, r.raw.take(), &mut pending)?;
        let mut attempts = Vec::new();
        for mut a in bundle.attempts {
            metadata::validate_time(&a.event)?;
            let raw = Capture::prepare(&owner, a.raw.take(), &mut pending)?;
            attempts.push((serde_json::to_string(&a)?, raw));
        }
        if let (Some(k), Some(call)) = (&r.conversation, bundle.call) {
            snapshots
                .entry(k.clone())
                .or_insert_with(|| MessageGraph::empty(k.conversation.clone()))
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
                .any(|d| d.severity != mpx_protocol::DiagnosticSeverity::Info),
            trace: r.event.trace.map(|t| t.trace_id),
            hash,
            metadata: serde_json::to_string(r)?,
            capture,
            attempts,
        });
    }
    let graphs = snapshots
        .into_iter()
        .map(|(key, s)| Transcript::prepare(key, &s, &mut pending))
        .collect::<Result<_>>()?;
    Ok((pending, logs, graphs))
}
type Links = BTreeMap<(String, String), i64>;

fn bind_capture(q: &mut QueryBuilder<Database>, owner: &str, c: &Capture, batch: &Batch) {
    let (request, response, request_complete, response_complete) = c.ids(owner, batch);
    q.push(",")
        .push_bind(c.captured)
        .push(",")
        .push_bind(request)
        .push(",")
        .push_bind(response)
        .push(",")
        .push_bind(request_complete)
        .push(",")
        .push_bind(response_complete)
        .push(")");
}

async fn write_logs(db: &mut Connection, batch: &Batch, logs: &[Prepared]) -> Result<Links> {
    let mut latest = BTreeMap::new();
    for log in logs {
        if let Some(key) = &log.key {
            let time = latest.entry(key).or_insert(log.started);
            *time = (*time).max(log.started);
        }
    }
    let mut scopes = BTreeMap::new();
    for (key, time) in latest {
        scopes.insert(key, ensure_scope(db, key, Some(time)).await?);
    }
    let scope = |log: &Prepared| log.key.as_ref().map(|k| scopes[k]);
    let mut links = Links::new();
    for chunk in logs.chunks(64) {
        let mut q = QueryBuilder::new(
            "INSERT INTO requests(owner,conversation_id,bundle_sha256,metadata,trace_id,
                has_warnings,captured,request_blob_id,response_blob_id,request_complete,response_complete)
             VALUES ");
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
                .push_bind(log.warnings);
            bind_capture(&mut q, &log.owner, &log.capture, batch);
        }
        q.push(" ON CONFLICT(owner,external_id) DO NOTHING RETURNING id,owner,external_id");
        for row in q.build().fetch_all(&mut *db).await? {
            links.insert(
                (row.try_get("owner")?, row.try_get("external_id")?),
                row.try_get("id")?,
            );
        }
    }
    let mut attempts = Vec::new();
    for log in logs {
        if let Some(&request) = links.get(&(log.owner.clone(), log.id.clone())) {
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
                captured,request_blob_id,response_blob_id,request_complete,response_complete)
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
                .push(")");
            bind_capture(&mut q, &log.owner, capture, batch);
        }
        q.build().execute(&mut *db).await?;
    }
    Ok(links)
}

pub(super) async fn ingest(store: &Sqlite, bundles: Vec<Bundle>) -> Result<()> {
    if bundles.len() > MAX_INGEST_BUNDLES {
        return Err(Error::Limit("ingest bundles"));
    }
    let _permit = store.preparation.lock().await;
    let (pending, logs, graphs) = blocking(move || prepare(bundles)).await?;
    let mut batch = pending.prepare(store).await?;
    let mut db = store.writer().await?;
    let mut tx = batch.start(&mut db).await?;
    let links = write_logs(&mut tx, &batch, &logs).await?;
    for graph in graphs {
        graph.write(&mut tx, &batch, Some(&links)).await?;
    }
    tx.commit().await?;
    drop(db);
    Ok(())
}

pub(super) async fn restore(store: &Sqlite, conversation: Conversation) -> Result<()> {
    let _permit = store.preparation.lock().await;
    let (pending, graph, events) = blocking(move || {
        conversation.validate()?;
        let mut pending = Pending::default();
        let s = &conversation.transcript;
        let graph = Transcript::prepare(conversation.key, s, &mut pending)?;
        Ok((pending, graph, s.events().to_vec()))
    })
    .await?;
    let mut batch = pending.prepare(store).await?;
    let mut db = store.writer().await?;
    let mut tx = batch.start(&mut db).await?;
    let id = graph.write(&mut tx, &batch, None).await?;
    events::write_events(&mut tx, id, &graph.key.owner, &events).await?;
    tx.commit().await?;
    drop(db);
    Ok(())
}
