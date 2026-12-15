use super::*;
use blobs::{Batch, Cache, Hash, Pending};
use mpx_graph::{CallOutcome, CallPath, Event, MessageGraph, MessageNode};
use mpx_model::{Block, MediaSource, ToolCatalog, Traversal};

// Only typed media can retain an upload. Arbitrary JSON, wire captures,
// and text containing the same digest do not grant access to its bytes.
fn media_digests<'a>(blocks: impl Iterator<Item = &'a Block>) -> Vec<Hash> {
    let mut media = Vec::new();
    for block in blocks {
        block.visit(Traversal::IncludeFallbacks, &mut |part| {
            if let Some(MediaSource::Blob(reference)) = part.media_source()
                && let Ok(Some(hash)) = reference.local_sha256()
            {
                media.push(hash);
            }
        });
    }
    media.sort_unstable();
    media.dedup();
    media
}

fn outcome_media(outcome: &CallOutcome) -> Vec<Hash> {
    let reply = match outcome {
        CallOutcome::Complete {
            reply: Some(message),
            ..
        } => message.content.as_slice(),
        _ => &[],
    };
    let response = outcome.observed_response().map_or(&[][..], |r| &r.content);
    media_digests(response.iter().chain(reply))
}

// A foreign key proves that the parent exists, but cannot prove that all
// edges agree with the media inside its compressed payload. Check those
// relationships during offline verification, before a backup is published.
pub(super) async fn verify_media(
    db: &mut Connection,
    scope: i64,
    graph: &MessageGraph,
) -> Result<()> {
    let mut inputs = BTreeMap::<String, Vec<Hash>>::new();
    let mut rows = sqlx::query(
        "SELECT m.path_sha256,r.sha256 FROM messages m JOIN message_media r ON r.message_id=m.id
         WHERE m.conversation_id=? ORDER BY r.sha256",
    )
    .bind(scope)
    .fetch(&mut *db);
    while let Some(row) = rows.try_next().await? {
        let key = metadata::path_key(row.try_get("path_sha256")?);
        inputs
            .entry(key)
            .or_default()
            .push(blobs::array(row.try_get("sha256")?)?);
    }
    drop(rows);
    // Nodes pending collection can be absent from the live graph.
    for node in graph.nodes() {
        if inputs.remove(&node.id).unwrap_or_default() != media_digests(node.message.content.iter())
        {
            return Err(Error::Invalid(
                "message media references do not match content",
            ));
        }
    }
    let mut outputs = BTreeMap::<String, Vec<Hash>>::new();
    let mut rows = sqlx::query(
        "SELECT c.external_id,r.sha256 FROM calls c JOIN call_media r ON r.call_id=c.id
         WHERE c.conversation_id=? ORDER BY r.sha256",
    )
    .bind(scope)
    .fetch(db);
    while let Some(row) = rows.try_next().await? {
        outputs
            .entry(row.try_get("external_id")?)
            .or_default()
            .push(blobs::array(row.try_get("sha256")?)?);
    }
    for path in graph.call_paths() {
        let call = &path.envelope;
        if outputs.remove(&call.id).unwrap_or_default() != outcome_media(&call.outcome) {
            return Err(Error::Invalid("call media references do not match outcome"));
        }
    }
    Ok(())
}

struct Node {
    path: Hash,
    parent: Option<Hash>,
    role: String,
    content: Hash,
    media: Vec<Hash>,
}
struct Call {
    id: String,
    sequence: i64,
    kind: CallKind,
    agent: Option<String>,
    model: String,
    tip: Option<Hash>,
    length: i64,
    tools: Option<Hash>,
    output: Hash,
    media: Vec<Hash>,
    links: String,
    metadata: String,
    metrics: Option<String>,
}
pub(super) struct Transcript {
    key: ConversationKey,
    events: Vec<Event>,
    nodes: Vec<Node>,
    calls: Vec<Call>,
}
impl Transcript {
    pub(super) fn prepare(
        key: ConversationKey,
        graph: MessageGraph,
        pending: &mut Pending,
    ) -> Result<Self> {
        let owner = &key.owner;
        let mut parts = graph.into_parts();
        let mut nodes = Vec::with_capacity(parts.nodes.len());
        for n in parts.nodes {
            nodes.push(Node {
                path: metadata::path(&n.id)?,
                parent: n.parent.as_deref().map(metadata::path).transpose()?,
                role: n.message.role.text().to_owned(),
                content: pending.add(owner, serde_json::to_vec(&n.message)?)?,
                media: media_digests(n.message.content.iter()),
            });
        }
        let mut calls = Vec::with_capacity(parts.calls.len());
        let mut previous_tools: Option<(ToolCatalog, Hash)> = None;
        for c in parts.calls {
            let (e, links, outcome, tools) = metadata::split(c.envelope);
            let tools = if tools.is_empty() {
                None
            } else if let Some((previous, hash)) = &previous_tools
                && std::ptr::eq(previous.as_slice(), tools.as_slice())
            {
                // Only shared storage guarantees identical bytes, including
                // JSON number representations and extension field order.
                Some(*hash)
            } else {
                let hash = pending.add(owner, serde_json::to_vec(&tools)?)?;
                previous_tools = Some((tools, hash));
                Some(hash)
            };
            let output = pending.add(owner, serde_json::to_vec(&outcome)?)?;
            let metadata = metadata::encode(&e)?;
            let links = metadata::encode(&links)?;
            let metrics = parts.metrics.remove(&e.id);
            if let Some(saved) = &metrics {
                // This JSON field is also indexed as a signed SQLite integer.
                if let Some(started) = saved.started_at_ns {
                    number(started)?;
                }
                if saved.cost_usd.is_some_and(|cost| !cost.is_finite()) {
                    return Err(Error::Invalid("non-finite call cost"));
                }
            }
            calls.push(Call {
                metrics: metrics.as_ref().map(metadata::encode).transpose()?,
                media: outcome_media(&outcome),
                id: e.id,
                sequence: number(e.sequence)?,
                kind: e.kind,
                agent: e.agent,
                model: e.request.model,
                tip: c.tip.as_deref().map(metadata::path).transpose()?,
                length: sql_size(c.length),
                tools,
                output,
                links,
                metadata,
            });
        }
        if !parts.metrics.is_empty() {
            return Err(Error::Invalid("metrics reference a missing call"));
        }
        Ok(Self {
            key,
            nodes,
            calls,
            events: parts.events,
        })
    }

    async fn write_nodes(
        &self,
        db: &mut Connection,
        batch: &Batch,
        scope: i64,
    ) -> Result<BTreeMap<Hash, i64>> {
        let owner = &self.key.owner;
        let mut ids = BTreeMap::<Hash, i64>::new();
        for chunk in self.nodes.chunks(256) {
            let mut q =
                QueryBuilder::new("SELECT id,path_sha256 FROM messages WHERE conversation_id=");
            q.push_bind(scope).push(" AND path_sha256 IN (");
            for (i, n) in chunk.iter().enumerate() {
                if i != 0 {
                    q.push(",");
                }
                q.push_bind(n.path.as_slice());
            }
            q.push(")");
            for r in q.build().fetch_all(&mut *db).await? {
                ids.insert(blobs::array(r.try_get("path_sha256")?)?, r.try_get("id")?);
            }
        }
        // Snapshots may supply children before their parents.
        let mut remaining: BTreeMap<_, _> = self
            .nodes
            .iter()
            .filter(|n| !ids.contains_key(&n.path))
            .map(|n| (n.path, n))
            .collect();
        while let Some((_, node)) = remaining.pop_first() {
            let mut path = vec![node];
            let mut parent = node.parent;
            while let Some(next) = parent.and_then(|p| remaining.remove(&p)) {
                path.push(next);
                parent = next.parent;
            }
            let mut parent = parent
                .map(|p| {
                    ids.get(&p)
                        .copied()
                        .ok_or(Error::Invalid("missing message parent"))
                })
                .transpose()?;
            for n in path.into_iter().rev() {
                let id = sqlx::query!(
                    "INSERT INTO messages(owner,conversation_id,parent_id,role,path_sha256,content_blob_id)
                     VALUES(?,?,?,?,?,?)",
                    owner,
                    scope,
                    parent,
                    n.role,
                    n.path.as_slice(),
                    batch.id(owner, n.content),
                )
                .execute(&mut *db)
                .await?.last_insert_rowid();
                for digest in &n.media {
                    sqlx::query!(
                        "INSERT INTO message_media(message_id,sha256) VALUES(?,?)",
                        id,
                        digest.as_slice()
                    )
                    .execute(&mut *db)
                    .await?;
                }
                ids.insert(n.path, id);
                parent = Some(id);
            }
        }
        Ok(ids)
    }

    pub(super) async fn write(
        &self,
        db: &mut Connection,
        batch: &Batch,
        links: Option<&BTreeMap<(String, String), i64>>,
    ) -> Result<()> {
        let owner = &self.key.owner;
        let scope = ensure_scope(db, &self.key, Some(0)).await?;
        let ids = self.write_nodes(db, batch, scope).await?;
        let mut has_snapshot_time = false;
        for c in &self.calls {
            let request = links.and_then(|m| m.get(&(owner.clone(), c.id.clone())).copied());
            if links.is_some() && request.is_none() {
                continue;
            }
            let tip = c.tip.map(|h| ids[&h]);
            let tools = c.tools.map(|h| batch.id(owner, h));
            let output = batch.id(owner, c.output);
            let row = sqlx::query!(
                r#"INSERT INTO calls(owner,conversation_id,request_id,external_id,sequence,kind,agent,model,last_message_id,
                 message_count,tools_blob_id,output_blob_id,links,metadata,metrics)
                 VALUES(?,?,?,?,?,?,?,?,?,?,?,?,jsonb(?),jsonb(?),jsonb(?))
                 ON CONFLICT(conversation_id,external_id) DO UPDATE SET
                    request_id=coalesce(calls.request_id,excluded.request_id),
                    metrics=coalesce(calls.metrics,excluded.metrics)
                 WHERE (calls.request_id IS NOT NULL OR calls.metrics IS NULL OR excluded.metrics IS NULL OR calls.metrics=excluded.metrics)
                 AND calls.last_message_id IS excluded.last_message_id AND calls.message_count=excluded.message_count
                 AND calls.tools_blob_id IS excluded.tools_blob_id AND calls.output_blob_id=excluded.output_blob_id
                 AND calls.links=excluded.links AND calls.metadata=excluded.metadata
                 RETURNING id, snapshot_started_at_ns AS "started!: i64""#,
                owner,
                scope,
                request,
                c.id,
                c.sequence,
                c.kind.as_str(),
                c.agent,
                c.model,
                tip,
                c.length,
                tools,
                output,
                c.links,
                c.metadata,
                c.metrics,
            )
            .fetch_optional(&mut *db)
            .await?.ok_or_else(|| Error::Conflict(c.id.clone()))?;
            has_snapshot_time |= row.started > 0;
            let id = row.id;
            for digest in &c.media {
                sqlx::query!(
                    "INSERT INTO call_media(call_id,sha256) VALUES(?,?) ON CONFLICT DO NOTHING",
                    id,
                    digest.as_slice()
                )
                .execute(&mut *db)
                .await?;
            }
        }
        if has_snapshot_time {
            maintenance::refresh_activity(db, &[scope]).await?;
        }
        events::write_events(db, scope, &self.events).await
    }
}

// Bound scratch space separately from the returned graph. A single call may
// include both a large tools array and a large output.
fn payload_chunk(rows: &[SqliteRow]) -> Result<&[SqliteRow]> {
    let mut bytes = 0_usize;
    for (index, row) in rows.iter().take(128).enumerate() {
        bytes = bytes.saturating_add(decoded_size(row.try_get("payload_size")?)?);
        if index > 0 && bytes > MAX_INGEST_BYTES {
            return Ok(&rows[..index]);
        }
    }
    Ok(&rows[..rows.len().min(128)])
}

// Select a whole conversation, a single submitted path, or the paths of one
// export page. Build distinct predicates so SQLite can seek to a single call.
async fn read_paths(
    db: &mut Connection,
    scope: i64,
    selected: Option<&[&str]>,
    cache: &mut Cache,
) -> Result<(Vec<CallPath>, Vec<MessageNode>)> {
    let mut query = QueryBuilder::new(
        "SELECT c.external_id, c.sequence, c.kind, c.agent, c.model, c.tools_blob_id, c.output_blob_id,
                c.message_count, json(c.metadata) AS document, json(c.links) AS correlation,
                m.path_sha256 AS tip, c.last_message_id,
                o.original_size + coalesce(t.original_size,0) AS payload_size
         FROM calls c LEFT JOIN messages m ON m.id=c.last_message_id
         LEFT JOIN blobs o ON o.id=c.output_blob_id
         LEFT JOIN blobs t ON t.id=c.tools_blob_id
         WHERE c.conversation_id = ",
    );
    query.push_bind(scope);
    if let Some(keys) = selected {
        query
            .push(" AND c.external_id IN (SELECT value FROM json_each(")
            .push_bind(serde_json::to_string(keys)?)
            .push("))");
    }
    let rows = query.build().fetch_all(&mut *db).await?;
    let mut tips: Vec<i64> = rows
        .iter()
        .map(|r| r.try_get::<Option<i64>, _>("last_message_id"))
        .collect::<sqlx::Result<Vec<_>>>()?
        .into_iter()
        .flatten()
        .collect();
    tips.sort_unstable();
    tips.dedup();
    let mut calls = Vec::with_capacity(rows.len());
    let mut remaining = rows.as_slice();
    while !remaining.is_empty() {
        let chunk = payload_chunk(remaining)?;
        remaining = &remaining[chunk.len()..];
        let mut last_use = BTreeMap::<i64, usize>::new();
        for (i, row) in chunk.iter().enumerate() {
            last_use.insert(row.try_get("output_blob_id")?, i);
            if let Some(id) = row.try_get("tools_blob_id")? {
                last_use.insert(id, i);
            }
        }
        cache.load(db, last_use.keys().copied()).await?;
        for (i, row) in chunk.iter().enumerate() {
            let tip = row
                .try_get::<Option<&[u8]>, _>("tip")?
                .map(metadata::path_key);
            let length = decoded_size(row.try_get("message_count")?)?;
            calls.push(CallPath {
                tip,
                length,
                envelope: metadata::join(row, cache)?,
            });
            // Release each reply's JSON after the last call using it in this
            // batch. Keep shared tool catalogs available for subsequent batches.
            let id = row.try_get("output_blob_id")?;
            if last_use.get(&id) == Some(&i) {
                cache.discard(id);
            }
        }
        cache.trim();
    }
    let nodes = read_nodes(db, scope, selected.is_none(), &tips, cache).await?;
    Ok((calls, nodes))
}

async fn read_nodes(
    db: &mut Connection,
    scope: i64,
    all_calls: bool,
    tips: &[i64],
    cache: &mut Cache,
) -> Result<Vec<MessageNode>> {
    if tips.is_empty() {
        return Ok(Vec::new());
    }
    let has_pending_gc = all_calls
        && sqlx::query_scalar::<_, bool>(
            "SELECT EXISTS(SELECT 1 FROM messages WHERE conversation_id=?1 AND gc_pending=1)",
        )
        .bind(scope)
        .fetch_one(&mut *db)
        .await?;
    let rows = if all_calls && !has_pending_gc {
        sqlx::query(
            "SELECT m.path_sha256, p.path_sha256 AS parent, m.content_blob_id, m.role,
                    b.original_size AS payload_size
             FROM messages m
             LEFT JOIN blobs b ON b.id=m.content_blob_id
             LEFT JOIN messages p ON p.id=m.parent_id
             WHERE m.conversation_id=?1",
        )
        .bind(scope)
        .fetch_all(&mut *db)
        .await?
    } else {
        sqlx::query(
            "WITH RECURSIVE reachable(id) AS (
                 SELECT CAST(value AS INTEGER) FROM json_each(?2)
                 UNION
                 SELECT m.parent_id FROM reachable r CROSS JOIN messages m ON m.id=r.id
                 WHERE m.conversation_id=?1 AND m.parent_id IS NOT NULL
             )
             SELECT m.path_sha256, p.path_sha256 AS parent, m.content_blob_id, m.role,
                    b.original_size AS payload_size
             FROM reachable r CROSS JOIN messages m ON m.id=r.id
             LEFT JOIN blobs b ON b.id=m.content_blob_id
             LEFT JOIN messages p ON p.id=m.parent_id WHERE m.conversation_id=?1",
        )
        .bind(scope)
        .bind(serde_json::to_string(tips)?)
        .fetch_all(&mut *db)
        .await?
    };
    let mut nodes = Vec::with_capacity(rows.len());
    let mut remaining = rows.as_slice();
    while !remaining.is_empty() {
        let chunk = payload_chunk(remaining)?;
        remaining = &remaining[chunk.len()..];
        cache
            .load(
                db,
                chunk
                    .iter()
                    .map(|r| r.try_get("content_blob_id"))
                    .collect::<sqlx::Result<Vec<i64>>>()?,
            )
            .await?;
        for row in chunk {
            let message: mpx_model::Message = cache.json(row.try_get("content_blob_id")?)?;
            if message.role.text() != row.try_get::<&str, _>("role")? {
                return Err(Error::Invalid("message role mismatch"));
            }
            nodes.push(MessageNode {
                id: metadata::path_key(row.try_get("path_sha256")?),
                parent: row
                    .try_get::<Option<&[u8]>, _>("parent")?
                    .map(metadata::path_key),
                message,
            });
        }
        cache.trim();
    }
    Ok(nodes)
}

pub(super) async fn selected_calls(
    db: &mut Connection,
    key: &ConversationKey,
    scope: i64,
    ids: &[&str],
    cache: &mut Cache,
) -> Result<MessageGraph> {
    let (calls, nodes) = read_paths(db, scope, Some(ids), cache).await?;
    MessageGraph::from_parts(&key.conversation, nodes, calls, []).map_err(Into::into)
}

pub(super) async fn exact_call(
    db: &mut Connection,
    key: &ConversationKey,
    id: &str,
) -> Result<Option<CallRecord>> {
    let Some(scope) = scope_id(db, key).await? else {
        return Ok(None);
    };
    let (calls, nodes) = read_paths(db, scope, Some(&[id]), &mut Cache::default()).await?;
    Ok(MessageGraph::from_parts(&key.conversation, nodes, calls, [])?.into_call(id))
}
pub(super) async fn read_conversation(
    db: &mut Connection,
    key: ConversationKey,
) -> Result<Conversation> {
    let Some(scope) = scope_id(db, &key).await? else {
        return Ok(Conversation {
            transcript: MessageGraph::new(&key.conversation),
            key,
        });
    };
    let (calls, nodes) = read_paths(db, scope, None, &mut Cache::default()).await?;
    let transcript = MessageGraph::from_parts(
        &key.conversation,
        nodes,
        calls,
        events::read_events(db, scope).await?,
    )?;
    let mut metrics = BTreeMap::new();
    let mut rows = sqlx::query(
        "SELECT c.external_id AS id,json(c.metrics) AS snapshot,r.started_at_ns AS started,r.observed_at_ns AS observed,r.duration_ns,
         r.ttft_ns,json(r.cost) AS cost,r.provider,
         (SELECT count(*)
         FROM attempts WHERE request_id=r.id) AS attempts FROM calls c LEFT JOIN requests r ON c.request_id=r.id
         WHERE c.conversation_id=? AND (c.metrics IS NOT NULL OR c.request_id IS NOT NULL)",
    )
    .bind(scope)
    .fetch(db);
    while let Some(row) = rows.try_next().await? {
        let id: String = row.try_get("id")?;
        let snapshot: Option<mpx_graph::CallMetrics> = row
            .try_get::<Option<&str>, _>("snapshot")?
            .map(serde_json::from_str)
            .transpose()?;
        let Some(started) = row.try_get::<Option<i64>, _>("started")? else {
            if let Some(saved) = snapshot {
                metrics.insert(id, saved);
            }
            continue;
        };
        let started = time(started);
        let observed = row.try_get::<i64, _>("observed")?.cast_unsigned();
        let duration = row.try_get::<i64, _>("duration_ns")?.cast_unsigned();
        let mut metrics_for_call = mpx_graph::CallMetrics {
            started_at_ns: (started != 0).then_some(started),
            observed_at_ns: (observed != 0).then_some(observed),
            duration_ns: (duration != 0).then_some(duration),
            time_to_first_token_ns: row
                .try_get::<Option<i64>, _>("ttft_ns")?
                .map(i64::cast_unsigned),
            provider: row.try_get("provider")?,
            retry_count: Some(
                row.try_get::<i64, _>("attempts")?
                    .cast_unsigned()
                    .saturating_sub(1),
            ),
            request_id: Some(id.clone()),
            ..Default::default()
        };
        if let Some(raw) = row.try_get::<Option<&str>, _>("cost")? {
            let cost: CostSummary = serde_json::from_str(raw)?;
            if let Some(usd) = cost.complete_usd() {
                metrics_for_call.cost_usd = Some(usd);
                metrics_for_call.cost_source = cost.source.map(|s| {
                    if s == crate::CostSource::Reported {
                        "reported".into()
                    } else {
                        "estimated".into()
                    }
                });
            }
        }
        // A subsequently attached log is authoritative for measured fields.
        // Runtime annotations are applied by the graph after this merge.
        if let Some(mut saved) = snapshot {
            saved.merge(&metrics_for_call);
            metrics_for_call = saved;
        }
        metrics.insert(id, metrics_for_call);
    }
    let transcript = transcript.with_call_metrics(metrics);
    Ok(Conversation { key, transcript })
}
