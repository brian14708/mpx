use super::*;
use crate::{Event, OtlpArchive, TraceContext};
use mpx_graph::{Annotation, Signal};
use std::borrow::Cow;

// Indexed identity, time, source, and trace fields live in their SQLite columns.
#[derive(serde::Serialize, serde::Deserialize)]
struct Metadata<'a> {
    name: Option<Cow<'a, str>>,
    signal: Option<Signal>,
    #[serde(default)]
    attributes: Cow<'a, BTreeMap<String, serde_json::Value>>,
    #[serde(flatten)]
    annotation: Option<Cow<'a, Annotation>>,
}

impl Sqlite {
    /// Append both kinds of telemetry from one routed delivery atomically.
    /// # Errors
    /// Invalid records, conflicting replay or database failure.
    pub async fn append_telemetry(
        &self,
        key: &ConversationKey,
        events: &[Event],
        archives: &[OtlpArchive],
    ) -> Result<()> {
        key.validate()?;
        if events.is_empty() && archives.is_empty() {
            return Ok(());
        }
        let mut pending = blobs::Pending::default();
        let mut hashes = Vec::new();
        for a in archives {
            a.validate()?;
            hashes.push(pending.add(&key.owner, a.payload.clone())?);
        }
        let mut batch = pending.prepare(self).await?;
        let mut db = self.writer().await?;
        let mut tx = batch.start(&mut db).await?;
        let scope = ensure_scope(&mut tx, key, None).await?;
        write_events(&mut tx, scope, &key.owner, events).await?;
        for (a, h) in archives.iter().zip(hashes) {
            let kind = if a.signal == "logs" {
                "otlp_logs"
            } else {
                "otlp_traces"
            };
            let id = batch.id(&key.owner, h);
            let result = sqlx::query!(
                "INSERT INTO events(owner,conversation_id,external_id,kind,agent,payload_blob_id) VALUES(?,?,?,?,?,?)
                 ON CONFLICT(conversation_id,external_id) WHERE payload_blob_id IS NOT NULL DO UPDATE SET agent=excluded.agent
                 WHERE events.agent=excluded.agent AND events.kind=excluded.kind AND events.payload_blob_id=excluded.payload_blob_id",
                key.owner,
                scope,
                a.id,
                kind,
                a.agent,
                id,
            )
            .execute(&mut *tx)
            .await?;
            if result.rows_affected() == 0 {
                return Err(Error::Conflict(a.id.clone()));
            }
        }
        tx.commit().await?;
        drop(db);
        Ok(())
    }
    /// Append typed observations and facts.
    /// # Errors
    /// Invalid events, conflicting replay or database failure.
    pub async fn append_events(&self, key: &ConversationKey, events: &[Event]) -> Result<()> {
        self.append_telemetry(key, events, &[]).await
    }
    /// Read runtime evidence in timestamp and ID order, without archives.
    /// # Errors
    /// Invalid scope, corrupt record or storage error.
    pub async fn events(&self, key: &ConversationKey) -> Result<Vec<Event>> {
        let mut db = self.reader().await?;
        let mut tx = db.begin().await?;
        let result = match scope_id(&mut tx, key).await? {
            Some(scope) => read_events(&mut tx, scope).await?,
            None => Vec::new(),
        };
        tx.commit().await?;
        drop(db);
        Ok(result)
    }
    /// Read sanitized OTLP archives by archive ID.
    /// # Errors
    /// Invalid scope, corrupt record or storage error.
    pub async fn otlp_archives(&self, key: &ConversationKey) -> Result<Vec<OtlpArchive>> {
        key.validate()?;
        let mut db = self.reader().await?;
        let mut rows = sqlx::query(
            "SELECT e.external_id,e.agent,e.kind,b.* FROM events e JOIN conversations c ON c.id=e.conversation_id
             JOIN blobs b ON b.id=e.payload_blob_id
             WHERE c.owner=? AND c.external_id=? ORDER BY e.external_id",
        )
            .bind(&key.owner)
            .bind(&key.conversation)
            .fetch(&mut *db);
        let mut out = Vec::new();
        let mut decoder = zstd::bulk::Decompressor::default();
        while let Some(row) = rows.try_next().await? {
            out.push(OtlpArchive {
                id: row.try_get("external_id")?,
                agent: row.try_get("agent")?,
                signal: signal(row.try_get("kind")?)?.into(),
                payload: compression::decode(&row, &mut decoder)?,
            });
        }
        drop(rows);
        drop(db);
        Ok(out)
    }
}
pub(super) fn signal(kind: &str) -> Result<&'static str> {
    match kind {
        "otlp_logs" => Ok("logs"),
        "otlp_traces" => Ok("traces"),
        _ => Err(Error::Invalid("archive kind")),
    }
}
pub(super) async fn write_events(
    db: &mut Connection,
    scope: i64,
    owner: &str,
    events: &[Event],
) -> Result<()> {
    for chunk in events.chunks(128) {
        let mut q = QueryBuilder::new(
            "INSERT INTO events(owner,conversation_id,external_id,kind,timestamp_ns,duration_ns,
                 agent,trace_id,span_id,parent_span_id,trace_flags,metadata) VALUES ",
        );
        for (i, e) in chunk.iter().enumerate() {
            e.validate()?;
            let kind = if e.annotation.is_some() {
                "annotation"
            } else {
                "observation"
            };
            let metadata = Metadata {
                name: e.name.as_deref().map(Cow::Borrowed),
                signal: e.signal,
                attributes: Cow::Borrowed(&e.attributes),
                annotation: e.annotation.as_ref().map(Cow::Borrowed),
            };
            if i != 0 {
                q.push(",");
            }
            q.push("(")
                .push_bind(owner)
                .push(",")
                .push_bind(scope)
                .push(",")
                .push_bind(&e.id)
                .push(",")
                .push_bind(kind)
                .push(",")
                .push_bind(number(e.timestamp_ns)?)
                .push(",")
                .push_bind(e.duration_ns.map(number).transpose()?)
                .push(",")
                .push_bind(e.source.as_deref())
                .push(",")
                .push_bind(e.trace.map(|t| t.trace_id.to_vec()))
                .push(",")
                .push_bind(e.trace.and_then(|t| t.span_id).map(|v| v.to_vec()))
                .push(",")
                .push_bind(e.trace.and_then(|t| t.parent_span_id).map(|v| v.to_vec()))
                .push(",")
                .push_bind(e.trace.map(|t| t.flags))
                .push(",jsonb(")
                .push_bind(serde_json::to_string(&metadata)?)
                .push("))");
        }
        let inserted = q
            .push(" ON CONFLICT(conversation_id,external_id) WHERE payload_blob_id IS NULL DO NOTHING")
            .build()
            .execute(&mut *db)
            .await?
            .rows_affected();
        if inserted != chunk.len() as u64 {
            for e in chunk {
                let row = sqlx::query(
                    "SELECT *,json(metadata) AS document
                     FROM events
                     WHERE conversation_id=? AND external_id=? AND payload_blob_id IS NULL",
                )
                .bind(scope)
                .bind(&e.id)
                .fetch_one(&mut *db)
                .await?;
                if decode(&row)? != *e {
                    return Err(Error::Conflict(e.id.clone()));
                }
            }
        }
    }
    Ok(())
}
fn decode(row: &SqliteRow) -> Result<Event> {
    let trace = if let Some(bytes) = row.try_get::<Option<&[u8]>, _>("trace_id")? {
        Some(TraceContext {
            trace_id: blobs::array(bytes)?,
            span_id: row
                .try_get::<Option<&[u8]>, _>("span_id")?
                .map(blobs::array)
                .transpose()?,
            parent_span_id: row
                .try_get::<Option<&[u8]>, _>("parent_span_id")?
                .map(blobs::array)
                .transpose()?,
            flags: row.try_get("trace_flags")?,
        })
    } else {
        None
    };
    let metadata: Metadata<'_> = serde_json::from_str(row.try_get("document")?)?;
    if metadata.annotation.is_some() != (row.try_get::<&str, _>("kind")? == "annotation") {
        return Err(Error::Invalid("event annotation"));
    }
    Ok(Event {
        id: row.try_get("external_id")?,
        timestamp_ns: time(row.try_get("timestamp_ns")?),
        duration_ns: row.try_get::<Option<i64>, _>("duration_ns")?.map(time),
        trace,
        source: row.try_get("agent")?,
        name: metadata.name.map(Cow::into_owned),
        signal: metadata.signal,
        attributes: metadata.attributes.into_owned(),
        annotation: metadata.annotation.map(Cow::into_owned),
    })
}
pub(super) async fn read_events(db: &mut Connection, scope: i64) -> Result<Vec<Event>> {
    let mut rows = sqlx::query(
        "SELECT *,json(metadata) AS document
         FROM events WHERE conversation_id=? AND payload_blob_id IS NULL ORDER BY timestamp_ns,external_id",
    )
    .bind(scope)
    .fetch(db);
    let mut out = Vec::new();
    while let Some(row) = rows.try_next().await? {
        out.push(decode(&row)?);
    }
    Ok(out)
}
