use super::*;
use crate::{Event, OtlpArchive};
use mpx_model::json::encoded_size_within;
use serde_json::value::RawValue;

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
        pending
            .commit(self, async |db, batch| {
                let scope = ensure_scope(db, key, None).await?;
                write_events(db, scope, events).await?;
                for (a, h) in archives.iter().zip(hashes) {
                    let id = batch.id(&key.owner, h);
                    let result = sqlx::query!(
                        "INSERT INTO otlp_archives(owner,conversation_id,external_id,signal,agent,payload_blob_id)
                         VALUES(?,?,?,?,?,?)
                         ON CONFLICT(conversation_id,external_id) DO UPDATE SET agent=excluded.agent
                         WHERE otlp_archives.agent=excluded.agent AND otlp_archives.signal=excluded.signal
                         AND otlp_archives.payload_blob_id=excluded.payload_blob_id",
                        key.owner,
                        scope,
                        a.id,
                        a.signal,
                        a.agent,
                        id,
                    )
                    .execute(&mut *db)
                    .await?;
                    if result.rows_affected() == 0 {
                        return Err(Error::Conflict(a.id.clone()));
                    }
                }
                Ok(())
            })
            .await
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
            "SELECT e.external_id,e.agent,e.signal,b.* FROM otlp_archives e JOIN conversations c ON c.id=e.conversation_id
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
                signal: row.try_get("signal")?,
                payload: compression::decode(&row, &mut decoder)?,
            });
        }
        drop(rows);
        drop(db);
        Ok(out)
    }
}

const BATCH_SIZE: usize = 128;

pub(super) async fn write_events(db: &mut Connection, scope: i64, events: &[Event]) -> Result<()> {
    if events.is_empty() {
        return Ok(());
    }
    let mut encoder = compression::encoder()?;
    let mut decoder = zstd::bulk::Decompressor::default();
    for chunk in events.chunks(BATCH_SIZE) {
        let mut incoming = BTreeMap::new();
        for event in chunk {
            event.validate()?;
            number(event.timestamp_ns)?;
            event.duration_ns.map(number).transpose()?;
            if incoming
                .insert(&event.id, event)
                .is_some_and(|prior| prior != event)
            {
                return Err(Error::Conflict(event.id.clone()));
            }
        }

        // Read only batches that share an ID, including earlier chunks of this write.
        let mut rows = sqlx::query(
            "SELECT data,ids FROM runtime_events WHERE conversation_id=?1 AND id IN (
                SELECT batch_id FROM event_ids WHERE conversation_id=?1
                AND external_id IN (SELECT value FROM json_each(?2)))",
        )
        .bind(scope)
        .bind(serde_json::to_string(&incoming.keys().collect::<Vec<_>>())?)
        .fetch(&mut *db);
        while let Some(row) = rows.try_next().await? {
            for prior in decode(&row, &mut decoder)? {
                if let Some(event) = incoming.remove(&prior.id)
                    && prior != *event
                {
                    return Err(Error::Conflict(prior.id));
                }
            }
        }
        drop(rows);
        let pending = incoming.into_values().collect::<Vec<_>>();
        insert_batches(db, scope, &pending, &mut encoder, MAX_INGEST_BYTES).await?;
    }
    Ok(())
}

// Restoring a conversation can combine events from many separate deliveries.
// Split the sorted, deduplicated events again at the decoded frame size limit.
async fn insert_batches(
    db: &mut Connection,
    scope: i64,
    mut events: &[&Event],
    encoder: &mut zstd::bulk::Compressor<'_>,
    limit: usize,
) -> Result<()> {
    let mut bytes = Vec::new();
    while !events.is_empty() {
        bytes.clear();
        let mut count = 0;
        for event in events {
            // Reserve the opening bracket or comma and the final closing bracket.
            let available = limit.saturating_sub(bytes.len() + 2);
            if encoded_size_within(event, available).is_none() {
                break;
            }
            bytes.push(if count == 0 { b'[' } else { b',' });
            let start = bytes.len();
            serde_json::to_writer(&mut bytes, event)?;
            // A Rust caller can build attributes deeper than the JSON reader accepts.
            serde_json::from_slice::<Event>(&bytes[start..])?;
            count += 1;
        }
        if count == 0 {
            return Err(Error::Limit("event batch bytes"));
        }
        bytes.push(b']');
        let data = encoder.compress(&bytes)?;
        let id = sqlx::query!(
            "INSERT INTO event_batches(conversation_id,data) VALUES(?,?)",
            scope,
            data
        )
        .execute(&mut *db)
        .await?
        .last_insert_rowid();
        let mut query =
            QueryBuilder::new("INSERT INTO event_ids(conversation_id,external_id,batch_id) ");
        query.push_values(&events[..count], |mut row, event| {
            row.push_bind(scope).push_bind(&event.id).push_bind(id);
        });
        query.build().execute(&mut *db).await?;
        events = &events[count..];
    }
    Ok(())
}

fn decode(row: &SqliteRow, decoder: &mut zstd::bulk::Decompressor<'_>) -> Result<Vec<Event>> {
    let bytes = compression::decompress(decoder, row.try_get("data")?, None)?;
    // Give each event its full JSON nesting budget, independent of the batch array.
    let raw: Vec<&RawValue> = serde_json::from_slice(&bytes)?;
    let ids: Vec<String> = serde_json::from_str(row.try_get("ids")?)?;
    if raw.is_empty() || raw.len() > BATCH_SIZE || raw.len() != ids.len() {
        return Err(Error::Invalid("event batch identity mismatch"));
    }
    let mut events = Vec::with_capacity(raw.len());
    for (value, id) in raw.into_iter().zip(ids) {
        let event: Event = serde_json::from_str(value.get())?;
        if event.id != id {
            return Err(Error::Invalid("event batch identity mismatch"));
        }
        events.push(event);
    }
    Ok(events)
}

pub(super) async fn read_events(db: &mut Connection, scope: i64) -> Result<Vec<Event>> {
    let mut rows = sqlx::query("SELECT data,ids FROM runtime_events WHERE conversation_id=?")
        .bind(scope)
        .fetch(db);
    let mut out = Vec::new();
    let mut decoder = zstd::bulk::Decompressor::default();
    while let Some(row) = rows.try_next().await? {
        out.extend(decode(&row, &mut decoder)?);
    }
    out.sort_unstable_by(|a, b| (a.timestamp_ns, &a.id).cmp(&(b.timestamp_ns, &b.id)));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn split_frames_account_for_escapes_commas_and_brackets() -> Result<()> {
        let store = Sqlite::memory().await?;
        let key = ConversationKey::new("owner", "chat")?;
        let mut db = store.writer().await?;
        let scope = ensure_scope(&mut db, &key, None).await?;
        let mut encoder = compression::encoder()?;
        // Two events fit exactly unless one has a newline that needs escaping.
        let events = ["a", "b", "c", "d", "e", "f"].map(|id| {
            Event::builder()
                .id(id)
                .timestamp_ns(1)
                .name(if id == "d" { "\n" } else { "x" })
                .build()
        });
        let single = serde_json::to_vec(&events[..1])?.len();
        let pair = serde_json::to_vec(&events[..2])?.len();
        let pending = events.each_ref();
        assert!(matches!(
            insert_batches(&mut db, scope, &pending, &mut encoder, single - 1).await,
            Err(Error::Limit("event batch bytes"))
        ));
        insert_batches(&mut db, scope, &pending, &mut encoder, pair).await?;
        let counts: Vec<i64> = sqlx::query_scalar(
            "SELECT count(*) FROM event_ids GROUP BY batch_id ORDER BY batch_id",
        )
        .fetch_all(&mut *db)
        .await?;
        drop(db);
        assert_eq!(counts, [2, 1, 1, 2]);
        assert_eq!(store.events(&key).await?, events);
        Ok(())
    }
}
