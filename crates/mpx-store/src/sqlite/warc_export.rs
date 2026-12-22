use std::{
    collections::{HashMap, HashSet},
    ops::Range,
};

use super::*;
use blobs::Cache;
use warc::Direction;

struct ExportRecord {
    external_id: String,
    attempt: Option<u32>,
    direction: Direction,
    chunks: Vec<i64>,
    digest: Vec<u8>,
    complete: bool,
    model: Option<String>,
}

impl Sqlite {
    /// Write all captured HTTP traffic for one session as WARC 1.1 records.
    ///
    /// The callback receives the opening `warcinfo` record followed by each
    /// stored gateway and upstream HTTP messages in exchange start-time order.
    /// Returns `None` when the owner has no conversation with that identifier.
    ///
    /// # Errors
    /// Returns an error for invalid identifiers, corrupt captures, a write
    /// failure reported by the callback, or a storage failure.
    pub async fn export_session_warc(
        &self,
        owner: &str,
        session_id: &str,
        mut write: impl FnMut(&[u8]) -> Result<()>,
    ) -> Result<Option<WarcExportStats>> {
        key_part(owner)?;
        key_part(session_id)?;
        let mut db = self.reader().await?;
        let mut tx = db.begin().await?;
        let Some(conversation_id) = sqlx::query_scalar::<_, i64>(
            "SELECT id FROM conversations WHERE owner=? AND external_id=?",
        )
        .bind(owner)
        .bind(session_id)
        .fetch_optional(&mut *tx)
        .await?
        else {
            return Ok(None);
        };
        let summary =
            sqlx::query("SELECT count(*),min(started_at_ns) FROM requests WHERE conversation_id=?")
                .bind(conversation_id)
                .fetch_one(&mut *tx)
                .await?;
        let request_count: i64 = summary.try_get(0)?;
        let first_date = summary.try_get::<Option<i64>, _>(1)?.map_or(0, time);
        write(&warc::encode_warcinfo(owner, session_id, first_date)?)?;

        let (records, sizes) = load_export_plan(&mut tx, owner, conversation_id).await?;

        let mut records_written = 0_u64;
        let mut output = Vec::new();
        for batch in record_batches(&records, &sizes) {
            records_written +=
                write_export_batch(&mut tx, &records[batch], &mut output, &mut write).await?;
        }
        tx.commit().await?;
        drop(db);
        Ok(Some(WarcExportStats {
            requests: u64::try_from(request_count).map_err(|_| Error::Limit("request count"))?,
            records: records_written,
        }))
    }
}

async fn load_export_plan(
    db: &mut Connection,
    owner: &str,
    conversation_id: i64,
) -> Result<(Vec<ExportRecord>, HashMap<i64, usize>)> {
    // `http_warc_chunks` is keyed by (request, attempt, direction, position),
    // so scanning one record's key prefix already yields chunk order.
    let rows = sqlx::query(
        "SELECT w.request_id,r.external_id,w.attempt,w.direction,w.chunks_sha256,
                w.complete,
                CASE WHEN w.attempt >= 0 THEN a.model ELSE r.model END AS model,
                (SELECT json_group_array(c.blob_id)
                 FROM http_warc_chunks c
                 WHERE c.request_id=w.request_id AND c.attempt=w.attempt
                   AND c.direction=w.direction) AS ids
         FROM http_warcs w JOIN requests r ON r.id=w.request_id
         LEFT JOIN attempts a ON a.request_id=w.request_id AND a.ordinal=w.attempt
         WHERE r.conversation_id=? AND w.owner=?
         ORDER BY CASE WHEN w.attempt=-1 THEN r.started_at_ns ELSE a.started_at_ns END,
                  r.external_id,r.id,w.attempt,
                  CASE WHEN w.direction='request' THEN 0 ELSE 1 END",
    )
    .bind(conversation_id)
    .bind(owner)
    .fetch_all(&mut *db)
    .await?;

    let mut records = Vec::with_capacity(rows.len());
    let mut needed = HashSet::new();
    for row in &rows {
        let chunks: Vec<i64> = serde_json::from_str(row.try_get("ids")?)?;
        if chunks.is_empty() {
            return Err(Error::Invalid("empty WARC chunk list"));
        }
        needed.extend(chunks.iter().copied());
        let attempt = row.try_get::<i64, _>("attempt")?;
        let attempt = if attempt >= 0 {
            Some(
                u32::try_from(attempt)
                    .map_err(|_| Error::Invalid("invalid WARC attempt ordinal"))?,
            )
        } else {
            None
        };
        records.push(ExportRecord {
            external_id: row.try_get("external_id")?,
            attempt,
            direction: Direction::parse(row.try_get("direction")?)?,
            chunks,
            digest: row.try_get::<Vec<u8>, _>("chunks_sha256")?,
            complete: row.try_get("complete")?,
            model: row.try_get("model")?,
        });
    }
    drop(rows);

    let mut needed: Vec<_> = needed.into_iter().collect();
    needed.sort_unstable();
    let mut sizes = HashMap::with_capacity(needed.len());
    let rows = sqlx::query(
        "SELECT b.id,b.original_size FROM json_each(?) ids
         CROSS JOIN blobs b ON b.id=ids.value",
    )
    .bind(serde_json::to_string(&needed)?)
    .fetch_all(&mut *db)
    .await?;
    for row in rows {
        sizes.insert(
            row.try_get("id")?,
            decoded_size(row.try_get("original_size")?)?,
        );
    }
    Ok((records, sizes))
}

async fn write_export_batch(
    db: &mut Connection,
    records: &[ExportRecord],
    output: &mut Vec<u8>,
    write: &mut impl FnMut(&[u8]) -> Result<()>,
) -> Result<u64> {
    let mut cache = Cache::default();
    cache
        .load_parallel(
            db,
            records
                .iter()
                .flat_map(|record| record.chunks.iter().copied()),
        )
        .await?;
    let mut records_written = 0_u64;
    for record in records {
        let mut digest = Sha256::new();
        let mut size = 0_usize;
        let mut chunks = Vec::with_capacity(record.chunks.len());
        for &id in &record.chunks {
            let (hash, bytes) = cache.chunk(id)?;
            digest.update(hash);
            size = size
                .checked_add(bytes.len())
                .ok_or(Error::Limit("stored WARC bytes"))?;
            chunks.push(bytes.as_slice());
        }
        if size > MAX_INGEST_BYTES {
            return Err(Error::Limit("stored WARC bytes"));
        }
        if digest.finalize().as_slice() != record.digest.as_slice() {
            return Err(Error::Invalid("WARC chunk integrity mismatch"));
        }
        warc::assemble_export_record(
            &chunks,
            record.direction,
            record.complete,
            &record.external_id,
            record.attempt,
            record.model.as_deref(),
            output,
        )?;
        write(output)?;
        records_written += 1;
    }
    Ok(records_written)
}

fn record_batches(records: &[ExportRecord], sizes: &HashMap<i64, usize>) -> Vec<Range<usize>> {
    const BATCH_BYTES: usize = MAX_INGEST_BYTES + MAX_INGEST_BYTES / 2;
    let mut batches = Vec::new();
    let mut start = 0;
    while start < records.len() {
        let mut end = start;
        let mut seen = HashSet::new();
        let mut bytes = 0_usize;
        while end < records.len() {
            let mut added_ids = HashSet::new();
            let mut added = 0_usize;
            for &id in &records[end].chunks {
                if !seen.contains(&id) && added_ids.insert(id) {
                    added = added.saturating_add(sizes.get(&id).copied().unwrap_or(0));
                }
            }
            if end > start && bytes.saturating_add(added) > BATCH_BYTES {
                break;
            }
            seen.extend(added_ids);
            bytes = bytes.saturating_add(added);
            end += 1;
        }
        batches.push(start..end);
        start = end;
    }
    batches
}
