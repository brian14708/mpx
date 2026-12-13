use futures_util::TryStreamExt as _;
use mpx_protocol::BlobReference;
use sha2::{Digest as _, Sha256};
use sqlx::{Connection as _, Row as _};
use zstd::DEFAULT_COMPRESSION_LEVEL;

use super::{Sqlite, digest_key, ordered, sql_size, time};
use crate::{
    ConversationKey, Error, ExtensionRecord, ExtensionTarget, Result, RuntimeEvent, StoredBlob,
    key_part,
};

const CODEC_RAW: i64 = 0;
const CODEC_ZSTD: i64 = 1;
const MIN_COMPRESS_BYTES: usize = 64;

impl Sqlite {
    /// Stores a content-addressed blob and returns its canonical [`BlobReference`].
    ///
    /// Identical digests are deduplicated automatically.
    ///
    /// # Errors
    /// Returns an error if `media_type` is empty or the write fails.
    pub async fn put_blob(
        &self,
        bytes: &[u8],
        media_type: impl Into<String>,
        filename: Option<String>,
    ) -> Result<BlobReference> {
        let media_type = media_type.into();
        key_part(&media_type)?;
        let digest_arr: [u8; 32] = Sha256::digest(bytes).into();
        let digest_urn = BlobReference::sha256_urn(&digest_arr);
        let size_bytes = u64::try_from(bytes.len()).unwrap_or(u64::MAX);

        let (codec, payload) = encode_blob(bytes)?;
        let mut db = self.writer().await?;
        let mut tx = db.begin().await?;
        sqlx::query(
            "INSERT OR IGNORE INTO blobs (digest, media_type, size_bytes, filename, codec, payload)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        )
        .bind(digest_arr.as_slice())
        .bind(&media_type)
        .bind(sql_size(bytes.len()))
        .bind(filename.as_deref())
        .bind(codec)
        .bind(&payload)
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        drop(db);

        Ok(BlobReference::builder()
            .digest(digest_urn)
            .media_type(media_type)
            .size_bytes(size_bytes)
            .maybe_filename(filename)
            .build())
    }

    /// Reads a content-addressed blob by its `"urn:sha256:<hex>"` digest URN or raw hex.
    ///
    /// # Errors
    /// Returns an error if the digest format is invalid or the query fails.
    pub async fn get_blob(&self, digest: &str) -> Result<Option<StoredBlob>> {
        let raw_digest = parse_sha256_digest(digest)?;
        let mut db = self.reader().await?;
        let Some(row) = sqlx::query(
            "SELECT media_type, size_bytes, filename, codec, payload
             FROM blobs WHERE digest = ?1",
        )
        .bind(raw_digest.as_slice())
        .fetch_optional(&mut *db)
        .await?
        else {
            return Ok(None);
        };
        drop(db);
        let media_type: String = row.try_get(0)?;
        let size_bytes = u64::try_from(row.try_get::<i64, _>(1)?)
            .map_err(|_| Error::Invalid("stored blob size out of range"))?;
        let filename: Option<String> = row.try_get(2)?;
        let codec: i64 = row.try_get(3)?;
        let payload: Vec<u8> = row.try_get(4)?;
        let bytes = decode_blob(codec, &payload)?;
        Ok(Some(StoredBlob {
            reference: BlobReference::builder()
                .digest(BlobReference::sha256_urn(&raw_digest))
                .media_type(media_type)
                .size_bytes(size_bytes)
                .maybe_filename(filename)
                .build(),
            bytes,
        }))
    }

    /// Checks whether a content-addressed blob exists without loading its bytes.
    ///
    /// # Errors
    /// Returns an error if the digest format is invalid or the query fails.
    pub async fn has_blob(&self, digest: &str) -> Result<bool> {
        let raw_digest = parse_sha256_digest(digest)?;
        let mut db = self.reader().await?;
        let exists = sqlx::query("SELECT 1 FROM blobs WHERE digest = ?1")
            .bind(raw_digest.as_slice())
            .fetch_optional(&mut *db)
            .await?
            .is_some();
        drop(db);
        Ok(exists)
    }

    /// Appends cooperative runtime events to a conversation scope.
    ///
    /// Re-appending an identical `(scope, event_id)` is idempotent; conflicting
    /// payloads return [`Error::Conflict`].
    ///
    /// # Errors
    /// Returns an error for invalid keys/events, conflicts, or storage failures.
    pub async fn append_runtime_events(
        &self,
        key: &ConversationKey,
        events: &[RuntimeEvent],
    ) -> Result<()> {
        key.validate()?;
        for event in events {
            event.validate()?;
        }
        if events.is_empty() {
            return Ok(());
        }
        let scope = digest_key(key)?;
        let mut db = self.writer().await?;
        let mut tx = db.begin().await?;
        ensure_conversation(&mut tx, &scope, key).await?;

        for event in events {
            let encoded = serde_json::to_vec(event)?;
            if let Some(existing) =
                sqlx::query("SELECT payload FROM runtime_events WHERE scope = ?1 AND event_id = ?2")
                    .bind(&scope)
                    .bind(&event.event_id)
                    .fetch_optional(&mut *tx)
                    .await?
            {
                let prev: Vec<u8> = existing.try_get(0)?;
                if prev != encoded {
                    return Err(Error::Conflict(event.event_id.clone()));
                }
                continue;
            }
            sqlx::query(
                "INSERT INTO runtime_events
                 (scope, event_id, sequence, timestamp_ns, call_id, action_id, kind, payload, bytes)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            )
            .bind(&scope)
            .bind(&event.event_id)
            .bind(ordered(event.sequence))
            .bind(ordered(event.timestamp_ns))
            .bind(event.call_id.as_deref())
            .bind(event.action_id.as_deref())
            .bind(event.kind.as_str())
            .bind(&encoded)
            .bind(sql_size(encoded.len()))
            .execute(&mut *tx)
            .await?;
        }
        tx.commit().await?;
        drop(db);
        Ok(())
    }

    /// Reads cooperative runtime events for a conversation in `(sequence, event_id)` order.
    ///
    /// # Errors
    /// Returns an error for invalid keys or storage failures.
    pub async fn runtime_events(&self, key: &ConversationKey) -> Result<Vec<RuntimeEvent>> {
        key.validate()?;
        let scope = digest_key(key)?;
        let mut db = self.reader().await?;
        let mut rows = sqlx::query(
            "SELECT payload FROM runtime_events
             WHERE scope = ?1
             ORDER BY sequence ASC, event_id ASC",
        )
        .bind(&scope)
        .fetch(&mut *db);
        let mut out = Vec::new();
        while let Some(row) = rows.try_next().await? {
            let payload: Vec<u8> = row.try_get(0)?;
            out.push(serde_json::from_slice(&payload)?);
        }
        drop(rows);
        drop(db);
        Ok(out)
    }

    /// Inserts or replaces an out-of-band namespaced [`ExtensionRecord`] for a
    /// target within a conversation scope.
    ///
    /// # Errors
    /// Returns an error for invalid keys/namespaces or storage failures.
    pub async fn put_extension(
        &self,
        key: &ConversationKey,
        record: &ExtensionRecord,
    ) -> Result<()> {
        key.validate()?;
        record.validate()?;
        let scope = digest_key(key)?;
        let encoded = serde_json::to_vec(&record.data)?;
        let mut db = self.writer().await?;
        let mut tx = db.begin().await?;
        ensure_conversation(&mut tx, &scope, key).await?;
        sqlx::query(
            "INSERT INTO extensions (scope, target, target_id, namespace, updated_at, payload, bytes)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
             ON CONFLICT(scope, target, target_id, namespace) DO UPDATE SET
                 updated_at = excluded.updated_at,
                 payload = excluded.payload,
                 bytes = excluded.bytes",
        )
        .bind(&scope)
        .bind(record.target.as_str())
        .bind(&record.target_id)
        .bind(&record.namespace)
        .bind(ordered(record.updated_at))
        .bind(&encoded)
        .bind(sql_size(encoded.len()))
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        drop(db);
        Ok(())
    }

    /// Lists out-of-band [`ExtensionRecord`]s in a conversation scope, optionally
    /// filtered by target kind and target ID.
    ///
    /// # Errors
    /// Returns an error for invalid keys or storage failures.
    pub async fn extensions(
        &self,
        key: &ConversationKey,
        target: Option<ExtensionTarget>,
        target_id: Option<&str>,
    ) -> Result<Vec<ExtensionRecord>> {
        key.validate()?;
        if let Some(id) = target_id {
            key_part(id)?;
        }
        let scope = digest_key(key)?;
        let mut db = self.reader().await?;
        let mut rows = sqlx::query(
            "SELECT target, target_id, namespace, updated_at, payload
             FROM extensions
             WHERE scope = ?1
               AND (?2 IS NULL OR target = ?2)
               AND (?3 IS NULL OR target_id = ?3)
             ORDER BY target ASC, target_id ASC, namespace ASC",
        )
        .bind(&scope)
        .bind(target.map(ExtensionTarget::as_str))
        .bind(target_id)
        .fetch(&mut *db);
        let mut out = Vec::new();
        while let Some(row) = rows.try_next().await? {
            let target: ExtensionTarget = row.try_get::<&str, _>(0)?.parse()?;
            let target_id: String = row.try_get(1)?;
            let namespace: String = row.try_get(2)?;
            let updated_at = time(row.try_get::<i64, _>(3)?);
            let payload: Vec<u8> = row.try_get(4)?;
            let data = serde_json::from_slice(&payload)?;
            out.push(ExtensionRecord {
                target,
                target_id,
                namespace,
                updated_at,
                data,
            });
        }
        drop(rows);
        drop(db);
        Ok(out)
    }

    /// Deletes a specific out-of-band [`ExtensionRecord`], returning whether a row was removed.
    ///
    /// # Errors
    /// Returns an error for invalid keys or storage failures.
    pub async fn delete_extension(
        &self,
        key: &ConversationKey,
        target: ExtensionTarget,
        target_id: &str,
        namespace: &str,
    ) -> Result<bool> {
        key.validate()?;
        key_part(target_id)?;
        key_part(namespace)?;
        let scope = digest_key(key)?;
        let mut db = self.writer().await?;
        let deleted = sqlx::query(
            "DELETE FROM extensions
             WHERE scope = ?1 AND target = ?2 AND target_id = ?3 AND namespace = ?4",
        )
        .bind(&scope)
        .bind(target.as_str())
        .bind(target_id)
        .bind(namespace)
        .execute(&mut *db)
        .await?
        .rows_affected();
        drop(db);
        Ok(deleted > 0)
    }
}

async fn ensure_conversation(
    tx: &mut sqlx::Transaction<'_, sqlx::Sqlite>,
    scope: &[u8],
    key: &ConversationKey,
) -> Result<()> {
    sqlx::query(
        "INSERT OR IGNORE INTO conversations (scope, owner, conversation, started)
         VALUES (?1, ?2, ?3, NULL)",
    )
    .bind(scope)
    .bind(&key.owner)
    .bind(&key.conversation)
    .execute(&mut **tx)
    .await?;
    Ok(())
}

fn encode_blob(bytes: &[u8]) -> Result<(i64, Vec<u8>)> {
    if bytes.len() >= MIN_COMPRESS_BYTES {
        let compressed = zstd::bulk::compress(bytes, DEFAULT_COMPRESSION_LEVEL)?;
        if compressed.len() < bytes.len() {
            return Ok((CODEC_ZSTD, compressed));
        }
    }
    Ok((CODEC_RAW, bytes.to_vec()))
}

fn decode_blob(codec: i64, payload: &[u8]) -> Result<Vec<u8>> {
    match codec {
        CODEC_RAW => Ok(payload.to_vec()),
        CODEC_ZSTD => Ok(zstd::stream::decode_all(payload)?),
        _ => Err(Error::Invalid("unknown stored blob codec")),
    }
}

fn parse_sha256_digest(digest: &str) -> Result<[u8; 32]> {
    let hex = digest.strip_prefix("urn:sha256:").unwrap_or(digest);
    if hex.len() != 64 {
        return Err(Error::Invalid("sha256 digest must be 64 hex characters"));
    }
    let mut out = [0u8; 32];
    for (idx, chunk) in hex.as_bytes().as_chunks::<2>().0.iter().enumerate() {
        let hi = hex_nibble(chunk[0])?;
        let lo = hex_nibble(chunk[1])?;
        out[idx] = (hi << 4) | lo;
    }
    Ok(out)
}

const fn hex_nibble(byte: u8) -> Result<u8> {
    match byte {
        b'0'..=b'9' => Ok(byte - b'0'),
        b'a'..=b'f' => Ok(byte - b'a' + 10),
        b'A'..=b'F' => Ok(byte - b'A' + 10),
        _ => Err(Error::Invalid("invalid hex character in sha256 digest")),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{Map, json};

    use super::*;
    use crate::RuntimeEventKind;

    #[tokio::test]
    async fn blobs_runtime_events_and_extensions_round_trip() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let db = Sqlite::open(dir.path().join("store.sqlite3")).await?;
        let key = ConversationKey {
            owner: "alice".to_owned(),
            conversation: "sess-1".to_owned(),
        };

        // Content-addressed blob deduplication + compression.
        let payload = b"hello world ".repeat(64);
        let blob_ref = db
            .put_blob(&payload, "text/plain", Some("out.txt".to_owned()))
            .await?;
        let blob_ref2 = db
            .put_blob(&payload, "text/plain", Some("out.txt".to_owned()))
            .await?;
        assert_eq!(blob_ref.digest, blob_ref2.digest);
        assert!(db.has_blob(blob_ref.digest.as_deref().unwrap()).await?);
        let loaded = db
            .get_blob(blob_ref.digest.as_deref().unwrap())
            .await?
            .unwrap();
        assert_eq!(loaded.bytes, payload);
        assert_eq!(loaded.reference.media_type, "text/plain");
        assert_eq!(loaded.reference.filename.as_deref(), Some("out.txt"));

        // Append-only runtime events: idempotent replay and conflict detection.
        let event = RuntimeEvent {
            event_id: "ev-1".to_owned(),
            sequence: 1,
            timestamp_ns: 1_700_000_000_000,
            call_id: Some("call-1".to_owned()),
            action_id: Some("act-1".to_owned()),
            kind: RuntimeEventKind::Action,
            payload: json!({"exit_code": 0}),
            extensions: mpx_protocol::Extensions::new(),
        };
        db.append_runtime_events(&key, std::slice::from_ref(&event))
            .await?;
        db.append_runtime_events(&key, std::slice::from_ref(&event))
            .await?;
        let mut conflicting = event.clone();
        conflicting.payload = json!({"exit_code": 1});
        assert!(matches!(
            db.append_runtime_events(&key, &[conflicting]).await,
            Err(Error::Conflict(_))
        ));
        assert_eq!(db.runtime_events(&key).await?, vec![event]);

        // Out-of-band namespaced extensions: per-namespace replace + target filtering.
        let grade = ExtensionRecord {
            target: ExtensionTarget::Session,
            target_id: "sess-1".to_owned(),
            namespace: "mpx.eval".to_owned(),
            updated_at: 100,
            data: Map::from_iter([("reward".to_owned(), json!(0.5))]),
        };
        db.put_extension(&key, &grade).await?;
        let updated_grade = ExtensionRecord {
            updated_at: 200,
            data: Map::from_iter([("reward".to_owned(), json!(1.0))]),
            ..grade
        };
        db.put_extension(&key, &updated_grade).await?;
        let loaded_ext = db
            .extensions(&key, Some(ExtensionTarget::Session), Some("sess-1"))
            .await?;
        assert_eq!(loaded_ext, vec![updated_grade]);
        assert!(
            db.delete_extension(&key, ExtensionTarget::Session, "sess-1", "mpx.eval")
                .await?
        );
        assert_eq!(
            db.extensions(&key, Some(ExtensionTarget::Session), Some("sess-1"))
                .await?,
            Vec::new()
        );
        Ok(())
    }
}
