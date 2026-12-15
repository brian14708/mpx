use super::*;
use crate::{AnnotationRecord, AnnotationTarget};
impl Sqlite {
    /// Inserts or replaces an out-of-band namespaced [`AnnotationRecord`] for a
    /// target within a conversation scope.
    ///
    /// # Errors
    /// Returns an error for invalid keys/namespaces or storage failures.
    pub async fn put_annotation(
        &self,
        key: &ConversationKey,
        record: &AnnotationRecord,
    ) -> Result<()> {
        key.validate()?;
        record.validate()?;

        let encoded = serde_json::to_string(&record.data)?;
        let mut db = self.writer().await?;
        let mut tx = db.begin_with("BEGIN IMMEDIATE").await?;
        let scope = ensure_scope(&mut tx, key, None).await?;
        sqlx::query(
            "INSERT INTO annotations (conversation_id,target_type,target_id,namespace,updated_at_ns,data)
             VALUES(?,?,?,?,?,jsonb(?))
             ON CONFLICT(conversation_id,target_type,target_id,namespace)
             DO UPDATE SET updated_at_ns=excluded.updated_at_ns,data=excluded.data",
        )
        .bind(scope)
        .bind(record.target.as_str())
        .bind(&record.target_id)
        .bind(&record.namespace)
        .bind(number(record.updated_at)?)
        .bind(&encoded)
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        drop(db);
        Ok(())
    }

    /// Lists out-of-band [`AnnotationRecord`]s in a conversation scope, optionally
    /// filtered by target kind and target ID.
    ///
    /// # Errors
    /// Returns an error for invalid keys or storage failures.
    pub async fn annotations(
        &self,
        key: &ConversationKey,
        target: Option<AnnotationTarget>,
        target_id: Option<&str>,
    ) -> Result<Vec<AnnotationRecord>> {
        key.validate()?;
        if let Some(id) = target_id {
            key_part(id)?;
        }

        let mut db = self.reader().await?;
        let mut rows = sqlx::query(
            "SELECT target_type, target_id, namespace, updated_at_ns, json(data)
             FROM annotations
             WHERE conversation_id = (SELECT id FROM conversations WHERE owner=?1 AND external_id=?4)
               AND (?2 IS NULL OR target_type = ?2)
               AND (?3 IS NULL OR target_id = ?3)
             ORDER BY target_type ASC, target_id ASC, namespace ASC",
        )
        .bind(&key.owner)
        .bind(target.map(AnnotationTarget::as_str))
        .bind(target_id)
        .bind(&key.conversation)
        .fetch(&mut *db);
        let mut out = Vec::new();
        while let Some(row) = rows.try_next().await? {
            let target: AnnotationTarget = row.try_get::<&str, _>(0)?.parse()?;
            let target_id: String = row.try_get(1)?;
            let namespace: String = row.try_get(2)?;
            let updated_at = time(row.try_get::<i64, _>(3)?);
            let payload: &str = row.try_get(4)?;
            let data = serde_json::from_str(payload)?;
            out.push(AnnotationRecord {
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

    /// Deletes a specific out-of-band [`AnnotationRecord`], returning whether a row was removed.
    ///
    /// # Errors
    /// Returns an error for invalid keys or storage failures.
    pub async fn delete_annotation(
        &self,
        key: &ConversationKey,
        target: AnnotationTarget,
        target_id: &str,
        namespace: &str,
    ) -> Result<bool> {
        key.validate()?;
        key_part(target_id)?;
        key_part(namespace)?;

        let mut db = self.writer().await?;
        let deleted = sqlx::query(
            "DELETE FROM annotations
             WHERE conversation_id = (SELECT id FROM conversations WHERE owner=?1 AND external_id=?5)
               AND target_type = ?2 AND target_id = ?3 AND namespace = ?4",
        )
        .bind(&key.owner)
        .bind(target.as_str())
        .bind(target_id)
        .bind(namespace)
        .bind(&key.conversation)
        .execute(&mut *db)
        .await?
        .rows_affected();
        drop(db);
        Ok(deleted > 0)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{Map, json};

    use super::*;
    use crate::Event;

    #[tokio::test]
    async fn blobs_runtime_events_and_annotations_round_trip() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let db = Sqlite::open(dir.path().join("store.sqlite3")).await?;
        let key = ConversationKey {
            owner: "alice".to_owned(),
            conversation: "sess-1".to_owned(),
        };

        // Content-addressed blob deduplication + compression.
        let payload = b"hello world ".repeat(64);
        let blob_ref = db
            .put_blob("alice", &payload, "text/plain", Some("out.txt"))
            .await?;
        let blob_ref2 = db
            .put_blob("alice", &payload, "text/plain", Some("out.txt"))
            .await?;
        assert_eq!(blob_ref.digest, blob_ref2.digest);
        assert!(
            db.has_blob("alice", blob_ref.digest.as_deref().unwrap())
                .await?
        );
        let loaded = db
            .get_blob("alice", blob_ref.digest.as_deref().unwrap())
            .await?
            .unwrap();
        assert_eq!(loaded, payload);
        assert_eq!(blob_ref.media_type, "text/plain");
        assert_eq!(blob_ref.filename.as_deref(), Some("out.txt"));

        // Append-only runtime events: idempotent replay and conflict detection.
        let event = Event::builder()
            .id("ev-1")
            .timestamp_ns(1_700_000_000_000)
            .name("tool.result")
            .signal(mpx_graph::Signal::Instant)
            .build();
        db.append_events(&key, std::slice::from_ref(&event)).await?;
        db.append_events(&key, std::slice::from_ref(&event)).await?;
        let mut conflicting = event.clone();
        conflicting.timestamp_ns += 1;
        assert!(matches!(
            db.append_events(&key, &[conflicting]).await,
            Err(Error::Conflict(_))
        ));
        assert_eq!(db.events(&key).await?, vec![event]);

        // Out-of-band namespaced annotations: per-namespace replace + target filtering.
        let grade = AnnotationRecord {
            target: AnnotationTarget::Session,
            target_id: "sess-1".to_owned(),
            namespace: "mpx.eval".to_owned(),
            updated_at: 100,
            data: Map::from_iter([("reward".to_owned(), json!(0.5))]),
        };
        db.put_annotation(&key, &grade).await?;
        let updated_grade = AnnotationRecord {
            updated_at: 200,
            data: Map::from_iter([("reward".to_owned(), json!(1.0))]),
            ..grade
        };
        db.put_annotation(&key, &updated_grade).await?;
        let loaded_ext = db
            .annotations(&key, Some(AnnotationTarget::Session), Some("sess-1"))
            .await?;
        assert_eq!(loaded_ext, vec![updated_grade]);
        assert!(
            db.delete_annotation(&key, AnnotationTarget::Session, "sess-1", "mpx.eval")
                .await?
        );
        assert_eq!(
            db.annotations(&key, Some(AnnotationTarget::Session), Some("sess-1"))
                .await?,
            Vec::new()
        );
        Ok(())
    }
}
