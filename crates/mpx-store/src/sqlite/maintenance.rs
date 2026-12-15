use super::*;
impl Sqlite {
    /// Inspect file sizes, reusable database pages, and pending node cleanup.
    ///
    /// # Errors
    /// Returns an error if storage state cannot be read.
    pub async fn storage_stats(&self) -> Result<StorageStats> {
        let wal = self.path.as_ref().map(|path| {
            let mut name = path.as_os_str().to_os_string();
            name.push("-wal");
            PathBuf::from(name)
        });
        let mut db = self.reader().await?;
        let row = sqlx::query(
            "SELECT (SELECT freelist_count FROM pragma_freelist_count)*(SELECT page_size FROM pragma_page_size) AS free_bytes,
             (SELECT count(*) FROM messages WHERE gc_pending=1) AS pending_messages,
             (SELECT count(*) FROM unreferenced_blobs) AS pending_blobs,
             coalesce(sum(pinned),0) AS pinned_blobs,
             (SELECT count(*) FROM blob_references) AS refs,
             (SELECT coalesce(sum(original_size),0) FROM blob_references r JOIN blobs b ON b.id=r.blob_id) AS referenced,
             count(*) AS objects,coalesce(sum(original_size),0) AS original,coalesce(sum(length(data)),0) AS stored FROM blobs",
        )
        .fetch_one(&mut *db)
        .await?;
        drop(db);
        let read = |k: &str| row.try_get::<i64, _>(k).map(time);
        Ok(StorageStats {
            database_bytes: file_size(self.path.as_deref())?,
            wal_bytes: file_size(wal.as_deref())?,
            free_bytes: read("free_bytes")?,
            pending_messages: read("pending_messages")?,
            pending_blobs: read("pending_blobs")?,
            pinned_blobs: read("pinned_blobs")?,
            blob_count: read("objects")?,
            blob_reference_count: read("refs")?,
            blob_referenced_bytes: read("referenced")?,
            blob_original_bytes: read("original")?,
            blob_stored_bytes: read("stored")?,
        })
    }
    /// Return table and index sizes in descending order, or None without dbstat.
    /// # Errors
    /// Returns an error if the database cannot be inspected.
    pub async fn object_sizes(&self) -> Result<Option<Vec<crate::ObjectSize>>> {
        let mut db = self.reader().await?;
        if !sqlx::query_scalar::<_, bool>("SELECT sqlite_compileoption_used('ENABLE_DBSTAT_VTAB')")
            .fetch_one(&mut *db)
            .await?
        {
            return Ok(None);
        }
        let rows: Vec<(String, i64, i64)> = sqlx::query_as(
            "SELECT name,pgsize,unused FROM dbstat WHERE aggregate=1 ORDER BY pgsize DESC,name",
        )
        .fetch_all(&mut *db)
        .await?;
        drop(db);
        Ok(Some(
            rows.into_iter()
                .map(|(name, bytes, unused)| crate::ObjectSize {
                    name,
                    bytes: time(bytes),
                    unused_bytes: time(unused),
                })
                .collect(),
        ))
    }

    /// Count translation diagnostics by kind across all owners.
    /// # Errors
    /// Returns an error if diagnostic metadata cannot be read.
    pub async fn diagnostic_counts(&self) -> Result<BTreeMap<String, u64>> {
        let mut db = self.reader().await?;
        // SQLite 3.51+ keeps nested objects binary during traversal.
        let rows: Vec<(String, i64)> = sqlx::query_as(
            "SELECT d.value ->> '$.kind', count(*) FROM requests r,
             jsonb_each(r.metadata, '$.diagnostics') d WHERE r.diagnostic_count>0 GROUP BY 1",
        )
        .fetch_all(&mut *db)
        .await?;
        drop(db);
        Ok(rows
            .into_iter()
            .map(|(kind, count)| (kind, time(count)))
            .collect())
    }

    /// Drain pending messages, sweep unreferenced blobs and truncate the write-ahead log.
    /// # Errors
    /// Returns an error if maintenance fails or another connection prevents truncation.
    pub async fn checkpoint(&self) -> Result<()> {
        let mut db = self.writer().await?;
        sweep(&mut db).await?;
        truncate_wal(&mut db).await
    }

    /// Reclaim free pages, truncate the write-ahead log, and refresh SQLite query statistics.
    ///
    /// This is an offline maintenance operation. It can return `SQLITE_BUSY` while another
    /// connection has an active read transaction.
    /// # Errors
    /// Returns an error if maintenance fails or another connection prevents compaction.
    pub async fn compact(&self) -> Result<()> {
        let mut db = self.writer().await?;
        sweep(&mut db).await?;
        sqlx::query!("VACUUM").execute(&mut *db).await?;
        sqlx::query("PRAGMA optimize").execute(&mut *db).await?;
        truncate_wal(&mut db).await?;
        drop(db);
        Ok(())
    }
}

pub(super) async fn sweep(db: &mut Connection) -> Result<bool> {
    let mut changed = false;
    loop {
        let mut tx = db.begin_with("BEGIN IMMEDIATE").await?;
        let processed = collect_messages(&mut tx).await?;
        changed |= processed != 0;
        if processed < MESSAGE_BATCH {
            // Keep the final reachability check and deletion in one write transaction.
            let removed =
                sqlx::query!("DELETE FROM blobs WHERE id IN (SELECT id FROM unreferenced_blobs)")
                    .execute(&mut *tx)
                    .await?
                    .rows_affected();
            tx.commit().await?;
            return Ok(changed || removed != 0);
        }
        tx.commit().await?;
    }
}

async fn truncate_wal(db: &mut Connection) -> Result<()> {
    let busy = sqlx::query_scalar::<_, i64>("PRAGMA wal_checkpoint(TRUNCATE)")
        .fetch_one(db)
        .await?;
    if busy != 0 {
        return Err(Error::Backend(Box::new(std::io::Error::new(
            std::io::ErrorKind::WouldBlock,
            "SQLITE_BUSY: SQLite WAL checkpoint is busy",
        ))));
    }
    Ok(())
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

async fn remove_empty(db: &mut Connection, scopes: &[i64]) -> Result<()> {
    if scopes.is_empty() {
        return Ok(());
    }
    sqlx::query(
        "DELETE FROM conversations WHERE id IN (SELECT value FROM json_each(?))
        AND NOT EXISTS(SELECT 1 FROM requests WHERE conversation_id=conversations.id)
        AND NOT EXISTS(SELECT 1 FROM calls WHERE conversation_id=conversations.id)
        AND NOT EXISTS(SELECT 1 FROM messages WHERE conversation_id=conversations.id)
        AND NOT EXISTS(SELECT 1 FROM event_batches WHERE conversation_id=conversations.id)
        AND NOT EXISTS(SELECT 1 FROM otlp_archives WHERE conversation_id=conversations.id)
        AND NOT EXISTS(SELECT 1 FROM annotations WHERE conversation_id=conversations.id)",
    )
    .bind(serde_json::to_string(scopes)?)
    .execute(db)
    .await?;
    Ok(())
}

// Log attachment can replace a snapshot time with an earlier measurement.
// Use one indexed maximum from each source, including after request pruning.
pub(super) async fn refresh_activity(db: &mut Connection, scopes: &[i64]) -> Result<()> {
    sqlx::query(
        "UPDATE conversations SET last_activity_ns=(
             SELECT max(activity) FROM (
                 SELECT max(started_at_ns) AS activity FROM requests
                 WHERE conversation_id=conversations.id
                 UNION ALL
                 SELECT max(snapshot_started_at_ns) FROM calls
                 WHERE conversation_id=conversations.id AND request_id IS NULL
             )
         ) WHERE id IN (SELECT value FROM json_each(?))",
    )
    .bind(serde_json::to_string(scopes)?)
    .execute(db)
    .await?;
    Ok(())
}

pub(super) async fn prune(
    db: &mut Connection,
    owner: &str,
    before: u64,
    limit: i64,
) -> Result<usize> {
    let mut tx = db.begin_with("BEGIN IMMEDIATE").await?;
    let scopes: Vec<Option<i64>> = sqlx::query_scalar(
        "DELETE FROM requests WHERE id IN
         (SELECT id FROM requests WHERE owner=? AND started_at_ns<? ORDER BY started_at_ns,external_id LIMIT ?)
         RETURNING conversation_id",
    )
        .bind(owner)
        .bind(number(before)?)
        .bind(limit)
        .fetch_all(&mut *tx)
        .await?;
    let count = scopes.len();
    let scopes = scopes.into_iter().flatten().collect::<Vec<_>>();
    refresh_activity(&mut tx, &scopes).await?;
    remove_empty(&mut tx, &scopes).await?;
    collect_messages(&mut tx).await?;
    tx.commit().await?;
    Ok(count)
}

const MESSAGE_BATCH: i64 = 1024;

async fn collect_messages(db: &mut Connection) -> Result<i64> {
    let mut scopes = Vec::new();
    let mut remaining = MESSAGE_BATCH;
    while remaining > 0 {
        let ids: Vec<i64> = sqlx::query_scalar(
            "UPDATE messages SET gc_pending=0 WHERE id IN
            (SELECT id FROM messages WHERE gc_pending=1 LIMIT ?) RETURNING id",
        )
        .bind(remaining)
        .fetch_all(&mut *db)
        .await?;
        if ids.is_empty() {
            break;
        }
        remaining -= sql_size(ids.len());
        scopes.extend(
            sqlx::query_scalar::<_, i64>(
                "DELETE FROM messages WHERE id IN (SELECT value FROM json_each(?))
            AND NOT EXISTS(SELECT 1 FROM calls WHERE last_message_id=messages.id)
            AND NOT EXISTS(SELECT 1 FROM messages child WHERE child.parent_id=messages.id)
            RETURNING conversation_id",
            )
            .bind(serde_json::to_string(&ids)?)
            .fetch_all(&mut *db)
            .await?,
        );
    }
    remove_empty(db, &scopes).await?;
    Ok(MESSAGE_BATCH - remaining)
}
