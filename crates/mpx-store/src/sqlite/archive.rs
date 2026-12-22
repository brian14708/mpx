//! Self-contained, verified exports. No source WAL or sidecar is copied.
use super::*;

impl Sqlite {
    /// Verify one committed snapshot, including graph identities and bundle hashes.
    /// # Errors
    /// Returns the first integrity or storage failure.
    pub async fn verify(&self) -> Result<()> {
        self.verify_with(|_, _| Ok(())).await
    }

    /// Verify content, passing each archived signal and decoded bytes to a protocol validator.
    /// # Errors
    /// Returns the first structural, payload or protocol failure.
    pub async fn verify_with(
        &self,
        validate: impl Fn(&str, &[u8]) -> Result<()> + Send,
    ) -> Result<()> {
        let mut db = self.reader().await?;
        let mut tx = db.begin().await?;
        check_schema(schema_version(&mut tx).await?)?;
        let check: String = sqlx::query_scalar("PRAGMA integrity_check")
            .fetch_one(&mut *tx)
            .await?;
        if check != "ok" {
            return Err(Error::Invalid("SQLite integrity check failed"));
        }
        if sqlx::query("PRAGMA foreign_key_check")
            .fetch_optional(&mut *tx)
            .await?
            .is_some()
        {
            return Err(Error::Invalid("broken foreign key"));
        }
        verify_relations(&mut tx).await?;
        {
            let mut decoder = zstd::bulk::Decompressor::default();
            let mut rows = sqlx::query("SELECT * FROM blobs").fetch(&mut *tx);
            while let Some(r) = rows.try_next().await? {
                compression::decode(&r, &mut decoder)?;
            }
        }
        {
            let mut decoder = zstd::bulk::Decompressor::default();
            let mut rows = sqlx::query(
                "SELECT b.sha256,b.compression,b.original_size,b.data,e.signal
                 FROM (SELECT DISTINCT payload_blob_id,signal FROM otlp_archives) e
                 JOIN blobs b ON b.id=e.payload_blob_id",
            )
            .fetch(&mut *tx);
            while let Some(r) = rows.try_next().await? {
                validate(
                    r.try_get("signal")?,
                    &compression::decode(&r, &mut decoder)?,
                )?;
            }
        }
        let scopes = sqlx::query!("SELECT id,owner,external_id FROM conversations")
            .fetch_all(&mut *tx)
            .await?;
        for scope in scopes {
            let snapshot = read_conversation(
                &mut tx,
                ConversationKey {
                    owner: scope.owner,
                    conversation: scope.external_id,
                },
            )
            .await?;
            snapshot.validate()?;
            graph::verify_media(&mut tx, scope.id, &snapshot.transcript).await?;
        }
        verify_bundles(&mut tx).await?;
        tx.commit().await?;
        drop(db);
        Ok(())
    }

    /// Create and verify a portable snapshot at a new path.
    /// # Errors
    /// Fails on corruption, an existing destination or a storage failure.
    pub async fn backup_to(&self, path: impl AsRef<Path>) -> Result<()> {
        self.backup_with(path, |_, _| Ok(())).await
    }

    /// Create a snapshot, validating archived protobuf before publication.
    /// # Errors
    /// Fails on corruption, an existing destination or a storage failure.
    pub async fn backup_with(
        &self,
        path: impl AsRef<Path>,
        validate: impl Fn(&str, &[u8]) -> Result<()> + Send,
    ) -> Result<()> {
        let path = std::path::absolute(path)?;
        let parent = path
            .parent()
            .ok_or(Error::Invalid("missing backup directory"))?;
        if path.try_exists()? {
            return Err(std::io::Error::from(std::io::ErrorKind::AlreadyExists).into());
        }
        let temp = tempfile::NamedTempFile::new_in(parent)?;
        let name = temp
            .path()
            .to_str()
            .ok_or(Error::Invalid("backup path is not UTF-8"))?;
        if let Some(source) = &self.path {
            let mut db = connection::source_options(source, self.immutable)?
                .read_only(true)
                .connect()
                .await?;
            sqlx::query("VACUUM INTO ?")
                .bind(name)
                .execute(&mut db)
                .await?;
            db.close().await?;
        } else {
            let mut db = self.writer().await?;
            sqlx::query("VACUUM INTO ?")
                .bind(name)
                .execute(&mut *db)
                .await?;
            drop(db);
        }
        // Clean only the private copy. The source may be read-only or still in use.
        let mut copy = file_options(temp.path())?.connect().await?;
        check_schema(schema_version(&mut copy).await?)?;
        sqlx::query("PRAGMA journal_mode=DELETE")
            .execute(&mut copy)
            .await?;
        if maintenance::sweep(&mut copy).await? {
            sqlx::query!("VACUUM").execute(&mut copy).await?;
        }
        copy.close().await?;
        let snapshot = Self::open_immutable(temp.path()).await?;
        snapshot.verify_with(validate).await?;
        if let Readers::File(pool) = snapshot.readers {
            pool.close().await;
        }
        temp.as_file().sync_all()?;
        temp.persist_noclobber(&path).map_err(|e| e.error)?;
        #[cfg(unix)]
        std::fs::File::open(parent)?.sync_all()?;
        Ok(())
    }
}

async fn verify_relations(db: &mut Connection) -> Result<()> {
    let mismatch = sqlx::query(
        "SELECT 1 FROM attempts a JOIN requests r ON r.id=a.request_id
         WHERE a.owner!=r.owner OR a.request_external_id!=r.external_id
            OR a.conversation_id IS NOT r.conversation_id
         UNION ALL
         SELECT 1 FROM http_warcs w JOIN requests r ON r.id=w.request_id
         LEFT JOIN attempts a ON a.request_id=w.request_id AND a.ordinal=w.attempt
         WHERE w.owner!=r.owner
            OR (w.attempt=-1 AND r.captured!=1)
            OR (w.attempt>=0 AND (a.id IS NULL OR a.owner!=w.owner OR a.captured!=1))
         UNION ALL
         SELECT 1 FROM http_warc_chunks c
         LEFT JOIN http_warcs w
           ON w.request_id=c.request_id AND w.attempt=c.attempt AND w.direction=c.direction
         WHERE w.request_id IS NULL OR w.owner!=c.owner
         UNION ALL
         SELECT 1 FROM requests r LEFT JOIN conversations c ON r.conversation_id=c.id
         WHERE (r.metadata ->> '$.conversation.conversation') IS NOT c.external_id
            OR (r.metadata ->> '$.conversation.owner') IS NOT c.owner
         LIMIT 1",
    )
    .fetch_optional(db)
    .await?;
    if mismatch.is_some() {
        return Err(Error::Invalid("archive relation mismatch"));
    }
    Ok(())
}

async fn verify_bundles(db: &mut Connection) -> Result<()> {
    let mut after = i64::MIN;
    loop {
        let rows = sqlx::query(
            "SELECT r.id,r.bundle_sha256,r.trace_id,r.has_warnings,
                    (r.captured OR EXISTS(SELECT 1 FROM attempts a WHERE a.request_id=r.id AND a.captured)
                     OR EXISTS(SELECT 1 FROM calls c WHERE c.request_id=r.id)) AS has_payload
             FROM requests r WHERE r.id>? ORDER BY r.id LIMIT 64",
        )
        .bind(after)
        .fetch_all(&mut *db)
        .await?;
        if rows.is_empty() {
            return Ok(());
        }
        // Batch metadata-only logs. Verify heavy captures individually to avoid
        // materializing a whole page of expanded transcript histories at once.
        let mut page = rows.as_slice();
        while !page.is_empty() {
            let count = page
                .iter()
                .take_while(|r| matches!(r.try_get::<bool, _>("has_payload"), Ok(false)))
                .count()
                .max(1);
            let (chunk, rest) = page.split_at(count);
            page = rest;
            let ids = chunk
                .iter()
                .map(|r| r.try_get("id"))
                .collect::<sqlx::Result<Vec<i64>>>()?;
            let bundles = requests::load_bundles(db, &ids).await?;
            if bundles.len() != count {
                return Err(Error::Invalid("missing bundle"));
            }
            for (r, mut bundle) in chunk.iter().zip(bundles) {
                after = r.try_get("id")?;
                let trace = bundle.request.event.trace.map(|t| t.trace_id);
                let warnings = bundle
                    .request
                    .diagnostics
                    .iter()
                    .any(|d| d.severity != mpx_model::DiagnosticSeverity::Info);
                if trace.as_ref().map(<[_; 16]>::as_slice)
                    != r.try_get::<Option<&[u8]>, _>("trace_id")?
                    || warnings != r.try_get::<bool, _>("has_warnings")?
                    || ingest::identity(&mut bundle)?.0.as_slice()
                        != r.try_get::<&[u8], _>("bundle_sha256")?
                {
                    return Err(Error::Invalid("bundle digest or projection mismatch"));
                }
            }
        }
    }
}
