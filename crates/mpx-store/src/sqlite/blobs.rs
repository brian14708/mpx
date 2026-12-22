use super::compression::{self, Encoded};
use super::*;
use mpx_model::{BlobReference, ToolCatalog};
use std::{borrow::Cow, collections::HashMap};

pub(super) type Hash = [u8; 32];
pub(super) type Ids = HashMap<(String, Hash), i64>;
#[derive(Default)]
pub(super) struct Pending {
    values: BTreeMap<String, BTreeMap<Hash, Vec<u8>>>,
}
impl Pending {
    pub(super) fn add<'a>(&mut self, owner: &str, bytes: impl Into<Cow<'a, [u8]>>) -> Result<Hash> {
        let bytes = bytes.into();
        if bytes.len() > MAX_INGEST_BYTES {
            return Err(Error::Limit("blob size"));
        }
        let hash = Sha256::digest(&bytes).into();
        self.values
            .entry(owner.to_owned())
            .or_default()
            .entry(hash)
            .or_insert_with(|| bytes.into_owned());
        Ok(hash)
    }
    // Prepare without holding the writer lock, then commit blobs and their
    // domain references together. Only the preflight can retry.
    pub(super) async fn commit(
        self,
        store: &Sqlite,
        write: impl AsyncFnOnce(&mut Connection, &Batch) -> Result<()>,
    ) -> Result<()> {
        self.prepare(store).await?.commit(store, write).await
    }

    async fn prepare(self, store: &Sqlite) -> Result<Batch> {
        let mut known = Ids::new();
        if !self.values.is_empty() {
            let mut db = store.reader().await?;
            for (owner, values) in &self.values {
                lookup(
                    &mut db,
                    owner,
                    &values.keys().copied().collect::<Vec<_>>(),
                    &mut known,
                )
                .await?;
            }
        }
        let mut batch = Batch {
            pending: self,
            encoded: BTreeMap::new(),
            ids: known,
        };
        if !batch.needs_compression() {
            return Ok(batch);
        }
        batch = blocking(move || {
            batch.compress_missing()?;
            Ok(batch)
        })
        .await?;
        Ok(batch)
    }
}
async fn lookup(db: &mut Connection, owner: &str, keys: &[Hash], ids: &mut Ids) -> Result<()> {
    for chunk in keys.chunks(256) {
        let mut q = QueryBuilder::new("SELECT id,sha256 FROM blobs WHERE owner=");
        q.push_bind(owner).push(" AND sha256 IN (");
        for (i, d) in chunk.iter().enumerate() {
            if i != 0 {
                q.push(",");
            }
            q.push_bind(d.as_slice());
        }
        q.push(")");
        for r in q.build().fetch_all(&mut *db).await? {
            ids.insert(
                (owner.to_owned(), array(r.try_get("sha256")?)?),
                r.try_get("id")?,
            );
        }
    }
    Ok(())
}

pub(super) struct Batch {
    pending: Pending,
    encoded: BTreeMap<(String, Hash), Encoded>,
    ids: Ids,
}
impl Batch {
    async fn commit(
        self,
        store: &Sqlite,
        write: impl AsyncFnOnce(&mut Connection, &Self) -> Result<()>,
    ) -> Result<()> {
        let mut batch = self;
        let mut db = store.writer().await?;
        let mut tx = db.begin_with("BEGIN IMMEDIATE").await?;
        batch.recheck(&mut tx).await?;
        if batch.needs_compression() {
            // A concurrent collector removed a preflight hit. Release the
            // file lock and encode all remaining values before retrying once.
            tx.rollback().await?;
            batch.ids.clear();
            batch = blocking(move || {
                batch.compress_missing()?;
                Ok(batch)
            })
            .await?;
            tx = db.begin_with("BEGIN IMMEDIATE").await?;
            batch.recheck(&mut tx).await?;
        }
        batch.insert_missing(&mut tx).await?;
        write(&mut tx, &batch).await?;
        tx.commit().await?;
        drop(db);
        Ok(())
    }

    fn compress_missing(&mut self) -> Result<()> {
        let mut c = compression::encoder()?;
        for (owner, values) in &mut self.pending.values {
            for (key, bytes) in values {
                let k = (owner.clone(), *key);
                if !self.ids.contains_key(&k) && !self.encoded.contains_key(&k) {
                    self.encoded
                        .insert(k, compression::encode(&mut c, std::mem::take(bytes))?);
                }
            }
        }
        Ok(())
    }
    async fn recheck(&mut self, db: &mut Connection) -> Result<()> {
        self.ids.clear();
        for (owner, values) in &self.pending.values {
            lookup(
                db,
                owner,
                &values.keys().copied().collect::<Vec<_>>(),
                &mut self.ids,
            )
            .await?;
        }
        Ok(())
    }
    fn needs_compression(&self) -> bool {
        self.pending.values.iter().any(|(owner, values)| {
            values.keys().any(|key| {
                let k = (owner.clone(), *key);
                !self.ids.contains_key(&k) && !self.encoded.contains_key(&k)
            })
        })
    }

    async fn insert_missing(&mut self, db: &mut Connection) -> Result<()> {
        let missing: Vec<_> = self
            .encoded
            .iter()
            .filter(|(k, _)| !self.ids.contains_key(*k))
            .collect();
        for chunk in missing.chunks(128) {
            let mut q = QueryBuilder::new(
                "INSERT INTO blobs(owner,sha256,compression,original_size,data) VALUES ",
            );
            for (i, ((owner, key), e)) in chunk.iter().enumerate() {
                if i != 0 {
                    q.push(",");
                }
                q.push("(")
                    .push_bind(owner)
                    .push(",")
                    .push_bind(key.as_slice())
                    .push(",")
                    .push_bind(e.codec)
                    .push(",")
                    .push_bind(e.original)
                    .push(",")
                    .push_bind(e.data.as_slice())
                    .push(")");
            }
            q.push(" RETURNING id,owner,sha256");
            for row in q.build().fetch_all(&mut *db).await? {
                self.ids.insert(
                    (row.try_get("owner")?, array(row.try_get("sha256")?)?),
                    row.try_get("id")?,
                );
            }
        }
        Ok(())
    }
    pub(super) fn id(&self, owner: &str, hash: Hash) -> i64 {
        self.ids[&(owner.to_owned(), hash)]
    }
}

pub(super) fn array<const N: usize>(bytes: &[u8]) -> Result<[u8; N]> {
    bytes
        .try_into()
        .map_err(|_| Error::Invalid("invalid binary identifier length"))
}

#[derive(Default)]
pub(super) struct Cache {
    values: HashMap<i64, (Hash, Vec<u8>)>,
    catalogs: HashMap<i64, ToolCatalog>,
    size: usize,
    decoder: zstd::bulk::Decompressor<'static>,
}
impl Cache {
    pub(super) async fn load_parallel(
        &mut self,
        db: &mut Connection,
        ids: impl IntoIterator<Item = i64>,
    ) -> Result<()> {
        let mut ids: Vec<_> = ids
            .into_iter()
            .filter(|id| !self.values.contains_key(id))
            .collect();
        ids.sort_unstable();
        ids.dedup();
        if ids.is_empty() {
            return Ok(());
        }
        self.values.reserve(ids.len());
        let encoded = load_encoded(db, &ids).await?;
        let bytes = encoded
            .iter()
            .fold(0_usize, |total, blob| total.saturating_add(blob.size));
        let tasks = decode_task_count(encoded.len(), bytes);
        if tasks <= 1 {
            for blob in encoded {
                let bytes = compression::decode_parts(
                    &mut self.decoder,
                    blob.compression,
                    &blob.data,
                    blob.size,
                    &blob.hash,
                )?;
                self.insert(blob.id, blob.hash, bytes);
            }
            return Ok(());
        }

        let mut encoded = encoded.into_iter();
        let mut groups = Vec::with_capacity(tasks);
        while groups.len() < tasks {
            let count = encoded.len().div_ceil(tasks - groups.len());
            groups.push(encoded.by_ref().take(count).collect::<Vec<_>>());
        }
        let mut handles = Vec::with_capacity(tasks);
        for group in groups {
            handles.push(tokio::task::spawn_blocking(
                move || -> Result<Vec<(i64, Hash, Vec<u8>)>> {
                    let mut decoder = zstd::bulk::Decompressor::new()?;
                    let mut results = Vec::with_capacity(group.len());
                    for blob in group {
                        let bytes = compression::decode_parts(
                            &mut decoder,
                            blob.compression,
                            &blob.data,
                            blob.size,
                            &blob.hash,
                        )?;
                        results.push((blob.id, blob.hash, bytes));
                    }
                    Ok(results)
                },
            ));
        }
        for handle in handles {
            let decoded = handle
                .await
                .map_err(|error| Error::Backend(Box::new(error)))??;
            for (id, hash, bytes) in decoded {
                self.insert(id, hash, bytes);
            }
        }
        Ok(())
    }

    fn insert(&mut self, id: i64, hash: Hash, bytes: Vec<u8>) {
        self.size = self.size.saturating_add(bytes.len());
        self.values.insert(id, (hash, bytes));
    }

    pub(super) async fn load(
        &mut self,
        db: &mut Connection,
        ids: impl IntoIterator<Item = i64>,
    ) -> Result<()> {
        let mut ids: Vec<_> = ids
            .into_iter()
            .filter(|i| !self.values.contains_key(i))
            .collect();
        ids.sort_unstable();
        ids.dedup();
        // One logical load can contain both the output and tools of one call.
        let mut remaining = 2 * MAX_INGEST_BYTES;
        for chunk in ids.chunks(128) {
            // Drive rowid lookups from the batch. With stale statistics on a growing
            // trace, an IN list can otherwise cause a full blobs scan per batch.
            let mut rows = sqlx::query(
                "SELECT b.id,b.sha256,b.compression,b.original_size,b.data
                 FROM json_each(?) ids CROSS JOIN blobs b ON b.id=ids.value",
            )
            .bind(serde_json::to_string(chunk)?)
            .fetch(&mut *db);
            while let Some(r) = rows.try_next().await? {
                remaining = remaining
                    .checked_sub(decoded_size(r.try_get("original_size")?)?)
                    .ok_or(Error::Limit("decoded payload batch"))?;
                let bytes = compression::decode(&r, &mut self.decoder)?;
                self.size += bytes.len();
                self.values
                    .insert(r.try_get("id")?, (array(r.try_get("sha256")?)?, bytes));
            }
        }
        Ok(())
    }
    pub(super) fn discard(&mut self, id: i64) {
        if let Some((_, bytes)) = self.values.remove(&id) {
            self.size -= bytes.len();
        }
    }
    pub(super) fn trim(&mut self) {
        if self.size >= MAX_INGEST_BYTES {
            self.values.clear();
            self.catalogs.clear();
            self.size = 0;
        }
    }
    pub(super) fn chunk(&self, id: i64) -> Result<&(Hash, Vec<u8>)> {
        self.values.get(&id).ok_or(Error::Invalid("missing blob"))
    }
    pub(super) fn get(&self, id: i64) -> Result<&[u8]> {
        Ok(&self.chunk(id)?.1)
    }
    pub(super) fn json<T: serde::de::DeserializeOwned>(&self, id: i64) -> Result<T> {
        Ok(serde_json::from_slice(self.get(id)?)?)
    }

    pub(super) fn tools(&mut self, id: i64) -> Result<ToolCatalog> {
        if let Some(tools) = self.catalogs.get(&id) {
            return Ok(tools.clone());
        }
        let tools: ToolCatalog = self.json(id)?;
        self.catalogs.insert(id, tools.clone());
        Ok(tools)
    }
}

struct EncodedBlob {
    id: i64,
    hash: Hash,
    compression: &'static str,
    size: usize,
    data: Vec<u8>,
}

async fn load_encoded(db: &mut Connection, ids: &[i64]) -> Result<Vec<EncodedBlob>> {
    let mut blobs = Vec::with_capacity(ids.len());
    let mut remaining = 2 * MAX_INGEST_BYTES;
    let mut rows = sqlx::query(
        "SELECT b.id,b.sha256,b.compression,b.original_size,b.data
         FROM json_each(?) ids CROSS JOIN blobs b ON b.id=ids.value",
    )
    .bind(serde_json::to_string(ids)?)
    .fetch(&mut *db);
    while let Some(row) = rows.try_next().await? {
        let size = decoded_size(row.try_get("original_size")?)?;
        if size > MAX_INGEST_BYTES {
            return Err(Error::Limit("blob size"));
        }
        remaining = remaining
            .checked_sub(size)
            .ok_or(Error::Limit("decoded payload batch"))?;
        let compression = match row.try_get::<&str, _>("compression")? {
            "none" => "none",
            "zstd" => "zstd",
            _ => return Err(Error::Invalid("invalid blob encoding or size")),
        };
        blobs.push(EncodedBlob {
            id: row.try_get("id")?,
            hash: array(row.try_get("sha256")?)?,
            compression,
            size,
            data: row.try_get("data")?,
        });
    }
    Ok(blobs)
}

fn decode_task_count(blobs: usize, bytes: usize) -> usize {
    const TARGET_BYTES_PER_TASK: usize = 1024 * 1024;
    const MAX_TASKS: usize = 16;
    if blobs < 2 {
        return 1;
    }
    let wanted = bytes.div_ceil(TARGET_BYTES_PER_TASK).clamp(1, MAX_TASKS);
    std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(MAX_TASKS)
        .min(blobs)
        .min(wanted)
}

impl Sqlite {
    /// Pin bytes within an owner. Descriptions belong to the returned reference.
    /// # Errors
    /// Invalid owner, size, media type or database failure.
    pub async fn put_blob(
        &self,
        owner: &str,
        bytes: &[u8],
        media_type: &str,
        filename: Option<&str>,
    ) -> Result<BlobReference> {
        key_part(owner)?;
        key_part(media_type)?;
        if bytes.len() > MAX_INGEST_BYTES {
            return Err(Error::Limit("blob size"));
        }
        let mut pending = Pending::default();
        let hash = pending.add(owner, bytes.to_vec())?;
        pending
            .commit(self, async |db, batch| {
                sqlx::query!(
                    "UPDATE blobs SET uploaded=1,pinned=1 WHERE id=?",
                    batch.id(owner, hash)
                )
                .execute(db)
                .await?;
                Ok(())
            })
            .await?;
        Ok(BlobReference::builder()
            .digest(BlobReference::sha256_urn(&hash))
            .media_type(media_type)
            .size_bytes(bytes.len() as u64)
            .maybe_filename(filename.map(str::to_owned))
            .build())
    }
    /// Read an upload retained by a pin or by a stored media block.
    /// # Errors
    /// Invalid identifier, corrupt content or storage failure.
    pub async fn get_blob(&self, owner: &str, digest: &str) -> Result<Option<Vec<u8>>> {
        key_part(owner)?;
        let hash = parse_sha256_digest(digest)?;
        let mut db = self.reader().await?;
        let row = sqlx::query("SELECT * FROM available_uploads WHERE owner=? AND sha256=?")
            .bind(owner)
            .bind(hash.as_slice())
            .fetch_optional(&mut *db)
            .await?;
        drop(db);
        row.map(|r| compression::decode(&r, &mut zstd::bulk::Decompressor::default()))
            .transpose()
    }
    /// Check upload availability without reading content.
    /// # Errors
    /// Invalid identifier or database failure.
    pub async fn has_blob(&self, owner: &str, digest: &str) -> Result<bool> {
        key_part(owner)?;
        let hash = parse_sha256_digest(digest)?;
        let mut db = self.reader().await?;
        Ok(sqlx::query!(
            "SELECT id FROM available_uploads WHERE owner=? AND sha256=?",
            owner,
            hash.as_slice()
        )
        .fetch_optional(&mut *db)
        .await?
        .is_some())
    }
    /// Release a pin. The next sweep removes unreferenced bytes.
    /// # Errors
    /// Invalid identifier or database failure.
    pub async fn release_blob(&self, owner: &str, digest: &str) -> Result<bool> {
        key_part(owner)?;
        let hash = parse_sha256_digest(digest)?;
        let mut db = self.writer().await?;
        Ok(sqlx::query!(
            "UPDATE blobs SET pinned=0 WHERE owner=? AND sha256=? AND pinned=1",
            owner,
            hash.as_slice()
        )
        .execute(&mut *db)
        .await?
        .rows_affected()
            != 0)
    }
}
fn parse_sha256_digest(digest: &str) -> Result<Hash> {
    BlobReference::parse_sha256(digest).ok_or(Error::Invalid("expected a SHA-256 digest"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn collected_preflight_hit_is_reencoded_before_writing_references() -> Result<()> {
        let db = Sqlite::memory().await?;
        let bytes = vec![7; 4096];
        let reference = db
            .put_blob("owner", &bytes, "application/octet-stream", None)
            .await?;
        let digest = reference.digest.unwrap();
        let mut pending = Pending::default();
        let key = pending.add("owner", bytes.clone())?;
        let batch = pending.prepare(&db).await?;
        assert!(batch.encoded.is_empty());
        assert!(db.release_blob("owner", &digest).await?);
        db.checkpoint().await?;
        assert_eq!(db.storage_stats().await?.blob_count, 0);

        let mut writes = 0;
        batch
            .commit(&db, async |connection, batch| {
                writes += 1;
                sqlx::query!(
                    "UPDATE blobs SET uploaded=1,pinned=1 WHERE id=?",
                    batch.id("owner", key)
                )
                .execute(connection)
                .await?;
                Ok(())
            })
            .await?;
        assert_eq!(writes, 1);
        assert_eq!(db.get_blob("owner", &digest).await?, Some(bytes));
        Ok(())
    }
}
