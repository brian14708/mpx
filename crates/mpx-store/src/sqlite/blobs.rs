use super::compression::{self, Encoded};
use super::*;
use mpx_protocol::BlobReference;
use std::collections::{BTreeSet, HashMap};

pub(super) type Hash = [u8; 32];
pub(super) type Ids = HashMap<(String, Hash), i64>;
#[derive(Default)]
pub(super) struct Pending {
    values: BTreeMap<String, BTreeMap<Hash, Vec<u8>>>,
}
impl Pending {
    pub(super) fn add(&mut self, owner: &str, bytes: Vec<u8>) -> Result<Hash> {
        if bytes.len() > MAX_INGEST_BYTES {
            return Err(Error::Limit("blob size"));
        }
        let hash = Sha256::digest(&bytes).into();
        self.values
            .entry(owner.to_owned())
            .or_default()
            .entry(hash)
            .or_insert(bytes);
        Ok(hash)
    }
    pub(super) async fn prepare(self, store: &Sqlite) -> Result<Batch> {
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
        if batch.pending.values.is_empty() {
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
    fn compress_missing(&mut self) -> Result<()> {
        let mut c = zstd::bulk::Compressor::new(3)?;
        c.include_checksum(true)?;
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
    // Preflight is advisory. Resolve IDs again after obtaining the SQLite write lock.
    pub(super) async fn start<'a>(
        &mut self,
        db: &'a mut Connection,
    ) -> Result<sqlx::Transaction<'a, Database>> {
        let mut tx = db.begin_with("BEGIN IMMEDIATE").await?;
        self.recheck(&mut tx).await?;
        if self.pending.values.iter().any(|(owner, values)| {
            values.keys().any(|key| {
                let k = (owner.clone(), *key);
                !self.ids.contains_key(&k) && !self.encoded.contains_key(&k)
            })
        }) {
            // A concurrent collector removed a preflight hit. Release the file
            // lock and prepare all remaining values before retrying exactly once.
            tx.rollback().await?;
            let mut retry = Self {
                pending: std::mem::take(&mut self.pending),
                encoded: std::mem::take(&mut self.encoded),
                ids: Ids::new(),
            };
            *self = blocking(move || {
                retry.compress_missing()?;
                Ok(retry)
            })
            .await?;
            tx = db.begin_with("BEGIN IMMEDIATE").await?;
            self.recheck(&mut tx).await?;
        }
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
            for row in q.build().fetch_all(&mut *tx).await? {
                self.ids.insert(
                    (row.try_get("owner")?, array(row.try_get("sha256")?)?),
                    row.try_get("id")?,
                );
            }
        }
        Ok(tx)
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
    values: HashMap<i64, Vec<u8>>,
    size: usize,
    decoder: zstd::bulk::Decompressor<'static>,
}
impl Cache {
    pub(super) async fn load(
        &mut self,
        db: &mut Connection,
        ids: impl IntoIterator<Item = i64>,
    ) -> Result<()> {
        let ids: BTreeSet<_> = ids
            .into_iter()
            .filter(|i| !self.values.contains_key(i))
            .collect();
        // One logical load can contain both the output and tools of one call.
        let mut remaining = 2 * MAX_INGEST_BYTES;
        for chunk in ids.into_iter().collect::<Vec<_>>().chunks(128) {
            let mut q = QueryBuilder::new("SELECT * FROM blobs WHERE id IN (");
            for (i, id) in chunk.iter().enumerate() {
                if i != 0 {
                    q.push(",");
                }
                q.push_bind(*id);
            }
            q.push(")");
            let mut rows = q.build().fetch(&mut *db);
            while let Some(r) = rows.try_next().await? {
                remaining = remaining
                    .checked_sub(decoded_size(r.try_get("original_size")?)?)
                    .ok_or(Error::Limit("decoded payload batch"))?;
                let bytes = compression::decode(&r, &mut self.decoder)?;
                self.size += bytes.len();
                self.values.insert(r.try_get("id")?, bytes);
            }
        }
        Ok(())
    }
    pub(super) fn trim(&mut self) {
        if self.size >= MAX_INGEST_BYTES {
            self.values.clear();
            self.size = 0;
        }
    }
    pub(super) fn get(&self, id: i64) -> Result<&[u8]> {
        self.values
            .get(&id)
            .map(Vec::as_slice)
            .ok_or(Error::Invalid("missing blob"))
    }
    pub(super) fn json<T: serde::de::DeserializeOwned>(&self, id: i64) -> Result<T> {
        Ok(serde_json::from_slice(self.get(id)?)?)
    }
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
        let mut batch = pending.prepare(self).await?;
        let mut db = self.writer().await?;
        let mut tx = batch.start(&mut db).await?;
        sqlx::query!(
            "UPDATE blobs SET pinned=1 WHERE id=?",
            batch.id(owner, hash)
        )
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        drop(db);
        Ok(BlobReference::builder()
            .digest(BlobReference::sha256_urn(&hash))
            .media_type(media_type)
            .size_bytes(bytes.len() as u64)
            .maybe_filename(filename.map(str::to_owned))
            .build())
    }
    /// Read a pinned upload.
    /// # Errors
    /// Invalid identifier, corrupt content or storage failure.
    pub async fn get_blob(&self, owner: &str, digest: &str) -> Result<Option<Vec<u8>>> {
        key_part(owner)?;
        let hash = parse_sha256_digest(digest)?;
        let mut db = self.reader().await?;
        let row = sqlx::query("SELECT * FROM blobs WHERE owner=? AND sha256=? AND pinned=1")
            .bind(owner)
            .bind(hash.as_slice())
            .fetch_optional(&mut *db)
            .await?;
        drop(db);
        row.map(|r| compression::decode(&r, &mut zstd::bulk::Decompressor::default()))
            .transpose()
    }
    /// Check a pin without reading content.
    /// # Errors
    /// Invalid identifier or database failure.
    pub async fn has_blob(&self, owner: &str, digest: &str) -> Result<bool> {
        key_part(owner)?;
        let hash = parse_sha256_digest(digest)?;
        let mut db = self.reader().await?;
        Ok(sqlx::query!(
            "SELECT id FROM blobs WHERE owner=? AND sha256=? AND pinned=1",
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
