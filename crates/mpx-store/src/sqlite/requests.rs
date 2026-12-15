use super::*;
use blobs::Cache;

struct Body {
    ids: Vec<i64>,
    complete: bool,
    digest: Option<blobs::Hash>,
}
impl Body {
    fn read(row: &SqliteRow, part: BodyPart) -> Result<Option<Self>> {
        match part {
            BodyPart::Request => {
                let Some(complete) = row.try_get("request_complete")? else {
                    return Ok(None);
                };
                Ok(Some(Self {
                    ids: serde_json::from_str(row.try_get("chunks")?)?,
                    complete,
                    digest: Some(blobs::array(row.try_get("chunks_sha256")?)?),
                }))
            }
            BodyPart::Response => {
                let Some(complete) = row.try_get("response_complete")? else {
                    return Ok(None);
                };
                Ok(Some(Self {
                    ids: vec![row.try_get("response_blob_id")?],
                    complete,
                    digest: None,
                }))
            }
        }
    }

    fn decode(&self, cache: &Cache, budget: &mut usize) -> Result<RawBody> {
        // Bound the expanded body even when many positions reuse one blob.
        let start = *budget;
        let mut digest = Sha256::new();
        for &id in &self.ids {
            let (hash, bytes) = cache.chunk(id)?;
            digest.update(hash);
            *budget = budget
                .checked_sub(bytes.len())
                .ok_or(Error::Limit("stored raw body bytes"))?;
        }
        if self.ids.is_empty()
            || self
                .digest
                .is_some_and(|d| digest.finalize().as_slice() != d)
        {
            return Err(Error::Invalid("request body integrity mismatch"));
        }
        let mut bytes = Vec::with_capacity(start - *budget);
        for &id in &self.ids {
            bytes.extend_from_slice(cache.get(id)?);
        }
        Ok(RawBody {
            bytes,
            complete: self.complete,
        })
    }

    async fn load(&self, db: &mut Connection) -> Result<RawBody> {
        let mut cache = Cache::default();
        cache.load(db, self.ids.iter().copied()).await?;
        let mut budget = MAX_INGEST_BYTES;
        self.decode(&cache, &mut budget)
    }
}

struct Capture {
    captured: bool,
    request: Option<Body>,
    response: Option<Body>,
}
impl Capture {
    fn read(row: &SqliteRow) -> Result<Self> {
        Ok(Self {
            captured: row.try_get("captured")?,
            request: Body::read(row, BodyPart::Request)?,
            response: Body::read(row, BodyPart::Response)?,
        })
    }
    fn ids(&self) -> impl Iterator<Item = i64> + '_ {
        self.request
            .iter()
            .chain(&self.response)
            .flat_map(|b| b.ids.iter().copied())
    }
    fn raw(&self, cache: &Cache, budget: &mut usize) -> Result<Option<RawExchange>> {
        if !self.captured {
            return Ok(None);
        }
        let mut body = |b: &Body| b.decode(cache, budget);
        Ok(Some(RawExchange {
            request: self.request.as_ref().map(&mut body).transpose()?,
            response: self.response.as_ref().map(body).transpose()?,
        }))
    }
}
async fn exchange_row(
    db: &mut Connection,
    owner: &str,
    id: &str,
    attempt: Option<u32>,
    part: Option<BodyPart>,
) -> Result<Option<SqliteRow>> {
    key_part(owner)?;
    key_part(id)?;
    let mut q = QueryBuilder::new(
        "SELECT captured,chunks_sha256,response_blob_id,request_complete,response_complete",
    );
    if !matches!(part, Some(BodyPart::Response)) {
        q.push(",chunks");
    }
    if part.is_none() {
        q.push(",json(metadata) AS document");
    }
    if let Some(n) = attempt {
        q.push(" FROM attempt_captures WHERE request_id=(SELECT id FROM requests WHERE owner=")
            .push_bind(owner)
            .push(" AND external_id=")
            .push_bind(id)
            .push(") AND ordinal=")
            .push_bind(n);
    } else {
        q.push(" FROM gateway_captures WHERE owner=")
            .push_bind(owner)
            .push(" AND external_id=")
            .push_bind(id);
    }
    Ok(q.build().fetch_optional(db).await?)
}

pub(super) async fn read_attempt_request(
    db: &mut Connection,
    key: i64,
    ordinal: i64,
) -> Result<(RequestCompletion, RawBody)> {
    let row = sqlx::query(
        "SELECT metadata -> '$.event' AS event,chunks_sha256,request_complete,chunks
         FROM attempt_captures WHERE request_id=? AND ordinal=? AND request_complete=1",
    )
    .bind(key)
    .bind(ordinal)
    .fetch_one(&mut *db)
    .await?;
    let body =
        Body::read(&row, BodyPart::Request)?.ok_or(Error::Invalid("missing attempt body"))?;
    Ok((
        serde_json::from_str(row.try_get("event")?)?,
        body.load(db).await?,
    ))
}

impl Sqlite {
    /// Read one request and its ordered attempts without loading captured HTTP bodies.
    ///
    /// # Errors
    /// Returns an error if either identifier is invalid or the query fails.
    pub async fn request_metadata(
        &self,
        owner: &str,
        id: &str,
    ) -> Result<Option<(RequestLog, Vec<AttemptLog>)>> {
        self.request_logs(owner, id, false).await
    }

    /// Read one gateway request without loading its attempts or captured HTTP bodies.
    ///
    /// # Errors
    /// Returns an error if either identifier is invalid or the query fails.
    pub async fn gateway_request(&self, owner: &str, id: &str) -> Result<Option<RequestLog>> {
        key_part(owner)?;
        key_part(id)?;
        let mut db = self.reader().await?;
        let value = sqlx::query_scalar!(
            r#"SELECT json(metadata) AS "document!: String" FROM requests WHERE owner=? AND external_id=?"#,
            owner,
            id,
        )
        .fetch_optional(&mut *db)
        .await?;
        Ok(value.as_deref().map(serde_json::from_str).transpose()?)
    }
    /// List captured directions without reading bodies.
    /// # Errors
    /// Invalid identity or storage failure.
    pub async fn request_bodies(
        &self,
        owner: &str,
        id: &str,
    ) -> Result<BTreeMap<Option<u32>, BodyAvailability>> {
        key_part(owner)?;
        key_part(id)?;
        let mut db = self.reader().await?;
        let rows = sqlx::query(
            "WITH r AS (SELECT * FROM requests WHERE owner=? AND external_id=?)
             SELECT NULL AS ordinal,request_complete IS NOT NULL,response_blob_id IS NOT NULL FROM r WHERE captured=1
             UNION ALL SELECT ordinal,request_complete IS NOT NULL,response_blob_id IS NOT NULL
             FROM attempts WHERE request_id=(SELECT id FROM r) AND captured=1",
        )
        .bind(owner)
        .bind(id)
        .fetch_all(&mut *db)
        .await?;
        drop(db);
        rows.iter()
            .map(|r| {
                Ok((
                    r.try_get(0)?,
                    BodyAvailability {
                        request: r.try_get(1)?,
                        response: r.try_get(2)?,
                    },
                ))
            })
            .collect()
    }
    /// Load one gateway or upstream exchange.
    /// # Errors
    /// Invalid identity, corrupt data or storage failure.
    pub async fn request_exchange(
        &self,
        owner: &str,
        id: &str,
        attempt: Option<u32>,
    ) -> Result<Option<HttpExchange>> {
        let mut db = self.reader().await?;
        let mut tx = db.begin().await?;
        let Some(row) = exchange_row(&mut tx, owner, id, attempt, None).await? else {
            return Ok(None);
        };
        let c = Capture::read(&row)?;
        let mut cache = Cache::default();
        cache.load(&mut tx, c.ids()).await?;
        tx.commit().await?;
        drop(db);
        let value = row.try_get("document")?;
        let (event, raw_omission) = if attempt.is_some() {
            let a: AttemptLog = serde_json::from_str(value)?;
            (a.event, a.raw_omission)
        } else {
            let r: RequestLog = serde_json::from_str(value)?;
            (r.event, r.raw_omission)
        };
        let mut budget = MAX_INGEST_BYTES;
        Ok(Some(HttpExchange {
            event,
            raw_omission,
            raw: c.raw(&cache, &mut budget)?,
        }))
    }
    /// Read one body without loading the opposite direction.
    /// # Errors
    /// Invalid identity, corrupt content or storage failure.
    pub async fn exchange_body(
        &self,
        owner: &str,
        id: &str,
        attempt: Option<u32>,
        part: BodyPart,
    ) -> Result<Option<RawBody>> {
        let mut db = self.reader().await?;
        let mut tx = db.begin().await?;
        let Some(row) = exchange_row(&mut tx, owner, id, attempt, Some(part)).await? else {
            return Ok(None);
        };
        let Some(body) = Body::read(&row, part)? else {
            return Ok(None);
        };
        let body = body.load(&mut tx).await?;
        tx.commit().await?;
        drop(db);
        Ok(Some(body))
    }
    pub(super) async fn request_logs(
        &self,
        owner: &str,
        id: &str,
        raw: bool,
    ) -> Result<Option<(RequestLog, Vec<AttemptLog>)>> {
        key_part(owner)?;
        key_part(id)?;
        let mut db = self.reader().await?;
        let mut tx = db.begin().await?;
        let Some(key) = sqlx::query_scalar!(
            "SELECT id FROM requests WHERE owner=? AND external_id=?",
            owner,
            id
        )
        .fetch_optional(&mut *tx)
        .await?
        else {
            return Ok(None);
        };
        let b = load_logs(&mut tx, &[key], raw)
            .await?
            .pop()
            .ok_or(Error::Invalid("missing request"))?;
        tx.commit().await?;
        drop(db);
        Ok(Some((b.request, b.attempts)))
    }
    /// Gateway observation times for explicitly linked calls.
    /// # Errors
    /// Invalid key or storage failure.
    pub async fn conversation_call_timestamps(
        &self,
        key: &ConversationKey,
    ) -> Result<Vec<(String, u64)>> {
        key.validate()?;
        let mut db = self.reader().await?;
        let rows = sqlx::query(
            "SELECT c.external_id,r.observed_at_ns FROM calls c JOIN requests r ON r.id=c.request_id
             JOIN conversations s ON s.id=c.conversation_id WHERE s.owner=? AND s.external_id=?",
        )
        .bind(&key.owner)
        .bind(&key.conversation)
        .fetch_all(&mut *db)
        .await?;
        drop(db);
        rows.iter()
            .map(|r| Ok((r.try_get(0)?, time(r.try_get(1)?))))
            .collect()
    }
    /// Find a session with a linked non-auxiliary call.
    /// # Errors
    /// Invalid key or storage failure.
    pub async fn session_conversation(
        &self,
        owner: &str,
        session_id: &str,
    ) -> Result<Option<ConversationKey>> {
        key_part(owner)?;
        key_part(session_id)?;
        let mut db = self.reader().await?;
        let found = sqlx::query!(
            "SELECT c.id FROM calls c JOIN conversations s ON s.id=c.conversation_id
             WHERE s.owner=? AND s.external_id=? AND c.kind != 'auxiliary' AND c.request_id IS NOT NULL LIMIT 1",
            owner,
            session_id,
        )
        .fetch_optional(&mut *db)
        .await?;
        Ok(found.map(|_| ConversationKey {
            owner: owner.into(),
            conversation: session_id.into(),
        }))
    }
    /// Visit upstream attempts with complete request bodies in dispatch order.
    ///
    /// The async callback can borrow local state and call [`CapturedAttemptRequest::read`]
    /// to load selected bodies. All visits share one read snapshot.
    /// # Errors
    /// Returns an error if an identifier is invalid or the captures cannot be read.
    pub async fn visit_session_attempt_requests(
        &self,
        owner: &str,
        session_id: &str,
        mut visit: impl AsyncFnMut(CapturedAttemptRequest<'_>) -> Result<()> + Send,
    ) -> Result<()> {
        key_part(owner)?;
        key_part(session_id)?;
        let mut db = self.reader().await?;
        let mut tx = db.begin().await?;
        let mut cursor = (-1_i64, String::new(), -1_i64);
        loop {
            let rows = sqlx::query(
                "SELECT started_at_ns,request_external_id,ordinal,request_id FROM attempts
                 WHERE conversation_id=(SELECT id FROM conversations WHERE owner=? AND external_id=?) AND request_complete=1
                 AND (started_at_ns,request_external_id,ordinal)>(?,?,?)
                 ORDER BY started_at_ns,request_external_id,ordinal LIMIT ?",
            )
            .bind(owner)
            .bind(session_id)
            .bind(cursor.0)
            .bind(&cursor.1)
            .bind(cursor.2)
            .bind(READ_BATCH_SIZE)
            .fetch_all(&mut *tx)
            .await?;
            for r in &rows {
                cursor = (r.try_get(0)?, r.try_get(1)?, r.try_get(2)?);
                visit(CapturedAttemptRequest {
                    request_id: &cursor.1,
                    ordinal: r.try_get(2)?,
                    request_key: r.try_get(3)?,
                    db: &mut tx,
                })
                .await?;
            }
            if rows.len() < usize::from(READ_BATCH_SIZE) {
                break;
            }
        }
        tx.commit().await?;
        drop(db);
        Ok(())
    }
}

async fn load_logs(db: &mut Connection, keys: &[i64], raw: bool) -> Result<Vec<Bundle>> {
    let keys_json = serde_json::to_string(keys)?;
    let rows = sqlx::query(
        "SELECT r.id,json(r.metadata) AS document,r.captured,r.chunks_sha256,r.response_blob_id,
         r.request_complete,r.response_complete,CASE WHEN ? THEN r.chunks END AS chunks
         FROM json_each(?) j JOIN gateway_captures r ON r.id=j.value ORDER BY j.key",
    )
    .bind(raw)
    .bind(&keys_json)
    .fetch_all(&mut *db)
    .await?;
    let mut attempts = BTreeMap::<i64, Vec<SqliteRow>>::new();
    for row in sqlx::query(
        "SELECT request_id,json(metadata) AS document,captured,chunks_sha256,response_blob_id,
         request_complete,response_complete,CASE WHEN ? THEN chunks END AS chunks
         FROM attempt_captures WHERE request_id IN (SELECT value FROM json_each(?)) ORDER BY request_id,ordinal",
    )
    .bind(raw)
    .bind(keys_json)
    .fetch_all(&mut *db)
    .await?
    {
        attempts.entry(row.try_get("request_id")?).or_default().push(row);
    }
    let mut cache = Cache::default();
    let mut results = Vec::new();
    for row in rows {
        let id: i64 = row.try_get("id")?;
        let children = attempts.remove(&id).unwrap_or_default();
        let mut budget = MAX_INGEST_BYTES;
        let mut request: RequestLog = serde_json::from_str(row.try_get("document")?)?;
        let mut logs = children
            .iter()
            .map(|r| Ok(serde_json::from_str::<AttemptLog>(r.try_get("document")?)?))
            .collect::<Result<Vec<_>>>()?;
        if raw {
            let captures = std::iter::once(&row)
                .chain(&children)
                .map(Capture::read)
                .collect::<Result<Vec<_>>>()?;
            cache
                .load(db, captures.iter().flat_map(Capture::ids))
                .await?;
            request.raw = captures[0].raw(&cache, &mut budget)?;
            for (log, capture) in logs.iter_mut().zip(&captures[1..]) {
                log.raw = capture.raw(&cache, &mut budget)?;
            }
        }
        results.push(Bundle {
            request,
            attempts: logs,
            call: None,
        });
        cache.trim();
    }
    Ok(results)
}

pub(super) async fn read_bundles(
    db: &mut Connection,
    mut query: QueryBuilder<Database>,
) -> Result<Vec<Bundle>> {
    let keys = query
        .build_query_scalar::<i64>()
        .fetch_all(&mut *db)
        .await?;
    load_bundles(db, &keys).await
}
pub(super) async fn load_bundles(db: &mut Connection, keys: &[i64]) -> Result<Vec<Bundle>> {
    let mut out = Vec::new();
    for page in keys.chunks(64) {
        let mut bundles = load_logs(db, page, true).await?;
        let ids = serde_json::to_string(page)?;
        let linked: BTreeMap<i64,i64> = sqlx::query_as(
            "SELECT request_id,conversation_id FROM calls WHERE request_id IN (SELECT value FROM json_each(?))",
        )
        .bind(ids)
        .fetch_all(&mut *db)
        .await?
        .into_iter()
        .collect();
        let mut groups = BTreeMap::<i64, Vec<usize>>::new();
        for (index, id) in page.iter().enumerate() {
            if let Some(&scope) = linked.get(id) {
                groups.entry(scope).or_default().push(index);
            }
        }
        let mut cache = Cache::default();
        for (scope, indices) in groups {
            let key = bundles[indices[0]]
                .request
                .conversation
                .as_ref()
                .ok_or(Error::Invalid("missing conversation"))?;
            let ids = indices
                .iter()
                .map(|&i| bundles[i].request.request_id.as_str())
                .collect::<Vec<_>>();
            let snapshot = graph::selected_calls(db, key, scope, &ids, &mut cache).await?;
            for index in indices {
                let bundle = &mut bundles[index];
                bundle.call = Some(
                    snapshot
                        .call(&bundle.request.request_id)
                        .ok_or(Error::Invalid("missing linked call"))?,
                );
            }
        }
        out.extend(bundles);
    }
    Ok(out)
}
