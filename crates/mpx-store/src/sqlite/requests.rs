use super::*;
use blobs::Cache;
use warc::Direction as WarcDirection;

struct WarcBody {
    ids: Vec<i64>,
    complete: bool,
    digest: blobs::Hash,
}

impl WarcBody {
    fn read(row: &SqliteRow, direction: WarcDirection) -> Result<Option<Self>> {
        let Some(complete) = row.try_get(format!("{}_complete", direction.as_str()).as_str())?
        else {
            return Ok(None);
        };
        Ok(Some(Self {
            ids: serde_json::from_str(
                row.try_get(format!("{}_ids", direction.as_str()).as_str())?,
            )?,
            complete,
            digest: blobs::array(row.try_get(format!("{}_sha256", direction.as_str()).as_str())?)?,
        }))
    }

    fn decode(
        &self,
        cache: &Cache,
        budget: &mut usize,
        direction: WarcDirection,
    ) -> Result<RawBody> {
        let start = *budget;
        let mut digest = Sha256::new();
        for &id in &self.ids {
            let (hash, bytes) = cache.chunk(id)?;
            digest.update(hash);
            *budget = budget
                .checked_sub(bytes.len())
                .ok_or(Error::Limit("stored WARC bytes"))?;
        }
        if self.ids.is_empty() || digest.finalize().as_slice() != self.digest {
            return Err(Error::Invalid("WARC chunk integrity mismatch"));
        }
        let mut bytes = Vec::with_capacity(start - *budget);
        for &id in &self.ids {
            bytes.extend_from_slice(cache.get(id)?);
        }
        let decoded = warc::decode_record(&bytes, direction)?;
        if decoded.complete != self.complete {
            return Err(Error::Invalid("WARC completion marker mismatch"));
        }
        Ok(decoded)
    }

    async fn load(&self, db: &mut Connection, direction: WarcDirection) -> Result<RawBody> {
        let mut cache = Cache::default();
        cache.load(db, self.ids.iter().copied()).await?;
        let mut budget = MAX_INGEST_BYTES;
        self.decode(&cache, &mut budget, direction)
    }
}

struct Capture {
    captured: bool,
    request: Option<WarcBody>,
    response: Option<WarcBody>,
}

impl Capture {
    fn read(row: &SqliteRow) -> Result<Self> {
        Ok(Self {
            captured: row.try_get("captured")?,
            request: WarcBody::read(row, WarcDirection::Request)?,
            response: WarcBody::read(row, WarcDirection::Response)?,
        })
    }

    fn ids(&self) -> impl Iterator<Item = i64> + '_ {
        self.request
            .iter()
            .chain(&self.response)
            .flat_map(|body| body.ids.iter().copied())
    }

    fn raw(&self, cache: &Cache, budget: &mut usize) -> Result<Option<RawExchange>> {
        if !self.captured {
            return Ok(None);
        }
        Ok(Some(RawExchange {
            request: self
                .request
                .as_ref()
                .map(|body| body.decode(cache, budget, WarcDirection::Request))
                .transpose()?,
            response: self
                .response
                .as_ref()
                .map(|body| body.decode(cache, budget, WarcDirection::Response))
                .transpose()?,
        }))
    }
}

const WARC_SELECT: &str = "
    wr.complete AS request_complete,
    wr.chunks_sha256 AS request_sha256,
    (SELECT json_group_array(c.blob_id ORDER BY c.position)
     FROM http_warc_chunks c
     WHERE c.request_id=wr.request_id AND c.attempt=wr.attempt
       AND c.direction='request') AS request_ids,
    ws.complete AS response_complete,
    ws.chunks_sha256 AS response_sha256,
    (SELECT json_group_array(c.blob_id ORDER BY c.position)
     FROM http_warc_chunks c
     WHERE c.request_id=ws.request_id AND c.attempt=ws.attempt
       AND c.direction='response') AS response_ids";

async fn exchange_row(
    db: &mut Connection,
    owner: &str,
    id: &str,
    attempt: Option<u32>,
    part: Option<BodyPart>,
) -> Result<Option<SqliteRow>> {
    key_part(owner)?;
    key_part(id)?;
    let capture = match attempt {
        Some(_) => "a.captured",
        None => "r.captured",
    };
    let mut query = QueryBuilder::new(format!("SELECT {capture} AS captured,{WARC_SELECT}"));
    if part.is_none() {
        let document = match attempt {
            Some(_) => ",json(a.metadata) AS document",
            None => ",json(r.metadata) AS document",
        };
        query.push(document);
    }
    query.push(" FROM requests r LEFT JOIN ");
    match attempt {
        Some(ordinal) => {
            query
                .push("attempts a ON a.request_id=r.id AND a.ordinal=")
                .push_bind(ordinal);
        }
        None => {
            query.push("attempts a ON 0");
        }
    }
    let capture_attempt = attempt.map_or(-1_i64, i64::from);
    query
        .push(" LEFT JOIN http_warcs wr ON wr.request_id=r.id AND wr.attempt=")
        .push_bind(capture_attempt)
        .push(" AND wr.direction='request'")
        .push(" LEFT JOIN http_warcs ws ON ws.request_id=r.id AND ws.attempt=")
        .push_bind(capture_attempt)
        .push(" AND ws.direction='response'")
        .push(" WHERE r.owner=")
        .push_bind(owner)
        .push(" AND r.external_id=")
        .push_bind(id);
    if attempt.is_some() {
        query.push(" AND a.id IS NOT NULL");
    }
    if part.is_some() {
        query.push(" AND ").push(capture).push("=1");
    }
    Ok(query.build().fetch_optional(db).await?)
}

pub(super) async fn read_attempt_request(
    db: &mut Connection,
    key: i64,
    ordinal: i64,
) -> Result<(RequestCompletion, RawBody)> {
    let row = sqlx::query(
        "SELECT a.metadata -> '$.event' AS event,
                w.complete AS request_complete,w.chunks_sha256 AS request_sha256,
                (SELECT json_group_array(c.blob_id ORDER BY c.position)
                 FROM http_warc_chunks c
                 WHERE c.request_id=a.request_id AND c.attempt=a.ordinal
                   AND c.direction='request') AS request_ids
         FROM attempts a JOIN http_warcs w
           ON w.request_id=a.request_id AND w.attempt=a.ordinal
          AND w.direction='request'
         WHERE a.request_id=? AND a.ordinal=? AND w.complete=1",
    )
    .bind(key)
    .bind(ordinal)
    .fetch_one(&mut *db)
    .await?;
    let body = WarcBody::read(&row, WarcDirection::Request)?
        .ok_or(Error::Invalid("missing attempt request WARC"))?;
    Ok((
        serde_json::from_str(row.try_get("event")?)?,
        body.load(db, WarcDirection::Request).await?,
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
            "WITH r AS (SELECT id,captured FROM requests WHERE owner=? AND external_id=?)
             SELECT -1 AS attempt,
                    EXISTS(SELECT 1 FROM http_warcs w WHERE w.request_id=r.id
                           AND w.attempt=-1 AND w.direction='request') AS request,
                    EXISTS(SELECT 1 FROM http_warcs w WHERE w.request_id=r.id
                           AND w.attempt=-1 AND w.direction='response') AS response
             FROM r WHERE r.captured=1
             UNION ALL
             SELECT a.ordinal,
                    EXISTS(SELECT 1 FROM http_warcs w WHERE w.request_id=a.request_id
                           AND w.attempt=a.ordinal AND w.direction='request') AS request,
                    EXISTS(SELECT 1 FROM http_warcs w WHERE w.request_id=a.request_id
                           AND w.attempt=a.ordinal AND w.direction='response') AS response
             FROM r JOIN attempts a ON a.request_id=r.id AND a.captured=1",
        )
        .bind(owner)
        .bind(id)
        .fetch_all(&mut *db)
        .await?;
        drop(db);
        rows.iter()
            .map(|row| {
                let attempt = row.try_get::<i64, _>(0)?;
                let attempt = if attempt < 0 {
                    None
                } else {
                    Some(
                        u32::try_from(attempt)
                            .map_err(|_| Error::Invalid("invalid attempt ordinal"))?,
                    )
                };
                Ok((
                    attempt,
                    BodyAvailability {
                        request: row.try_get(1)?,
                        response: row.try_get(2)?,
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
        let capture = Capture::read(&row)?;
        let mut cache = Cache::default();
        cache.load(&mut tx, capture.ids()).await?;
        tx.commit().await?;
        drop(db);
        let document = row.try_get("document")?;
        let (event, raw_omission) = if attempt.is_some() {
            let attempt: AttemptLog = serde_json::from_str(document)?;
            (attempt.event, attempt.raw_omission)
        } else {
            let request: RequestLog = serde_json::from_str(document)?;
            (request.event, request.raw_omission)
        };
        let mut budget = MAX_INGEST_BYTES;
        Ok(Some(HttpExchange {
            event,
            raw_omission,
            raw: capture.raw(&cache, &mut budget)?,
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
        let direction = match part {
            BodyPart::Request => WarcDirection::Request,
            BodyPart::Response => WarcDirection::Response,
        };
        let Some(body) = WarcBody::read(&row, direction)? else {
            return Ok(None);
        };
        let body = body.load(&mut tx, direction).await?;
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
        let bundle = load_logs(&mut tx, &[key], raw)
            .await?
            .pop()
            .ok_or(Error::Invalid("missing request"))?;
        tx.commit().await?;
        drop(db);
        Ok(Some((bundle.request, bundle.attempts)))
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
            .map(|row| Ok((row.try_get(0)?, time(row.try_get(1)?))))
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
                "SELECT a.started_at_ns,a.request_external_id,a.ordinal,a.request_id
                 FROM attempts a JOIN http_warcs w
                   ON w.request_id=a.request_id AND w.attempt=a.ordinal
                  AND w.direction='request'
                 WHERE a.conversation_id=(SELECT id FROM conversations WHERE owner=? AND external_id=?)
                   AND a.captured=1 AND w.complete=1
                   AND (a.started_at_ns,a.request_external_id,a.ordinal)>(?,?,?)
                 ORDER BY a.started_at_ns,a.request_external_id,a.ordinal LIMIT ?",
            )
            .bind(owner)
            .bind(session_id)
            .bind(cursor.0)
            .bind(&cursor.1)
            .bind(cursor.2)
            .bind(READ_BATCH_SIZE)
            .fetch_all(&mut *tx)
            .await?;
            for row in &rows {
                cursor = (row.try_get(0)?, row.try_get(1)?, row.try_get(2)?);
                visit(CapturedAttemptRequest {
                    request_id: &cursor.1,
                    ordinal: row.try_get(2)?,
                    request_key: row.try_get(3)?,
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
    let mut request_query =
        QueryBuilder::new("SELECT r.id,json(r.metadata) AS document,r.captured");
    if raw {
        request_query.push(",").push(WARC_SELECT);
    }
    request_query.push(" FROM json_each(?) j JOIN requests r ON r.id=j.value");
    if raw {
        request_query.push(
            " LEFT JOIN http_warcs wr ON wr.request_id=r.id AND wr.attempt=-1
               AND wr.direction='request'
              LEFT JOIN http_warcs ws ON ws.request_id=r.id AND ws.attempt=-1
               AND ws.direction='response'",
        );
    }
    request_query.push(" ORDER BY j.key");
    let rows = request_query
        .build()
        .bind(&keys_json)
        .fetch_all(&mut *db)
        .await?;
    let mut attempts = BTreeMap::<i64, Vec<SqliteRow>>::new();
    let mut attempt_query =
        QueryBuilder::new("SELECT a.request_id,json(a.metadata) AS document,a.captured");
    if raw {
        attempt_query.push(",").push(WARC_SELECT);
    }
    attempt_query.push(" FROM attempts a");
    if raw {
        attempt_query.push(
            " LEFT JOIN http_warcs wr ON wr.request_id=a.request_id
               AND wr.attempt=a.ordinal AND wr.direction='request'
              LEFT JOIN http_warcs ws ON ws.request_id=a.request_id
               AND ws.attempt=a.ordinal AND ws.direction='response'",
        );
    }
    attempt_query.push(
        " WHERE a.request_id IN (SELECT value FROM json_each(?))
          ORDER BY a.request_id,a.ordinal",
    );
    for row in attempt_query
        .build()
        .bind(&keys_json)
        .fetch_all(&mut *db)
        .await?
    {
        attempts
            .entry(row.try_get("request_id")?)
            .or_default()
            .push(row);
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
            .map(|row| {
                Ok(serde_json::from_str::<AttemptLog>(
                    row.try_get("document")?,
                )?)
            })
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
        let linked: BTreeMap<i64, i64> = sqlx::query_as(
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
                .map(|&index| bundles[index].request.request_id.as_str())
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
