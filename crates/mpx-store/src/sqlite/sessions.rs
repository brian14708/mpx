use super::*;
const SUMMARY_COLUMNS: &str = "external_id,started_at_ns,observed_at_ns,duration_ns,
protocol,operation,model,service_tier,http_status,outcome,json(usage) AS tokens,
json(cost) AS price,diagnostic_count,has_warnings,
(SELECT external_id FROM conversations WHERE id=requests.conversation_id) AS session_id,
EXISTS(SELECT 1 FROM calls WHERE request_id=requests.id) AS has_call,
(SELECT model FROM attempts WHERE request_id=requests.id ORDER BY ordinal DESC LIMIT 1) AS upstream_model,
(SELECT protocol FROM attempts WHERE request_id=requests.id ORDER BY ordinal DESC LIMIT 1) AS upstream_protocol";
const USAGE_COLUMNS: &str = "outcome,json(usage),json(cost)";
// Request logs include generations for which no transcript was available.
// Restored calls have no linked log and must not add to request counts.
const GENERATION_REQUEST: &str = "r.operation = 'generate' AND r.call_kind IS NOT 'auxiliary'";
const RESTORED_CALL: &str = "s.request_id IS NULL AND s.kind != 'auxiliary'";

pub(super) fn session_model() -> String {
    // Prefer the newest upstream attempt model in the scope, then fall back to
    // the newest request's model. Scanning requests in start order lets SQLite
    // stop at the first match instead of joining every request with every
    // attempt.
    format!(
        "coalesce(
             (SELECT (SELECT a.model
                      FROM attempts a WHERE a.request_id = r.id
                        AND nullif(a.model, '') IS NOT NULL
                      ORDER BY a.ordinal DESC LIMIT 1)
              FROM requests r
              WHERE r.conversation_id = c.id AND {GENERATION_REQUEST}
                AND EXISTS (
                    SELECT 1 FROM attempts a WHERE a.request_id = r.id
                      AND nullif(a.model, '') IS NOT NULL)
              ORDER BY r.started_at_ns DESC, r.external_id DESC LIMIT 1),
             (SELECT nullif(r.model, '') FROM requests r
              WHERE r.conversation_id = c.id AND {GENERATION_REQUEST}
                AND nullif(r.model, '') IS NOT NULL
              ORDER BY r.started_at_ns DESC, r.external_id DESC LIMIT 1),
             (SELECT s.model FROM calls s
              WHERE s.conversation_id = c.id AND {RESTORED_CALL} AND nullif(s.model, '') IS NOT NULL
              ORDER BY s.snapshot_started_at_ns DESC, s.sequence DESC, s.external_id DESC LIMIT 1))"
    )
}

const SESSION_USER_AGENT: &str = "(SELECT json_extract(r.metadata, '$.event.http.user_agent')
  FROM requests r
  WHERE r.conversation_id = c.id
    AND json_extract(r.metadata, '$.event.http.user_agent') IS NOT NULL
  ORDER BY r.started_at_ns DESC, r.external_id DESC LIMIT 1)";

fn listed_session() -> String {
    format!(
        "(EXISTS (
            SELECT 1 FROM requests r
            WHERE r.conversation_id = c.id AND {GENERATION_REQUEST}
        ) OR EXISTS (
            SELECT 1 FROM calls s
            WHERE s.conversation_id = c.id AND {RESTORED_CALL}
        ))"
    )
}

/// The projected columns shared by single-session and paged session queries.
fn session_columns() -> String {
    format!(
        "external_id, last_activity_ns, (
             SELECT count(*) FROM requests r WHERE r.conversation_id = c.id AND r.owner = ?1
         ), {}, coalesce({SESSION_USER_AGENT},
             (SELECT s.metadata ->> '$.user_agent' FROM calls s
              WHERE s.conversation_id = c.id AND {RESTORED_CALL}
                AND s.metadata ->> '$.user_agent' IS NOT NULL
              ORDER BY s.snapshot_started_at_ns DESC, s.sequence DESC, s.external_id DESC LIMIT 1))",
        session_model()
    )
}

fn session_summary_row(row: &SqliteRow) -> sqlx::Result<SessionSummary> {
    Ok(SessionSummary {
        id: row.try_get(0)?,
        started_at: time(row.try_get(1)?),
        requests: row.try_get::<i64, _>(2)?.cast_unsigned(),
        model: row.try_get(3)?,
        user_agent: row.try_get(4)?,
    })
}

impl Sqlite {
    /// Read one page of typed request metadata.
    ///
    /// # Errors
    /// Returns an error if filters are invalid or the query fails.
    pub async fn request_summaries(
        &self,
        owner: &str,
        query: RequestQuery,
    ) -> Result<Vec<RequestSummary>> {
        let query = request_query(owner, query, SUMMARY_COLUMNS, Some(PageOrder::Descending))?;
        self.read_summaries(query).await
    }

    /// Read the nearest requests newer than the cursor, in ascending start time and ID order.
    /// # Errors
    /// Returns an error if the cursor is missing, filters are invalid, or the query fails.
    pub async fn newer_request_summaries(
        &self,
        owner: &str,
        query: RequestQuery,
    ) -> Result<Vec<RequestSummary>> {
        if query.cursor.is_none() {
            return Err(Error::Invalid("newer requests require a cursor"));
        }
        let query = request_query(owner, query, SUMMARY_COLUMNS, Some(PageOrder::Ascending))?;
        self.read_summaries(query).await
    }

    /// Read a limited snapshot ordered by completion observation time and ID, newest first.
    /// # Errors
    /// Returns an error if the query uses a start-time cursor, has invalid filters, or fails.
    pub async fn recent_request_summaries(
        &self,
        owner: &str,
        query: RequestQuery,
    ) -> Result<Vec<RequestSummary>> {
        if query.cursor.is_some() {
            return Err(Error::Invalid(
                "recent requests do not use a start-time cursor",
            ));
        }
        let limit = page_limit(query.limit);
        let mut query = request_query(owner, query, SUMMARY_COLUMNS, None)?;

        query
            .push(" ORDER BY observed_at_ns DESC, external_id DESC LIMIT ")
            .push_bind(limit);
        self.read_summaries(query).await
    }

    async fn read_summaries(
        &self,
        mut query: QueryBuilder<Database>,
    ) -> Result<Vec<RequestSummary>> {
        let mut db = self.reader().await?;
        let mut rows = query.build().fetch(&mut *db);
        let mut result = Vec::new();
        while let Some(row) = rows.try_next().await? {
            result.push(read_summary(&row)?);
        }
        drop(rows);
        drop(db);
        Ok(result)
    }

    /// Read one listed session by identifier.
    ///
    /// # Errors
    /// Returns an error if an identifier is invalid or the query fails.
    pub async fn session_summary(
        &self,
        owner: &str,
        session_id: &str,
    ) -> Result<Option<SessionSummary>> {
        key_part(owner)?;
        key_part(session_id)?;
        let sql = format!(
            "SELECT {} FROM conversations c
             WHERE c.owner = ?1 AND c.external_id = ?2
               AND c.last_activity_ns IS NOT NULL AND {}",
            session_columns(),
            listed_session(),
        );
        let mut db = self.reader().await?;
        Ok(sqlx::query(AssertSqlSafe(sql))
            .bind(owner)
            .bind(session_id)
            .try_map(|row| session_summary_row(&row))
            .fetch_optional(&mut *db)
            .await?)
    }

    /// Read sessions ordered by the latest request or restored call start, then ID.
    /// Each listed session has a non-auxiliary generation request or restored call.
    ///
    /// The cursor contains the last visible session's start time and identifier.
    ///
    /// # Errors
    /// Returns an error if an identifier is invalid or the query fails.
    pub async fn session_summaries(
        &self,
        owner: &str,
        cursor: Option<(u64, String)>,
        limit: usize,
    ) -> Result<Vec<SessionSummary>> {
        self.search_sessions(owner, "", cursor, limit, false).await
    }

    /// Read the nearest listed sessions newer than the cursor in ascending order.
    ///
    /// # Errors
    /// Returns an error if an identifier is invalid or the query fails.
    pub async fn newer_session_summaries(
        &self,
        owner: &str,
        cursor: (u64, String),
        limit: usize,
    ) -> Result<Vec<SessionSummary>> {
        self.search_sessions(owner, "", Some(cursor), limit, true)
            .await
    }

    /// List sessions whose IDs contain `term`, optionally paging toward newer rows.
    ///
    /// # Errors
    /// Returns an error for invalid identifiers or database errors.
    pub async fn search_sessions(
        &self,
        owner: &str,
        term: &str,
        cursor: Option<(u64, String)>,
        limit: usize,
        newer: bool,
    ) -> Result<Vec<SessionSummary>> {
        key_part(owner)?;
        if let Some((_, id)) = &cursor {
            key_part(id)?;
        }
        let (comparison, order) = if newer {
            PageOrder::Ascending
        } else {
            PageOrder::Descending
        }
        .sql();
        // A separate cursor query lets SQLite seek directly to the page boundary.
        let boundary = cursor.as_ref().map_or_else(String::new, |_| {
            format!("AND (last_activity_ns, external_id) {comparison} (?4, ?5)")
        });
        let sql = format!(
            "WITH page AS (
                 SELECT id, external_id, last_activity_ns
                 FROM conversations c
                 WHERE owner = ?1 AND last_activity_ns IS NOT NULL
                   AND (?3 = '' OR instr(lower(external_id), lower(?3)) > 0)
                   {boundary}
                   AND {}
                 ORDER BY last_activity_ns {order}, external_id {order} LIMIT ?2
             )
             SELECT {} FROM page c ORDER BY last_activity_ns {order}, external_id {order}",
            listed_session(),
            session_columns(),
        );
        let mut query = sqlx::query(AssertSqlSafe(sql))
            .bind(owner)
            .bind(page_limit(limit))
            .bind(term);
        if let Some((last_activity_ns, id)) = cursor {
            query = query.bind(number(last_activity_ns)?).bind(id);
        }
        let mut db = self.reader().await?;
        Ok(query
            .try_map(|row| session_summary_row(&row))
            .fetch_all(&mut *db)
            .await?)
    }

    /// Aggregate outcomes and token counts for all matching requests.
    ///
    /// # Errors
    /// Returns an error if filters are invalid or the query fails.
    pub async fn usage_summary(&self, owner: &str, query: RequestQuery) -> Result<UsageSummary> {
        let query = request_query(owner, query, USAGE_COLUMNS, None)?;
        self.read_usage(query, |_, _| Ok(())).await
    }

    /// Aggregate usage with a read-only fallback for requests with unavailable costs.
    /// The callback can reuse a previous estimate for the same bundle or decode
    /// the missing attempts. Changes to the cost summary affect this result only.
    ///
    /// # Errors
    /// Returns an error if filters are invalid or the query or callback fails.
    pub async fn usage_summary_with_fallback(
        &self,
        owner: &str,
        query: RequestQuery,
        mut fallback: impl FnMut(UnpricedRequest<'_>, &mut CostSummary) -> Result<()>,
    ) -> Result<UsageSummary> {
        // Keep the attempts and totals in one snapshot, without reading metadata for
        // requests that already have complete pricing.
        let columns = format!(
            "{USAGE_COLUMNS},external_id,bundle_sha256,
             CASE WHEN cost ->> '$.unavailable' > 0 THEN
                 (SELECT json_group_array(json(a.metadata)) FROM attempts a
                  WHERE a.request_id=requests.id AND a.cost ->> '$.unavailable' > 0)
             END"
        );
        let query = request_query(owner, query, &columns, None)?;
        self.read_usage(query, |row, cost| {
            if let Some(attempts) = row.try_get::<Option<&str>, _>(5)? {
                let request = UnpricedRequest {
                    request_id: row.try_get(3)?,
                    bundle_sha256: blobs::array(row.try_get(4)?)?,
                    attempts,
                };
                fallback(request, cost)?;
            }
            Ok(())
        })
        .await
    }

    async fn read_usage(
        &self,
        mut query: QueryBuilder<Database>,
        mut resolve: impl FnMut(&SqliteRow, &mut CostSummary) -> Result<()>,
    ) -> Result<UsageSummary> {
        let mut db = self.reader().await?;
        let mut rows = query.build().fetch(&mut *db);
        let mut total = UsageSummary::default();
        while let Some(row) = rows.try_next().await? {
            total.requests += 1;
            if let Some(mut cost) = read_cost(&row, 2)? {
                resolve(&row, &mut cost)?;
                total.cost.add(&cost);
            }
            match row.try_get::<&str, _>(0)?.parse()? {
                crate::Outcome::Complete => total.complete += 1,
                crate::Outcome::Error => total.errors += 1,
                crate::Outcome::Interrupted => total.interrupted += 1,
            }
            let u: mpx_model::Usage = serde_json::from_str(row.try_get(1)?)?;
            for (value, sum) in [
                (u.input_tokens, &mut total.input_tokens),
                (u.output_tokens, &mut total.output_tokens),
                (u.cached_input_tokens, &mut total.cache_read_tokens),
                (u.reported_cache_writes(), &mut total.cache_write_tokens),
                (u.reasoning_tokens, &mut total.reasoning_tokens),
            ] {
                if let Some(value) = value {
                    *sum.get_or_insert(0) += u128::from(value);
                }
            }
        }
        drop(rows);
        drop(db);
        Ok(total)
    }
}
pub(super) fn request_query(
    owner: &str,
    filters: RequestQuery,
    projection: &str,
    order: Option<PageOrder>,
) -> Result<QueryBuilder<Database>> {
    key_part(owner)?;
    let mut query = QueryBuilder::new(format!("SELECT {projection} FROM requests WHERE owner = "));
    query.push_bind(owner.to_owned());
    if let Some(session_id) = filters.session_id {
        key_part(&session_id)?;
        let session = ConversationKey {
            owner: owner.to_owned(),
            conversation: session_id,
        };
        query
            .push(
                " AND conversation_id=(SELECT id FROM conversations
             WHERE owner=",
            )
            .push_bind(session.owner)
            .push(" AND external_id=")
            .push_bind(session.conversation)
            .push(")");
    }
    if let Some(scope) = filters.conversation {
        scope.validate()?;
        if scope.owner != owner {
            return Err(Error::Invalid("conversation owner mismatch"));
        }
        query
            .push(
                " AND conversation_id=(SELECT id FROM conversations
             WHERE owner=",
            )
            .push_bind(scope.owner)
            .push(" AND external_id=")
            .push_bind(scope.conversation)
            .push(")");
    }
    if let Some(since) = filters.since {
        query
            .push(" AND started_at_ns >= ")
            .push_bind(number(since)?);
    }
    if let Some(before) = filters.before {
        query
            .push(" AND started_at_ns < ")
            .push_bind(number(before)?);
    }
    for (predicate, value) in [
        (" AND protocol = ", filters.protocol),
        (" AND operation = ", filters.operation),
        (" AND model = ", filters.model),
        (
            " AND outcome = ",
            filters.outcome.map(|value| value.as_str().to_owned()),
        ),
    ] {
        if let Some(value) = value {
            query.push(predicate).push_bind(value);
        }
    }
    if let Some(status) = filters.status {
        query
            .push(" AND http_status = ")
            .push_bind(i64::from(status));
    }
    if let Some(trace_id) = filters.trace_id {
        query.push(" AND trace_id = ").push_bind(trace_id.to_vec());
    }
    if let Some(order) = order {
        let (comparison, order) = order.sql();
        if let Some(cursor) = filters.cursor {
            query
                .push(format!(" AND (started_at_ns, external_id) {comparison} ("))
                .push_bind(number(cursor.started_at)?)
                .push(", ")
                .push_bind(cursor.request_id)
                .push(")");
        }
        query
            .push(format!(
                " ORDER BY started_at_ns {order}, external_id {order} LIMIT "
            ))
            .push_bind(page_limit(filters.limit));
    }
    Ok(query)
}

fn read_cost(row: &SqliteRow, column: usize) -> Result<Option<CostSummary>> {
    let json = row.try_get::<Option<&str>, _>(column)?;
    Ok(json.map(serde_json::from_str).transpose()?)
}

fn read_summary(row: &SqliteRow) -> Result<RequestSummary> {
    Ok(RequestSummary {
        request_id: row.try_get("external_id")?,
        session_id: row.try_get("session_id")?,
        started_at: time(row.try_get("started_at_ns")?),
        observed_at: time(row.try_get("observed_at_ns")?),
        duration_ns: time(row.try_get("duration_ns")?),
        protocol: row.try_get("protocol")?,
        operation: row.try_get("operation")?,
        model: row.try_get("model")?,
        service_tier: row.try_get("service_tier")?,
        upstream_model: row.try_get("upstream_model")?,
        upstream_protocol: row.try_get("upstream_protocol")?,
        status: row.try_get("http_status")?,
        outcome: row.try_get::<&str, _>("outcome")?.parse()?,
        usage: serde_json::from_str(row.try_get("tokens")?)?,
        cost: row
            .try_get::<Option<&str>, _>("price")?
            .map(serde_json::from_str)
            .transpose()?,
        diagnostic_count: decoded_size(row.try_get("diagnostic_count")?)?,
        has_translation_warnings: row.try_get("has_warnings")?,
        has_call: row.try_get("has_call")?,
    })
}
