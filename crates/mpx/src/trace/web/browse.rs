use crate::trace::atif::agent_from_user_agent;
use mpx_store::{Cursor, Outcome, RequestQuery, RequestSummary, UsageSummary};
use serde::Deserialize;
use topcoat::{
    Result,
    context::{Cx, context},
    router::{content::Html, error::bad_request, page, route},
    view::{View, ViewExt, view},
};

use self::pagination::{Boundary, Direction, PAGE_SIZE, PageQuery, Pagination, Position, page_url};
use super::transcript::conversation_url;
use super::{
    Viewer, compact_duration, compact_number, document, duration, identifier, number, query,
    recorded_time, reuse, token_percentage, url,
};
use crate::OWNER;

mod pagination;
mod usage;

#[derive(Debug, Default, Deserialize)]
struct Filters {
    id: Option<String>,
    session: Option<String>,
    protocol: Option<String>,
    model: Option<String>,
    outcome: Option<Outcome>,
    #[serde(flatten)]
    page: PageQuery,
}

impl Filters {
    fn session(&self) -> Option<&str> {
        self.id.as_deref().or(self.session.as_deref())
    }

    fn is_filtered(&self) -> bool {
        self.session().is_some()
            || self.protocol.is_some()
            || self.model.is_some()
            || self.outcome.is_some()
    }

    fn clear_url(&self, path: &str) -> Option<String> {
        (path != "/session" && self.is_filtered()).then(|| path.to_owned())
    }

    fn request_query(&self, boundary: Option<&Boundary>) -> Result<RequestQuery> {
        let session_id = self.session();
        if let Some(id) = session_id {
            identifier(id)?;
        }
        Ok(RequestQuery {
            session_id: session_id.map(str::to_owned),
            protocol: self.protocol.clone(),
            model: self.model.clone(),
            outcome: self.outcome,
            cursor: boundary.map(|boundary| Cursor {
                started_at: boundary.started_at,
                request_id: boundary.id.clone(),
            }),
            limit: PAGE_SIZE + 1,
            ..RequestQuery::default()
        })
    }

    fn list_url(&self, path: &str, cursor: Option<Position<'_>>) -> String {
        page_url(
            path,
            [
                ("id", self.id.as_deref()),
                ("session", self.session.as_deref()),
                ("protocol", self.protocol.as_deref()),
                ("model", self.model.as_deref()),
                ("outcome", self.outcome.map(Outcome::as_str)),
            ]
            .into_iter()
            .filter_map(|(key, value)| value.map(|value| (key, value))),
            cursor,
        )
    }
}

#[page("/")]
pub(super) async fn home(cx: &Cx) -> Result<impl View> {
    requests(cx).await
}

#[page("/requests")]
pub(super) async fn requests_page(cx: &Cx) -> Result<impl View> {
    requests(cx).await
}

async fn requests(cx: &Cx) -> Result<impl View> {
    request_listing(cx, "/requests", query(cx)?).await
}

#[route(GET "/request-snapshot")]
pub(super) async fn request_snapshot(cx: &Cx) -> Result<Html<String>> {
    let filters: Filters = query(cx)?;
    if filters.page.boundary()?.is_some() {
        return Err(bad_request("Pagination is available on the Requests page.").into());
    }
    let query = RequestQuery {
        limit: PAGE_SIZE,
        ..filters.request_query(None)?
    };
    let store = &context::<Viewer>(cx).store;
    let rows = store.recent_request_summaries(OWNER, query).await?;
    Ok(Html(
        request_rows(cx, rows, true, filters.clear_url("/requests"), None)
            .single()
            .await?
            .render(cx),
    ))
}

#[page("/history")]
pub(super) async fn history(cx: &Cx) -> Result<impl View> {
    request_listing(cx, "/history", query(cx)?).await
}

#[derive(Deserialize)]
struct SessionQuery {
    id: Option<String>,
    #[serde(flatten)]
    page: PageQuery,
}

#[page("/session")]
pub(super) async fn session_page(cx: &Cx) -> Result<impl View> {
    let SessionQuery { id, page } = query(cx)?;
    request_listing(
        cx,
        "/session",
        Filters {
            id,
            page,
            ..Filters::default()
        },
    )
    .await
}

#[page("/sessions")]
pub(super) async fn sessions_page(cx: &Cx) -> Result<impl View> {
    let page: PageQuery = query(cx)?;
    let boundary = page.boundary()?;
    let store = &context::<Viewer>(cx).store;
    let mut sessions = match boundary.as_ref() {
        Some(boundary) if boundary.direction == Direction::Newer => {
            store
                .newer_session_summaries(
                    OWNER,
                    (boundary.started_at, boundary.id.clone()),
                    PAGE_SIZE + 1,
                )
                .await?
        }
        boundary => {
            let cursor = boundary.map(|boundary| (boundary.started_at, boundary.id.clone()));
            store
                .session_summaries(OWNER, cursor, PAGE_SIZE + 1)
                .await?
        }
    };
    let pagination = Pagination::new(
        &mut sessions,
        boundary.as_ref(),
        |session| (session.started_at, &session.id),
        |cursor| page_url("/sessions", [], cursor),
    );
    Ok(document(
        cx,
        "Sessions",
        None,
        view! {
            <header class="page-heading">
                <h1 class="page-title">"Sessions"</h1>
            </header>
            <div class="space-y-3">
                (pagination.controls(cx, "Session pages", "session", false).boxed())
                <div class="panel overflow-hidden">
                    <table class="request-table session-table" role="table" aria-label="Sessions">
                        <thead role="rowgroup"><tr role="row">
                            <th role="columnheader" scope="col">"Session"</th>
                            <th role="columnheader" scope="col">"Agent"</th>
                            <th role="columnheader" scope="col">"Model"</th>
                            <th role="columnheader" scope="col" class="text-right">"Requests"</th>
                            <th role="columnheader" scope="col">"Last request started"</th>
                        </tr></thead>
                        <tbody role="rowgroup">
                            if sessions.is_empty() {
                                <tr role="row"><td role="cell" colspan="5"><p class="table-empty">"No sessions captured."</p></td></tr>
                            }
                            for session in sessions {
                                <tr role="row">
                                    <td role="cell">
                                        <a class="trace-link table-id" title=(&session.id)
                                            href=(url("/session", [("id", session.id.as_str())]))>(&session.id)</a>
                                    </td>
                                    <td role="cell" class="cell-stack">
                                        <span class="table-cell-label" aria-hidden="true">"Agent"</span>
                                        <span class="cell-model">(agent_label(session.user_agent.as_deref().unwrap_or("—")))</span>
                                    </td>
                                    <td role="cell" class="cell-stack">
                                        <span class="table-cell-label" aria-hidden="true">"Model"</span>
                                        <span class="cell-model">(session.model.as_deref().unwrap_or("—"))</span>
                                    </td>
                                    <td role="cell" class="md:text-right">
                                        <span class="table-cell-label" aria-hidden="true">"Requests"</span>
                                        <span class="data-value">(session.requests)</span>
                                    </td>
                                    <td role="cell">
                                        <span class="table-cell-label" aria-hidden="true">"Last request started"</span>
                                        (recorded_time(cx, session.started_at, true).boxed())
                                    </td>
                                </tr>
                            }
                        </tbody>
                    </table>
                </div>
                (pagination.controls(cx, "Session pages at end of results", "session", true).boxed())
            </div>
        },
    ))
}

async fn request_listing(cx: &Cx, path: &'static str, filters: Filters) -> Result<impl View> {
    if path == "/session" && filters.id.is_none() {
        return Err(bad_request("A session ID is required.").into());
    }
    let boundary = filters.page.boundary()?;
    let viewer = context::<Viewer>(cx);
    let store = &viewer.store;
    let query = filters.request_query(boundary.as_ref())?;
    let mut rows = match boundary.as_ref() {
        Some(boundary) if boundary.direction == Direction::Newer => {
            store.newer_request_summaries(OWNER, query).await?
        }
        _ => store.request_summaries(OWNER, query).await?,
    };
    let pagination = Pagination::new(
        &mut rows,
        boundary.as_ref(),
        |row| (row.started_at, &row.request_id),
        |cursor| format!("{}#request-list", filters.list_url(path, cursor)),
    );
    let session = if let Some(id) = filters.id.as_deref().filter(|_| path == "/session") {
        let (summary, conversation, usage, reuse) = tokio::try_join!(
            store.session_summary(OWNER, id),
            store.session_conversation(OWNER, id),
            store.usage_summary(
                OWNER,
                RequestQuery {
                    session_id: Some(id.to_owned()),
                    ..RequestQuery::default()
                },
            ),
            reuse::load(store, id, &rows),
        )?;
        let (agent, model) =
            summary.map_or((None, None), |summary| (summary.user_agent, summary.model));
        Some(SessionOverview {
            agent,
            model,
            transcript: conversation.map(|key| conversation_url(&key, None)),
            usage,
            reuse,
        })
    } else {
        None
    };
    let title = if path == "/session" {
        "Session"
    } else {
        "Requests"
    };
    Ok(document(
        cx,
        title,
        None,
        listing(cx, path, title, filters, rows, pagination, session),
    ))
}

struct SessionOverview {
    agent: Option<String>,
    model: Option<String>,
    transcript: Option<String>,
    usage: UsageSummary,
    reuse: reuse::PrefixReuse,
}

fn agent_label(user_agent: &str) -> String {
    agent_from_user_agent(user_agent).map_or_else(
        || user_agent.to_owned(),
        |(name, version)| format!("{name}/{version}"),
    )
}

fn listing(
    cx: &Cx,
    path: &'static str,
    title: &'static str,
    filters: Filters,
    rows: Vec<RequestSummary>,
    pagination: Pagination,
    mut session: Option<SessionOverview>,
) -> impl View {
    let request_page = path != "/session";
    let estimates = session
        .as_mut()
        .map(|session| std::mem::take(&mut session.reuse.rows));
    let agent = session
        .as_ref()
        .and_then(|session| session.agent.as_deref())
        .map_or_else(|| "—".to_owned(), agent_label);
    let model = session
        .as_ref()
        .and_then(|session| session.model.as_deref())
        .map_or_else(|| "—".to_owned(), str::to_owned);
    view! {
        <header class="page-heading">
            <div class="w-full min-w-0">
                if !request_page {
                    <a href="/sessions" class="back-link">"← Sessions"</a>
                }
                <div class="flex items-center justify-between gap-4">
                    <h1 id="listing-title" class="page-title">(title)</h1>
                    if let Some(transcript) = session.as_ref().and_then(|session| session.transcript.as_deref()) {
                        <a class="button button-primary shrink-0" href=(transcript)>"Transcript"</a>
                    }
                </div>
                if !request_page && let Some(id) = &filters.id {
                    <p class="page-identifier">(id)</p>
                    <dl class="mt-3 flex flex-wrap gap-x-6 gap-y-3">
                        <div>
                            <dt class="field-label">"Agent"</dt>
                            <dd class="data-value wrap-anywhere">(agent)</dd>
                        </div>
                        <div>
                            <dt class="field-label">"Model"</dt>
                            <dd class="data-value wrap-anywhere">(model)</dd>
                        </div>
                    </dl>
                }
            </div>
        </header>
        if request_page {
            (filter_bar(cx, path, &filters).boxed())
        }
        if let Some(SessionOverview { usage, reuse, .. }) = session {
            (usage::session_metrics(cx, &usage, &reuse).boxed())
        }
        (request_results(cx, &filters, rows, pagination, path, estimates).boxed())
    }
}

fn filter_bar(cx: &Cx, path: &'static str, filters: &Filters) -> impl View + use<> {
    let fields = [
        ("session", "Session ID", filters.session()),
        ("protocol", "Protocol", filters.protocol.as_deref()),
        ("model", "Model", filters.model.as_deref()),
    ]
    .map(|(name, label, value)| (name, label, value.unwrap_or_default().to_owned()));
    let outcome = filters.outcome;
    let clear = filters.clear_url(path);
    let cx = cx.clone();
    view! {
        <form class="panel filter-bar" method="get" action=(path) aria-label="Request filters">
            for (name, label, value) in fields {
                <label class="filter-field">
                    <span class="field-label">(label)</span>
                    <input class="filter-input" type="text" name=(name) value=(value) spellcheck="false" autocomplete="off">
                </label>
            }
            <label class="filter-field">
                <span class="field-label">"Outcome"</span>
                <select class="filter-input" name="outcome">
                    <option value="" if outcome.is_none() { selected="selected" }>"All outcomes"</option>
                    for value in [Outcome::Complete, Outcome::Error, Outcome::Interrupted] {
                        <option value=(value.as_str()) if outcome == Some(value) { selected="selected" }>
                            (match value {
                                Outcome::Complete => "Complete",
                                Outcome::Error => "Error",
                                Outcome::Interrupted => "Interrupted",
                            })
                        </option>
                    }
                </select>
            </label>
            <div class="filter-actions">
                <button class="button button-primary" type="submit">"Apply"</button>
                if let Some(clear) = clear { <a class="button" href=(clear)>"Clear"</a> }
            </div>
        </form>
    }
}

fn request_results(
    cx: &Cx,
    filters: &Filters,
    rows: Vec<RequestSummary>,
    pagination: Pagination,
    path: &'static str,
    reuse: Option<reuse::AttemptRows>,
) -> impl View + use<> {
    let is_session = path == "/session";
    let clear = filters.clear_url(path);
    let heading_id = if is_session {
        "session-requests"
    } else {
        "listing-title"
    };
    let count = rows.len();
    let cx = cx.clone();
    view! {
        <section id="request-list" class="space-y-3 scroll-mt-4" tabindex="-1" aria-labelledby=(heading_id)>
            <div class="section-heading empty:hidden">
                if is_session {
                    <h2 id=(heading_id) class="section-title">"Requests"</h2>
                }
                (pagination.controls(cx, "Request pages", "request", false).boxed())
            </div>
            <div class="panel overflow-hidden">
                <table class="request-table request-data" role="table" aria-label="Requests">
                    <thead role="rowgroup">
                        <tr role="row">
                            <th role="columnheader" scope="col">"Request"</th>
                            <th role="columnheader" scope="col">"Started"</th>
                            <th role="columnheader" scope="col">"Model"</th>
                            <th role="columnheader" scope="col" class="text-right">"Duration"</th>
                            <th role="columnheader" scope="col">"Tokens"</th>
                            <th role="columnheader" scope="col" class="text-right">"Estimated cost"</th>
                        </tr>
                    </thead>
                    (request_rows(cx, rows, false, clear, reuse).boxed())
                </table>
            </div>
            if count > 1 {
                (pagination.controls(cx, "Request pages at end of results", "request", true).boxed())
            }
        </section>
    }
}

fn request_rows(
    cx: &Cx,
    rows: Vec<RequestSummary>,
    by_completion: bool,
    clear: Option<String>,
    mut reuse: Option<reuse::AttemptRows>,
) -> impl View {
    let rows = rows
        .into_iter()
        .map(move |row| {
            let estimates = reuse
                .as_mut()
                .and_then(|rows| rows.remove(&row.request_id))
                .unwrap_or_default();
            (row, estimates)
        })
        .collect::<Vec<_>>();
    view! {
        <tbody role="rowgroup">
            if rows.is_empty() {
                <tr role="row"><td role="cell" colspan="6">
                    <p class="table-empty">
                        "No matching requests."
                        if let Some(clear) = clear { <a class="trace-link" href=(clear)>"Clear filters"</a> }
                    </p>
                </td></tr>
            }
            for (row, estimates) in rows {
                let prompt = row.usage.reported_prompt_tokens();
                let output = row.usage.output_tokens.map(u128::from);
                let exact_duration = duration(row.duration_ns);
                let elapsed = compact_duration(row.duration_ns);
                let cost = row.cost.as_ref();
                let outcome = row.outcome.as_str();
                let request_url = url("/request", [("id", row.request_id.as_str())]);
                <tr role="row">
                    <td role="cell">
                        <div class="flex min-w-0 items-baseline gap-1.5">
                            if row.has_translation_warnings {
                                <a class="shrink-0 text-warning hover:underline"
                                    aria-label="Translation warnings" title="Translation warnings"
                                    href=(format!("{request_url}#translation-warnings-title"))>"⚠\u{fe0e}"</a>
                            }
                            <a class="trace-link table-id min-w-0" title=(&row.request_id)
                                href=(&request_url)>(&row.request_id)</a>
                        </div>
                    </td>
                    <td role="cell">
                        <span class="table-cell-label" aria-hidden="true">(if by_completion { "Observed" } else { "Started" })</span>
                        (recorded_time(cx, if by_completion { row.observed_at } else { row.started_at }, true).boxed())
                    </td>
                    <td role="cell" class="cell-stack">
                        <span class="table-cell-label" aria-hidden="true">"Model"</span>
                        <span class="cell-model">(row.upstream_model.as_deref().unwrap_or("—"))</span>
                        <span class="cell-secondary wrap-anywhere">(row.upstream_protocol.as_deref().unwrap_or("—"))</span>
                    </td>
                    <td role="cell" class="md:text-right">
                        <span class="table-cell-label" aria-hidden="true">"Duration"</span>
                        <span class="data-value wrap-anywhere" title=(exact_duration)>(elapsed)</span>
                        <span class="request-outcome">
                            <span class="status-dot" data-outcome=(outcome) aria-hidden="true"></span>
                            <span class="capitalize">
                                (outcome)
                                if let Some(status) = row.status {
                                    " · " <span class="sr-only">"HTTP "</span>(status)
                                }
                            </span>
                        </span>
                    </td>
                    <td role="cell" class="cell-stack">
                        <span class="table-cell-label" aria-hidden="true">"Tokens"</span>
                        <span class="cell-secondary">
                            <span class="inline-block" title=(format!("Input tokens · {}", number(prompt)))>
                                "In " <span class="data-value">(compact_number(prompt))</span>
                            </span>
                            " · "
                            <span class="inline-block" title=(format!("Output tokens · {}", number(output)))>
                                "Out " <span class="data-value">(compact_number(output))</span>
                            </span>
                        </span>
                        if estimates.is_empty() {
                            if let Some(rate) = token_percentage(row.usage.cached_input_tokens.map(u128::from), prompt) {
                                <span class="cell-secondary" title="Cache hit rate">"Hit " <span class="data-value">(rate)</span></span>
                            }
                        } else {
                            let label_attempt = estimates.len() > 1 || estimates[0].ordinal > 0;
                            for (estimate, label_attempt) in estimates.into_iter().map(move |estimate| (estimate, label_attempt)) {
                                (usage::attempt_hit_rate(cx, &request_url, estimate, label_attempt).boxed())
                            }
                        }
                    </td>
                    <td role="cell" class="cell-stack md:text-right">
                        <span class="table-cell-label" aria-hidden="true">"Est. cost"</span>
                        if let Some(amount) = cost.and_then(|cost| cost.units) {
                            <span class="data-value wrap-anywhere">(super::usd(amount))</span>
                            if cost.is_some_and(super::has_incomplete_attempts) {
                                <span class="cell-secondary text-warning">"Partial"</span>
                            }
                        } else {
                            <span class="cell-secondary">(super::cost_label(cost))</span>
                        }
                    </td>
                </tr>
            }
        </tbody>
    }
}

#[cfg(test)]
pub(super) mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use mpx_protocol::{
        Diagnostic, DiagnosticKind, DiagnosticSeverity, DiagnosticStage, Protocol, Usage,
    };
    use mpx_store::{
        AttemptLog, Bundle, ConversationKey, Event, HttpMetadata, RawBody, RawExchange, RequestLog,
        Sqlite, StoreBackend,
    };
    use serde_json::json;
    use topcoat::router::{Body, Router, to_bytes};

    fn filters(uri: &str) -> Filters {
        let (parts, ()) = http::Request::builder()
            .uri(uri)
            .body(())
            .unwrap()
            .into_parts();
        query(&Cx::new().with(parts)).unwrap()
    }

    #[test]
    fn blank_form_fields_leave_requests_unfiltered() {
        let filters = filters("/requests?view=history&session=&protocol=&model=&outcome=");
        assert!(!filters.is_filtered());
        assert_eq!(filters.list_url("/requests", None), "/requests");
    }

    #[test]
    fn request_filters_keep_the_legacy_session_alias_and_exact_values() {
        let filters = filters(
            "/requests?id=legacy%2B%2F&session=other&protocol=responses&model=org%2Fmodel%2Btrial&outcome=error",
        );
        let query = filters.request_query(None).unwrap();
        assert_eq!(query.session_id.as_deref(), Some("legacy+/"));
        assert_eq!(query.protocol.as_deref(), Some("responses"));
        assert_eq!(query.model.as_deref(), Some("org/model+trial"));
        assert_eq!(query.outcome, Some(Outcome::Error));
        assert_eq!(
            filters.list_url("/requests", None),
            "/requests?id=legacy%2B%2F&session=other&protocol=responses&model=org%2Fmodel%2Btrial&outcome=error",
        );
    }

    #[tokio::test]
    async fn requests_page_links_warnings_to_request_details() {
        let store = Sqlite::memory().await.unwrap();
        let diagnostic = Diagnostic::builder()
            .stage(DiagnosticStage::ClientResponseEncode)
            .kind(DiagnosticKind::Dropped)
            .protocol(Protocol::Messages)
            .path("content.tool_use.id")
            .message("a translation warning")
            .build();
        let mut one = captured_prompt("one", 1, "abc", 10, None);
        one.request.diagnostics.push(diagnostic.clone());
        let mut multiple = captured_prompt("multiple", 2, "abc", 10, None);
        let mut other_location = diagnostic.clone();
        other_location.path = "content.tool_result.id".to_owned();
        let mut note = diagnostic.clone();
        note.severity = DiagnosticSeverity::Info;
        multiple.request.diagnostics = vec![diagnostic, other_location, note.clone()];
        let mut info_only = captured_prompt("info-only", 4, "abc", 10, None);
        info_only.request.diagnostics.push(note);
        store
            .ingest(vec![
                one,
                multiple,
                captured_prompt("clean", 3, "abc", 10, None),
                info_only,
            ])
            .await
            .unwrap();
        let router = Router::builder()
            .with(Viewer::new(store).await)
            .page(requests_page)
            .build();
        let response = router
            .handle(http::Request::get("/requests").body(Body::empty()).unwrap())
            .await;
        assert_eq!(response.status(), http::StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let html = str::from_utf8(&bytes).unwrap();
        for id in ["one", "multiple"] {
            let warning_target = format!(r#"href="/request?id={id}#translation-warnings-title""#);
            let warning = html
                .split("<a ")
                .find(|anchor| anchor.contains(&warning_target))
                .unwrap();
            let (attributes, content) = warning.split_once('>').unwrap();
            assert!(attributes.contains(r#"aria-label="Translation warnings""#));
            assert_eq!(content, "⚠\u{fe0e}</a>");
            let details_target = format!(r#"href="/request?id={id}""#);
            assert!(html.find(&warning_target).unwrap() < html.find(&details_target).unwrap());
        }
        for id in ["clean", "info-only"] {
            assert!(html.contains(&format!(r#"href="/request?id={id}""#)));
            assert!(!html.contains(&format!("{id}#translation-warnings-title")));
        }
    }

    #[tokio::test]
    async fn session_pagination_and_retry_links_land_on_their_targets() {
        let store = Sqlite::memory().await.unwrap();
        let mut bundles: Vec<_> = (1..=PAGE_SIZE + 1)
            .map(|n| captured_prompt(&format!("req-{n}"), n as u64, "abc", 100, Some(50)))
            .collect();
        let latest = bundles.last_mut().unwrap();
        let mut retry = latest.attempts[0].clone();
        retry.ordinal = 1;
        latest.attempts.push(retry);
        let latest_id = latest.request.request_id.clone();
        store.ingest(bundles).await.unwrap();
        let router = Router::builder()
            .with(Viewer::new(store).await)
            .page(session_page)
            .page(super::super::detail::request_page)
            .build();
        let get = |path: &str| http::Request::get(path).body(Body::empty()).unwrap();
        let session = router.handle(get("/session?id=session")).await;
        assert_eq!(session.status(), http::StatusCode::OK);
        let body = to_bytes(session.into_body(), usize::MAX).await.unwrap();
        let html = str::from_utf8(&body).unwrap();
        assert!(html.contains(r#"id="request-list""#));
        assert!(!html.contains(">Transcript</a>"));
        assert!(html.contains(r#"#request-list" rel="next">Older"#));
        assert!(html.contains(&format!(
            r#"href="/request?id={latest_id}#attempt-1">Attempt 2</a>"#
        )));
        let detail = router
            .handle(get(&format!("/request?id={latest_id}")))
            .await;
        assert_eq!(detail.status(), http::StatusCode::OK);
        let body = to_bytes(detail.into_body(), usize::MAX).await.unwrap();
        assert!(str::from_utf8(&body).unwrap().contains(r#"id="attempt-1""#));
    }

    #[tokio::test]
    async fn session_page_shows_agent_and_model() {
        let store = Sqlite::memory().await.unwrap();
        let mut bundle = captured_prompt("request", 1, "abc", 10, None);
        bundle.request.event.http.user_agent = Some("Codex-TUI/0.174.0 (Linux)".into());
        store.ingest(vec![bundle]).await.unwrap();
        let router = Router::builder()
            .with(Viewer::new(store).await)
            .page(session_page)
            .build();
        let response = router
            .handle(
                http::Request::get("/session?id=session")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await;
        assert_eq!(response.status(), http::StatusCode::OK);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let html = str::from_utf8(&body).unwrap();
        assert!(html.contains(">Codex-TUI/0.174.0<"));
        assert!(html.contains(">test<"));
    }

    #[tokio::test]
    async fn session_compares_visible_attempts_against_the_full_session() {
        let store = Sqlite::memory().await.unwrap();
        let mut first = captured_prompt("first", 1, "abcd", 14_000, Some(0));
        let mut second = captured_prompt("second", 5, "abcde", 8_000, Some(12_000));
        for (bundle, limit) in [(&mut first, 100), (&mut second, 200)] {
            let body = bundle.attempts[0]
                .raw
                .as_mut()
                .unwrap()
                .request
                .as_mut()
                .unwrap();
            let mut fields: serde_json::Value = serde_json::from_slice(&body.bytes).unwrap();
            fields["client_metadata"] = json!({"limit": limit});
            fields["max_output_tokens"] = json!(limit);
            body.bytes = serde_json::to_vec(&fields).unwrap();
        }
        store
            .ingest(vec![
                first,
                second,
                captured_prompt("unknown-reads", 7, "abcde", 20_000, None),
            ])
            .await
            .unwrap();
        let router = Router::builder()
            .with(Viewer::new(store).await)
            .page(session_page)
            .build();
        let response = router
            .handle(
                http::Request::builder()
                    .uri("/session?id=session&after=1&after_id=first")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await;
        assert_eq!(response.status(), http::StatusCode::OK);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let html = str::from_utf8(&body).unwrap();
        assert!(html.contains("href=\"/request?id=second\""));
        assert!(!html.contains("href=\"/request?id=first\""));
        assert!(html.contains(concat!(
            ">Observed cache hit rate</dt><dd class=\"metric-value\">35.3%</dd>",
            "<dd class=\"section-meta\">Estimated prefix reuse <strong class=\"data-value\">41.2%</strong></dd>",
        )));
        assert!(!html.contains("comparable attempt"));
        assert!(!html.contains("input tokens read from cache"));
        assert!(!html.contains("How prefix reuse is estimated"));
        assert!(html.contains(">Hit <span class=\"data-value\">60.0%</span>"));
        assert!(html.contains(">Hit <span class=\"data-value\">—</span>"));
        assert!(!html.contains(">Reuse "));
        assert!(!html.contains("outside prefix"));
        assert!(!html.contains("shortfall"));
    }

    #[tokio::test]
    async fn reuse_stops_at_the_first_difference_and_requires_a_completed_match_in_scope() {
        let store = Sqlite::memory().await.unwrap();
        let mut overlapping = captured_prompt("overlapping", 1, "abcd", 101, Some(0));
        overlapping.attempts[0].event.observed_at = 12;
        let mut failed = captured_prompt("failed", 2, "abcd", 101, Some(0));
        failed.attempts[0].event.outcome = Outcome::Error;
        let mut other_endpoint = captured_prompt("other-endpoint", 4, "abcd", 101, Some(0));
        other_endpoint.attempts[0].event.http.url =
            Some("https://other.example/v1/responses".into());
        store
            .ingest(vec![
                overlapping,
                failed,
                other_endpoint,
                captured_prompt("first", 7, "axcd", 101, Some(0)),
                captured_prompt("second", 9, "abcd", 101, Some(0)),
            ])
            .await
            .unwrap();
        let rows = store
            .request_summaries(OWNER, RequestQuery::default())
            .await
            .unwrap();
        let reuse = reuse::load(&store, "session", &rows).await.unwrap();
        assert_eq!(reuse.reusable, 25);
        store
            .ingest(vec![captured_prompt("longer", 14, "abcde", 100, Some(0))])
            .await
            .unwrap();
        let reuse = reuse::load(&store, "session", &rows).await.unwrap();
        assert_eq!(reuse.reusable, 105);

        let mut late = captured_prompt("late", 5, "abcd", 101, Some(0));
        let raw = late.attempts[0]
            .raw
            .as_mut()
            .unwrap()
            .request
            .as_mut()
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&raw.bytes).unwrap();
        raw.bytes = serde_json::to_vec_pretty(&body).unwrap();
        store.ingest(vec![late]).await.unwrap();
        let reuse = reuse::load(&store, "session", &rows).await.unwrap();
        assert_eq!(reuse.reusable, 206);

        store.prune(OWNER, 7, 10).await.unwrap();
        let reuse = reuse::load(&store, "session", &rows).await.unwrap();
        assert_eq!(reuse.reusable, 105);
    }

    pub(in super::super) fn captured_prompt(
        id: &str,
        started_at: u64,
        messages: &str,
        input_tokens: u64,
        cache_reads: Option<u64>,
    ) -> Bundle {
        let protocol = Protocol::Responses;
        let event = Event {
            started_at,
            observed_at: started_at + 1,
            duration_ns: 1,
            time_to_first_token_ns: None,
            time_per_output_token_ns: None,
            protocol: Some(protocol.as_str().into()),
            operation: Some("generate".into()),
            provider: None,
            model: Some("test".into()),
            response_model: None,
            service_tier: None,
            http: HttpMetadata {
                url: Some("https://upstream.example/v1/responses".into()),
                ..HttpMetadata::default()
            },
            outcome: Outcome::Complete,
            error: None,
            streaming: false,
            stream_end: None,
            usage: Usage::builder()
                .input_tokens(input_tokens)
                .maybe_cached_input_tokens(cache_reads)
                .build(),
            cost: None,
            trace: None,
            attributes: BTreeMap::new(),
            source: None,
        };
        let messages: Vec<_> = messages
            .chars()
            .map(|text| json!({"role": "user", "content": text.to_string()}))
            .collect();
        let raw = RawExchange {
            request: Some(RawBody {
                complete: true,
                bytes: serde_json::to_vec(&json!({"model": "test", "input": messages})).unwrap(),
            }),
            response: None,
        };
        Bundle {
            request: RequestLog {
                call_kind: None,
                owner: OWNER.into(),
                request_id: id.into(),
                conversation: ConversationKey::from_session(OWNER, "session"),
                event: event.clone(),
                diagnostics: Vec::new(),
                transcript_omission: None,
                raw: Some(raw.clone()),
                raw_omission: None,
            },
            attempts: vec![AttemptLog {
                ordinal: 0,
                estimate: None,
                event,
                sent_tier: None,
                cache_write_hint: mpx_protocol::CacheWriteHint::default(),
                usage_incomplete: false,
                raw: Some(raw),
                raw_omission: None,
            }],
            call: None,
        }
    }
}
