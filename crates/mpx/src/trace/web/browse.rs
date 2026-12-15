use mpx_atif::agent_from_user_agent;
use mpx_store::{Outcome, RequestQuery};
use serde::Deserialize;
use topcoat::{
    Result,
    context::{Cx, context},
    router::page,
    view::{View, ViewExt, view},
};

use self::pagination::{Direction, PageQuery, Pagination, page_url};
use super::{
    TURNS_PER_PAGE, Viewer, cache_hit_label, compact_duration, compact_number, cost_label,
    document, identifier, query, recorded_time, requests, topbar, url,
};
use crate::OWNER;

pub(super) mod pagination;

#[page("/")]
pub(super) async fn home(cx: &Cx) -> Result<impl View> {
    directory(cx).await
}

#[derive(Deserialize)]
struct SessionQuery {
    id: String,
}

#[page("/session")]
pub(super) async fn session_page(cx: &Cx) -> Result<impl View> {
    let SessionQuery { id } = query(cx)?;
    identifier(&id)?;
    let viewer = context::<Viewer>(cx);
    if let Some(model) = super::explorer::load(viewer, &id).await? {
        return super::explorer::workspace(cx, model).await;
    }

    // Fallback for log-only sessions (e.g., failed/non-transcript requests).
    let filter = RequestQuery {
        session_id: Some(id.clone()),
        limit: TURNS_PER_PAGE + 1,
        ..RequestQuery::default()
    };
    let mut captured = viewer
        .store
        .request_summaries(OWNER, filter.clone())
        .await?;
    let total = if captured.len() > TURNS_PER_PAGE {
        captured.truncate(TURNS_PER_PAGE);
        match viewer.store.session_summary(OWNER, &id).await? {
            Some(session) => session.requests,
            // Auxiliary-only sessions aren't listed in the directory.
            None => viewer.store.usage_summary(OWNER, filter).await?.requests,
        }
    } else {
        captured.len() as u64
    };

    Ok(document(
        cx,
        format!("Session {id}"),
        None,
        view! {
            (topbar(cx, "sessions", None).boxed())
            <div class="space-y-1">
                <a class="back-link" href="/sessions">"← Sessions"</a>
                <div class="flex flex-wrap items-center gap-2">
                    <h1 class="font-mono text-base font-semibold text-ink wrap-anywhere">(&id)</h1>
                    <button type="button" class="copy-btn" data-copy=(&id)>"Copy ID"</button>
                    if !captured.is_empty() {
                        <span class="pill pill-warning">"Log-only session · " (total) " requests"</span>
                        <a class="back-link" href=(url("/requests", [("session", id.as_str())]))>"View all requests"</a>
                    }
                </div>
            </div>
            if captured.is_empty() {
                <p class="text-sm text-muted">"No model calls were recorded for this session."</p>
            } else {
                <p class="text-xs text-muted">
                    "No normalized trajectory was constructed for this session, but raw boundary requests were captured:"
                </p>
                <div class="table-card">
                    <table class="data-table" aria-label="Captured session requests">
                        <thead>
                            <tr>
                                <th scope="col">"Request"</th>
                                <th scope="col">"Model & protocol"</th>
                                <th scope="col">"Status"</th>
                                <th scope="col">"Duration"</th>
                                <th scope="col">"Started"</th>
                            </tr>
                        </thead>
                        <tbody>
                            for row in &captured {
                                <tr if row.outcome == Outcome::Error { data-error="true" }>
                                    <td>
                                        <a class="table-id-link" href=(url("/request", [("id", row.request_id.as_str())]))>(&row.request_id)</a>
                                    </td>
                                    <td>
                                        <span class="font-medium text-ink">(row.model.as_deref().unwrap_or("—"))</span>
                                        if let Some(proto) = &row.protocol {
                                            <span class="ml-1.5 pill">(proto)</span>
                                        }
                                    </td>
                                    <td>(requests::outcome_pill(cx, row.outcome, row.status).boxed())</td>
                                    <td data-label="Duration" class="font-mono text-xs text-secondary">(compact_duration(row.duration_ns))</td>
                                    <td>(recorded_time(cx, row.started_at, true).boxed())</td>
                                </tr>
                            }
                        </tbody>
                    </table>
                </div>
            }
        },
    )
    .boxed())
}

#[page("/sessions")]
pub(super) async fn sessions_page(cx: &Cx) -> Result<impl View> {
    directory(cx).await
}

#[derive(Deserialize)]
struct Search {
    #[serde(default)]
    q: Option<String>,
    #[serde(flatten)]
    page: PageQuery,
}

#[expect(
    clippy::too_many_lines,
    reason = "directory rendering combines session aggregation, pagination, and markup generation"
)]
async fn directory(cx: &Cx) -> Result<impl View> {
    const SESSIONS_PER_PAGE: usize = 20;

    let Search { q, page } = query(cx)?;
    let term = q.unwrap_or_default();
    let boundary = page.boundary()?;
    let viewer = context::<Viewer>(cx);

    let overall = viewer.usage(RequestQuery::default()).await?;

    let mut sessions = viewer
        .store
        .search_sessions(
            OWNER,
            &term,
            boundary.as_ref().map(|b| (b.started_at, b.id.clone())),
            SESSIONS_PER_PAGE + 1,
            boundary
                .as_ref()
                .is_some_and(|b| b.direction == Direction::Newer),
        )
        .await?;
    let pagination = Pagination::new(
        &mut sessions,
        SESSIONS_PER_PAGE,
        boundary.as_ref(),
        |session| (session.started_at, &session.id),
        |cursor| page_url("/sessions", [("q", term.as_str())], cursor),
    );
    let mut rows = Vec::with_capacity(sessions.len());
    for session in sessions {
        let usage = viewer
            .usage(RequestQuery {
                session_id: Some(session.id.clone()),
                ..RequestQuery::default()
            })
            .await?;
        rows.push((session, usage));
    }

    let overall_cache = cache_hit_label(overall.prompt_tokens(), overall.cache_read_tokens);
    let search_term = term.clone();
    let search_form = view! {
        <form action="/sessions" class="session-search">
            <input type="search" class="filter-input" name="q" value=(&search_term) placeholder="Search session IDs…" aria-label="Search session IDs">
            <button class="sr-only" type="submit">"Search"</button>
            if !search_term.is_empty() {
                <a class="btn btn-sm btn-ghost" href="/sessions">"Clear"</a>
            }
        </form>
    };

    Ok(document(
        cx,
        "Sessions",
        None,
        view! {
            (topbar(cx, "sessions", Some(search_form.boxed())).boxed())
            <section class="kpi-grid" aria-label="Trace overview">
                <div class="kpi-card">
                    <span class="kpi-label">"Captured requests"</span>
                    <strong class="kpi-value">(compact_number(Some(u128::from(overall.requests))))</strong>
                    <span class="kpi-sub">(rows.len()) " sessions on page"</span>
                </div>
                <div class="kpi-card">
                    <span class="kpi-label">"Input tokens"</span>
                    <strong class="kpi-value text-metric-in">(compact_number(overall.prompt_tokens()))</strong>
                    <span class="kpi-sub">
                        if let Some(pct) = &overall_cache { (pct) " cache hit" } else { "No cache hits" }
                    </span>
                </div>
                <div class="kpi-card">
                    <span class="kpi-label">"Output tokens"</span>
                    <strong class="kpi-value text-metric-out">(compact_number(overall.output_tokens))</strong>
                    <span class="kpi-sub">
                        if let Some(r) = overall.reasoning_tokens { (compact_number(Some(r))) " reasoning" } else { "—" }
                    </span>
                </div>
                <div class="kpi-card">
                    <span class="kpi-label">"Total cost"</span>
                    <strong class="kpi-value text-metric-cost">(cost_label(Some(&overall.cost)))</strong>
                    <span class="kpi-sub">(overall.cost.complete) " priced attempts"</span>
                </div>
            </section>

            <div class="table-card">
                <table class="data-table" aria-label="Sessions">
                    <thead>
                        <tr>
                            <th scope="col">"Model & agent"</th>
                            <th scope="col">"Session"</th>
                            <th scope="col">"Requests"</th>
                            <th scope="col">"Input / Output"</th>
                            <th scope="col">"Cost"</th>
                            <th scope="col">"Last activity"</th>
                        </tr>
                    </thead>
                    <tbody>
                        if rows.is_empty() {
                            <tr><td colspan="6"><p class="table-empty">(if term.is_empty() { "No sessions captured." } else { "No matching sessions." })</p></td></tr>
                        }
                        for (session, usage) in &rows {
                            let row_cache = cache_hit_label(usage.prompt_tokens(), usage.cache_read_tokens);
                            <tr data-session=(&session.id)>
                                <td>
                                    <a class="row-link" href=(url("/session", [("id", session.id.as_str())]))>(session.model.as_deref().unwrap_or("Unknown model"))</a>
                                    if let Some(agent) = &session.user_agent {
                                        <span class="table-sub">(agent_label(agent))</span>
                                    }
                                </td>
                                <td>
                                    <a class="table-id-link" title=(&session.id) href=(url("/session", [("id", session.id.as_str())]))>(&session.id)</a>
                                </td>
                                <td data-label="Requests" class="font-mono text-xs text-secondary">(session.requests)</td>
                                <td data-label="Tokens" class="font-mono text-xs">
                                    <span if let Some(n) = usage.prompt_tokens() { title=(n) }>(compact_number(usage.prompt_tokens()))</span>
                                    <span class="text-muted">" / "</span>
                                    <span if let Some(n) = usage.output_tokens { title=(n) }>(compact_number(usage.output_tokens))</span>
                                    if let Some(pct) = &row_cache {
                                        <span class="block text-[11px] text-muted">(pct) " cached"</span>
                                    }
                                </td>
                                <td data-label="Cost" class="font-mono text-xs text-secondary">(cost_label(Some(&usage.cost)))</td>
                                <td>(recorded_time(cx, session.started_at, true).boxed())</td>
                            </tr>
                        }
                    </tbody>
                </table>
            </div>
            (pagination.controls(cx).boxed())
        },
    ))
}

fn agent_label(user_agent: &str) -> String {
    agent_from_user_agent(user_agent).map_or_else(
        || user_agent.to_owned(),
        |(name, version)| format!("{name}/{version}"),
    )
}
