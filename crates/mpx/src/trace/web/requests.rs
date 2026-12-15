use std::collections::{BTreeMap, HashMap};

use mpx_model::{Diagnostic, DiagnosticKind, DiagnosticSeverity};
use mpx_store::{
    AttemptLog, BodyAvailability, Cursor, HttpHeader, Outcome, RequestCompletion, RequestLog,
    RequestQuery, StreamEnd,
};
use serde::Deserialize;
use topcoat::{
    Result,
    context::{Cx, context},
    router::{
        error::{bad_request, not_found},
        page,
    },
    view::{View, ViewExt, view},
};

use super::{
    EXPLORER_SCRIPT, TURNS_PER_PAGE, Viewer,
    browse::pagination::{Direction, PageQuery, Pagination, page_url},
    cache_hit_label, compact_duration, compact_number, cost_label, document, identifier, payload,
    query, recorded_time, topbar, url, usage_prompt_tokens,
};
use crate::OWNER;

#[derive(Deserialize)]
struct RequestsFilter {
    #[serde(default)]
    outcome: Option<String>,
    #[serde(default)]
    protocol: Option<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    session: Option<String>,
    #[serde(default)]
    status: Option<String>,
    #[serde(flatten)]
    page: PageQuery,
}

#[derive(Deserialize)]
struct RequestIdQuery {
    id: String,
}

fn parse_outcome(raw: Option<&str>) -> Result<Option<Outcome>> {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        None => Ok(None),
        Some("complete") => Ok(Some(Outcome::Complete)),
        Some("error") => Ok(Some(Outcome::Error)),
        Some("interrupted") => Ok(Some(Outcome::Interrupted)),
        Some(_) => Err(bad_request("Invalid outcome filter.").into()),
    }
}

fn parse_status(raw: Option<&str>) -> Result<Option<u16>> {
    raw.map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::parse)
        .transpose()
        .map_err(|_| bad_request("Invalid HTTP status filter.").into())
}

fn non_empty(value: Option<String>) -> Option<String> {
    value.map(|v| v.trim().to_owned()).filter(|v| !v.is_empty())
}

#[page("/requests")]
pub(super) async fn requests_page(cx: &Cx) -> Result<impl View> {
    requests_view(cx).await
}

#[expect(
    clippy::too_many_lines,
    reason = "request listing keeps filtering, aggregation, and table rendering together"
)]
async fn requests_view(cx: &Cx) -> Result<impl View> {
    let filter: RequestsFilter = query(cx)?;
    let outcome = parse_outcome(filter.outcome.as_deref())?;
    let status = parse_status(filter.status.as_deref())?;
    let protocol = non_empty(filter.protocol);
    let model = non_empty(filter.model);
    let session = non_empty(filter.session);
    if let Some(ref s) = session {
        identifier(s)?;
    }
    let boundary = filter.page.boundary()?;

    let base_query = RequestQuery {
        session_id: session.clone(),
        protocol: protocol.clone(),
        model: model.clone(),
        outcome,
        status,
        ..RequestQuery::default()
    };

    let viewer = context::<Viewer>(cx);
    let store = &viewer.store;
    let mut page_query = base_query.clone();
    page_query.limit = TURNS_PER_PAGE + 1;
    let mut rows = if let Some(ref b) = boundary {
        page_query.cursor = Some(Cursor {
            started_at: b.started_at,
            request_id: b.id.clone(),
        });
        if b.direction == Direction::Newer {
            store.newer_request_summaries(OWNER, page_query).await?
        } else {
            store.request_summaries(OWNER, page_query).await?
        }
    } else {
        store.request_summaries(OWNER, page_query).await?
    };
    let mut visible: HashMap<_, _> = rows
        .iter_mut()
        .map(|row| (row.request_id.as_str(), &mut row.cost))
        .collect();
    let usage = viewer
        .usage_with_estimates(base_query, |id, estimate| {
            if let Some(cost) = visible.remove(id) {
                *cost = Some(estimate.clone());
            }
        })
        .await?;

    let outcome_str = outcome.map_or_default(Outcome::as_str);
    let status_str = status.map_or_default(|s| s.to_string());
    let protocol_val = protocol.unwrap_or_default();
    let model_val = model.unwrap_or_default();
    let session_val = session.unwrap_or_default();

    let filter_url = |ov_outcome: &str| {
        url(
            "/requests",
            [
                ("outcome", ov_outcome),
                ("protocol", protocol_val.as_str()),
                ("model", model_val.as_str()),
                ("session", session_val.as_str()),
                ("status", status_str.as_str()),
            ]
            .into_iter()
            .filter(|(_, v)| !v.is_empty()),
        )
    };
    let all_href = filter_url("");
    let complete_href = filter_url("complete");
    let error_href = filter_url("error");
    let interrupted_href = filter_url("interrupted");

    let pagination = Pagination::new(
        &mut rows,
        TURNS_PER_PAGE,
        boundary.as_ref(),
        |row| (row.started_at, row.request_id.as_str()),
        |cursor| {
            page_url(
                "/requests",
                [
                    ("outcome", outcome_str),
                    ("protocol", protocol_val.as_str()),
                    ("model", model_val.as_str()),
                    ("session", session_val.as_str()),
                    ("status", status_str.as_str()),
                ]
                .into_iter()
                .filter(|(_, v)| !v.is_empty()),
                cursor,
            )
        },
    );

    let cache_pct = cache_hit_label(usage.prompt_tokens(), usage.cache_read_tokens);
    let has_filters = !outcome_str.is_empty()
        || !protocol_val.is_empty()
        || !model_val.is_empty()
        || !session_val.is_empty()
        || !status_str.is_empty();

    Ok(document(
        cx,
        "Requests",
        None,
        view! {
            (topbar(cx, "requests", None).boxed())
            <section class="kpi-grid" aria-label="Request summary">
                <div class="kpi-card">
                    <span class="kpi-label">"Requests"</span>
                    <strong class="kpi-value">(usage.requests)</strong>
                    <span class="kpi-sub">(usage.complete) " complete"</span>
                </div>
                <div class="kpi-card">
                    <span class="kpi-label">"Input tokens"</span>
                    <strong class="kpi-value text-metric-in">(compact_number(usage.prompt_tokens()))</strong>
                    <span class="kpi-sub">
                        if let Some(pct) = &cache_pct { (pct) " cached" } else { "No cache data" }
                    </span>
                </div>
                <div class="kpi-card">
                    <span class="kpi-label">"Output tokens"</span>
                    <strong class="kpi-value text-metric-out">(compact_number(usage.output_tokens))</strong>
                    <span class="kpi-sub">
                        if let Some(r) = usage.reasoning_tokens { (compact_number(Some(r))) " reasoning" } else { "—" }
                    </span>
                </div>
                <div class="kpi-card">
                    <span class="kpi-label">"Total cost"</span>
                    <strong class="kpi-value text-metric-cost">(cost_label(Some(&usage.cost)))</strong>
                    <span class="kpi-sub">(usage.cost.complete) " priced"</span>
                </div>
                <div class="kpi-card">
                    <span class="kpi-label">"Error rate"</span>
                    <strong class=(if usage.errors > 0 { "kpi-value text-failure" } else { "kpi-value text-success" })>
                        (error_rate(usage.errors, usage.requests))
                    </strong>
                    <span class="kpi-sub">(usage.errors) " failed requests"</span>
                </div>
            </section>

            <form action="/requests" class="filter-bar" aria-label="Filter requests">
                <div class="filter-pills">
                    <a class="filter-pill" href=(&all_href) if outcome.is_none() {aria-current="true"}>"All"</a>
                    <a class="filter-pill" href=(&complete_href) if outcome == Some(Outcome::Complete) {aria-current="true"}>"Complete"</a>
                    <a class="filter-pill" href=(&error_href) if outcome == Some(Outcome::Error) {aria-current="true"}>"Errors"</a>
                    <a class="filter-pill" href=(&interrupted_href) if outcome == Some(Outcome::Interrupted) {aria-current="true"}>"Interrupted"</a>
                </div>
                <details class="advanced" if !protocol_val.is_empty() || !model_val.is_empty() || !session_val.is_empty() || status.is_some() { open="open" }>
                <summary>"Filters"</summary>
                <div class="filter-fields">
                <input type="text" class="filter-input w-36" name="model" value=(&model_val) placeholder="Model…" aria-label="Filter by model">
                <input type="text" class="filter-input w-32" name="protocol" value=(&protocol_val) placeholder="Protocol…" aria-label="Filter by protocol">
                <input type="text" class="filter-input w-36" name="session" value=(&session_val) placeholder="Session ID…" aria-label="Filter by session ID">
                <input type="number" min="100" max="599" class="filter-input w-24" name="status" value=(&status_str) placeholder="Status" aria-label="Filter by HTTP status">
                if !outcome_str.is_empty() {
                    <input type="hidden" name="outcome" value=(outcome_str)>
                }
                <button class="btn" type="submit">"Apply"</button>
                </div>
                </details>
                if has_filters {
                    <a class="btn btn-ghost" href="/requests">"Reset"</a>
                }
            </form>

            <div class="table-card">
                <table class="data-table" aria-label="Boundary requests">
                    <thead>
                        <tr>
                            <th scope="col">"Model & route"</th>
                            <th scope="col">"Request / Session"</th>
                            <th scope="col">"Status & signals"</th>
                            <th scope="col">"Tokens"</th>
                            <th scope="col">"Duration"</th>
                            <th scope="col">"Cost"</th>
                            <th scope="col">"Started"</th>
                        </tr>
                    </thead>
                    <tbody>
                        if rows.is_empty() {
                            <tr><td colspan="7"><p class="table-empty">"No matching requests recorded. " if has_filters { <a class="trace-link" href="/requests">"Clear filters"</a> }</p></td></tr>
                        }
                        for row in &rows {
                            let req_href = url("/request", [("id", row.request_id.as_str())]);
                            let prompt_toks = usage_prompt_tokens(&row.usage);
                            let out_toks = row.usage.output_tokens.map(u128::from);
                            let row_cache = cache_hit_label(prompt_toks, row.usage.cached_input_tokens.map(u128::from));
                            <tr
                                if row.outcome == Outcome::Error { data-error="true" }
                                if row.outcome == Outcome::Interrupted || row.has_translation_warnings { data-warning="true" }>
                                <td>
                                    <div class="font-medium text-ink">
                                        <a class="row-link" href=(&req_href)>(row.model.as_deref().unwrap_or("Unknown model"))</a>
                                        if let Some(up) = &row.upstream_model && row.model.as_deref() != Some(up.as_str()) {
                                            <span class="text-muted">" → " (up)</span>
                                        }
                                    </div>
                                    <div class="mt-0.5 flex flex-wrap items-center gap-1.5 font-mono text-[11px] text-muted">
                                        if let Some(proto) = &row.protocol {
                                            <span>
                                                (proto)
                                                if let Some(up) = &row.upstream_protocol && up != proto {
                                                    " → " (up)
                                                }
                                            </span>
                                        }
                                        if let Some(op) = &row.operation {
                                            <span>"· " (op)</span>
                                        }
                                    </div>
                                </td>
                                <td>
                                    <a class="table-id-link" href=(&req_href) title=(&row.request_id)>(&row.request_id)</a>
                                    if let Some(sid) = &row.session_id {
                                        <a class="table-sub hover:text-accent" title=(sid) href=(url("/session", [("id", sid.as_str()), ("call", row.request_id.as_str())]))>(sid)</a>
                                    } else {
                                        <span class="table-sub">"No session"</span>
                                    }
                                </td>
                                <td>
                                    <div class="flex flex-wrap items-center gap-1">
                                        (outcome_pill(cx, row.outcome, row.status).boxed())
                                        if row.has_translation_warnings {
                                            <span class="pill pill-warning" title="Translation warnings recorded">(row.diagnostic_count) " warn"</span>
                                        } else if row.diagnostic_count > 0 {
                                            <span class="pill" title="Translation diagnostics">(row.diagnostic_count) " diag"</span>
                                        }
                                        if !row.has_call {
                                            <span class="pill" title="No normalized transcript call captured">"log-only"</span>
                                        }
                                    </div>
                                </td>
                                <td data-label="Tokens" class="font-mono text-xs">
                                    <span>(compact_number(prompt_toks)) " / " (compact_number(out_toks))</span>
                                    if let Some(pct) = &row_cache {
                                        <span class="block text-[11px] text-muted">(pct) " cached"</span>
                                    }
                                </td>
                                <td data-label="Duration" class="font-mono text-xs text-secondary">(compact_duration(row.duration_ns))</td>
                                <td data-label="Cost" class="font-mono text-xs text-secondary">(cost_label(row.cost.as_ref()))</td>
                                <td>(recorded_time(cx, row.started_at, true).boxed())</td>
                            </tr>
                        }
                    </tbody>
                </table>
            </div>
            (pagination.controls(cx).boxed())
        },
    ))
}

#[page("/request")]
pub(super) async fn request_detail_page(cx: &Cx) -> Result<impl View> {
    let RequestIdQuery { id } = query(cx)?;
    identifier(&id)?;
    let viewer = context::<Viewer>(cx);
    let Some((req, attempts)) = viewer.request_metadata(&id).await? else {
        return Err(not_found().into());
    };
    let bodies = viewer.store.request_bodies(OWNER, &id).await?;
    let session_link = req.conversation.as_ref().map(|c| {
        url(
            "/session",
            [
                ("id", c.conversation.as_str()),
                ("call", req.request_id.as_str()),
            ],
        )
    });

    Ok(document(
        cx,
        format!("Request {}", req.request_id),
        Some(EXPLORER_SCRIPT),
        view! {
            (topbar(cx, "requests", None).boxed())
            <div class="flex flex-wrap items-center justify-between gap-3">
                <div class="space-y-1">
                    <div class="flex items-center gap-2">
                        <a class="back-link" href="/requests">"← Requests"</a>
                        if let Some(ref href) = session_link {
                            <span class="text-edge-strong">"·"</span>
                            <a class="trace-link text-xs" href=(href)>"Open in Session Workbench ↗"</a>
                        }
                    </div>
                    <div class="flex flex-wrap items-center gap-2">
                        <h1 class="font-mono text-base font-semibold text-ink wrap-anywhere">(&req.request_id)</h1>
                        <button type="button" class="copy-btn" data-copy=(&req.request_id)>"Copy ID"</button>
                        (outcome_pill(cx, req.event.outcome, req.event.http.status).boxed())
                    </div>
                </div>
            </div>

            <div class="grid gap-8 lg:grid-cols-2 border-t border-edge pt-6">
                <section class="space-y-4">
                    <h2 class="text-xs font-medium uppercase tracking-wider text-muted">"Boundary & Wire Exchanges"</h2>
                    (boundary_panel(cx, &req, &attempts, &bodies).boxed())
                </section>
                <section class="space-y-4">
                    <h2 class="text-xs font-medium uppercase tracking-wider text-muted">"Diagnostics & Provenance"</h2>
                    (diagnostics_panel(cx, &req, &attempts).boxed())
                </section>
            </div>
        },
    ))
}

pub(super) fn outcome_pill(cx: &Cx, outcome: Outcome, status: Option<u16>) -> impl View + use<> {
    let class = match outcome {
        Outcome::Complete => "pill pill-success",
        Outcome::Error => "pill pill-failure",
        Outcome::Interrupted => "pill pill-warning",
    };
    let label = status.map_or_else(
        || outcome.as_str().to_owned(),
        |code| format!("{code} · {}", outcome.as_str()),
    );
    let cx = cx.clone();
    view! { <span class=(class)>(label)</span> }
}

pub(super) fn boundary_panel<'a>(
    cx: &'a Cx,
    req: &'a RequestLog,
    attempts: &'a [AttemptLog],
    bodies: &'a BTreeMap<Option<u32>, BodyAvailability>,
) -> impl View + 'a {
    let client_bodies = bodies.get(&None).copied();
    view! {
        <div class="space-y-4">
            <div class="attempt-card">
                <div class="attempt-head">
                    <strong class="text-ink">"Client Boundary"</strong>
                    <div class="flex flex-wrap items-center gap-1.5">
                        if let Some(proto) = &req.event.protocol {
                            <span class="pill">(proto)</span>
                        }
                        (outcome_pill(cx, req.event.outcome, req.event.http.status).boxed())
                        <span class="pill">(compact_duration(req.event.duration_ns))</span>
                    </div>
                </div>
                (event_summary(cx, &req.event).boxed())
                if let Some(ref reason) = req.raw_omission {
                    <p class="text-xs text-warning">"Raw body omitted: " (reason)</p>
                }
                (body_controls(cx, &req.request_id, None, client_bodies).boxed())
                (headers_disclosure(cx, "Client request headers", req.event.http.request_headers.as_deref()).boxed())
                (headers_disclosure(cx, "Client response headers", req.event.http.response_headers.as_deref()).boxed())
            </div>

            <div class="space-y-2.5">
                <h4 class="text-[11px] font-semibold uppercase tracking-wider text-muted">
                    "Upstream Attempts (" (attempts.len()) ")"
                </h4>
                if attempts.is_empty() {
                    <p class="text-xs text-muted">"No upstream attempts recorded."</p>
                }
                for attempt in attempts {
                    let att_bodies = bodies.get(&Some(attempt.ordinal)).copied();
                    <div class="attempt-card">
                        <div class="attempt-head">
                            <strong class="font-mono text-ink">"Attempt #" (attempt.ordinal)</strong>
                            <div class="flex flex-wrap items-center gap-1.5">
                                if let Some(provider) = &attempt.event.provider {
                                    <span class="pill">(provider)</span>
                                }
                                if let Some(proto) = &attempt.event.protocol {
                                    <span class="pill">(proto)</span>
                                }
                                (outcome_pill(cx, attempt.event.outcome, attempt.event.http.status).boxed())
                                <span class="pill">(compact_duration(attempt.event.duration_ns))</span>
                            </div>
                        </div>
                        (event_summary(cx, &attempt.event).boxed())
                        if attempt.sent_tier.is_some() || attempt.usage_incomplete {
                            <div class="flex flex-wrap gap-1.5">
                                if let Some(tier) = &attempt.sent_tier {
                                    <span class="pill">"tier: " (tier)</span>
                                }
                                if attempt.usage_incomplete {
                                    <span class="pill pill-warning">"usage incomplete"</span>
                                }
                            </div>
                        }
                        if let Some(ref est) = attempt.estimate {
                            <details>
                                <summary class="text-xs text-muted hover:text-ink" title=(&est.source)>
                                    "Cost breakdown · " (&est.provider) " / " (&est.model) " (" (short_source(&est.source)) ")"
                                    if est.partial { " · partial" }
                                </summary>
                                <div class="mt-2 space-y-1">
                                    <table class="kv-table">
                                        for rate in &est.applied {
                                            <tr>
                                                <td>(&rate.bucket) if rate.inferred_lifetime { " (inferred)" }</td>
                                                <td>(rate.tokens) " tokens"</td>
                                            </tr>
                                        }
                                    </table>
                                </div>
                            </details>
                        }
                        if let Some(ref reason) = attempt.raw_omission {
                            <p class="text-xs text-warning">"Raw body omitted: " (reason)</p>
                        }
                        (body_controls(cx, &req.request_id, Some(attempt.ordinal), att_bodies).boxed())
                        (headers_disclosure(cx, "Upstream request headers", attempt.event.http.request_headers.as_deref()).boxed())
                        (headers_disclosure(cx, "Upstream response headers", attempt.event.http.response_headers.as_deref()).boxed())
                    </div>
                }
            </div>
        </div>
    }
}

pub(super) fn diagnostics_panel<'a>(
    cx: &'a Cx,
    req: &'a RequestLog,
    attempts: &'a [AttemptLog],
) -> impl View + 'a {
    let translated = attempts.iter().any(|a| {
        a.event.protocol.is_some()
            && req.event.protocol.is_some()
            && a.event.protocol != req.event.protocol
    });
    let same_protocol = req.event.protocol.is_some()
        && !attempts.is_empty()
        && attempts
            .iter()
            .all(|a| a.event.protocol == req.event.protocol);
    view! {
        <div class="space-y-3">
            <div class="flex flex-wrap items-center gap-2 text-xs">
                if translated {
                    <span class="pill pill-accent">"Translated across protocols"</span>
                } else if same_protocol {
                    <span class="pill">"Same protocol"</span>
                }
                if req.event.streaming {
                    <span class="pill">"Streaming"</span>
                }
                if let Some(end) = req.event.stream_end {
                    <span class="pill">"Stream end: " (stream_end_label(end))</span>
                }
                if let Some(ref reason) = req.transcript_omission {
                    <span class="pill pill-warning">"Transcript omitted: " (reason)</span>
                }
            </div>

            if req.diagnostics.is_empty() {
                <p class="text-xs text-muted">"No translation diagnostics recorded for this request."</p>
            } else {
                <div class="space-y-2">
                    for diag in &req.diagnostics {
                        (diagnostic_card(cx, diag).boxed())
                    }
                </div>
            }
        </div>
    }
}

fn diagnostic_card<'a>(cx: &'a Cx, diag: &'a Diagnostic) -> impl View + 'a {
    let sev = match diag.severity {
        DiagnosticSeverity::Info => "info",
        _ => "warning",
    };
    let kind_label = match diag.kind {
        DiagnosticKind::Dropped => "dropped",
        DiagnosticKind::Approximated => "approximated",
        DiagnosticKind::Synthesized => "synthesized",
        DiagnosticKind::Fallback => "fallback",
        _ => "changed",
    };
    view! {
        <div class="diag-item" data-severity=(sev)>
            <div class="flex flex-wrap items-center gap-1.5">
                <span class=(if sev == "info" { "pill" } else { "pill pill-warning" })>(kind_label)</span>
                <span class="pill">(diag.stage.as_str())</span>
                <span class="pill">(diag.protocol.as_str())</span>
                <code class="font-mono text-[11px] text-ink">(&diag.path)</code>
            </div>
            <p class="text-xs text-secondary">(&diag.message)</p>
        </div>
    }
}

fn event_summary<'a>(cx: &'a Cx, event: &'a RequestCompletion) -> impl View + 'a {
    let method_url = match (&event.http.method, &event.http.url) {
        (Some(m), Some(u)) => Some(format!("{m} {u}")),
        (None, Some(u)) => Some(u.clone()),
        _ => None,
    };
    view! {
        <dl class="x-metrics">
            if let Some(ref req_line) = method_url {
                <dt>"Endpoint"</dt><dd class="truncate" title=(req_line)>(req_line)</dd>
            }
            if let Some(model) = &event.model {
                <dt>"Model"</dt><dd>(model)</dd>
            }
            if let Some(resp_model) = &event.response_model && event.model.as_deref() != Some(resp_model.as_str()) {
                <dt>"Resolved model"</dt><dd>(resp_model)</dd>
            }
            if let Some(cost) = &event.cost {
                <dt>"Cost"</dt><dd>(cost_label(Some(cost)))</dd>
            }
            if let Some(ttft) = event.time_to_first_token_ns {
                <dt>"Time to first token"</dt><dd>(compact_duration(ttft))</dd>
            }
            if let Some(tpot) = event.time_per_output_token_ns {
                <dt>"Time / output token"</dt><dd>(compact_duration(tpot))</dd>
            }
            if let Some(err) = &event.error {
                <dt>"Error category"</dt><dd class="text-failure">(err)</dd>
            }
            if let Some(tier) = &event.service_tier {
                <dt>"Service tier"</dt><dd>(tier)</dd>
            }
        </dl>
    }
}

fn body_controls<'a>(
    cx: &'a Cx,
    request_id: &'a str,
    attempt: Option<u32>,
    availability: Option<BodyAvailability>,
) -> impl View + 'a {
    let has_req = availability.is_some_and(|b| b.request);
    let has_resp = availability.is_some_and(|b| b.response);
    view! {
        if has_req || has_resp {
            <div class="space-y-2">
                <div class="flex flex-wrap items-center gap-2">
                    if has_req {
                        <button type="button" class="btn btn-sm"
                            data-body-url=(payload::body_url(request_id, attempt, "request", false))
                            data-body-dl=(payload::body_url(request_id, attempt, "request", true))
                            data-body-label="Request body">
                            "Load request body"
                        </button>
                    }
                    if has_resp {
                        <button type="button" class="btn btn-sm"
                            data-body-url=(payload::body_url(request_id, attempt, "response", false))
                            data-body-dl=(payload::body_url(request_id, attempt, "response", true))
                            data-body-label="Response body">
                            "Load response body"
                        </button>
                    }
                </div>
                <div class="body-viewer" hidden="hidden"></div>
            </div>
        }
    }
}

fn headers_disclosure<'a>(
    cx: &'a Cx,
    label: &'static str,
    headers: Option<&'a [HttpHeader]>,
) -> impl View + 'a {
    view! {
        if let Some(list) = headers && !list.is_empty() {
            <details>
                <summary class="text-xs text-muted hover:text-ink">(label) " (" (list.len()) ")"</summary>
                <table class="kv-table mt-1.5">
                    for h in list {
                        <tr><td>(&h.name)</td><td>(&h.value)</td></tr>
                    }
                </table>
            </details>
        }
    }
}

const fn stream_end_label(end: StreamEnd) -> &'static str {
    match end {
        StreamEnd::Complete => "complete",
        StreamEnd::ClientCancelled => "client_cancelled",
        StreamEnd::UpstreamTruncated => "upstream_truncated",
        StreamEnd::ProviderError => "provider_error",
        StreamEnd::ObservationIncomplete => "observation_incomplete",
    }
}

fn short_source(source: &str) -> String {
    if let Some((prefix, hash)) = source.split_once("@sha256:")
        && hash.len() > 10
    {
        return format!("{prefix}@sha256:{}…", &hash[..10]);
    }
    source.to_owned()
}

fn error_rate(errors: u64, total: u64) -> String {
    if total == 0 {
        return "0%".to_owned();
    }
    let tenths = (u128::from(errors) * 1_000 + u128::from(total) / 2) / u128::from(total);
    if tenths.is_multiple_of(10) {
        format!("{}%", tenths / 10)
    } else {
        format!("{}.{}%", tenths / 10, tenths % 10)
    }
}
