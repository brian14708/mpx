use std::collections::BTreeMap;

use mpx_atif::v2::TrajectoryWithSteps;
use mpx_graph::{CallOutcome, CallRecord, Locator};
use mpx_protocol::ContentBlock;
use mpx_store::{AttemptLog, BodyAvailability, RequestLog};
use topcoat::{
    context::Cx,
    view::{View, ViewExt, view},
};

use super::{Model, Selection, evidence, link, locator, navigation, outcome, pretty};
use crate::trace::web::{
    cache_hit_label, compact_duration, compact_duration_ms, format_usd, requests,
};

pub(super) struct BoundaryData {
    pub(super) request: RequestLog,
    pub(super) attempts: Vec<AttemptLog>,
    pub(super) bodies: BTreeMap<Option<u32>, BodyAvailability>,
}

pub(super) fn linked_call_id(
    t: &TrajectoryWithSteps,
    index: Option<usize>,
    q: &Selection,
) -> Option<String> {
    if let Some(id) = q.call.as_deref() {
        return Some(id.to_owned());
    }
    let step = index.map(|i| &t.steps[i]);
    let action = step.and_then(|s| {
        s.actions
            .iter()
            .find(|a| Some(&a.action_id) == q.action.as_ref())
    });
    if let Some(loc) = action.and_then(|a| locator(&a.extensions, "call_locator")) {
        return Some(loc.call_id().to_owned());
    }
    step.and_then(|s| evidence(&s.extensions, "call_id"))
        .or_else(|| {
            step.is_none()
                .then(|| evidence(&t.trajectory.extensions, "tip_call_id"))
                .flatten()
        })
        .map(str::to_owned)
}

fn adjacent(
    model: &Model,
    t: &TrajectoryWithSteps,
    index: Option<usize>,
    q: &Selection,
) -> [Option<String>; 2] {
    let calls = q.tab.as_deref() == Some("calls");
    let position = if calls {
        model
            .calls
            .iter()
            .position(|id| Some(id) == q.call.as_ref())
    } else {
        index
    };
    [-1, 1].map(|offset| {
        let i = position?.checked_add_signed(offset)?;
        let mut path = if calls {
            navigation::call_url(model, q, model.calls.get(i)?)
        } else {
            let step = t.steps.get(i)?;
            link(
                model.id(),
                &t.trajectory_id,
                step.step_id,
                None,
                q.call
                    .as_ref()
                    .and_then(|_| evidence(&step.extensions, "call_id")),
            )
        };
        match q.pane.as_deref() {
            Some("boundary") => path.push_str("&pane=boundary"),
            Some("diagnostics") => path.push_str("&pane=diagnostics"),
            Some("raw") => path.push_str("&pane=raw"),
            _ => {}
        }
        if q.raw.as_deref() == Some("1") {
            path.push_str("&raw=1");
        }
        Some(path)
    })
}

fn atif_url(model: &Model, t: &TrajectoryWithSteps, q: &Selection) -> Option<String> {
    if q.tab.as_deref() == Some("calls") {
        let src = model.sources.get(q.call.as_ref()?)?.first()?;
        return Some(link(
            model.id(),
            &model.doc.trajectories[src.trajectory].trajectory_id,
            src.step,
            src.action.as_deref(),
            None,
        ));
    }
    Some(link(
        model.id(),
        &t.trajectory_id,
        q.step,
        q.action.as_deref(),
        None,
    ))
}

#[allow(clippy::too_many_lines)]
pub(super) fn panel<'a>(
    cx: &'a Cx,
    model: &'a Model,
    t: &'a TrajectoryWithSteps,
    index: Option<usize>,
    q: &'a Selection,
    boundary: Option<&'a BoundaryData>,
) -> impl View + 'a {
    let step = index.map(|i| &t.steps[i]);
    let action = step.and_then(|s| {
        s.actions
            .iter()
            .find(|a| Some(&a.action_id) == q.action.as_ref())
    });
    let invocation = action.and_then(|a| locator(&a.extensions, "call_locator"));
    let result = action.and_then(|a| locator(&a.extensions, "result_locator"));
    let source = invocation
        .as_ref()
        .map(Locator::call_id)
        .or_else(|| step.and_then(|s| evidence(&s.extensions, "call_id")))
        .or_else(|| {
            step.is_none()
                .then(|| evidence(&t.trajectory.extensions, "tip_call_id"))
                .flatten()
        })
        .map(str::to_owned);
    let active_call_id = q
        .call
        .clone()
        .or_else(|| source.clone())
        .or_else(|| result.as_ref().map(|loc| loc.call_id().to_owned()));

    let base = atif_url(model, t, q);
    let [prev, next] = adjacent(model, t, index, q);
    let calls_tab = q.tab.as_deref() == Some("calls");
    let target = move |id: &str, pane: Option<&str>| {
        let mut path = link(
            model.id(),
            &t.trajectory_id,
            q.step,
            q.action.as_deref(),
            Some(id),
        );
        if calls_tab {
            path.push_str("&tab=calls");
        }
        if let Some(p) = pane {
            path.push_str("&pane=");
            path.push_str(p);
        }
        path
    };

    let pane = if q.raw.as_deref() == Some("1") || q.pane.as_deref() == Some("raw") {
        "raw"
    } else if q.pane.as_deref() == Some("boundary") {
        "boundary"
    } else if q.pane.as_deref() == Some("diagnostics") {
        "diagnostics"
    } else if q.call.is_some() {
        "call"
    } else {
        "overview"
    };

    let raw_href = q.call.as_deref().map_or_else(
        || {
            base.as_deref()
                .map_or_else(String::new, |b| format!("{b}&raw=1"))
        },
        |id| format!("{}&raw=1", target(id, None)),
    );
    let diag_count = boundary.map_or(0, |b| b.request.diagnostics.len());

    view! {
        <div class="inspect-head">
            <h2 tabindex="-1">"Inspector"</h2>
            <div class="flex items-center gap-1.5">
                if let Some(path) = prev {
                    <a class="btn btn-sm" data-offset="-1" data-inspect-link="true" href=(path) aria-label=(if calls_tab { "Previous call" } else { "Previous step" })>"← Prev"</a>
                }
                if let Some(path) = next {
                    <a class="btn btn-sm" data-offset="1" data-inspect-link="true" href=(path) aria-label=(if calls_tab { "Next call" } else { "Next step" })>"Next →"</a>
                }
                <button type="button" class="btn btn-sm btn-ghost" data-inspect-wide="true" title="Toggle wide inspector">"Wide"</button>
                <button type="button" class="btn btn-sm btn-ghost" data-inspect-close="true" aria-label="Close inspector">"✕"</button>
            </div>
        </div>
        <nav class="inspect-tabs" aria-label="Inspector sections">
            if let Some(path) = &base {
                <a data-inspect-link="true" href=(path) if pane == "overview" { aria-current="page" }>"Overview"</a>
            }
            if let Some(ref id) = active_call_id {
                <a data-inspect-link="true" href=(target(id, None)) if pane == "call" { aria-current="page" }>"Model call"</a>
                <a data-inspect-link="true" href=(target(id, Some("boundary"))) if pane == "boundary" { aria-current="page" }>"Boundary"</a>
                <a data-inspect-link="true" href=(target(id, Some("diagnostics"))) if pane == "diagnostics" { aria-current="page" }>
                    "Diagnostics"
                    if diag_count > 0 {
                        <span class="ml-1 pill pill-warning">(diag_count)</span>
                    }
                </a>
            }
            if !raw_href.is_empty() {
                <a data-inspect-link="true" href=(raw_href) if pane == "raw" { aria-current="page" }>"Raw"</a>
            }
        </nav>
        <div class="inspect-body">
            if pane == "boundary" {
                if let Some(b) = boundary {
                    (requests::boundary_panel(cx, &b.request, &b.attempts, &b.bodies).boxed())
                } else {
                    <p class="text-xs text-muted">"Boundary metadata is unavailable for this item."</p>
                }
            } else if pane == "diagnostics" {
                if let Some(b) = boundary {
                    (requests::diagnostics_panel(cx, &b.request, &b.attempts).boxed())
                } else {
                    <p class="text-xs text-muted">"No boundary diagnostics available for this item."</p>
                }
            } else if let Some(id) = &q.call {
                if let Some(record) = model.graph().call(id) {
                    if pane == "raw" {
                        (json_box(cx, "Model call record", pretty(&record)).boxed())
                    } else {
                        (call_view(cx, model, &record, q, boundary).boxed())
                    }
                } else if let Some(b) = boundary {
                    if pane == "raw" {
                        (json_box(cx, "Request log", pretty(&b.request)).boxed())
                    } else {
                        (requests::boundary_panel(cx, &b.request, &b.attempts, &b.bodies).boxed())
                    }
                } else {
                    <p class="text-xs text-muted">"This model call is unavailable."</p>
                }
            } else if pane == "raw" {
                (json_box(
                    cx,
                    "Raw JSON",
                    match (action, step) {
                        (Some(a), _) => pretty(a),
                        (_, Some(s)) => pretty(s),
                        _ => pretty(&t.trajectory),
                    },
                ).boxed())
            } else {
                <div class="inspect-section">
                    <div class="flex flex-wrap items-center justify-between gap-2">
                        <h3 class="text-sm font-semibold text-ink">
                            (action.map_or_else(
                                || step.map_or_else(
                                    || "Branch overview".to_owned(),
                                    |s| format!("Step {} · {}", s.step_id.unwrap_or_default(), s.source),
                                ),
                                |a| a.name.clone().unwrap_or_else(|| "Tool".into()),
                            ))
                        </h3>
                        <span class="pill" title=(&t.trajectory_id)>(&model.branch(t).label)</span>
                    </div>
                    <div class="flex flex-wrap items-center gap-2 text-xs">
                        if let Some(id) = &source && invocation.is_some() {
                            <a class="trace-link" data-inspect-link="true" title=(id) href=(target(id, None))>"Tool request" (call_number(model, id))</a>
                        }
                        if let Some(loc) = &result {
                            <a class="trace-link" data-inspect-link="true" title=(loc.call_id()) href=(target(loc.call_id(), None))>"Tool result" (call_number(model, loc.call_id()))</a>
                        }
                        if source.is_none() && result.is_none() {
                            <span class="text-muted">"No linked model call."</span>
                        }
                    </div>
                </div>

                if let Some(a) = action {
                    if let Some(args) = &a.arguments {
                        <div class="inspect-section">
                            <h4>"Arguments"</h4>
                            (json_box(cx, "JSON", pretty(args)).boxed())
                        </div>
                    }
                    if !a.output.is_empty() {
                        <div class="inspect-section">
                            <h4>"Result"</h4>
                            (json_box(cx, "Output", pretty(&a.output)).boxed())
                        </div>
                    }
                } else if let Some(s) = step {
                    <div class="inspect-section">
                        <div class="flex flex-wrap items-center gap-1.5 text-xs">
                            if let Some(name) = s.model.as_ref().and_then(|m| m.name.as_ref()) {
                                <span class="pill">(name)</span>
                            }
                            if let Some(reason) = &s.stop_reason {
                                <span class="pill">"stop: " (reason)</span>
                            }
                            if let Some(time) = &s.start_time {
                                <span class="font-mono text-[11px] text-muted">(time)</span>
                            }
                        </div>
                        if let Some(m) = &s.metrics {
                            <h4>"Metrics"</h4>
                            (metrics_grid(
                                cx,
                                [
                                    m.input_tokens,
                                    m.output_tokens,
                                    m.cache_read_tokens,
                                    m.cache_write_tokens,
                                    m.reasoning_tokens,
                                ],
                                m.duration_ms,
                                m.time_to_first_token_ms,
                                m.cost_usd,
                                m.cost_source.as_deref(),
                            ).boxed())
                        }
                    </div>
                    if !s.actions.is_empty() {
                        <div class="inspect-section">
                            <h4>"Tool actions (" (s.actions.len()) ")"</h4>
                            <div class="flex flex-wrap gap-1.5">
                                for a in &s.actions {
                                    <a class=(if a.errored == Some(true) { "pill pill-failure" } else { "pill pill-tool" })
                                        data-inspect-link="true"
                                        href=(link(model.id(), &t.trajectory_id, s.step_id, Some(&a.action_id), None))>
                                        (a.name.as_deref().unwrap_or(&a.action_id))
                                    </a>
                                }
                            </div>
                        </div>
                    }
                    <div class="inspect-section">
                        <details>
                            <summary class="text-xs font-medium text-muted hover:text-ink">"Step content JSON"</summary>
                            <div class="mt-2">(json_box(cx, "Content", pretty(&s.content)).boxed())</div>
                        </details>
                    </div>
                } else {
                    if let Some(agent) = &t.trajectory.agent {
                        <div class="inspect-section">
                            <h4>"Agent & Model"</h4>
                            <dl class="x-metrics">
                                if let Some(name) = &agent.name {
                                    <dt>"Agent"</dt><dd>(name)</dd>
                                }
                                if let Some(name) = agent.model.as_ref().and_then(|m| m.name.as_ref()) {
                                    <dt>"Model"</dt><dd>(name)</dd>
                                }
                            </dl>
                        </div>
                    }
                    if let Some(m) = &t.trajectory.final_metrics {
                        <div class="inspect-section">
                            <h4>"Branch metrics"</h4>
                            (metrics_grid(
                                cx,
                                [
                                    m.total_input_tokens,
                                    m.total_output_tokens,
                                    m.total_cache_read_tokens,
                                    m.total_cache_write_tokens,
                                    m.total_reasoning_tokens,
                                ],
                                m.total_duration_ms,
                                None,
                                m.total_cost_usd,
                                m.cost_source.as_deref(),
                            ).boxed())
                        </div>
                    }
                    if let Some(s) = model.doc.sessions.first() {
                        <div class="inspect-section">
                            <details>
                                <summary class="text-xs font-medium text-muted hover:text-ink">"Session metadata JSON"</summary>
                                <div class="mt-2">(json_box(cx, "Session", pretty(s)).boxed())</div>
                            </details>
                        </div>
                    }
                }
            }
        </div>
    }
}

fn json_box(cx: &Cx, title: &'static str, text: String) -> impl View + use<> {
    let cx = cx.clone();
    view! {
        <div class="code-box">
            <div class="code-box-head">
                <span>(title)</span>
                <button type="button" class="copy-btn" data-copy-pre="true">"Copy"</button>
            </div>
            <pre data-json="true">(text)</pre>
        </div>
    }
}

fn metrics_grid<'a>(
    cx: &'a Cx,
    tokens: [Option<u64>; 5],
    duration_ms: Option<f64>,
    ttft_ms: Option<f64>,
    cost: Option<f64>,
    source: Option<&'a str>,
) -> impl View + 'a {
    // ATIF input tokens already include cache reads and writes.
    let cache_pct = cache_hit_label(tokens[0].map(u128::from), tokens[2].map(u128::from));
    view! {
        <dl class="x-metrics">
            for (label, value) in ["Input tokens", "Output tokens", "Cache read", "Cache write", "Reasoning"].into_iter().zip(tokens) {
                if let Some(count) = value {
                    <dt>(label)</dt><dd>(count)</dd>
                }
            }
            if let Some(pct) = cache_pct {
                <dt>"Cache hit"</dt><dd class="text-metric-cache">(pct)</dd>
            }
            if let Some(ms) = ttft_ms {
                <dt>"First token"</dt><dd>(compact_duration_ms(ms))</dd>
            }
            if let Some(ms) = duration_ms {
                <dt>"Duration"</dt><dd>(compact_duration_ms(ms))</dd>
            }
            if let Some(usd) = cost {
                <dt>"Cost" if let Some(src) = source { " (" (src) ")" }</dt>
                <dd class="text-metric-cost">(format_usd(usd))</dd>
            }
        </dl>
    }
}

fn call_number(model: &Model, id: &str) -> String {
    model
        .call_ordinal(id)
        .map_or_else(String::new, |n| format!(" · Call #{n}"))
}

#[allow(clippy::too_many_lines)]
fn call_view<'a>(
    cx: &'a Cx,
    model: &'a Model,
    c: &'a CallRecord,
    q: &'a Selection,
    boundary: Option<&'a BoundaryData>,
) -> impl View + 'a {
    let sources = model.sources.get(&c.id).map_or(&[][..], Vec::as_slice);
    let transport = model
        .session
        .conversation
        .transcript
        .call_metrics()
        .get(&c.id);
    let ordinal = model.call_ordinal(&c.id);
    view! {
        <div class="inspect-section">
            <div class="flex flex-wrap items-center justify-between gap-2">
                <h3 class="font-mono text-sm font-semibold text-ink" title=(&c.id)>
                    "Model call #" (ordinal.map_or_else(|| c.sequence.to_string(), |n| n.to_string()))
                </h3>
                <button type="button" class="copy-btn" data-copy=(&c.id)>"Copy ID"</button>
            </div>
            <div class="flex flex-wrap items-center gap-1.5 text-xs">
                <span class="pill">(&c.request.model)</span>
                <span class=(match outcome(c) {
                    "Complete" => "pill pill-success",
                    "Error" => "pill pill-failure",
                    "Interrupted" => "pill pill-warning",
                    _ => "pill",
                })>(outcome(c))</span>
                if let Some(m) = transport {
                    if let Some(ns) = m.duration_ns {
                        <span class="pill">(compact_duration(ns))</span>
                    }
                    if let Some(cost) = m.cost_usd {
                        <span class="pill pill-accent">(format_usd(cost))</span>
                    }
                }
                if let Some(b) = boundary {
                    if b.attempts.len() > 1 {
                        <span class="pill pill-warning">(b.attempts.len()) " attempts"</span>
                    }
                    if !b.request.diagnostics.is_empty() {
                        <span class="pill pill-warning">(b.request.diagnostics.len()) " diag"</span>
                    }
                }
            </div>
            if let Some(agent) = &c.agent {
                <p class="text-xs text-secondary">(agent)</p>
            }
            if let Some(ua) = &c.user_agent {
                <p class="font-mono text-[11px] text-muted truncate" title=(ua)>(ua)</p>
            }
        </div>

        for src in sources {
            if src.action == q.action
                && src.step == q.step
                && q.trajectory.as_ref() == Some(&model.doc.trajectories[src.trajectory].trajectory_id)
                && let Some(loc) = &src.locator
            {
                <div class="inspect-section">
                    <div class="x-highlight">
                        <span class="text-[11px] font-semibold text-accent">(src.label)</span>
                        <pre class="mt-1">(located(c, loc).unwrap_or_else(|| "Content unavailable".into()))</pre>
                    </div>
                </div>
            }
        }

        <div class="inspect-section">
            <h4>"Model input"</h4>
            if let Some(id) = c.previous_response() {
                <p class="font-mono text-[11px] text-muted">"Continues " (id.as_str())</p>
            }
            <details open="open">
                <summary class="text-xs font-medium text-secondary hover:text-ink">"Messages · " (c.request.messages.len())</summary>
                <div class="mt-2 space-y-1.5">
                    for (index, msg) in c.request.messages.iter().enumerate() {
                        <details class="rounded border border-edge bg-canvas/60 px-2.5 py-1.5">
                            <summary class="font-mono text-[11px] text-muted hover:text-ink">"#" (index) " · " (msg.role.text())</summary>
                            <div class="mt-1.5 space-y-1.5">
                                (blocks(cx, &msg.content).boxed())
                            </div>
                        </details>
                    }
                </div>
            </details>
            <details>
                <summary class="text-xs font-medium text-muted hover:text-ink">"Tools · " (c.request.tools.len())</summary>
                <div class="mt-1.5">(json_box(cx, "Tools", pretty(&c.request.tools)).boxed())</div>
            </details>
            <details>
                <summary class="text-xs font-medium text-muted hover:text-ink">"Parameters"</summary>
                <div class="mt-1.5">(json_box(cx, "Sampling", pretty(&c.request.sampling)).boxed())</div>
            </details>
        </div>

        <div class="inspect-section">
            <h4>"Outcome · " (outcome(c))</h4>
            if let CallOutcome::Complete { response, .. } = &c.outcome {
                <div class="flex flex-wrap gap-1.5 text-xs">
                    <span class="pill">(&response.model)</span>
                    <span class="pill">"stop: " (response.stop_reason.text())</span>
                </div>
                <div class="space-y-1.5">
                    (blocks(cx, &response.content).boxed())
                </div>
                <details>
                    <summary class="text-xs font-medium text-muted hover:text-ink">"Usage"</summary>
                    <div class="mt-1.5">(json_box(cx, "Usage", pretty(&response.usage)).boxed())</div>
                </details>
            } else {
                (json_box(cx, "Outcome", pretty(&c.outcome)).boxed())
            }
        </div>
    }
}

fn blocks<'a>(cx: &'a Cx, content: &'a [ContentBlock]) -> impl View + 'a {
    view! {
        for block in content {
            if let ContentBlock::Text { text, .. } = block {
                (super::prompt(cx, text, false).boxed())
            } else {
                (json_box(cx, "Block", pretty(block)).boxed())
            }
        }
    }
}

fn located(c: &CallRecord, loc: &Locator) -> Option<String> {
    let (msg, block) = match loc {
        Locator::Input { message, block, .. } => (
            std::borrow::Cow::Borrowed(c.request.messages.get(*message)?),
            block,
        ),
        Locator::Reply { block, .. } => (c.outcome.reply()?, block),
        Locator::Call { .. } => return None,
    };
    Some(match block {
        Some(i) => pretty(msg.content.get(*i)?),
        None => pretty(msg.as_ref()),
    })
}
