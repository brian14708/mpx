use std::{
    collections::HashMap,
    sync::{Arc, PoisonError},
};

use hashlink::LinkedHashMap;
use mpx_atif::v2::{
    self, AtifTrajectoriesDocument, MPX_EVIDENCE_NAMESPACE, Step, TrajectoryWithSteps,
};
use mpx_graph::{CallOutcome, CallRecord, Locator, snapshot::Snapshot};
use mpx_protocol::Extensions;
use mpx_store::{Cursor, Error, RequestQuery, UsageSummary};
use serde::{Deserialize, Serialize};
use topcoat::{
    Result,
    context::{Cx, context},
    router::{error::not_found, page},
    view::{BoxView, View, ViewExt, view},
};

use super::{
    EXPLORER_SCRIPT, SNAPSHOT_CAPACITY, Viewer, cache_hit_label, compact_duration_ms,
    compact_number, cost_label, document, identifier, query, url, usage_prompt_tokens,
};
use crate::{OWNER, trace::AtifV2Session};

mod inspector;
mod navigation;
#[cfg(test)]
mod tests;

pub(super) type Cache = LinkedHashMap<String, (i64, Arc<Model>)>;

#[derive(Debug)]
pub(super) struct Model {
    session: AtifV2Session,
    doc: AtifTrajectoriesDocument,
    trajectories: HashMap<String, usize>,
    sources: HashMap<String, Vec<Source>>,
    branches: Vec<navigation::Branch>,
    calls: Vec<String>,
    call_numbers: HashMap<String, usize>,
    usage: UsageSummary,
    request_summaries: HashMap<String, CallSummary>,
    warning_count: usize,
}

#[derive(Debug)]
struct CallSummary {
    prompt: Option<u128>,
    output: Option<u64>,
    cached: Option<u64>,
    protocol: Option<String>,
    upstream_protocol: Option<String>,
    status: Option<u16>,
    has_translation_warnings: bool,
}

#[derive(Debug)]
struct Source {
    trajectory: usize,
    step: Option<usize>,
    action: Option<String>,
    label: &'static str,
    locator: Option<Locator>,
}

fn evidence<'a>(ext: &'a Extensions, field: &str) -> Option<&'a str> {
    ext.namespace(MPX_EVIDENCE_NAMESPACE)?.get(field)?.as_str()
}

fn locator(ext: &Extensions, field: &str) -> Option<Locator> {
    serde_json::from_value(ext.namespace(MPX_EVIDENCE_NAMESPACE)?.get(field)?.clone()).ok()
}

impl Model {
    fn project(
        session: AtifV2Session,
        usage: UsageSummary,
        request_summaries: HashMap<String, CallSummary>,
    ) -> mpx_store::Result<Self> {
        let options = v2::ProjectOptions::builder()
            .truncation(v2::TruncationConfig::disabled())
            .build();
        let (doc, _) = v2::project_sessions(&[session.as_input()], &options)
            .map_err(|e| Error::Io(std::io::Error::other(e.to_string())))?;
        let mut sources: HashMap<String, Vec<Source>> = HashMap::new();
        let mut trajectories = HashMap::new();
        for (trajectory, t) in doc.trajectories.iter().enumerate() {
            trajectories.insert(t.trajectory_id.clone(), trajectory);
            for s in &t.steps {
                if let Some(id) = evidence(&s.extensions, "call_id") {
                    sources.entry(id.into()).or_default().push(Source {
                        trajectory,
                        step: s.step_id,
                        action: None,
                        label: "Step",
                        locator: None,
                    });
                }
                for a in &s.actions {
                    for (field, label) in [
                        ("call_locator", "Tool request"),
                        ("result_locator", "Tool result"),
                    ] {
                        if let Some(loc) = locator(&a.extensions, field) {
                            sources
                                .entry(loc.call_id().into())
                                .or_default()
                                .push(Source {
                                    trajectory,
                                    step: s.step_id,
                                    action: Some(a.action_id.clone()),
                                    label,
                                    locator: Some(loc),
                                });
                        }
                    }
                }
            }
            if let Some(id) = evidence(&t.trajectory.extensions, "tip_call_id") {
                sources.entry(id.into()).or_default().push(Source {
                    trajectory,
                    step: None,
                    action: None,
                    label: "Last call",
                    locator: None,
                });
            }
        }
        let branches = navigation::branches(&doc, &session);
        let snapshot = session.conversation.transcript.snapshot();
        let mut calls: Vec<_> = snapshot.calls().map(|path| &path.envelope).collect();
        calls.sort_by_key(|c| (c.sequence, &c.id));
        let calls: Vec<String> = calls.into_iter().map(|c| c.id.clone()).collect();
        let call_numbers = calls
            .iter()
            .enumerate()
            .map(|(i, id)| (id.clone(), i + 1))
            .collect();
        Ok(Self {
            session,
            doc,
            trajectories,
            sources,
            branches,
            calls,
            call_numbers,
            usage,
            warning_count: request_summaries
                .values()
                .filter(|r| r.has_translation_warnings)
                .count(),
            request_summaries,
        })
    }

    pub(super) const fn snapshot(&self) -> &Snapshot {
        self.session.conversation.transcript.snapshot()
    }

    fn id(&self) -> &str {
        &self.session.conversation.key.conversation
    }

    fn tree(&self) -> Vec<&TrajectoryWithSteps> {
        let mut stack: Vec<_> = self
            .doc
            .trajectories
            .iter()
            .rev()
            .filter(|t| t.trajectory.parent_trajectory_id.is_none())
            .collect();
        let mut rows = Vec::new();
        while let Some(t) = stack.pop() {
            rows.push(t);
            stack.extend(
                t.trajectory
                    .child_trajectory_ids
                    .iter()
                    .rev()
                    .filter_map(|id| self.get(id)),
            );
        }
        rows
    }

    fn get(&self, id: &str) -> Option<&TrajectoryWithSteps> {
        self.doc.trajectories.get(*self.trajectories.get(id)?)
    }

    fn branch(&self, t: &TrajectoryWithSteps) -> &navigation::Branch {
        &self.branches[self.trajectories[&t.trajectory_id]]
    }

    fn call_ordinal(&self, id: &str) -> Option<usize> {
        self.call_numbers.get(id).copied()
    }
}

async fn call_summaries(
    viewer: &Viewer,
    mut query: RequestQuery,
) -> mpx_store::Result<HashMap<String, CallSummary>> {
    query.limit = 1_000;
    let mut summaries = HashMap::new();
    loop {
        let page = viewer.store.request_summaries(OWNER, query.clone()).await?;
        let last_page = page.len() < query.limit;
        if !last_page && let Some(last) = page.last() {
            query.cursor = Some(Cursor {
                started_at: last.started_at,
                request_id: last.request_id.clone(),
            });
        }
        for s in page {
            let summary = CallSummary {
                prompt: usage_prompt_tokens(&s.usage),
                output: s.usage.output_tokens,
                cached: s.usage.cached_input_tokens,
                protocol: s.protocol,
                upstream_protocol: s.upstream_protocol,
                status: s.status,
                has_translation_warnings: s.has_translation_warnings,
            };
            summaries.insert(s.request_id, summary);
        }
        if last_page {
            return Ok(summaries);
        }
    }
}

pub(super) async fn load(viewer: &Viewer, id: &str) -> Result<Option<Arc<Model>>> {
    let version = match &viewer.changes {
        Some(changes) => Some(changes.data_version().await?),
        None => None,
    };
    let cache = || {
        viewer
            .explorers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    };
    if let Some((cached, model)) = cache().to_back(id)
        && Some(*cached) == version
    {
        return Ok(Some(Arc::clone(model)));
    }
    let Some(session) = AtifV2Session::load(&viewer.store, id).await? else {
        return Ok(None);
    };
    let query = RequestQuery {
        session_id: Some(id.to_owned()),
        ..RequestQuery::default()
    };
    let usage = viewer.store.usage_summary(OWNER, query.clone()).await?;
    let request_summaries = call_summaries(viewer, query).await?;
    let model = Arc::new(
        tokio::task::spawn_blocking(move || Model::project(session, usage, request_summaries))
            .await??,
    );
    if let Some(version) = version {
        let mut cache = cache();
        cache.insert(id.to_owned(), (version, Arc::clone(&model)));
        while cache.len() > SNAPSHOT_CAPACITY {
            cache.pop_front();
        }
        drop(cache);
    }
    Ok(Some(model))
}

#[derive(Deserialize)]
struct Selection {
    #[serde(default)]
    id: Option<String>,
    trajectory: Option<String>,
    step: Option<usize>,
    action: Option<String>,
    call: Option<String>,
    tab: Option<String>,
    pane: Option<String>,
    raw: Option<String>,
}

fn link(
    id: &str,
    t: &str,
    step: Option<usize>,
    action: Option<&str>,
    call: Option<&str>,
) -> String {
    let number = step.map(|s| s.to_string());
    url(
        "/session",
        [
            ("id", Some(id)),
            ("trajectory", Some(t)),
            ("step", number.as_deref()),
            ("action", action),
            ("call", call),
        ]
        .into_iter()
        .filter_map(|(k, v)| v.map(|v| (k, v))),
    )
}

fn pretty(value: &impl Serialize) -> String {
    serde_json::to_string_pretty(value).unwrap_or_else(|_| "Record unavailable".into())
}

fn resolve_selection(model: &Model, q: &mut Selection) -> Result<(usize, Option<usize>)> {
    if q.trajectory.is_none()
        && q.step.is_none()
        && q.action.is_none()
        && let Some(source) = q
            .call
            .as_ref()
            .and_then(|id| model.sources.get(id))
            .and_then(|s| s.first())
    {
        q.trajectory = Some(
            model.doc.trajectories[source.trajectory]
                .trajectory_id
                .clone(),
        );
        q.step = source.step;
        q.action.clone_from(&source.action);
    }
    let main_idx = model.branches.iter().position(|b| b.main).unwrap_or(0);
    let idx = match &q.trajectory {
        Some(id) => {
            if let Some(&i) = model.trajectories.get(id) {
                i
            } else if let Some(src) = model.sources.get(id).and_then(|s| s.first()) {
                // Handle stale tip IDs after the session advances.
                src.trajectory
            } else if model.snapshot().call_path(id).is_some() {
                main_idx
            } else {
                return Err(not_found().into());
            }
        }
        None => main_idx,
    };
    let t = model.doc.trajectories.get(idx).ok_or_else(not_found)?;
    q.trajectory = Some(t.trajectory_id.clone());
    let step = q
        .step
        .map(|n| {
            t.steps
                .iter()
                .position(|s| s.step_id == Some(n))
                .ok_or_else(not_found)
        })
        .transpose()?;
    if let Some(id) = &q.action
        && !step.is_some_and(|i| t.steps[i].actions.iter().any(|a| &a.action_id == id))
    {
        return Err(not_found().into());
    }
    Ok((idx, step))
}

async fn load_boundary(
    viewer: &Viewer,
    t: &TrajectoryWithSteps,
    step: Option<usize>,
    q: &Selection,
) -> Option<inspector::BoundaryData> {
    let call_id = inspector::linked_call_id(t, step, q)?;
    let (request, attempts) = viewer
        .store
        .request_metadata(OWNER, &call_id)
        .await
        .ok()??;
    let bodies = viewer
        .store
        .request_bodies(OWNER, &call_id)
        .await
        .unwrap_or_default();
    Some(inspector::BoundaryData {
        request,
        attempts,
        bodies,
    })
}

#[page("/session/inspect")]
pub(super) async fn inspect_fragment(cx: &Cx) -> Result<impl View> {
    let mut q: Selection = query(cx)?;
    let id = q.id.clone().ok_or_else(not_found)?;
    identifier(&id)?;
    let viewer = context::<Viewer>(cx);
    let model = load(viewer, &id).await?.ok_or_else(not_found)?;
    let (idx, step) = resolve_selection(&model, &mut q)?;
    let boundary = load_boundary(viewer, &model.doc.trajectories[idx], step, &q).await;
    Ok(view! {
        (inspector::panel(cx, &model, &model.doc.trajectories[idx], step, &q, boundary.as_ref()).boxed())
    })
}

#[allow(clippy::too_many_lines)]
pub(super) async fn workspace(cx: &Cx, model: Arc<Model>) -> Result<BoxView<'_>> {
    let mut q: Selection = query(cx)?;
    let (idx, step) = resolve_selection(&model, &mut q)?;
    let viewer = context::<Viewer>(cx);
    let calls = q.tab.as_deref() == Some("calls");
    let inspecting = step.is_some() || q.call.is_some() || q.raw.is_some() || q.pane.is_some();
    let boundary = if inspecting {
        load_boundary(viewer, &model.doc.trajectories[idx], step, &q).await
    } else {
        None
    };

    let branches = model.doc.trajectories.len() > 1 && !calls;
    let id = model.id().to_owned();
    let selected = model.doc.trajectories[idx].trajectory_id.clone();
    let step_count = model.doc.trajectories[idx].steps.len();
    let cache_pct = cache_hit_label(model.usage.prompt_tokens(), model.usage.cache_read_tokens);
    let warnings = model.warning_count;

    Ok(document(
        cx,
        if calls { "Model calls" } else { "Session steps" },
        Some(EXPLORER_SCRIPT),
        view! {
            <div class="workbench"
                data-session-id=(&id)
                data-trajectory=(&selected)
                data-mode=(if calls { "calls" } else { "steps" })
                if inspecting { data-inspecting="true" }>
                <header class="wb-header">
                    <div class="wb-header-top">
                        (super::primary_nav(cx, "sessions").boxed())
                        <nav class="wb-nav" aria-label="Session views">
                            if branches {
                                <button type="button" class="btn btn-sm" data-tree-toggle="true" aria-controls="tree">"Branches"</button>
                            }
                            <a href=(link(&id, &selected, None, None, None)) if !calls { aria-current="page" }>"Trajectory"</a>
                            <a href=(url("/session", [("id", id.as_str()), ("trajectory", &selected), ("tab", "calls")])) if calls { aria-current="page" }>
                                "Calls (" (model.calls.len()) ")"
                            </a>
                        </nav>
                        <details class="x-export">
                            <summary>"Export ▾"</summary>
                            <div class="x-export-menu">
                                <a href=(url("/conversation/atif", [("id", id.as_str()), ("format", "v2")]))>"Session (JSONL)"</a>
                                <a href=(url("/conversation/atif", [("id", id.as_str()), ("format", "v2-events")]))>"Events (JSONL)"</a>
                                <a href=(url("/conversation/atif", [("id", id.as_str()), ("format", "v2-archive")]))>"Session archive (.tar.zst)"</a>
                                <hr>
                                <a href=(url("/conversation/markdown", [("id", id.as_str())]))>"Markdown transcript (.md)"</a>
                                <a href=(url("/conversation/atif", [("id", id.as_str()), ("format", "v1")]))>"Legacy format (v1)"</a>
                            </div>
                        </details>
                    </div>
                    <div class="wb-telemetry" aria-label="Session telemetry">
                        <span class="wb-stat">"Steps " <strong>(step_count)</strong></span>
                        if model.doc.trajectories.len() > 1 {
                            <span class="wb-stat-sep">"·"</span>
                            <span class="wb-stat">"Branches " <strong>(model.doc.trajectories.len())</strong></span>
                        }
                        <span class="wb-stat-sep">"·"</span>
                        <span class="wb-stat">
                            <strong class="text-metric-in">(compact_number(model.usage.prompt_tokens()))</strong>
                            " / "
                            <strong class="text-metric-out">(compact_number(model.usage.output_tokens))</strong>
                            if let Some(pct) = &cache_pct {
                                <span class="text-metric-cache ml-1">(pct) " cached"</span>
                            }
                        </span>
                        <span class="wb-stat-sep">"·"</span>
                        <span class="wb-stat"><strong class="text-metric-cost">(cost_label(Some(&model.usage.cost)))</strong></span>
                        if model.usage.errors > 0 {
                            <span class="wb-stat-sep">"·"</span>
                            <button type="button" class="pill pill-failure cursor-pointer" data-quick-filter="error">
                                (model.usage.errors) " error" (if model.usage.errors == 1 { "" } else { "s" })
                            </button>
                        }
                        if warnings > 0 {
                            <span class="wb-stat-sep">"·"</span>
                            <a class="pill pill-warning" href=(url("/session", [("id", id.as_str()), ("trajectory", &selected), ("tab", "calls")]))>
                                (warnings) " warn"
                            </a>
                        }
                    </div>
                </header>

                <div class="wb-body">
                    if branches {
                        (navigation::sidebar(cx, &model, &selected).boxed())
                        <div class="wb-resizer" data-resize="tree" aria-hidden="true"></div>
                    }
                    <section id="feed" class="wb-pane" tabindex="-1" aria-label=(if calls { "Model calls" } else { "Trajectory" })>
                        <div class="wb-feed-inner">
                            if calls {
                                (directory(cx, &model, &q).boxed())
                            } else {
                                (timeline(cx, &model, &model.doc.trajectories[idx], &q).boxed())
                            }
                        </div>
                    </section>
                    <div class="wb-resizer" data-resize="inspect" aria-hidden="true"></div>
                    <aside id="inspect" class="wb-pane" tabindex="-1" aria-label="Inspector">
                        (inspector::panel(cx, &model, &model.doc.trajectories[idx], step, &q, boundary.as_ref()).boxed())
                    </aside>
                </div>
            </div>
        },
    )
    .boxed())
}

const fn outcome(call: &CallRecord) -> &'static str {
    match call.outcome {
        CallOutcome::Complete { .. } => "Complete",
        CallOutcome::Interrupted { .. } => "Interrupted",
        CallOutcome::Error { .. } => "Error",
        _ => "Unknown",
    }
}

#[allow(clippy::too_many_lines)]
fn directory<'a>(cx: &'a Cx, model: &'a Model, q: &'a Selection) -> impl View + 'a {
    view! {
        <div class="wb-feed-head">
            <div class="wb-feed-title">
                <h2>"Model calls"</h2>
                <span class="pill">(model.calls.len()) " in capture order"</span>
            </div>
            <div class="flex items-center gap-2">
                <a class="btn btn-sm" href=(url("/requests", [("session", model.id())]))>"Boundary log ↗"</a>
            </div>
        </div>
        <div class="wb-toolbar" data-feed-filter="calls">
            <input type="search" class="filter-input" data-filter-text="true" placeholder="Search calls…" aria-label="Filter calls">
            <button type="button" class="btn btn-sm" data-filter-flag="error" aria-pressed="false">"Errors"</button>
            <button type="button" class="btn btn-sm" data-filter-flag="warning" aria-pressed="false">"Warnings"</button>
        </div>
        <div class="x-list">
            for (pos, id) in model.calls.iter().enumerate() {
                let ordinal = pos + 1;
                let c = &model.snapshot().call_path(id).expect("indexed call").envelope;
                let timing = model.session.enrichment.get(&c.id);
                let summary = model.request_summaries.get(&c.id);
                let out_str = outcome(c);
                let prompt_toks = summary.and_then(|s| s.prompt);
                let out_toks = summary.and_then(|s| s.output).map(u128::from);
                let cache_read = summary.and_then(|s| s.cached).map(u128::from);
                let cache_pct = cache_hit_label(prompt_toks, cache_read);
                let has_warn = summary.is_some_and(|s| s.has_translation_warnings);
                <a class="x-call"
                    data-call-id=(&c.id)
                    if let Some(n) = prompt_toks { data-input=(n) }
                    if let Some(n) = cache_read { data-cache-read=(n) }
                    if let Some(n) = out_toks { data-output=(n) }
                    data-inspect-link="true"
                    href=(navigation::call_url(model, q, id))
                    if q.call.as_ref() == Some(&c.id) { aria-current="location" }
                    data-index=(ordinal)
                    data-role=(out_str)
                    if out_str == "Error" { data-error="true" }
                    if has_warn { data-warning="true" }
                    if let Some(ns) = timing.and_then(|m| m.started_at_ns) { data-start-ns=(ns) }
                    if let Some(ns) = timing.and_then(|m| m.duration_ns) { data-duration-ns=(ns) }
                    if let Some(ns) = timing.and_then(|m| m.time_to_first_token_ns) { data-first-ns=(ns) }
                    if let Some(cost) = timing.and_then(|m| m.cost_usd) { data-cost=(cost) }>
                    <span class="x-call-seq" title=(format!("Sequence {}", c.sequence))>"#" (ordinal)</span>
                    <div class="x-call-main" title=(&c.id)>
                        <div class="x-call-model">
                            <span>(&c.request.model)</span>
                            if let Some(s) = summary && let Some(proto) = &s.protocol {
                                <span class="font-mono text-[11px] font-normal text-muted">
                                    (proto)
                                    if let Some(up) = &s.upstream_protocol && up != proto {
                                        " → " (up)
                                    }
                                </span>
                            }
                            if has_warn {
                                <span class="pill pill-warning">"warn"</span>
                            }
                        </div>
                        <div class="x-call-sub">
                            <span>(super::call_purpose(c.kind))</span>
                            if let Some(src) = model.sources.get(id).and_then(|s| s.first()) {
                                <span>"· " (&model.branches[src.trajectory].label)</span>
                                if let Some(step) = src.step {
                                    <span>"· Step " (step)</span>
                                }
                            }
                        </div>
                    </div>
                    <div class="x-call-tokens">
                        if prompt_toks.is_some() || out_toks.is_some() {
                            <span class="text-metric-in">(compact_number(prompt_toks))</span>
                            <span class="text-muted">"/"</span>
                            <span class="text-metric-out">(compact_number(out_toks))</span>
                            if let Some(pct) = &cache_pct {
                                <span class="block text-[10px] text-metric-cache">(pct) " cache"</span>
                            }
                        } else {
                            <span class="text-muted">"—"</span>
                        }
                    </div>
                    <div class="x-outcome">
                        if let Some(code) = summary.and_then(|s| s.status) {
                            <span>(code) " · " (out_str)</span>
                        } else {
                            <span>(out_str)</span>
                        }
                    </div>
                </a>
            }
        </div>
    }
}

fn timeline<'a>(
    cx: &'a Cx,
    model: &'a Model,
    t: &'a TrajectoryWithSteps,
    q: &'a Selection,
) -> impl View + 'a {
    let parent = t
        .trajectory
        .parent_trajectory_id
        .as_deref()
        .and_then(|id| model.get(id));
    let branch_details_href = format!(
        "{}&pane=overview",
        link(model.id(), &t.trajectory_id, None, None, None)
    );
    view! {
        <div class="wb-feed-head">
            <div class="wb-feed-title">
                <h2 class="truncate" title=(&t.trajectory_id)>(&model.branch(t).label)</h2>
                <span class="pill">(navigation::count(t))</span>
                if let Some(status) = &t.trajectory.status {
                    <span class="pill">(status)</span>
                }
            </div>
            <div class="flex items-center gap-2">
                <a class="btn btn-sm" data-inspect-link="true" href=(branch_details_href)>"Branch details"</a>
            </div>
        </div>
        <div class="wb-toolbar" data-feed-filter="steps">
            <input type="search" class="filter-input" data-filter-text="true" placeholder="Search steps…" aria-label="Search steps">
            <button type="button" class="btn btn-sm" data-filter-flag="error" aria-pressed="false">"Errors"</button>
            <button type="button" class="btn btn-sm" data-filter-flag="tools" aria-pressed="false">"Tools"</button>
            <button type="button" class="btn btn-sm" data-filter-flag="compaction" aria-pressed="false">"Compactions"</button>
            <button type="button" class="btn btn-sm btn-ghost" data-expand-all="true">"Expand all"</button>
        </div>
        if let Some(parent) = parent {
            <div class="x-parent">
                <a class="trace-link" href=(link(model.id(), &parent.trajectory_id, t.trajectory.parent_step_id, t.trajectory.parent_action_id.as_deref(), None))>
                    "← " (&model.branch(parent).label)
                    if let Some(n) = t.trajectory.parent_step_id { " · Step " (n) }
                </a>
                if t.trajectory.parent_steps_excluded == Some(true) && let Some(count) = t.trajectory.parent_step_id {
                    <details class="mt-2">
                        <summary class="text-xs text-muted hover:text-ink">(count) " shared parent steps"</summary>
                        <div class="x-steps">
                            for s in parent.steps.iter().take(count) {
                                (row(cx, model, parent, s, false).boxed())
                            }
                        </div>
                    </details>
                }
            </div>
        }
        if t.steps.is_empty() {
            <p class="py-10 text-center text-sm text-muted">"No steps in this branch."</p>
        }
        <div class="x-steps x-list">
            for s in &t.steps {
                (row(cx, model, t, s, q.step == s.step_id).boxed())
            }
        </div>
    }
}

#[allow(clippy::too_many_lines)]
fn row<'a>(
    cx: &'a Cx,
    model: &'a Model,
    t: &'a TrajectoryWithSteps,
    s: &'a Step,
    selected: bool,
) -> impl View + 'a {
    let target = |action, call| link(model.id(), &t.trajectory_id, s.step_id, action, call);
    let has_err = s.error.is_some();
    let dur_label = s
        .metrics
        .as_ref()
        .and_then(|m| m.duration_ms)
        .map(compact_duration_ms);
    let tok_label = s
        .metrics
        .as_ref()
        .and_then(|m| match (m.input_tokens, m.output_tokens) {
            (Some(i), Some(o)) => Some(format!(
                "{} / {}",
                compact_number(Some(u128::from(i))),
                compact_number(Some(u128::from(o)))
            )),
            (Some(i), None) => Some(format!("{} in", compact_number(Some(u128::from(i))))),
            (None, Some(o)) => Some(format!("{} out", compact_number(Some(u128::from(o))))),
            (None, None) => None,
        });
    view! {
        <article class="x-step"
            data-role=(&s.source)
            if selected { aria-current="location" }
            data-index=(s.step_id.unwrap_or_default())
            data-actions=(s.actions.len())
            if s.compaction.is_some() { data-compaction="true" }
            if has_err { data-error="true" }
            if let Some(n) = s.metrics.as_ref().and_then(|m| m.input_tokens) { data-input=(n) }
            if let Some(n) = s.metrics.as_ref().and_then(|m| m.cache_read_tokens) { data-cache-read=(n) }
            if let Some(n) = s.metrics.as_ref().and_then(|m| m.output_tokens) { data-output=(n) }
            if let Some(ms) = s.metrics.as_ref().and_then(|m| m.duration_ms) { data-duration=(ms) }
            if let Some(ms) = s.metrics.as_ref().and_then(|m| m.time_to_first_token_ms) { data-first=(ms) }
            if let Some(cost) = s.metrics.as_ref().and_then(|m| m.cost_usd) { data-cost=(cost) }>
            <header class="x-step-head">
                <a class="x-select" data-inspect-link="true" href=(target(None, None))>
                    <span class="x-step-num">(format!("{:02}", s.step_id.unwrap_or_default()))</span>
                    <span class="x-role-badge">(&s.source)</span>
                </a>
                if let Some(name) = s.model.as_ref().and_then(|m| m.name.as_ref()) {
                    <span class="pill">(name)</span>
                }
                if s.compaction.is_some() {
                    <span class="pill pill-compaction">"Compaction"</span>
                }
                if has_err {
                    <span class="pill pill-failure">"Error"</span>
                }
                <div class="x-step-meta">
                    if let Some(toks) = &tok_label {
                        <span>(toks)</span>
                    }
                    if let Some(dur) = &dur_label {
                        <span>(dur)</span>
                    }
                    if let Some(id) = evidence(&s.extensions, "call_id") {
                        <a class="x-source" data-inspect-link="true" href=(target(None, Some(id))) title=(id)>
                            "Call " (model.call_ordinal(id).map_or_else(|| id.to_owned(), |n| format!("#{n}")))
                        </a>
                    }
                </div>
            </header>
            <div class="x-step-body">
                if let Some(c) = &s.compaction {
                    <details class="x-compaction-box">
                        <summary>"Context compaction summary"</summary>
                        <div class="mt-2 space-y-2">
                            if let (Some(start), Some(end)) = (c.step_id_start, c.step_id_end) {
                                <p class="text-muted">"Compacted steps " (start) "–" (end)</p>
                            }
                            if let Some(summary) = c.summary.as_deref() {
                                <div class="x-step-text">(summary)</div>
                            } else {
                                <p class="text-muted">"Summary unavailable"</p>
                            }
                        </div>
                    </details>
                }
                (step_content(cx, model, t, s).boxed())
                for action in s.actions.iter().filter(|a| !s.content.iter().any(|part| part.action_id.as_ref() == Some(&a.action_id))) {
                    (tool_card(cx, action, target(Some(&action.action_id), None)).boxed())
                }
                if let Some(e) = &s.error {
                    <div class="code-box border-failure/40">
                        <div class="code-box-head text-failure"><span>"Step error"</span></div>
                        <pre class="text-failure">(pretty(e))</pre>
                    </div>
                }
                for child in t.trajectory.child_trajectory_ids.iter().filter_map(|id| model.get(id)).filter(|c| c.trajectory.parent_step_id == s.step_id) {
                    <a class="x-child" href=(link(model.id(), &child.trajectory_id, None, None, None))>
                        "↳ " (&model.branch(child).label) " · " (navigation::count(child))
                    </a>
                }
                if !s.truncated_fields.is_empty() {
                    <span class="pill pill-warning">"Truncated step"</span>
                }
            </div>
        </article>
    }
}

fn step_content<'a>(
    cx: &'a Cx,
    model: &'a Model,
    t: &'a TrajectoryWithSteps,
    s: &'a Step,
) -> impl View + 'a {
    view! {
        for part in &s.content {
            if let Some(text) = &part.text {
                (prompt(cx, text, s.source != "system").boxed())
            } else if let Some(r) = &part.reasoning {
                if let Some(text) = r.text.as_deref().filter(|text| !text.trim().is_empty()) {
                    <details class="x-reasoning">
                        <summary>"Reasoning · " (text.chars().count()) " chars"</summary>
                        <p class="x-reasoning-body">(text)</p>
                    </details>
                } else {
                    <p class="text-xs text-muted">"Reasoning unavailable"</p>
                }
            } else if let Some(id) = &part.action_id && let Some(action) = s.actions.iter().find(|a| &a.action_id == id) {
                (tool_card(cx, action, link(model.id(), &t.trajectory_id, s.step_id, Some(id), None)).boxed())
            } else {
                <pre data-json="true">(pretty(part))</pre>
            }
            if !part.truncated_fields.is_empty() {
                <span class="pill pill-warning">"Truncated content"</span>
            }
        }
    }
}

fn prompt<'a>(cx: &'a Cx, text: &'a str, markdown: bool) -> impl View + 'a {
    let trimmed = text.trim_start();
    let preview = trimmed.chars().take(280).collect::<String>();
    view! {
        if !trimmed.is_empty() {
            <details class="x-prompt">
                <summary>
                    <span class="x-preview">(&preview) if preview.len() < trimmed.len() { "…" }</span>
                    <span class="x-collapse">"Collapse prompt"</span>
                </summary>
                <div class="x-step-text mt-2" if markdown { data-markdown="true" }>(text)</div>
            </details>
        }
    }
}

fn action_preview(args: Option<&serde_json::Map<String, serde_json::Value>>) -> Option<String> {
    let obj = args?;
    let preferred = [
        "command",
        "cmd",
        "path",
        "file_path",
        "filepath",
        "query",
        "url",
        "pattern",
        "prompt",
        "name",
    ];
    let candidate = preferred
        .iter()
        .find_map(|key| obj.get(*key).and_then(serde_json::Value::as_str))
        .or_else(|| obj.values().find_map(serde_json::Value::as_str))?;
    let single_line = candidate.lines().next().unwrap_or(candidate).trim();
    if single_line.is_empty() {
        return None;
    }
    let truncated: String = single_line.chars().take(96).collect();
    if truncated.len() < single_line.len() {
        Some(format!("{truncated}…"))
    } else {
        Some(truncated)
    }
}

fn tool_card<'a>(cx: &'a Cx, a: &'a v2::Action, href: String) -> impl View + 'a {
    let preview = action_preview(a.arguments.as_ref());
    let has_io = a.arguments.is_some() || !a.output.is_empty();
    let is_err = a.errored == Some(true) || a.error.is_some();
    view! {
        <div class="x-action" if is_err { data-error="true" }>
            <div class="x-action-head">
                <a class="x-action-name" data-inspect-link="true" href=(href)>
                    "↳ " (a.name.as_deref().unwrap_or(&a.action_id))
                </a>
                if let Some(summary) = &preview {
                    <span class="x-action-summary" title=(summary)>(summary)</span>
                }
                if is_err {
                    <span class="pill pill-failure">"Failed"</span>
                }
                if !a.truncated_fields.is_empty() {
                    <span class="pill pill-warning">"Truncated"</span>
                }
            </div>
            if has_io {
                <details class="x-action-details">
                    <summary>"View input & output"</summary>
                    <div class="x-action-io">
                        if let Some(args) = &a.arguments {
                            <div>
                                <span class="x-io-label">"Arguments"</span>
                                <pre data-json="true">(pretty(args))</pre>
                            </div>
                        }
                        if !a.output.is_empty() {
                            <div>
                                <span class="x-io-label">"Output"</span>
                                for p in &a.output {
                                    <pre>(p.text.clone().unwrap_or_else(|| pretty(p)))</pre>
                                    if !p.truncated_fields.is_empty() {
                                        <span class="pill pill-warning">"Truncated output"</span>
                                    }
                                }
                            </div>
                        }
                    </div>
                </details>
            }
        </div>
    }
}
