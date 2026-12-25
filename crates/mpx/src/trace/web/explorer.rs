use std::{
    collections::HashMap,
    sync::{Arc, PoisonError},
};

use hashlink::LinkedHashMap;
use mpx_atif::v2::{
    self, AtifTrajectoriesDocument, MPX_EVIDENCE_NAMESPACE, Step, TrajectoryWithSteps,
};
use mpx_graph::{CallOutcome, CallRecord, Locator, MessageGraph};
use mpx_model::Extensions;
use mpx_store::{CostSummary, Cursor, Error, RequestQuery, UsageSummary};
use serde::{Deserialize, Serialize};
use topcoat::{
    Result,
    context::{Cx, context},
    router::{error::not_found, page},
    view::{BoxView, View, ViewExt, view},
};

use super::{
    EXPLORER_SCRIPT, SNAPSHOT_CAPACITY, TURNS_PER_PAGE, Viewer, cache_hit_label,
    compact_duration_ms, compact_number, cost_label, document, identifier, query, url,
    usage_prompt_tokens,
};
use crate::{OWNER, trace::AtifV2Session};

pub(super) mod feed;
mod inspector;
mod navigation;
#[cfg(test)]
mod tests;

pub(super) type Cache = LinkedHashMap<String, (i64, Arc<Model>)>;

#[derive(Debug)]
pub(super) struct Model {
    pub(super) session: AtifV2Session,
    pub(super) has_viewer_estimates: bool,
    pub(super) doc: AtifTrajectoriesDocument,
    trajectories: HashMap<String, usize>,
    sources: HashMap<String, Vec<Source>>,
    branches: Vec<navigation::Branch>,
    calls: Vec<String>,
    call_numbers: HashMap<String, usize>,
    usage: UsageSummary,
    request_summaries: HashMap<String, CallSummary>,
    warning_count: usize,
    revision: String,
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
        mut session: AtifV2Session,
        usage: UsageSummary,
        estimates: HashMap<String, CostSummary>,
        request_summaries: HashMap<String, CallSummary>,
    ) -> mpx_store::Result<Self> {
        let has_viewer_estimates = !estimates.is_empty();
        if has_viewer_estimates {
            let mut metrics = session.conversation.transcript.call_metrics().clone();
            for (id, cost) in estimates {
                if let Some(call) = metrics.get_mut(&id)
                    && call.cost_usd.is_none()
                    && let Some(usd) = cost.complete_usd()
                {
                    call.cost_usd = Some(usd);
                    call.cost_source = Some("estimated".into());
                }
            }
            session.conversation.transcript =
                session.conversation.transcript.with_call_metrics(metrics);
        }
        let options = v2::ProjectOptions::builder()
            .tip_policy(mpx_graph::TipPolicy::Conversation)
            .include_interrupted_branches(true)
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
        let graph = &session.conversation.transcript;
        let calls: Vec<_> = graph
            .call_paths()
            .map(|path| path.envelope.id.clone())
            .collect();
        let call_numbers = calls
            .iter()
            .enumerate()
            .map(|(i, id)| (id.clone(), i + 1))
            .collect();
        let warning_count = calls
            .iter()
            .filter(|id| {
                request_summaries
                    .get(*id)
                    .is_some_and(|s| s.has_translation_warnings)
            })
            .count();
        Ok(Self {
            session,
            has_viewer_estimates,
            doc,
            trajectories,
            sources,
            branches,
            calls,
            call_numbers,
            usage,
            revision: uuid::Uuid::new_v4().to_string(),
            warning_count,
            request_summaries,
        })
    }

    pub(super) const fn graph(&self) -> &MessageGraph {
        &self.session.conversation.transcript
    }

    fn visible_branch_count(&self) -> usize {
        self.branches.iter().filter(|branch| branch.visible).count()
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
            if self.branch(t).visible {
                rows.push(t);
            }
            // Keep walking hidden rewind branches so visible children such
            // as subagents remain reachable from the tree.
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

// All consumers of the explorer snapshot, including downloads, check the same
// connection's SQLite change counter. Without a counter always read afresh.
pub(super) async fn cached(viewer: &Viewer, id: &str) -> Result<(Option<i64>, Option<Arc<Model>>)> {
    let Some(changes) = &viewer.changes else {
        return Ok((None, None));
    };
    let version = changes.data_version().await?;
    let model = viewer
        .explorers
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .to_back(id)
        .filter(|(cached, _)| *cached == version)
        .map(|(_, model)| Arc::clone(model));
    Ok((Some(version), model))
}

pub(super) async fn load(viewer: &Viewer, id: &str) -> Result<Option<Arc<Model>>> {
    let (version, cached) = cached(viewer, id).await?;
    if cached.is_some() {
        return Ok(cached);
    }
    let Some(session) = AtifV2Session::load(&viewer.store, id).await? else {
        return Ok(None);
    };
    // An interrupted-only session still has a request log, but no conversation to select.
    if session.conversation.transcript.tips().len() == 0 {
        return Ok(None);
    }
    let query = RequestQuery {
        session_id: Some(id.to_owned()),
        ..RequestQuery::default()
    };
    let mut estimates = HashMap::new();
    let usage = viewer
        .usage_with_estimates(query.clone(), |id, cost| {
            estimates.insert(id.to_owned(), cost.clone());
        })
        .await?;
    let request_summaries = call_summaries(viewer, query).await?;
    let model = Arc::new(
        tokio::task::spawn_blocking(move || {
            Model::project(session, usage, estimates, request_summaries)
        })
        .await??,
    );
    if let Some(version) = version {
        let mut cache = viewer
            .explorers
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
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
    messages: Option<usize>,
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
            } else if model.graph().call_path(id).is_some() {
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
                .binary_search_by_key(&Some(n), |s| s.step_id)
                .map_err(|_| not_found())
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
    let (request, attempts) = viewer.request_metadata(&call_id).await.ok()??;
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

    let branches = model.visible_branch_count() > 1 && !calls;
    let id = model.id().to_owned();
    let selected = model.doc.trajectories[idx].trajectory_id.clone();
    let filter = query(cx)?;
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
                    (super::primary_nav(cx, "sessions").boxed())
                    <nav class="wb-nav" aria-label="Session views">
                        <a href=(link(&id, &selected, None, None, None)) if !calls { aria-current="page" }>"Trajectory"</a>
                        <a href=(url("/session", [("id", id.as_str()), ("trajectory", &selected), ("tab", "calls")])) if calls { aria-current="page" }>
                            "Calls " <span>(model.calls.len())</span>
                        </a>
                    </nav>
                    <div class="wb-telemetry" aria-label="Session telemetry">
                        <span title="Input tokens"><strong>(compact_number(model.usage.prompt_tokens()))</strong> " in"</span>
                        <span title="Output tokens"><strong>(compact_number(model.usage.output_tokens))</strong> " out"</span>
                        if let Some(pct) = &cache_pct {
                            <span>(pct) " cached"</span>
                        }
                        if model.usage.cost.units.is_some() || super::has_incomplete_attempts(&model.usage.cost) {
                            <strong title="Session cost">(cost_label(Some(&model.usage.cost)))</strong>
                        }
                        if model.usage.errors > 0 {
                            <a class="pill pill-failure" title="Show failed requests" href=(url("/requests", [("session", id.as_str()), ("outcome", "error")]))>
                                (model.usage.errors) " error" (if model.usage.errors == 1 { "" } else { "s" })
                            </a>
                        }
                        if warnings > 0 {
                            <a class="pill pill-warning" title="Show calls with translation warnings" href=(url("/session", [("id", id.as_str()), ("trajectory", &selected), ("tab", "calls"), ("flags", "warning")]))>
                                (warnings) " warning" (if warnings == 1 { "" } else { "s" })
                            </a>
                        }
                    </div>
                    <details class="x-export">
                        <summary>"Export"</summary>
                        <div class="x-export-menu">
                            <a href=(url("/conversation/atif", [("id", id.as_str()), ("format", "v2")]))>"Session (JSONL)"</a>
                            <a href=(url("/conversation/atif", [("id", id.as_str()), ("format", "v2-events")]))>"Events (JSONL)"</a>
                            <a href=(url("/conversation/atif", [("id", id.as_str()), ("format", "v2-archive")]))>"Session archive (.tar.zst)"</a>
                            <a href=(url("/conversation/warc", [("id", id.as_str())]))>"HTTP archive (.warc)"</a>
                            <a href=(url("/conversation/warc", [("id", id.as_str()), ("gzip", "true")]))>"HTTP archive (.warc.gz)"</a>
                            <hr>
                            <a href=(url("/conversation/markdown", [("id", id.as_str())]))>"Markdown transcript (.md)"</a>
                            <a href=(url("/conversation/atif", [("id", id.as_str()), ("format", "v1")]))>"Legacy format (v1)"</a>
                        </div>
                    </details>
                </header>

                <div class="wb-body">
                    if branches {
                        (navigation::sidebar(cx, &model, &selected).boxed())
                        <div class="wb-resizer" data-resize="tree" aria-hidden="true"></div>
                    }
                    <section id="feed" class="wb-pane" tabindex="-1" aria-label=(if calls { "Model calls" } else { "Trajectory" })>
                        <div class="wb-feed-inner">
                            let t = &model.doc.trajectories[idx];
                            let feed = feed::Feed::new(&filter, &model, t, &q);
                            if calls {
                                (call_header(cx, &model).boxed())
                            } else {
                                (timeline(cx, &model, t).boxed())
                            }
                            (feed.render(cx, &model, t, &q).boxed())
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

fn toolbar(cx: &Cx, model: &Model, calls: bool) -> impl View + use<> {
    let cx = cx.clone();
    let branches = !calls && model.visible_branch_count() > 1;
    let search = if calls {
        "Search calls"
    } else {
        "Search steps"
    };
    view! {
        <div class="wb-toolbar" data-feed-filter=(if calls { "calls" } else { "steps" })>
            if branches {
                <button type="button" class="btn" data-tree-toggle="true" aria-controls="tree" aria-label="Branches" aria-keyshortcuts="[" title="Show or hide branches">
                    "Branches"
                </button>
            }
            <label class="x-search">
                <input type="search" class="filter-input" data-filter-text="true" placeholder=(search) aria-label=(search) aria-keyshortcuts="/">
                <kbd aria-hidden="true">"/"</kbd>
            </label>
            <button type="button" class="btn" aria-controls="feed-filters" aria-expanded="false">
                "Filters" <span data-filter-count="true"></span>
            </button>
            if !calls {
                <button type="button" class="btn" data-expand-all="true" title="Expand page">"Expand"</button>
            }
            <div id="feed-filters" role="group" aria-label="Filters" hidden="hidden">
                <button type="button" class="btn btn-sm" data-filter-flag="error" aria-pressed="false">"Errors"</button>
                if calls {
                    <button type="button" class="btn btn-sm" data-filter-flag="warning" aria-pressed="false">"Warnings"</button>
                } else {
                    <button type="button" class="btn btn-sm" data-filter-flag="tools" aria-pressed="false">"Tool calls"</button>
                    <button type="button" class="btn btn-sm" data-filter-flag="compaction" aria-pressed="false">"Compactions"</button>
                    <button type="button" class="btn btn-sm" data-filter-flag="hide-system" aria-pressed="false"
                        title="Keep compactions, tools and errors visible">"Hide system"</button>
                }
            </div>
        </div>
    }
}

fn call_header<'a>(cx: &'a Cx, model: &'a Model) -> impl View + 'a {
    view! {
        <div class="wb-feed-head">
            <h2 class="wb-feed-title">"Model calls"</h2>
            <a class="btn btn-sm" href=(url("/requests", [("session", model.id())]))>"Request log ↗"</a>
        </div>
        (toolbar(cx, model, true).boxed())
    }
}

fn directory<'a>(
    cx: &'a Cx,
    model: &'a Model,
    q: &'a Selection,
    feed: &'a feed::Feed,
) -> impl View + 'a {
    view! {
        <div class="x-list">
            for pos in feed.rows() {
                let id = &model.calls[pos];
                let ordinal = pos + 1;
                let c = &model.graph().call_path(id).expect("indexed call").envelope;
                let timing = model.session.conversation.transcript.call_metrics().get(&c.id);
                let summary = model.request_summaries.get(&c.id);
                let out_str = outcome(c);
                let prompt_toks = summary.and_then(|s| s.prompt);
                let out_toks = summary.and_then(|s| s.output).map(u128::from);
                let cache_read = summary.and_then(|s| s.cached).map(u128::from);
                let cache_pct = cache_hit_label(prompt_toks, cache_read);
                let has_warn = summary.is_some_and(|s| s.has_translation_warnings);
                <a class="x-call"
                    data-call-id=(&c.id)
                    data-inspect-link="true"
                    href=(navigation::call_url(model, q, id))
                    if q.call.as_ref() == Some(&c.id) { aria-current="location" }
                    data-index=(ordinal)
                    data-role=(out_str)
                    if let Some(ns) = timing.and_then(|m| m.started_at_ns) { data-start-ns=(ns) }
                    if let Some(ns) = timing.and_then(|m| m.duration_ns) { data-duration-ns=(ns) }
                    if let Some(ns) = timing.and_then(|m| m.time_to_first_token_ns) { data-first-ns=(ns) }>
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
                    <div class="x-call-tokens" title="Input / output tokens">
                        if prompt_toks.is_some() || out_toks.is_some() {
                            <span>(compact_number(prompt_toks)) " / " (compact_number(out_toks))</span>
                            if let Some(pct) = &cache_pct {
                                <span class="block text-[11px] text-muted">(pct) " cached"</span>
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

fn timeline<'a>(cx: &'a Cx, model: &'a Model, t: &'a TrajectoryWithSteps) -> impl View + 'a {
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
            <a class="btn btn-sm" data-inspect-link="true" href=(branch_details_href)>"Details"</a>
        </div>
        (toolbar(cx, model, false).boxed())
        if let Some(parent) = parent {
            <div class="x-parent">
                <a class="trace-link" href=(link(model.id(), &parent.trajectory_id, t.trajectory.parent_step_id, t.trajectory.parent_action_id.as_deref(), None))>
                    "← " (&model.branch(parent).label)
                    if let Some(n) = t.trajectory.parent_step_id { " · Step " (n) }
                </a>
                if t.trajectory.parent_steps_excluded == Some(true) && let Some(count) = t.trajectory.parent_step_id {
                    if count > TURNS_PER_PAGE {
                        <span class="ml-2">(count) " shared parent steps"</span>
                    } else {
                        <details class="mt-2">
                            <summary class="text-xs text-muted hover:text-ink">(count) " shared parent steps"</summary>
                            <div class="x-steps">
                                for s in parent.steps.iter().take(count) {
                                    (row(cx, model, parent, s, false).boxed())
                                }
                            </div>
                        </details>
                    }
                }
            </div>
        }
        if t.steps.is_empty() {
            <p class="py-10 text-center text-sm text-muted">"No steps in this branch."</p>
        }
    }
}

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
            if s.compaction.is_some() { data-compaction="true" }
            if has_err { data-error="true" }>
            <header class="x-step-head">
                <a class="x-select" data-inspect-link="true" href=(target(None, None)) title="Open step details">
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
                        <span title="Input / output tokens">(toks)</span>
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
                    (compaction(cx, model, t, c).boxed())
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
                for child in t.trajectory.child_trajectory_ids.iter().filter_map(|id| model.get(id)).filter(|c| model.branch(c).visible && c.trajectory.parent_step_id == s.step_id) {
                    <a class="x-child" href=(link(model.id(), &child.trajectory_id, None, None, None))>
                        "↳ " (&model.branch(child).label) " · " (navigation::count(child))
                    </a>
                }
                if s.modified_fields.values().any(|field| field.truncation.is_some()) {
                    <span class="pill pill-warning">"Truncated step"</span>
                }
            </div>
        </article>
    }
}

fn compaction<'a>(
    cx: &'a Cx,
    model: &'a Model,
    t: &'a TrajectoryWithSteps,
    c: &'a v2::CompactionInfo,
) -> impl View + 'a {
    let replayed: Vec<_> = c.replayed_step_ids().collect();
    let original = move |step| {
        // A delta branch omits the shared prefix from its own list of steps.
        let trajectory = t
            .trajectory
            .parent_trajectory_id
            .as_deref()
            .filter(|_| {
                t.trajectory.parent_steps_excluded == Some(true)
                    && t.trajectory.parent_step_id.is_some_and(|end| step <= end)
            })
            .unwrap_or(&t.trajectory_id);
        link(model.id(), trajectory, Some(step), None, None)
    };
    view! {
        <details class="x-compaction-box">
            <summary>
                "Context compaction summary"
                if !replayed.is_empty() {
                    " · " (replayed.len()) (if replayed.len() == 1 { " message" } else { " messages" }) " carried forward"
                }
            </summary>
            <div class="mt-2 space-y-2">
                if let (Some(start), Some(end)) = (c.step_id_start, c.step_id_end) {
                    <p class="text-muted">"Compacted steps " (start) "–" (end)</p>
                }
                if !replayed.is_empty() {
                    <div class="flex flex-wrap items-center gap-2">
                        <span class="text-muted">"Original steps"</span>
                        for &id in &replayed {
                            <a class="trace-link inline-flex min-h-6 min-w-6 items-center justify-center"
                                aria-label=(format!("Open original step {id}"))
                                data-inspect-link="true" href=(original(id))>"#" (id)</a>
                        }
                    </div>
                }
                if let Some(summary) = c.summary.as_deref() {
                    <div class="x-step-text">(summary)</div>
                } else {
                    <p class="text-muted">"Summary unavailable"</p>
                }
            </div>
        </details>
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
            if part.modified_fields.values().any(|field| field.truncation.is_some()) {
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
                if a.modified_fields.values().any(|field| field.truncation.is_some()) {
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
                                    <pre>if let Some(text) = &p.text { (text) } else { (pretty(p)) }</pre>
                                    if p.modified_fields.values().any(|field| field.truncation.is_some()) {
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
