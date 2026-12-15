//! Keep full text and tool output on the server outside the current page.
//! The chart and the inspector navigate the same ordered, filtered index.

use mpx_atif::v2::{Step, TrajectoryWithSteps};
use serde::{Deserialize, Serialize};
use topcoat::{
    Result,
    context::{Cx, context},
    router::{error::not_found, page},
    view::{View, ViewExt, view},
};

use super::{
    Model, Selection, TURNS_PER_PAGE, Viewer, evidence, identifier, link, load, outcome, query,
    resolve_selection,
};

#[derive(Deserialize)]
pub(super) struct Filter {
    page: Option<usize>,
    revision: Option<String>,
    search: Option<String>,
    flags: Option<String>,
}

// Step numbers can start above 1 on branches with a shared prefix.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Point<'a> {
    index: usize,
    kind: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    call: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    input: Option<u128>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_read: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    output: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    duration: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    first: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cost: Option<f64>,
}

impl<'a> Point<'a> {
    fn step(s: &'a Step) -> Self {
        let metrics = s.metrics.as_ref();
        Self {
            index: s.step_id.unwrap_or_default(),
            kind: if s.error.is_some() {
                "Error"
            } else if s.compaction.is_some() {
                "Summary"
            } else if s.actions.is_empty() {
                &s.source
            } else {
                "Tool"
            },
            call: evidence(&s.extensions, "call_id"),
            input: metrics.and_then(|m| m.input_tokens).map(u128::from),
            cache_read: metrics.and_then(|m| m.cache_read_tokens),
            output: metrics.and_then(|m| m.output_tokens),
            duration: metrics.and_then(|m| m.duration_ms),
            first: metrics.and_then(|m| m.time_to_first_token_ms),
            cost: metrics.and_then(|m| m.cost_usd),
        }
    }

    fn call(ordinal: usize, model: &'a Model) -> Self {
        let id = &model.calls[ordinal];
        let call = &model.graph().call_path(id).expect("indexed call").envelope;
        let summary = model.request_summaries.get(id);
        let timing = model.graph().call_metrics().get(id);
        let millis = |ns| std::time::Duration::from_nanos(ns).as_secs_f64() * 1_000.0;
        Self {
            index: ordinal + 1,
            kind: outcome(call),
            call: Some(id),
            input: summary.and_then(|s| s.prompt),
            cache_read: summary.and_then(|s| s.cached),
            output: summary.and_then(|s| s.output),
            duration: timing.and_then(|m| m.duration_ns).map(millis),
            first: timing.and_then(|m| m.time_to_first_token_ns).map(millis),
            cost: timing.and_then(|m| m.cost_usd),
        }
    }
}

fn matches_step(model: &Model, s: &Step, term: &str) -> bool {
    let contains = |value: &str| value.to_lowercase().contains(term);
    contains(&s.source)
        || s.step_id.is_some_and(|n| contains(&format!("{n:02}")))
        || s.model
            .as_ref()
            .and_then(|m| m.name.as_deref())
            .is_some_and(contains)
        || evidence(&s.extensions, "call_id").is_some_and(|id| {
            contains(id)
                || model
                    .call_ordinal(id)
                    .is_some_and(|n| contains(&format!("call #{n}")))
        })
        || s.compaction
            .as_ref()
            .is_some_and(|c| contains("compaction") || c.summary.as_deref().is_some_and(contains))
        || s.error
            .as_ref()
            .is_some_and(|e| contains("step error") || contains(&super::pretty(e)))
        || s.content.iter().any(|p| match (&p.text, &p.reasoning) {
            (Some(text), _) => contains(text),
            (_, Some(reasoning)) => {
                contains("reasoning") || reasoning.text.as_deref().is_some_and(contains)
            }
            _ => p.action_id.is_none() && contains(&super::pretty(p)),
        })
        || s.actions.iter().any(|a| {
            contains(&a.action_id)
                || a.name.as_deref().is_some_and(contains)
                || a.arguments
                    .as_ref()
                    .is_some_and(|args| contains(&super::pretty(args)))
                || a.output.iter().any(|part| {
                    part.text
                        .as_deref()
                        .map_or_else(|| contains(&super::pretty(part)), contains)
                })
        })
}

fn matches_call(model: &Model, id: &str, n: usize, term: &str) -> bool {
    let c = &model.graph().call_path(id).expect("indexed call").envelope;
    let contains = |value: &str| value.to_lowercase().contains(term);
    contains(id)
        || contains(&format!("#{n}"))
        || contains(&format!("Sequence {}", c.sequence))
        || contains(&c.request.model)
        || contains(outcome(c))
        || contains(super::super::call_purpose(c.kind))
        || model.request_summaries.get(id).is_some_and(|s| {
            s.protocol.as_deref().is_some_and(contains)
                || s.upstream_protocol.as_deref().is_some_and(contains)
                || s.status.is_some_and(|status| contains(&status.to_string()))
                || (s.has_translation_warnings && contains("warn"))
        })
        || model
            .sources
            .get(id)
            .and_then(|s| s.first())
            .is_some_and(|src| {
                contains(&model.branches[src.trajectory].label)
                    || src
                        .step
                        .is_some_and(|step| contains(&format!("Step {step}")))
            })
}

impl Filter {
    // Without a filter the position is the ordinal. Page changes can then
    // skip directly to the requested rows without visiting the full session.
    fn matching_ordinals(
        &self,
        model: &Model,
        t: &TrajectoryWithSteps,
        calls: bool,
    ) -> Option<Vec<usize>> {
        let term = self
            .search
            .as_deref()
            .unwrap_or_default()
            .trim()
            .to_lowercase();
        let flags = self.flags.as_deref().unwrap_or_default();
        if term.is_empty() && flags.is_empty() {
            return None;
        }
        let flag = |name| flags.split(',').any(|f| f == name);
        let errors = flag("error");
        if calls {
            let warnings = flag("warning");
            return Some(
                (0..model.calls.len())
                    .filter(|&i| {
                        let id = &model.calls[i];
                        (!errors
                            || outcome(
                                &model.graph().call_path(id).expect("indexed call").envelope,
                            ) == "Error")
                            && (!warnings
                                || model
                                    .request_summaries
                                    .get(id)
                                    .is_some_and(|s| s.has_translation_warnings))
                            && (term.is_empty() || matches_call(model, id, i + 1, &term))
                    })
                    .collect(),
            );
        }
        let tools = flag("tools");
        let hide_system = flag("hide-system");
        let compactions = flag("compaction");
        Some(
            (0..t.steps.len())
                .filter(|&i| {
                    let s = &t.steps[i];
                    let system_prompt = s.source == "system"
                        && s.compaction.is_none()
                        && s.error.is_none()
                        && s.actions.is_empty();
                    (!hide_system || !system_prompt)
                        && (!compactions || s.compaction.is_some())
                        && (!tools || !s.actions.is_empty())
                        && (!errors
                            || s.error.is_some()
                            || s.actions
                                .iter()
                                .any(|a| a.errored == Some(true) || a.error.is_some()))
                        && (term.is_empty() || matches_step(model, s, &term))
                })
                .collect(),
        )
    }
}

pub(super) struct Feed {
    index: Option<String>,
    rows: Vec<usize>,
    total: usize,
    page: usize,
    pages: usize,
}

impl Feed {
    pub(super) fn new(
        filter: &Filter,
        model: &Model,
        t: &TrajectoryWithSteps,
        q: &Selection,
    ) -> Self {
        let calls = q.tab.as_deref() == Some("calls");
        let matched = filter.matching_ordinals(model, t, calls);
        let len = if calls {
            model.calls.len()
        } else {
            t.steps.len()
        };
        let total = matched.as_ref().map_or(len, Vec::len);
        let ordinal = |i| matched.as_ref().map_or(i, |indices| indices[i]);
        let pages = total.div_ceil(TURNS_PER_PAGE).max(1);
        let page = filter
            .page
            .unwrap_or_else(|| {
                let selected = if calls {
                    q.call
                        .as_deref()
                        .and_then(|id| model.call_ordinal(id))
                        .map(|n| n - 1)
                } else {
                    q.step
                        .and_then(|n| t.steps.binary_search_by_key(&Some(n), |s| s.step_id).ok())
                };
                selected
                    .and_then(|i| {
                        matched
                            .as_ref()
                            .map_or(Some(i), |indices| indices.binary_search(&i).ok())
                    })
                    .unwrap_or_default()
                    / TURNS_PER_PAGE
                    + 1
            })
            .clamp(1, pages);

        // A page change can reuse the browser's index for the same filters and
        // projection. A newly projected session always supplies a fresh index.
        let index = (filter.revision.as_ref() != Some(&model.revision)).then(|| {
            let points = (0..total).map(ordinal).map(|i| {
                if calls {
                    Point::call(i, model)
                } else {
                    Point::step(&t.steps[i])
                }
            });
            let mut bytes = Vec::new();
            serde::Serializer::collect_seq(&mut serde_json::Serializer::new(&mut bytes), points)
                .expect("serializable feed index");
            String::from_utf8(bytes).expect("JSON is UTF-8")
        });
        let rows = ((page - 1) * TURNS_PER_PAGE..total)
            .take(TURNS_PER_PAGE)
            .map(ordinal)
            .collect();
        Self {
            index,
            rows,
            total,
            page,
            pages,
        }
    }

    const fn start(&self) -> usize {
        (self.page - 1) * TURNS_PER_PAGE
    }

    pub(super) fn rows(&self) -> impl Iterator<Item = usize> {
        self.rows.iter().copied()
    }

    fn pager(
        &self,
        cx: &Cx,
        model: &Model,
        t: &TrajectoryWithSteps,
        calls: bool,
    ) -> impl View + use<> {
        let cx = cx.clone();
        let page = self.page;
        let pages = self.pages;
        let total = self.total;
        let start = self.start();
        let base = link(model.id(), &t.trajectory_id, None, None, None);
        let href = move |n| format!("{base}{}&page={n}", if calls { "&tab=calls" } else { "" });
        view! {
            if pages > 1 {
                <nav class="x-pages" aria-label=(if calls { "Call pages" } else { "Step pages" })>
                    <span><strong>(start + 1) "–" ((start + TURNS_PER_PAGE).min(total))</strong> " of " (total)</span>
                    <div>
                        if page > 1 {
                            <a class="btn btn-sm" data-page="1" href=(href(1)) title="First page" aria-label="First page">"«"</a>
                            <a class="btn btn-sm" data-page=(page - 1) href=(href(page - 1)) title="Previous page" aria-label="Previous page">"‹"</a>
                        } else {
                            <button class="btn btn-sm" type="button" disabled="disabled" aria-label="First page">"«"</button>
                            <button class="btn btn-sm" type="button" disabled="disabled" aria-label="Previous page">"‹"</button>
                        }
                        <label>
                            <span>"Page"</span>
                            <input type="number" min="1" max=(pages) value=(page) aria-label="Go to page" title="Enter a page number and press Enter">
                            " / " (pages)
                        </label>
                        if page < pages {
                            <a class="btn btn-sm" data-page=(page + 1) href=(href(page + 1)) title="Next page" aria-label="Next page">"›"</a>
                            <a class="btn btn-sm" data-page=(pages) href=(href(pages)) title="Last page" aria-label="Last page">"»"</a>
                        } else {
                            <button class="btn btn-sm" type="button" disabled="disabled" aria-label="Next page">"›"</button>
                            <button class="btn btn-sm" type="button" disabled="disabled" aria-label="Last page">"»"</button>
                        }
                    </div>
                </nav>
            }
        }
    }

    pub(super) fn render<'a>(
        &'a self,
        cx: &'a Cx,
        model: &'a Model,
        t: &'a TrajectoryWithSteps,
        q: &'a Selection,
    ) -> impl View + 'a {
        let calls = q.tab.as_deref() == Some("calls");
        view! {
            <div class="x-window" data-page=(self.page) data-page-size=(TURNS_PER_PAGE) data-revision=(&model.revision)>
                if let Some(points) = &self.index {
                    <template data-points="true">(points)</template>
                }
                (self.pager(cx, model, t, calls).boxed())
                if calls {
                    (super::directory(cx, model, q, self).boxed())
                } else {
                    <div class="x-steps x-list">
                        for i in self.rows() {
                            let s = &t.steps[i];
                            (super::row(cx, model, t, s, q.step == s.step_id).boxed())
                        }
                    </div>
                }
            </div>
        }
    }
}

#[page("/session/feed")]
pub(in crate::trace::web) async fn fragment(cx: &Cx) -> Result<impl View> {
    let mut q: Selection = query(cx)?;
    let id = q.id.as_deref().ok_or_else(not_found)?;
    identifier(id)?;
    let model = load(context::<Viewer>(cx), id)
        .await?
        .ok_or_else(not_found)?;
    let (idx, _) = resolve_selection(&model, &mut q)?;
    let filter = query(cx)?;
    Ok(view! {
        let t = &model.doc.trajectories[idx];
        let feed = Feed::new(&filter, &model, t, &q);
        (feed.render(cx, &model, t, &q).boxed())
    })
}
