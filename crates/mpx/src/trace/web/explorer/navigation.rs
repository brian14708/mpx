use std::collections::HashMap;

use topcoat::{
    context::Cx,
    view::{View, view},
};

use super::{
    AtifTrajectoriesDocument, AtifV2Session, Model, Selection, TrajectoryWithSteps, evidence, link,
    url,
};

#[derive(Debug)]
pub(super) struct Branch {
    pub(super) label: String,
    preview: String,
    pub(super) main: bool,
    pub(super) visible: bool,
}

fn has_own_user_turn(t: &TrajectoryWithSteps) -> bool {
    let shared = if t.trajectory.parent_steps_excluded == Some(true) {
        0
    } else {
        t.trajectory.parent_step_id.unwrap_or_default()
    };
    t.steps
        .iter()
        .skip(shared)
        .any(|step| step.source == "user")
}

pub(super) fn branches(doc: &AtifTrajectoriesDocument, session: &AtifV2Session) -> Vec<Branch> {
    let tip = session
        .conversation
        .transcript
        .main()
        .map(mpx_graph::Thread::tip_id);
    let mut numbers = HashMap::new();
    doc.trajectories
        .iter()
        .map(|t| {
            let meta = &t.trajectory;
            let reason = meta.parent_reason.as_deref();
            // Interrupted retries and replay branches often contain only a
            // cancelled/duplicate agent step from the shared turn. Keep those
            // out of navigation. A branch that introduces its own user turn,
            // or a delegated worker, remains reachable.
            let visible = !matches!(reason, Some("rewind" | "interrupted")) || has_own_user_turn(t);
            let main = tip.is_some()
                && tip == evidence(&meta.extensions, "tip_call_id")
                && meta.parent_trajectory_id.is_none();
            let title = meta
                .title
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty() && *s != t.trajectory_id);
            let label = if main {
                "Main conversation".into()
            } else {
                let kind = match reason {
                    Some("retry") => "Retry",
                    Some("rewind") if visible => "Rewind",
                    Some("interrupted") if visible => "Interrupted",
                    Some("subagent") => "Subagent",
                    Some(_) => "Branch",
                    None => "Conversation",
                };
                let n = numbers.entry(kind).or_insert(0usize);
                *n += 1;
                match (reason, title) {
                    (Some("subagent"), Some(name)) => name.to_owned(),
                    _ => format!("{kind} {n}"),
                }
            };
            let preview = title
                .filter(|s| *s != label)
                .or_else(|| {
                    t.steps
                        .iter()
                        .filter(|s| s.source == "user")
                        .flat_map(|s| &s.content)
                        .filter_map(|p| p.text.as_deref())
                        .find(|text| !text.trim().is_empty() && text.trim() != label)
                })
                .or_else(|| {
                    t.steps
                        .iter()
                        .find_map(|s| s.model.as_ref()?.name.as_deref())
                })
                .unwrap_or_default()
                .trim_start()
                .chars()
                .take(120)
                .collect();
            Branch {
                label,
                preview,
                main,
                visible,
            }
        })
        .collect()
}

pub(super) fn count(t: &TrajectoryWithSteps) -> String {
    match t.steps.len() {
        1 => "1 step".into(),
        n => format!("{n} steps"),
    }
}

pub(super) fn sidebar<'a>(cx: &'a Cx, model: &'a Model, selected: &'a str) -> impl View + 'a {
    let branch_count = model.visible_branch_count();
    view! {
        <aside id="tree" class="wb-pane" aria-label="Session branches">
            <div class="wb-pane-head">
                <span>"Branches" <small class="ml-1">(branch_count)</small></span>
                <button type="button" class="btn btn-sm btn-ghost x-mobile" data-mobile-close="tree">"Close"</button>
            </div>
            if branch_count > 4 {
                <div class="tree-search">
                    <input type="search" class="filter-input" placeholder="Filter branches…" aria-label="Filter branches">
                    <p class="mt-2 text-xs text-muted" role="status" hidden="hidden">"No matching branches"</p>
                </div>
            }
            for t in model.tree() {
                let b = model.branch(t);
                <a class="x-branch" title=(&t.trajectory_id)
                    href=(link(model.id(), &t.trajectory_id, None, None, None))
                    if t.trajectory_id == selected { aria-current="location" }>
                    for _ in 0..t.trajectory.trajectory_depth.unwrap_or_default().min(4) {
                        <span class="x-branch-indent" aria-hidden="true"></span>
                    }
                    <div class="x-branch-body">
                        <div class="x-branch-title">
                            <span class="truncate">(&b.label)</span>
                        </div>
                        if !b.preview.is_empty() {
                            <span class="x-snippet">(&b.preview)</span>
                        }
                        <div class="x-branch-meta">
                            <span>(count(t))</span>
                            if let Some(n) = t.trajectory.parent_step_id {
                                <span>"· from #" (n)</span>
                            }
                            if let Some(status) = &t.trajectory.status {
                                <span>"· " (status)</span>
                            }
                        </div>
                    </div>
                </a>
            }
        </aside>
    }
}

pub(super) fn call_url(model: &Model, q: &Selection, id: &str) -> String {
    url(
        "/session",
        [
            ("id", model.id()),
            (
                "trajectory",
                q.trajectory.as_deref().expect("selected branch"),
            ),
            ("tab", "calls"),
            ("call", id),
        ],
    )
}
