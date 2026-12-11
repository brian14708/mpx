use std::collections::HashSet;

use mpx_graph::{MessageGraph, Thread};
use mpx_store::ConversationKey;
use topcoat::{
    context::Cx,
    view::{View, view},
};

use super::conversation_url;

pub(super) struct Entry {
    label: String,
    href: String,
    current: bool,
}

pub(super) fn entries(
    key: &ConversationKey,
    graph: &MessageGraph,
    primary: Thread<'_>,
    selected: Thread<'_>,
) -> mpx_graph::Result<Vec<Entry>> {
    let primary_compaction = detached_compaction(primary);
    let selected_compaction = detached_compaction(selected);
    let primary_selected = selected.tip() == primary.tip()
        || match (primary_compaction, selected_compaction) {
            (Some(start), Some(selected_start)) => start == selected_start,
            (None, None) => match (primary.id(), selected.id()) {
                (Some(primary), Some(selected)) => primary == selected,
                (None, None) => primary.calls().iter().any(|call| call.id == selected.tip()),
                _ => false,
            },
            _ => false,
        };
    let primary_call = if primary_selected {
        selected.tip()
    } else {
        primary.tip()
    };
    let mut starts: HashSet<_> = primary_compaction.into_iter().collect();
    let mut threads: HashSet<_> = primary
        .id()
        .filter(|_| primary_compaction.is_none())
        .into_iter()
        .collect();
    let mut unidentified_roots = HashSet::from([primary.root().id]);
    let selected_unidentified_root = selected.id().is_none().then(|| selected.root().id);
    let mut continuations = Vec::new();
    let mut agents = Vec::new();
    // A pinned call can still open after a newer call takes its place among the tips.
    for thread in std::iter::once(selected).chain(graph.tips()?) {
        let call = thread.tip();
        if call == primary.tip() || call == primary_call {
            continue;
        }
        if let Some(start) = detached_compaction(thread) {
            if starts.insert(start) {
                continuations.push((call, start));
            }
        } else if let Some(id) = thread.id() {
            if !threads.insert(id) {
                continue;
            }
            let fallback = if thread.delegation().is_some() {
                "Subagent"
            } else {
                "Agent thread"
            };
            agents.push((call, thread_label(thread, fallback)));
        } else {
            let root = thread.root().id;
            // A continuation distinguishes a continuing history from a one-off request.
            if call != root && unidentified_roots.insert(root) {
                let call = if selected_unidentified_root == Some(root) {
                    selected.tip()
                } else {
                    call
                };
                agents.push((call, "Agent thread".to_owned()));
            }
        }
    }
    agents.sort_unstable_by(|left, right| (&left.1, left.0).cmp(&(&right.1, right.0)));
    let continuation_label = |start| {
        if starts.len() == 1 {
            "Continuation".to_owned()
        } else {
            format!("Continuation ({})", short_id(start))
        }
    };
    let primary_label = match (primary_compaction, primary.id()) {
        (Some(start), _) => continuation_label(start),
        (None, Some(_)) if agents.is_empty() && continuations.is_empty() => {
            thread_label(primary, "Conversation")
        }
        (None, Some(_)) => "Main conversation".to_owned(),
        (None, None) => "Conversation".to_owned(),
    };
    let entry = |call, label| Entry {
        label,
        href: conversation_url(key, Some(call)),
        current: call == selected.tip(),
    };
    let mut entries = vec![entry(primary_call, primary_label)];
    entries.extend(
        continuations
            .into_iter()
            .map(|(call, start)| entry(call, continuation_label(start))),
    );
    for group in agents.chunk_by(|left, right| left.1 == right.1) {
        entries.extend(group.iter().map(|(call, label)| {
            let label = if group.len() > 1 {
                format!("{label} ({})", short_id(call))
            } else {
                label.clone()
            };
            entry(call, label)
        }));
    }
    if !entries.iter().any(|entry| entry.current) {
        entries.push(entry(selected.tip(), "Conversation branch".to_owned()));
    }
    Ok(entries)
}

fn detached_compaction(thread: Thread<'_>) -> Option<&str> {
    let root = thread.root();
    root.compaction.map(|_| root.id)
}

fn short_id(id: &str) -> String {
    id.chars().take(8).collect()
}

fn thread_label(thread: Thread<'_>, fallback: &str) -> String {
    match (
        thread.label(),
        thread.id().and_then(|id| id.strip_prefix("claude:")),
    ) {
        (Some(label), _) => label.to_owned(),
        (None, Some(agent_id)) => format!("Claude subagent · {}", short_id(agent_id)),
        (None, None) => fallback.to_owned(),
    }
}

pub(super) fn active_label(entries: &[Entry]) -> &str {
    entries
        .iter()
        .find(|entry| entry.current)
        .map_or("Conversation", |entry| entry.label.as_str())
}

pub(super) fn navigation(cx: &Cx, entries: Vec<Entry>) -> impl View {
    let label = active_label(&entries).to_owned();
    view! {
        <nav aria-label="Transcripts" class="panel">
            <details class="transcript-switcher" open="open">
                <summary class="transcript-switcher-heading">
                    <span class="hidden lg:inline">"Transcripts"</span>
                    <span class="min-w-0 truncate lg:hidden" title=(&label)>
                        <span class="sr-only">"Switch transcript. Current transcript is "</span>(&label)
                    </span>
                    <span class="ml-auto text-xs font-medium text-muted lg:hidden" aria-hidden="true">"Switch"</span>
                </summary>
                <ul class="transcript-switcher-list">
                    for entry in entries {
                        <li class="min-w-0">
                            <a href=(entry.href) class="transcript-switcher-link" title=(&entry.label)
                                if entry.current { aria-current="page" }>
                                <span>(entry.label)</span>
                            </a>
                        </li>
                    }
                </ul>
            </details>
        </nav>
    }
}
