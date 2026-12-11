use std::collections::{HashMap, HashSet};

use mpx_graph::{Delegation, MessageGraph, Thread};
use mpx_store::ConversationKey;
use topcoat::{
    context::Cx,
    view::{BoxView, View, ViewExt, view},
};

use super::conversation_url;

pub(super) struct Entry {
    label: String,
    href: String,
    current: bool,
    children: Vec<Self>,
}

impl Entry {
    pub(super) const fn has_children(&self) -> bool {
        !self.children.is_empty()
    }
}

struct Transcript<'a> {
    call: &'a str,
    history: &'a str,
    label: String,
}

impl<'a> Transcript<'a> {
    const fn new(call: &'a str, label: String) -> Self {
        Self {
            call,
            history: call,
            label,
        }
    }
}

pub(super) fn entries(
    key: &ConversationKey,
    graph: &MessageGraph,
    primary: Thread<'_>,
    selected: Thread<'_>,
) -> Vec<Entry> {
    let primary_compaction = detached_compaction(primary);
    let primary_selected = is_primary_history(primary, selected);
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
    let branches = main_branches(primary, selected, selected.is_main() && !primary_selected);
    // A pinned call can still open after a newer call takes its place among the tips.
    for thread in std::iter::once(selected).chain(graph.tips()) {
        let call = thread.tip();
        if call == primary.tip() || call == primary_call {
            continue;
        }
        if let Some(start) = detached_compaction(thread) {
            if starts.insert(start) {
                continuations.push((call, start));
            }
        } else if let Some(id) = thread.id() {
            if (thread.is_main() && primary.is_main()) || !threads.insert(id) {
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
        (None, Some(_)) if branches.is_empty() && agents.is_empty() && continuations.is_empty() => {
            thread_label(primary, "Conversation")
        }
        (None, Some(_)) => "Main conversation".to_owned(),
        (None, None) => "Conversation".to_owned(),
    };
    let mut transcripts = vec![Transcript {
        call: primary_call,
        history: primary.tip(),
        label: primary_label,
    }];
    transcripts.extend(branches.into_iter().map(|(call, history)| Transcript {
        call,
        history,
        label: format!("Conversation branch ({})", short_id(history)),
    }));
    transcripts.extend(
        continuations
            .into_iter()
            .map(|(call, start)| Transcript::new(call, continuation_label(start))),
    );
    transcripts.extend(agent_entries(&agents));
    if !transcripts.iter().any(|entry| entry.call == selected.tip()) {
        transcripts.push(Transcript::new(
            selected.tip(),
            "Conversation branch".to_owned(),
        ));
    }
    nest(key, graph, selected.tip(), &transcripts)
}

fn is_primary_history(primary: Thread<'_>, selected: Thread<'_>) -> bool {
    if selected.tip() == primary.tip() {
        return true;
    }
    match (detached_compaction(primary), detached_compaction(selected)) {
        (Some(start), Some(selected_start)) => start == selected_start,
        (None, None)
            if (primary.is_main() && selected.is_main())
                || (primary.id().is_none() && selected.id().is_none()) =>
        {
            primary.calls().iter().any(|call| call.id == selected.tip())
        }
        (None, None) => primary.id() == selected.id(),
        _ => false,
    }
}

fn main_branches<'a>(
    primary: Thread<'a>,
    selected: Thread<'a>,
    pin_selected: bool,
) -> Vec<(&'a str, &'a str)> {
    if !primary.is_main() {
        return Vec::new();
    }
    let mut pinned = false;
    primary
        .tips()
        .filter(|tip| tip.tip() != primary.tip() && detached_compaction(*tip).is_none())
        .map(|tip| {
            if pin_selected && !pinned && tip.calls().iter().any(|call| call.id == selected.tip()) {
                pinned = true;
                (selected.tip(), tip.tip())
            } else {
                (tip.tip(), tip.tip())
            }
        })
        .collect()
}

fn agent_entries<'a>(agents: &'a [(&'a str, String)]) -> impl Iterator<Item = Transcript<'a>> {
    agents
        .chunk_by(|left, right| left.1 == right.1)
        .flat_map(|group| {
            group.iter().map(|(call, label)| {
                let label = if group.len() > 1 {
                    format!("{label} ({})", short_id(call))
                } else {
                    label.clone()
                };
                Transcript::new(call, label)
            })
        })
}

fn nest(
    key: &ConversationKey,
    graph: &MessageGraph,
    selected: &str,
    transcripts: &[Transcript<'_>],
) -> Vec<Entry> {
    let histories: Vec<_> = transcripts
        .iter()
        .map(|entry| {
            graph.thread(entry.history).map(|thread| {
                // Links to earlier requests keep their place in the current tree.
                if thread.tip() == selected && !thread.is_main() && thread.id().is_some() {
                    thread
                        .tips()
                        .find(|tip| tip.calls().iter().any(|call| call.id == selected))
                        .unwrap_or(thread)
                } else {
                    thread
                }
            })
        })
        .collect();
    let mut by_thread = HashMap::<_, Vec<_>>::new();
    for (index, history) in histories.iter().enumerate() {
        if let Some(id) = history.and_then(Thread::id) {
            by_thread.entry(id).or_default().push(index);
        }
    }
    let mut descendants = vec![Vec::new(); transcripts.len()];
    let mut roots = Vec::new();
    for (index, history) in histories.iter().enumerate() {
        let parent = history.and_then(Thread::delegation).and_then(|link| {
            let Delegation { parent, launches } = link;
            let candidates = by_thread.get(parent.id()?)?;
            let mut matches = candidates.iter().copied().filter(|&candidate| {
                let Some(branch) = histories[candidate] else {
                    return false;
                };
                if launches.is_empty() {
                    branch.tip() == parent.tip()
                        && parent.tips().all(|tip| tip.root().id == parent.root().id)
                } else {
                    branch
                        .calls()
                        .iter()
                        .any(|call| launches.iter().any(|launch| launch.call_id() == call.id))
                }
            });
            let parent_index = matches.next()?;
            matches.next().is_none().then_some(parent_index)
        });
        if let Some(parent) = parent {
            descendants[parent].push(index);
        } else {
            roots.push(index);
        }
    }
    roots
        .into_iter()
        .map(|index| build_entry(key, selected, transcripts, &descendants, index))
        .collect()
}

fn build_entry(
    key: &ConversationKey,
    selected: &str,
    transcripts: &[Transcript<'_>],
    descendants: &[Vec<usize>],
    index: usize,
) -> Entry {
    let transcript = &transcripts[index];
    Entry {
        label: transcript.label.clone(),
        href: conversation_url(key, Some(transcript.call)),
        current: transcript.call == selected,
        children: descendants[index]
            .iter()
            .map(|&child| build_entry(key, selected, transcripts, descendants, child))
            .collect(),
    }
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
    current_entry(entries).map_or("Conversation", |entry| entry.label.as_str())
}

fn current_entry(entries: &[Entry]) -> Option<&Entry> {
    entries.iter().find_map(|entry| {
        if entry.current {
            Some(entry)
        } else {
            current_entry(&entry.children)
        }
    })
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
                        (branch_view(cx, entry))
                    }
                </ul>
            </details>
        </nav>
    }
}

fn branch_view(cx: &Cx, entry: Entry) -> BoxView<'static> {
    let cx = cx.clone();
    view! {
        <li class="min-w-0">
            <a href=(entry.href) class="transcript-switcher-link" title=(&entry.label)
                if entry.current { aria-current="page" }>
                <span>(entry.label)</span>
            </a>
            if !entry.children.is_empty() {
                <ul class="transcript-switcher-children">
                    for child in entry.children {
                        (branch_view(cx, child))
                    }
                </ul>
            }
        </li>
    }
    .boxed()
}
