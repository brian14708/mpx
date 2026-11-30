use std::collections::{BTreeMap, HashMap, HashSet};

use mpx_protocol::{ContentBlock, Role};
use mpx_store::{CallHeader, ConversationKey, MessageNode, Sqlite, StoredMessage};
use serde::Deserialize;
use topcoat::{
    context::Cx,
    view::{View, view},
};

use super::{TRANSCRIPT_LIMITS, conversation_url};

#[derive(Deserialize)]
struct AgentArguments {
    prompt: String,
    description: Option<String>,
}

struct Launch<'a> {
    parent: &'a str,
    id: &'a str,
    label: String,
}

pub(super) struct Entry {
    label: String,
    href: String,
    current: bool,
}

pub(super) fn selection<'a>(
    key: &ConversationKey,
    calls: impl Iterator<Item = &'a CallHeader> + Clone,
    nodes: &'a BTreeMap<String, MessageNode>,
    requested: Option<&'a CallHeader>,
) -> Option<(&'a CallHeader, Vec<Entry>)> {
    let latest_call = calls.clone().max_by_key(|call| (call.sequence, &call.id))?;
    let fallback = requested.unwrap_or(latest_call);
    let mut roots = HashMap::new();
    let mut latest = HashMap::<&str, &CallHeader>::new();
    for call in calls {
        let Some(tip) = call.tip.as_deref() else {
            continue;
        };
        let root = root_for(tip, nodes, &mut roots);
        let entry = latest.entry(root).or_insert(call);
        if (call.sequence, &call.id) > (entry.sequence, &entry.id) {
            *entry = call;
        }
    }
    let parents = launch_parents(nodes, &roots, &latest);
    let children: Vec<_> = parents
        .iter()
        .filter_map(|(&root, launch)| Some((top_parent(root, &parents)?, root, launch.as_ref()?)))
        .collect();
    let requested_root = requested
        .and_then(|call| call.tip.as_deref())
        .and_then(|tip| roots.get(tip).copied());
    let main = requested_root
        .and_then(|root| top_parent(root, &parents))
        .filter(|root| children.iter().any(|&(main, _, _)| main == *root))
        .or_else(|| {
            children
                .iter()
                .map(|&(main, _, _)| main)
                .max_by_key(|main| (latest[main].sequence, &latest[main].id))
        });
    let Some(main) = main else {
        return Some((fallback, Vec::new()));
    };

    let selected = requested.unwrap_or_else(|| latest[main]);
    let active_root = requested.map_or(Some(main), |_| requested_root);
    let mut children: Vec<_> = children
        .into_iter()
        .filter_map(|(parent, root, launch)| {
            (parent == main).then_some((root, launch.label.as_str()))
        })
        .collect();
    children.sort_unstable_by_key(|&(root, label)| (label, root));
    let agents = std::iter::once((main, "Main conversation")).chain(children);
    let mut seen = HashSet::new();
    let duplicates: HashSet<_> = agents
        .clone()
        .filter_map(|(_, label)| (!seen.insert(label)).then_some(label))
        .collect();
    let entries = agents
        .map(|(root, label)| {
            let current = active_root == Some(root);
            let call = if current { selected } else { latest[root] };
            let label = if duplicates.contains(label) {
                let id: String = latest[root].id.chars().take(8).collect();
                format!("{label} ({id})")
            } else {
                label.to_owned()
            };
            Entry {
                label,
                href: conversation_url(key, Some(&call.id)),
                current,
            }
        })
        .collect();
    Some((selected, entries))
}

pub(in crate::trace::web) async fn session_links(
    store: &Sqlite,
    key: &ConversationKey,
) -> mpx_store::Result<Vec<(String, String)>> {
    let (calls, nodes) = store.conversation_messages(key, TRANSCRIPT_LIMITS).await?;
    let Some((_, entries)) = selection(key, calls.iter(), &nodes, None) else {
        return Ok(Vec::new());
    };
    Ok(entries
        .into_iter()
        .filter(|entry| !entry.current)
        .map(|entry| (entry.href, entry.label))
        .collect())
}

pub(super) fn active_label(entries: &[Entry]) -> &str {
    if entries.is_empty() {
        return "Conversation";
    }
    entries
        .iter()
        .find(|entry| entry.current)
        .map_or("Request transcript", |entry| entry.label.as_str())
}

pub(super) fn navigation(cx: &Cx, entries: Vec<Entry>) -> impl View {
    let label = active_label(&entries).to_owned();
    view! {
        <nav aria-label="Agent transcripts" class="panel">
            <details class="transcript-switcher" open="open">
                <summary class="transcript-switcher-heading">
                    <span class="hidden lg:inline">"Agent transcripts"</span>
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

fn launch_parents<'a>(
    nodes: &'a BTreeMap<String, MessageNode>,
    roots: &HashMap<&'a str, &'a str>,
    latest: &HashMap<&'a str, &CallHeader>,
) -> HashMap<&'a str, Option<Launch<'a>>> {
    let mut prompts = HashMap::new();
    for (&root, call) in latest {
        for prompt in root_text(&nodes[root].message) {
            let prompt = prompt.trim();
            if prompt.is_empty() {
                continue;
            }
            let entry = prompts.entry(prompt).or_insert((call.length, Some(root)));
            // Claude Code submits the same prompt in short preparatory calls.
            // Prefer the longest captured history and leave ties unresolved.
            if call.length > entry.0 {
                *entry = (call.length, Some(root));
            } else if call.length == entry.0 && entry.1 != Some(root) {
                entry.1 = None;
            }
        }
    }
    let blocks = nodes
        .iter()
        .filter_map(|(id, node)| {
            let root = *roots.get(id.as_str())?;
            if let StoredMessage::Extended { mpx } = &node.message {
                Some(mpx.content.iter().map(move |block| (root, block)))
            } else {
                None
            }
        })
        .flatten();
    let results: HashSet<_> = blocks
        .clone()
        .filter_map(|(root, block)| match block {
            ContentBlock::ToolResult {
                call_id,
                is_error: false,
                ..
            } => Some((root, call_id)),
            _ => None,
        })
        .collect();
    let mut parents = HashMap::<_, Option<Launch<'_>>>::new();
    for (parent, block) in blocks {
        let ContentBlock::ToolCall {
            id,
            name,
            arguments,
            ..
        } = block
        else {
            continue;
        };
        if name != "Agent" || !results.contains(&(parent, id)) {
            continue;
        }
        let Ok(args) = serde_json::from_str::<AgentArguments>(arguments.as_str()) else {
            continue;
        };
        let Some((_, Some(child))) = prompts.get(args.prompt.trim()).copied() else {
            continue;
        };
        if child == parent {
            continue;
        }
        let label = args
            .description
            .as_deref()
            .filter(|text| !text.trim().is_empty())
            .unwrap_or(&args.prompt)
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let label: String = label.chars().take(100).collect();
        parents
            .entry(child)
            .and_modify(|entry| {
                if entry
                    .as_ref()
                    .is_some_and(|launch| launch.parent != parent || launch.id != id.as_str())
                {
                    *entry = None;
                }
            })
            .or_insert(Some(Launch {
                parent,
                id: id.as_str(),
                label,
            }));
    }
    parents
}

fn root_for<'a>(
    id: &'a str,
    nodes: &'a BTreeMap<String, MessageNode>,
    roots: &mut HashMap<&'a str, &'a str>,
) -> &'a str {
    let mut cursor = id;
    let mut path = Vec::new();
    while !roots.contains_key(cursor) {
        path.push(cursor);
        let Some(parent) = nodes[cursor].parent.as_deref() else {
            break;
        };
        cursor = parent;
    }
    let root = roots.get(cursor).copied().unwrap_or(cursor);
    for node in path {
        roots.insert(node, root);
    }
    root
}

fn root_text(message: &StoredMessage) -> impl Iterator<Item = &str> {
    let (plain, blocks) = match message {
        StoredMessage::Text { source, message } if source == "user" => {
            (Some(message.as_str()), &[][..])
        }
        StoredMessage::Extended { mpx } if mpx.role == Role::User => (None, mpx.content.as_slice()),
        _ => (None, &[][..]),
    };
    plain
        .into_iter()
        .chain(blocks.iter().filter_map(|block| match block {
            ContentBlock::Text { text, .. } => Some(text.as_str()),
            _ => None,
        }))
}

fn top_parent<'a>(
    mut root: &'a str,
    parents: &HashMap<&str, Option<Launch<'a>>>,
) -> Option<&'a str> {
    let mut remaining = parents.len();
    while let Some(Some(launch)) = parents.get(root) {
        remaining = remaining.checked_sub(1)?;
        root = launch.parent;
    }
    Some(root)
}
