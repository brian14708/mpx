use std::collections::{BTreeMap, HashMap, HashSet};

use mpx_protocol::{ContentBlock, Role};
use mpx_store::{CallHeader, ConversationKey, HttpHeader, MessageNode, Sqlite, StoredMessage};
use serde::Deserialize;
use topcoat::{
    context::Cx,
    view::{View, view},
};

use super::{TRANSCRIPT_LIMITS, conversation_url};

mod codex;

pub(super) use codex::request_headers as codex_request_headers;

#[derive(Deserialize)]
struct AgentArguments {
    #[serde(alias = "Prompt")]
    prompt: String,
    #[serde(alias = "Role")]
    description: Option<String>,
}

impl AgentArguments {
    fn label(&self) -> String {
        let label = self
            .description
            .as_deref()
            .filter(|text| !text.trim().is_empty())
            .unwrap_or(&self.prompt)
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        label.chars().take(100).collect()
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum LaunchTool {
    Claude,
    Antigravity,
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
    headers: &BTreeMap<String, Vec<HttpHeader>>,
    requested: Option<&'a CallHeader>,
) -> Option<(&'a CallHeader, Vec<Entry>)> {
    if let Some(selection) = codex::selection(key, calls.clone(), headers, requested) {
        return Some(selection);
    }
    let latest_call = calls.clone().max_by_key(|call| (call.sequence, &call.id))?;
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
    let antigravity_roots = antigravity_main_roots(latest.keys().copied(), nodes);
    let antigravity_main = antigravity_roots
        .iter()
        .copied()
        .max_by_key(|root| (latest[root].sequence, &latest[root].id));
    let main_root = |root| {
        antigravity_main
            .filter(|_| antigravity_roots.contains(root))
            .unwrap_or(root)
    };
    let parents = launch_parents(nodes, &roots, &latest);
    let children: Vec<_> = parents
        .iter()
        .filter_map(|(&root, launch)| {
            Some((
                main_root(top_parent(root, &parents)?),
                root,
                launch.as_ref()?,
            ))
        })
        .collect();
    let requested_root = requested
        .and_then(|call| call.tip.as_deref())
        .and_then(|tip| roots.get(tip).copied());
    let main = requested_root
        .and_then(|root| top_parent(root, &parents))
        .map(main_root)
        .filter(|root| children.iter().any(|&(main, _, _)| main == *root))
        .or_else(|| {
            children
                .iter()
                .map(|&(main, _, _)| main)
                .max_by_key(|main| (latest[main].sequence, &latest[main].id))
        });
    let Some(main) = main else {
        let fallback =
            requested.unwrap_or_else(|| antigravity_main.map_or(latest_call, |root| latest[root]));
        return Some((fallback, Vec::new()));
    };

    let selected = requested.unwrap_or_else(|| latest[main]);
    let active_root = requested.map_or(Some(main), |_| requested_root.map(main_root));
    let mut children: Vec<_> = children
        .into_iter()
        .filter_map(|(parent, root, launch)| {
            (parent == main).then_some((root, launch.label.as_str()))
        })
        .collect();
    children.sort_unstable_by_key(|&(root, label)| (label, root));
    let agents = std::iter::once((main, "Main conversation"))
        .chain(children)
        .map(|(root, label)| (root, label, latest[root]));
    Some((selected, entries(key, agents, selected, active_root)))
}

fn entries<'a>(
    key: &ConversationKey,
    agents: impl Iterator<Item = (&'a str, &'a str, &'a CallHeader)> + Clone,
    selected: &CallHeader,
    active: Option<&str>,
) -> Vec<Entry> {
    let mut seen = HashSet::new();
    let duplicates: HashSet<_> = agents
        .clone()
        .filter_map(|(_, label, _)| (!seen.insert(label)).then_some(label))
        .collect();
    agents
        .map(|(root, label, latest)| {
            let current = active == Some(root);
            let call = if current { selected } else { latest };
            let label = if duplicates.contains(label) {
                let id: String = latest.id.chars().take(8).collect();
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
        .collect()
}

pub(in crate::trace::web) async fn session_links(
    store: &Sqlite,
    key: &ConversationKey,
) -> mpx_store::Result<Vec<(String, String)>> {
    let ((calls, nodes), headers) = tokio::try_join!(
        store.conversation_messages(key, TRANSCRIPT_LIMITS),
        codex_request_headers(store, key),
    )?;
    let Some((_, entries)) = selection(key, calls.iter(), &nodes, &headers, None) else {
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
        let root_prompts = root_text(&nodes[root].message).flat_map(|text| {
            std::iter::once((LaunchTool::Claude, text))
                .chain(antigravity_prompt(text).map(|prompt| (LaunchTool::Antigravity, prompt)))
        });
        for (tool, prompt) in root_prompts {
            let prompt = prompt.trim();
            if prompt.is_empty() {
                continue;
            }
            // Claude Code submits the same prompt in short preparatory calls.
            // Prefer the longest Claude history and leave ambiguous launches unresolved.
            let length = match tool {
                LaunchTool::Claude => call.length,
                LaunchTool::Antigravity => 0,
            };
            let entry = prompts
                .entry((tool, prompt))
                .or_insert((length, Some(root)));
            if length > entry.0 {
                *entry = (length, Some(root));
            } else if length == entry.0 && entry.1 != Some(root) {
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
        let tool = match name.as_str() {
            "Agent" => LaunchTool::Claude,
            "invoke_subagent" => LaunchTool::Antigravity,
            _ => continue,
        };
        if !results.contains(&(parent, id)) {
            continue;
        }
        let Ok(args) = serde_json::from_str::<AgentArguments>(arguments.as_str()) else {
            continue;
        };
        let Some((_, Some(child))) = prompts.get(&(tool, args.prompt.trim())).copied() else {
            continue;
        };
        if child == parent {
            continue;
        }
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
            .or_insert_with(|| {
                Some(Launch {
                    parent,
                    id: id.as_str(),
                    label: args.label(),
                })
            });
    }
    parents
}

fn antigravity_main_roots<'a>(
    roots: impl Iterator<Item = &'a str> + Clone,
    nodes: &BTreeMap<String, MessageNode>,
) -> HashSet<&'a str> {
    let has_subagent = roots
        .clone()
        .any(|root| root_text(&nodes[root].message).any(|text| antigravity_prompt(text).is_some()));
    if !has_subagent {
        return HashSet::new();
    }
    // Antigravity can start a new submitted path for a user turn in the same main session.
    roots
        .filter(|root| {
            root_text(&nodes[*root].message)
                .any(|text| text.trim_start().starts_with("<USER_REQUEST>"))
        })
        .collect()
}

fn antigravity_prompt(text: &str) -> Option<&str> {
    let text = text.trim();
    let body = text
        .strip_prefix("<SYSTEM_MESSAGE>")
        .or_else(|| text.split_once("\n<SYSTEM_MESSAGE>").map(|(_, body)| body))?;
    let (_, prompt) = body
        .strip_suffix("</SYSTEM_MESSAGE>")?
        .trim_start()
        .strip_prefix("[Message] ")?
        .split_once(" content=")?;
    let prompt = prompt.trim();
    (!prompt.is_empty()).then_some(prompt)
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

#[cfg(test)]
mod tests {
    use mpx_protocol::{Message, ModelRequest, ModelResponse};
    use mpx_store::{Bundle, CallOutcome, CallRecord, StoreBackend as _};
    use topcoat::router::{Body, Router, to_bytes};

    use super::*;
    use crate::trace::web::{
        Viewer,
        browse::{session_page, tests::captured_prompt},
        reuse::PromptCache,
        transcript::conversation_page,
    };

    #[tokio::test]
    async fn antigravity_main_stays_selected_as_subagents_advance() {
        let store = Sqlite::memory().unwrap();
        let launch = ContentBlock::tool_call(
            "launch",
            "invoke_subagent",
            r#"{"Prompt":"Review the code.\nCheck edge cases.","Role":"Reviewer","TypeName":"research"}"#,
        );
        let result = ContentBlock::ToolResult {
            call_id: "launch".into(),
            name: Some("invoke_subagent".into()),
            content: vec![ContentBlock::text("Subagent started")],
            discovered_tools: None,
            is_error: false,
            extra: None,
        };
        let child = Message::text(
            Role::User,
            "The following is a <SYSTEM_MESSAGE> provided by the system.\n\n\
             <SYSTEM_MESSAGE>\n\
             [Message] timestamp=2026-01-01T00:00:00Z sender=parent priority=MESSAGE_PRIORITY_HIGH content=Review the code.\n\
             Check edge cases.\n\
             </SYSTEM_MESSAGE>",
        );
        let initial = bundle(
            "launch-parent",
            1,
            vec![
                Message::text(Role::User, "<USER_REQUEST>Review</USER_REQUEST>"),
                Message::builder()
                    .role(Role::Assistant)
                    .content(vec![launch])
                    .build(),
                Message::builder()
                    .role(Role::Tool)
                    .content(vec![result])
                    .build(),
            ],
        );
        let main = bundle(
            "latest-main",
            2,
            vec![Message::text(
                Role::User,
                "<USER_REQUEST>Summarize the findings</USER_REQUEST>",
            )],
        );
        let helper = bundle(
            "helper",
            3,
            vec![Message::text(
                Role::User,
                "Review the code.\nCheck edge cases.",
            )],
        );
        store
            .ingest(vec![
                initial,
                main,
                helper,
                bundle("child", 4, vec![child.clone()]),
            ])
            .await
            .unwrap();
        let router = Router::builder()
            .with(Viewer {
                store: store.clone(),
                prompt_cache: PromptCache::default(),
            })
            .page(conversation_page)
            .page(session_page)
            .build();

        let html = page(&router, "/conversation?id=session").await;
        assert!(html.contains(">Main conversation</h1>"));
        assert!(html.contains("Summarize the findings"));
        assert!(html.contains("amp;call=child\""));

        store
            .ingest(vec![bundle("child-later", 5, vec![child])])
            .await
            .unwrap();
        let html = page(&router, "/conversation?id=session").await;
        assert!(html.contains(">Main conversation</h1>"));
        assert!(html.contains("Summarize the findings"));
        assert!(html.contains("amp;call=child-later\""));

        let child = page(&router, "/conversation?id=session&call=child").await;
        assert!(child.contains(">Reviewer</h1>"));
        assert!(child.contains("amp;call=latest-main\""));
        let launch_parent = page(&router, "/conversation?id=session&call=launch-parent").await;
        assert!(launch_parent.contains(">Main conversation</h1>"));

        let session = page(&router, "/session?id=session").await;
        assert!(session.contains("1 subagent"));
        assert!(session.contains("amp;call=child-later\""));
    }

    #[tokio::test]
    async fn codex_navigation_uses_thread_metadata_and_keeps_main_selected() {
        let store = Sqlite::memory().unwrap();
        store
            .ingest(vec![
                codex_call("main", 1, "session", "user", "/root", None),
                codex_call(
                    "child",
                    2,
                    "thread",
                    "subagent",
                    "/root/check",
                    Some("session"),
                ),
                codex_call(
                    "nested",
                    3,
                    "nested-thread",
                    "subagent",
                    "/root/check/nested",
                    Some("thread"),
                ),
                codex_call(
                    "title",
                    4,
                    "title-thread",
                    "thread_title",
                    "/root/title",
                    None,
                ),
                codex_call(
                    "orphan",
                    5,
                    "other-thread",
                    "subagent",
                    "/root/orphan",
                    Some("other-parent"),
                ),
            ])
            .await
            .unwrap();
        let router = Router::builder()
            .with(Viewer {
                store: store.clone(),
                prompt_cache: PromptCache::default(),
            })
            .page(conversation_page)
            .page(session_page)
            .build();

        let html = page(&router, "/conversation?id=session").await;
        assert!(html.contains(">Main conversation</h1>"));
        for id in ["main", "child", "nested"] {
            assert!(html.contains(&format!("amp;call={id}\"")));
        }
        assert!(!html.contains("amp;call=title\""));
        assert!(!html.contains("amp;call=orphan\""));

        store
            .ingest(vec![codex_call(
                "child-later",
                6,
                "thread",
                "subagent",
                "/root/check",
                Some("session"),
            )])
            .await
            .unwrap();
        let html = page(&router, "/conversation?id=session").await;
        assert!(html.contains(">Main conversation</h1>"));
        assert!(html.contains("amp;call=main\""));
        assert!(html.contains("amp;call=child-later\""));

        let child = page(&router, "/conversation?id=session&call=child").await;
        assert!(child.contains(">/root/check</h1>"));
        assert!(child.contains("amp;call=child\""));
        assert!(!child.contains("amp;call=child-later\""));
        let session = page(&router, "/session?id=session").await;
        assert!(session.contains("2 subagents"));
        assert!(session.contains("amp;call=child-later\""));
        assert!(session.contains("amp;call=nested\""));
    }

    fn codex_call(
        id: &str,
        sequence: u64,
        thread: &str,
        source: &str,
        name: &str,
        parent: Option<&str>,
    ) -> Bundle {
        let mut bundle = bundle(
            id,
            sequence,
            vec![Message::text(Role::User, "Shared history")],
        );
        let mut headers = vec![HttpHeader {
            name: "x-codex-turn-metadata".into(),
            value: serde_json::json!({
                "session_id": "session",
                "thread_id": thread,
                "thread_source": source,
                "agent_name": name,
            })
            .to_string(),
        }];
        if let Some(parent) = parent {
            headers.push(HttpHeader {
                name: "X-Codex-Parent-Thread-Id".into(),
                value: parent.into(),
            });
        }
        bundle.request.event.http.request_headers = Some(headers);
        bundle
    }

    fn bundle(id: &str, sequence: u64, messages: Vec<Message>) -> Bundle {
        let mut bundle = captured_prompt(id, sequence, "prompt", 10, None);
        bundle.call = Some(
            CallRecord::builder()
                .id(id)
                .sequence(sequence)
                .request(
                    ModelRequest::builder()
                        .model("test")
                        .messages(messages)
                        .build(),
                )
                .outcome(CallOutcome::complete(
                    ModelResponse::builder().id(id).model("test").build(),
                ))
                .build(),
        );
        bundle
    }

    async fn page(router: &Router, path: &str) -> String {
        let response = router
            .handle(http::Request::get(path).body(Body::empty()).unwrap())
            .await;
        assert_eq!(response.status(), http::StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        String::from_utf8(bytes.to_vec()).unwrap()
    }
}
