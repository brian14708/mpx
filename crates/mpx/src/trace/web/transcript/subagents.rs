use std::collections::{BTreeMap, HashSet};

use mpx_store::{
    CallHeader, ConversationKey, HttpHeader, MessageNode, agents, conversation::ConversationGraph,
};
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

pub(super) fn selection<'a>(
    key: &ConversationKey,
    calls: impl Iterator<Item = &'a CallHeader> + Clone,
    nodes: &'a BTreeMap<String, MessageNode>,
    headers: &BTreeMap<String, Vec<HttpHeader>>,
    histories: &'a ConversationGraph,
    requested: Option<&'a CallHeader>,
) -> Option<(&'a str, Vec<Entry>)> {
    let graph = agents::resolve(key, calls, nodes, headers);
    let has_children = |id: &str| {
        graph.agents().values().any(|agent| {
            agent
                .parent
                .as_ref()
                .is_some_and(|parent| parent.agent_id == id)
        })
    };
    let selected = requested.map(|call| call.id.as_str()).or_else(|| {
        let main = graph.main();
        if main.is_some_and(has_children) {
            graph.default_call().map(|call| call.id.as_str())
        } else {
            histories
                .longest_history_call(|call| {
                    main.is_none_or(|id| graph.agent_for_call(&call.record.id) == Some(id))
                })
                .map(|call| call.record.id.as_str())
        }
    })?;
    let active = graph.agent_for_call(selected);
    let main = requested
        .and(active)
        .and_then(|agent| graph.root_agent(agent))
        .filter(|root| has_children(root))
        .or_else(|| graph.main());
    let Some(main) = main else {
        return Some((selected, Vec::new()));
    };
    let mut children: Vec<_> = graph
        .agents()
        .iter()
        .filter(|(id, _)| id.as_str() != main && graph.root_agent(id) == Some(main))
        .map(|(id, agent)| {
            (
                id.as_str(),
                agent.label.as_deref().unwrap_or("Subagent"),
                agent.latest_call,
            )
        })
        .collect();
    if children.is_empty() {
        return Some((selected, Vec::new()));
    }
    children.sort_unstable_by_key(|&(id, label, _)| (label, id));
    let agents = std::iter::once((main, "Main conversation", graph.agents()[main].latest_call))
        .chain(children);
    Some((selected, entries(key, agents, selected, active)))
}

fn entries<'a>(
    key: &ConversationKey,
    agents: impl Iterator<Item = (&'a str, &'a str, &'a CallHeader)> + Clone,
    selected: &str,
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
            let call = if current {
                selected
            } else {
                latest.id.as_str()
            };
            let label = if duplicates.contains(label) {
                let id: String = latest.id.chars().take(8).collect();
                format!("{label} ({id})")
            } else {
                label.to_owned()
            };
            Entry {
                label,
                href: conversation_url(key, Some(call)),
                current,
            }
        })
        .collect()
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

#[cfg(test)]
mod tests {
    use bytes::Bytes;
    use http::{Request, StatusCode, header};
    use mpx_protocol::{
        ContentBlock, Continuation, MediaSource, Message, ModelRequest, ModelResponse, Role,
    };
    use mpx_store::{Bundle, CallOutcome, CallRecord, Sqlite, StoreBackend as _};
    use serde_json::Value;
    use topcoat::router::{Body, Router, to_bytes};

    use super::*;
    use crate::trace::{
        export_atif,
        web::{
            Viewer,
            browse::{session_page, tests::captured_prompt},
            reuse::PromptCache,
            transcript::{conversation_page, download_atif},
            viewer_headers,
        },
    };

    #[tokio::test]
    async fn conversation_download_matches_the_cli_session_export() {
        let store = Sqlite::memory().unwrap();
        let mut log_only = captured_prompt("log", 4, "prompt", 10, None);
        log_only.request.conversation.as_mut().unwrap().conversation = "log-only".into();
        store
            .ingest(vec![
                codex_call("main", 1, "session", "user", "/root", None),
                atif_media_call(),
                codex_call("other", 3, "other", "user", "/other", None),
                log_only,
            ])
            .await
            .unwrap();
        let router = Router::builder()
            .with(Viewer {
                store: store.clone(),
                prompt_cache: PromptCache::default(),
            })
            .layer(topcoat::router::LayerFn::new(None::<&str>, viewer_headers))
            .page(conversation_page)
            .route(download_atif)
            .build();
        let download = "/conversation/atif?id=session";
        for path in [
            "/conversation?id=session",
            "/conversation?id=session&call=child",
        ] {
            let html = page(&router, path).await;
            assert!(html.contains(&format!(
                r#"href="{download}" download="session.atif.jsonl">Download session ATIF</a>"#
            )));
        }

        let get = |path: &str| Request::get(path).body(Body::empty()).unwrap();
        let body = download_matches_cli(&router, &store, download).await;
        let documents: Vec<Value> = str::from_utf8(&body)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(documents.len(), 2);
        assert_eq!(documents[0]["trajectory_id"], "other");
        let main = &documents[1];
        assert_eq!(main["trajectory_id"], "main");
        assert_eq!(
            main["steps"][1]["timestamp"],
            "1970-01-01T00:00:00.000000002Z"
        );
        let child = &main["subagent_trajectories"][0];
        assert_eq!(child["trajectory_id"], "child");
        assert_eq!(
            child["steps"][1]["timestamp"],
            "1970-01-01T00:00:00.000000003Z"
        );
        assert!(main.pointer("/extra/mpx/manifest").is_none());
        assert_eq!(
            child["steps"][0]["message"][1]["source"]["path"],
            "data:image/png;base64,iVBORw0KGgo="
        );

        for (id, status) in [
            ("", StatusCode::BAD_REQUEST),
            ("missing", StatusCode::NOT_FOUND),
            ("log-only", StatusCode::NOT_FOUND),
        ] {
            let path = format!("/conversation/atif?id={id}");
            assert_eq!(router.handle(get(&path)).await.status(), status);
        }
    }

    fn atif_media_call() -> Bundle {
        let mut child = codex_call(
            "child",
            2,
            "worker",
            "subagent",
            "/root/check",
            Some("session"),
        );
        child.call.as_mut().unwrap().request.messages[0]
            .content
            .push(ContentBlock::Image {
                source: MediaSource::Base64 {
                    media_type: "image/png".into(),
                    data: "iVBORw0KGgo=".into(),
                },
                detail: None,
                extra: None,
            });
        child
    }

    async fn download_matches_cli(router: &Router, store: &Sqlite, path: &str) -> Bytes {
        let response = router
            .handle(Request::get(path).body(Body::empty()).unwrap())
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers()[header::CONTENT_TYPE],
            "application/jsonl"
        );
        assert_eq!(response.headers()[header::CACHE_CONTROL], "no-store");
        assert_eq!(
            response.headers()[header::CONTENT_DISPOSITION],
            r#"attachment; filename="session.atif.jsonl""#
        );
        let size = response.headers()[header::CONTENT_LENGTH]
            .to_str()
            .unwrap()
            .parse::<usize>()
            .unwrap();
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert_eq!(body.len(), size);
        let mut cli = Vec::new();
        export_atif(store, &mut cli, &["session"]).await.unwrap();
        assert_eq!(body.as_ref(), cli);
        body
    }

    #[tokio::test]
    async fn longest_history_is_stable_after_shorter_and_tied_requests() {
        let store = Sqlite::memory().unwrap();
        let mut continuation = bundle(
            "continued",
            2,
            vec![Message::text(Role::User, "Continue the main history")],
        );
        continuation.call.as_mut().unwrap().request.continuation = Some(
            Continuation::builder()
                .previous_response_id("start".into())
                .build(),
        );
        store
            .ingest(vec![
                bundle(
                    "start",
                    1,
                    vec![Message::text(Role::User, "Start the main history")],
                ),
                continuation,
                bundle(
                    "short",
                    3,
                    vec![Message::text(Role::User, "Short side request")],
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
            .build();
        let url = "/conversation?id=session";
        assert!(
            page(&router, url)
                .await
                .contains("Continue the main history")
        );

        store
            .ingest(vec![bundle(
                "tie",
                4,
                vec![Message::text(Role::User, "Equal-length side history"); 3],
            )])
            .await
            .unwrap();
        let refreshed = page(&router, url).await;
        assert!(refreshed.contains("Continue the main history"));
        assert!(!refreshed.contains("Equal-length side history"));

        store
            .ingest(vec![bundle(
                "longer",
                5,
                vec![Message::text(Role::User, "Longer new history"); 4],
            )])
            .await
            .unwrap();
        assert!(
            page(&router, url)
                .await
                .contains(r#"data-fallback-call="longer""#)
        );
        let pinned = page(&router, "/conversation?id=session&call=continued").await;
        assert!(pinned.contains("Continue the main history"));
        assert!(!pinned.contains("data-fallback-call"));
        assert!(
            page(&router, "/conversation?id=session&call=short")
                .await
                .contains("Short side request")
        );
    }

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
        let (_, heading) = session
            .split_once(r#"<header class="page-heading">"#)
            .unwrap();
        let (heading, _) = heading.split_once("</header>").unwrap();
        assert!(heading.contains(r#"href="/conversation?id=session">Transcript</a>"#));
        assert!(!session.contains("conversations-title"));
        assert!(!session.contains("amp;call=child-later\""));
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
            .handle(Request::get(path).body(Body::empty()).unwrap())
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        String::from_utf8(bytes.to_vec()).unwrap()
    }
}
