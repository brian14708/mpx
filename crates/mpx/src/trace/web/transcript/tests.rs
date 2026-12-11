use std::collections::BTreeMap;

use http::{Request, StatusCode, header};
use mpx_graph::{CallKind, CallOutcome, CallRecord, ThreadMetadata};
use mpx_protocol::{
    ContentBlock, MediaSource, Message, ModelRequest, ModelResponse, ModelResponseBody, Protocol,
    Role, Translator,
};
use mpx_store::{Bundle, ConversationKey, Sqlite, StoreBackend as _};
use mpx_tower::transport::HttpTranslator as _;
use serde_json::{Value, json};
use topcoat::router::{Body, Router, to_bytes};

use crate::trace::{
    export_atif, export_atif_files,
    web::{
        Viewer,
        browse::{session_page, tests::captured_prompt},
        detail::request_page,
        viewer_headers,
    },
};

use super::{conversation_page, download_atif, transcript};

const ATIF_PATH: &str = "/conversation/atif?id=session";
const CODEX_SUMMARY_PREFIX: &str = concat!(
    "Another language model started to solve this problem and produced a summary of its thinking process. ",
    "You also have access to the state of the tools that were used by that language model. ",
    "Use this to build on the work that has already been done and avoid duplicating work. ",
    "Here is the summary produced by the other language model, use the information in this summary to assist with your own analysis:\n",
);

#[tokio::test]
async fn conversation_download_serves_one_document_as_json() {
    let store = Sqlite::memory().await.unwrap();
    store
        .ingest(vec![
            codex_call("main", 1, "session", "user", "/root", None),
            codex_call(
                "child",
                2,
                "worker",
                "subagent",
                "/root/check",
                Some("session"),
            ),
            codex_call("other", 3, "other", "user", "/other", None),
        ])
        .await
        .unwrap();
    let router = viewer_router(&store).await;
    for path in [
        "/conversation?id=session",
        "/conversation?id=session&branch=child",
    ] {
        let html = page(&router, path).await;
        assert!(html.contains(&format!(r#"href="{ATIF_PATH}">Download session ATIF</a>"#)));
    }

    let body = atif_download(&router, "json").await;
    let document: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(document["trajectory_id"], "main");
    let mut cli = Vec::new();
    export_atif(&store, &mut cli, &["session"]).await.unwrap();
    assert_eq!(body.as_ref(), cli);
    assert_export_file(&store, &document).await;
}

#[tokio::test]
async fn conversation_download_rejects_invalid_or_unavailable_sessions() {
    let store = Sqlite::memory().await.unwrap();
    let mut log_only = captured_prompt("log", 1, "prompt", 10, None);
    log_only.request.conversation.as_mut().unwrap().conversation = "log-only".into();
    store.ingest(vec![log_only]).await.unwrap();
    let router = viewer_router(&store).await;

    for (id, status) in [
        ("", StatusCode::BAD_REQUEST),
        ("missing", StatusCode::NOT_FOUND),
        ("log-only", StatusCode::NOT_FOUND),
    ] {
        let path = format!("/conversation/atif?id={id}");
        assert_eq!(router.handle(get(&path)).await.status(), status);
    }
}

#[tokio::test]
async fn conversation_download_uses_jsonl_for_multiple_trajectories() {
    let store = Sqlite::memory().await.unwrap();
    store
        .ingest(vec![
            bundle("first", 1, vec![Message::text(Role::User, "First")]),
            bundle("second", 2, vec![Message::text(Role::User, "Second")]),
        ])
        .await
        .unwrap();

    let body = atif_download(&viewer_router(&store).await, "jsonl").await;
    let documents = atif_documents(&body);
    let mut ids: Vec<_> = documents
        .iter()
        .map(|document| document["trajectory_id"].as_str().unwrap())
        .collect();
    ids.sort_unstable();
    assert_eq!(ids, ["first", "second"]);
}

async fn atif_download(router: &Router, extension: &str) -> bytes::Bytes {
    let response = router.handle(get(ATIF_PATH)).await;
    assert_eq!(response.status(), StatusCode::OK);
    let headers = response.headers();
    assert_eq!(
        headers[header::CONTENT_TYPE],
        format!("application/{extension}")
    );
    assert_eq!(headers[header::CACHE_CONTROL], "no-store");
    assert_eq!(
        headers[header::CONTENT_DISPOSITION],
        format!(r#"attachment; filename="session.atif.{extension}""#)
    );
    let size = headers[header::CONTENT_LENGTH]
        .to_str()
        .unwrap()
        .parse::<usize>()
        .unwrap();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(body.len(), size);
    body
}

async fn assert_export_file(store: &Sqlite, document: &Value) {
    let directory = tempfile::tempdir().unwrap();
    let output = directory.path().join("trajectories");
    assert!(
        export_atif_files(store, &output, &["session", "missing"])
            .await
            .is_err()
    );
    assert!(!output.exists());
    export_atif_files(store, &output, &["session"])
        .await
        .unwrap();
    let mut files = std::fs::read_dir(&output).unwrap();
    let path = files.next().unwrap().unwrap().path();
    assert!(files.next().is_none());
    assert_eq!(path.extension().unwrap(), "json");
    let main: Value = serde_json::from_reader(std::fs::File::open(path).unwrap()).unwrap();
    assert_eq!(&main, document);
    let child = &main["subagent_trajectories"][0];
    for (trajectory, id, timestamp) in [
        (&main, "main", "1970-01-01T00:00:00.000000002Z"),
        (child, "child", "1970-01-01T00:00:00.000000003Z"),
    ] {
        assert_eq!(trajectory["trajectory_id"], id);
        assert_eq!(trajectory["steps"][1]["timestamp"], timestamp);
    }
}

fn reply_with_id(id: &str, text: &str) -> CallOutcome {
    CallOutcome::complete(
        ModelResponse::builder()
            .id(id)
            .model("test")
            .content(vec![ContentBlock::text(text)])
            .build(),
    )
}

fn atif_documents(body: &[u8]) -> Vec<Value> {
    str::from_utf8(body)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

#[tokio::test]
async fn pinned_compaction_links_survive_new_calls_and_a_late_summary() {
    let store = Sqlite::memory().await.unwrap();
    let mut first = codex_call("first", 1, "session", "user", "Main", None);
    first.call.as_mut().unwrap().outcome = reply_with_id("before", "Main reply before reset");
    let worker = codex_call(
        "worker",
        2,
        "worker",
        "subagent",
        "Reviewer",
        Some("session"),
    );
    let replacement = format!("{CODEX_SUMMARY_PREFIX}Captured work.");
    let context = vec![
        Message::text(Role::System, "Persistent instructions"),
        Message::text(Role::System, "Retained context prefix"),
        Message::text(Role::User, &replacement),
        Message::text(Role::Assistant, "Retained reply"),
        Message::text(Role::User, "Resumed request"),
        Message::text(Role::Assistant, "Copied reply"),
    ];
    let mut resume = codex_call("resume", 4, "session", "user", "Main", None);
    let call = resume.call.as_mut().unwrap();
    call.request.messages.clone_from(&context);
    call.outcome = reply_with_id("resumed", "First resumed reply");
    store.ingest(vec![first, worker, resume]).await.unwrap();
    let router = viewer_router(&store).await;

    let session = "/conversation?id=session";
    let continuation_url = "/conversation?id=session&branch=resume";
    let main = page(&router, session).await;
    assert!(main.contains("Main reply before reset"));
    let primary = main.find("amp;branch=first").unwrap();
    let continuation = main.find("amp;branch=resume").unwrap();
    let worker = main.find("amp;branch=worker").unwrap();
    assert!(primary < continuation && continuation < worker);
    let detached = page(&router, continuation_url).await;
    assert!(detached.contains(">Continuation</h1>"));

    let mut later = codex_call("later", 5, "session", "user", "Main", None);
    let request = &mut later.call.as_mut().unwrap().request;
    request.messages = context;
    request.messages.extend([
        Message::text(Role::Assistant, "First resumed reply"),
        Message::text(Role::User, "Latest resumed request"),
    ]);
    store.ingest(vec![later]).await.unwrap();
    let pinned = page(&router, continuation_url).await;
    assert!(pinned.contains("First resumed reply"));
    assert!(!pinned.contains("Latest resumed request"));
    assert!(page(&router, session).await.contains("amp;branch=later"));

    let mut summary = codex_call("summary", 3, "session", "user", "Main", None);
    let call = summary.call.as_mut().unwrap();
    call.kind = CallKind::Compaction;
    call.request.messages = vec![
        Message::text(Role::User, "Shared history"),
        Message::text(Role::Assistant, "Main reply before reset"),
        Message::text(
            Role::User,
            "You are performing a CONTEXT CHECKPOINT COMPACTION. Create a handoff summary.",
        ),
    ];
    call.outcome = reply_with_id("summary-response", "Captured work.");
    store.ingest(vec![summary]).await.unwrap();
    let linked = page(&router, continuation_url).await;
    assert!(linked.contains("Main reply before reset"));
    assert!(!linked.contains("Latest resumed request"));
    assert!(linked.contains("/request?id=summary"));
    assert_eq!(linked.matches(">Context compacted</span>").count(), 1);
    let (_, retained) = linked.split_once(">Retained context</summary>").unwrap();
    let (retained, resumed) = retained.split_once("</details>").unwrap();
    assert!(retained.contains("Retained context prefix"));
    assert!(resumed.contains("Resumed request"));

    let mut jsonl = Vec::new();
    export_atif(&store, &mut jsonl, &["session"]).await.unwrap();
    let documents = atif_documents(&jsonl);
    let latest = documents
        .iter()
        .find(|doc| doc["trajectory_id"] == "later")
        .unwrap();
    let steps = latest["steps"].as_array().unwrap();
    let boundary = steps
        .iter()
        .position(|step| step["message"] == "Context compacted")
        .unwrap();
    let step = &steps[boundary];
    assert_eq!(step["timestamp"], "1970-01-01T00:00:00.000000005Z");
    assert_eq!(step["extra"]["context_management"]["boundary"], "replace");
    assert_eq!(
        step["observation"]["results"],
        json!([
            {"content": "Persistent instructions"},
            {"content": "Retained context prefix"},
            {"content": replacement},
            {"content": "Retained reply"},
        ])
    );
    assert_eq!(steps[boundary + 1]["message"], "Resumed request");
    assert_eq!(steps[boundary + 2]["message"], "Copied reply");
    assert_eq!(steps[boundary + 2]["is_copied_context"], true);
    assert_eq!(steps[boundary + 3]["message"], "First resumed reply");
    assert_eq!(steps[boundary + 3]["timestamp"], step["timestamp"]);
}

#[tokio::test]
async fn requests_link_to_their_conversation_or_individual_transcript() {
    let store = Sqlite::memory().await.unwrap();
    let mut title = bundle(
        "title",
        2,
        vec![Message::text(Role::User, "Generate a title")],
    );
    title.call.as_mut().unwrap().kind = CallKind::Auxiliary;
    store
        .ingest(vec![
            bundle(
                "original",
                1,
                vec![Message::text(Role::User, "Original user request")],
            ),
            title,
        ])
        .await
        .unwrap();
    let router = viewer_router(&store).await;
    let request = page(&router, "/request?id=original").await;
    assert!(request.contains(r#"href="/conversation?id=session">View conversation</a>"#));
    let initial = page(&router, "/conversation?id=session").await;
    assert!(initial.contains("Original user request"));
    assert!(!initial.contains("conversation-sidebar"));
    let title = page(&router, "/request?id=title").await;
    assert!(title.contains(r#"href="/transcript?id=title""#));
    assert!(title.contains(">View transcript</a>"));
    assert!(!title.contains(">View conversation</a>"));
    for path in [
        "/conversation?branch=original",
        "/conversation?id=session&agent=original",
        "/conversation?id=session&from=original",
    ] {
        assert_eq!(
            router.handle(get(path)).await.status(),
            StatusCode::BAD_REQUEST
        );
    }
    let missing = get("/conversation?id=session&branch=missing");
    assert_eq!(router.handle(missing).await.status(), StatusCode::NOT_FOUND);

    store.ingest(vec![bundle("side", 3, vec![])]).await.unwrap();
    assert!(
        page(&router, "/conversation?id=session&branch=side")
            .await
            .contains(">Conversation branch</h1>")
    );
}

#[tokio::test]
async fn transcript_preserves_renderable_block_order_and_skips_unknown_native_blocks() {
    let store = Sqlite::memory().await.unwrap();
    let protocols = [
        Protocol::ChatCompletions,
        Protocol::Responses,
        Protocol::Messages,
        Protocol::GenerateContent,
        Protocol::Interactions,
    ];
    let mut content = vec![
        ContentBlock::text("before media"),
        ContentBlock::Image {
            source: MediaSource::Url {
                url: "https://example.test/image.png".to_owned(),
                media_type: Some("image/png".to_owned()),
            },
            detail: None,
            extra: None,
        },
        ContentBlock::text("between media and reasoning"),
        ContentBlock::Reasoning {
            text: String::new(),
            summary: Vec::new(),
            seal: None,
            redacted: true,
            extra: None,
        },
    ];
    content.extend(protocols.into_iter().map(|protocol| {
        ContentBlock::native(
            protocol,
            json!({"type":"future_item","origin":protocol.as_str()}),
            vec![],
        )
    }));
    content.push(ContentBlock::native(
        Protocol::Messages,
        json!({"type":"provider_item"}),
        vec![ContentBlock::text("Readable provider message")],
    ));
    store
        .ingest(vec![bundle(
            "mixed-content",
            1,
            vec![Message::builder().role(Role::User).content(content).build()],
        )])
        .await
        .unwrap();
    let router = viewer_router(&store).await;
    let html = page(&router, "/transcript?id=mixed-content").await;

    let ordered = [
        "before media",
        "Image",
        "between media and reasoning",
        "Reasoning redacted by the provider",
        "Readable provider message",
    ];
    let mut cursor = 0;
    for text in ordered {
        let index = html[cursor..]
            .find(text)
            .unwrap_or_else(|| panic!("missing {text:?} after byte {cursor}"));
        cursor += index + text.len();
    }
    assert!(html.contains("MPX transcript"));
    assert!(html.contains("MPX request"));
    assert!(!html.contains("Normalized"));
    assert!(!html.contains("future_item"));
    assert!(!html.contains("provider_item"));
}

#[tokio::test]
async fn conversation_renders_agent_message_fallback_with_its_role() {
    let wire = json!({
        "model": "test",
        "input": [{
            "type": "agent_message",
            "id": "amsg_1",
            "author": "/root",
            "recipient": "/root/reviewer",
            "content": [
                {"type": "input_text", "text": "Message Type: NEW_TASK\nPayload:\nReview <the patch>."},
                {"type": "input_text", "text": "Report findings."}
            ]
        }]
    });
    let request = Translator::default()
        .decode_http_request(
            Request::post("/v1/responses")
                .body(bytes::Bytes::from(wire.to_string()))
                .unwrap(),
        )
        .unwrap()
        .into_body();
    let store = Sqlite::memory().await.unwrap();
    store
        .ingest(vec![bundle("worker", 1, request.messages)])
        .await
        .unwrap();
    let html = page(
        &viewer_router(&store).await,
        "/conversation?id=session&branch=worker",
    )
    .await;
    let (_, message) = html.split_once(r#"data-role="User""#).unwrap();
    let mut remaining = message;
    for text in [
        r#"<h3 class="message-role">User</h3>"#,
        r#"<div class="plain-text">Message Type: NEW_TASK"#,
        "Review &lt;the patch&gt;.",
        "Report findings.",
    ] {
        (_, remaining) = remaining
            .split_once(text)
            .unwrap_or_else(|| panic!("missing {text:?}"));
    }
    assert!(!message.contains("From /root to /root/reviewer"));
    assert!(!message.contains("amsg_1"));
}

#[tokio::test]
async fn latest_main_tip_is_selected_without_linked_workers() {
    let store = Sqlite::memory().await.unwrap();
    let mut earlier = codex_call("earlier-main", 1, "session", "user", "Main", None);
    earlier.call.as_mut().unwrap().request.messages =
        vec![Message::text(Role::User, "Longer main history"); 4];
    let mut latest = codex_call("latest-main", 2, "session", "user", "Main", None);
    latest.call.as_mut().unwrap().request.messages =
        vec![Message::text(Role::User, "Latest main question")];
    let unrelated = bundle(
        "unrelated",
        3,
        vec![Message::text(Role::User, "Newest unrelated call")],
    );
    store
        .ingest(vec![earlier, latest, unrelated])
        .await
        .unwrap();

    let html = page(&viewer_router(&store).await, "/conversation?id=session").await;
    assert!(html.contains("Latest main question"));
    assert!(!html.contains("Longer main history"));
    assert!(!html.contains("Newest unrelated call"));
}

#[tokio::test]
async fn transcript_lists_independent_histories_with_multiple_calls() {
    let store = Sqlite::memory().await.unwrap();
    let main = codex_call("main", 1, "session", "user", "Main", None);
    let prompt = Message::text(Role::User, "Check the configuration");
    let mut start = bundle("worker-start", 2, vec![prompt.clone()]);
    start.call.as_mut().unwrap().outcome = reply_with_id("worker-response", "Configuration read");
    let follow_up = |id, sequence, text| {
        bundle(
            id,
            sequence,
            vec![
                prompt.clone(),
                Message::text(Role::Assistant, "Configuration read"),
                Message::text(Role::User, text),
            ],
        )
    };
    let one_off = bundle(
        "one-off",
        5,
        vec![Message::text(Role::User, "Previously submitted conversation"); 6],
    );
    store
        .ingest(vec![
            main,
            start,
            follow_up("worker-other-tip", 3, "Check the defaults"),
            follow_up("worker-tip", 4, "Check the overrides"),
            one_off,
        ])
        .await
        .unwrap();
    let router = viewer_router(&store).await;

    let html = page(&router, "/conversation?id=session").await;
    assert!(html.contains(">Main conversation</h1>"));
    assert!(html.contains("amp;branch=worker-tip\""));
    assert!(html.contains(">Agent thread</span>"));
    assert!(!html.contains("amp;branch=worker-other-tip"));
    assert!(!html.contains("amp;branch=one-off"));

    let pinned = page(&router, "/conversation?id=session&branch=worker-start").await;
    assert!(pinned.contains(">Agent thread</h1>"));
    assert!(pinned.contains("Check the configuration"));
    assert!(!pinned.contains("amp;branch=worker-tip"));
    assert!(!pinned.contains("Check the overrides"));
}

#[tokio::test]
async fn antigravity_main_stays_selected_as_subagents_advance() {
    let store = Sqlite::memory().await.unwrap();
    let instructions = Message::text(Role::System, "Antigravity system instructions");
    let (calls, child) = antigravity_calls(&instructions);
    store.ingest(calls.into()).await.unwrap();
    let router = viewer_router(&store).await;

    let html = page(&router, "/conversation?id=session").await;
    assert!(html.contains(">Main conversation</h1>"));
    assert!(html.contains("Summarize the findings"));
    assert!(html.contains("amp;branch=child\""));

    let pinned_main = page(&router, "/conversation?id=session&branch=launch-parent").await;
    assert!(pinned_main.contains(">Main conversation</h1>"));
    assert!(!pinned_main.contains("Conversation branch"));
    assert!(pinned_main.contains("amp;branch=launch-parent\""));
    assert!(!pinned_main.contains("Summarize the findings"));
    assert!(pinned_main.contains("amp;branch=child\""));

    store
        .ingest(vec![bundle(
            "child-later",
            5,
            vec![
                instructions,
                child,
                Message::text(Role::User, "Later worker request"),
            ],
        )])
        .await
        .unwrap();
    let html = page(&router, "/conversation?id=session").await;
    assert!(html.contains(">Main conversation</h1>"));
    assert!(html.contains("Summarize the findings"));
    assert!(html.contains("amp;branch=child-later\""));

    let pinned = page(&router, "/conversation?id=session&branch=child").await;
    assert!(pinned.contains(">Reviewer</h1>"));
    assert!(!pinned.contains("Later worker request"));
    let child = page(&router, "/conversation?id=session&branch=child-later").await;
    assert!(child.contains(">Reviewer</h1>"));
    assert!(child.contains("Later worker request"));
    assert!(child.contains("amp;branch=latest-main\""));

    let session = page(&router, "/session?id=session").await;
    let (_, heading) = session
        .split_once(r#"<header class="page-heading">"#)
        .unwrap();
    let (heading, _) = heading.split_once("</header>").unwrap();
    assert!(heading.contains(r#"href="/conversation?id=session">Transcript</a>"#));
    assert!(!session.contains("conversations-title"));
    assert!(!session.contains("amp;branch="));
}

fn antigravity_calls(instructions: &Message) -> ([Bundle; 4], Message) {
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
            instructions.clone(),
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
        vec![
            instructions.clone(),
            Message::text(
                Role::User,
                "<USER_REQUEST>Summarize the findings</USER_REQUEST>",
            ),
        ],
    );
    let helper = bundle(
        "helper",
        3,
        vec![
            instructions.clone(),
            Message::text(Role::User, "Review the code.\nCheck edge cases."),
        ],
    );
    (
        [
            initial,
            main,
            helper,
            bundle("child", 4, vec![instructions.clone(), child.clone()]),
        ],
        child,
    )
}

#[tokio::test]
async fn claude_worker_is_selectable_without_a_parent_link() {
    let store = Sqlite::memory().await.unwrap();
    let mut worker = bundle(
        "worker",
        2,
        vec![Message::text(Role::User, "Longer Claude worker history"); 4],
    );
    worker.call.as_mut().unwrap().thread = Some(ThreadMetadata::new("claude:a1234567890abcdef"));
    store.ingest(vec![worker]).await.unwrap();
    let router = viewer_router(&store).await;

    let session_url = "/conversation?id=session";
    let worker_only = page(&router, session_url).await;
    assert!(worker_only.contains(">Claude subagent · a1234567</h1>"));

    let main = bundle(
        "main",
        1,
        vec![Message::text(Role::User, "Run the review skill")],
    );
    store.ingest(vec![main]).await.unwrap();
    let summary = page(&router, session_url).await;
    assert!(summary.contains("Run the review skill"));
    assert!(!summary.contains("Longer Claude worker history"));
    assert!(summary.contains(">Conversation</h1>"));
    assert!(summary.contains(r#"href="/conversation?id=session&amp;branch=worker""#));

    let worker = page(&router, "/conversation?id=session&branch=worker").await;
    assert!(worker.contains(">Claude subagent · a1234567</h1>"));
    assert!(worker.contains("<title>Claude subagent · a1234567 · MPX</title>"));
    assert!(worker.contains("Longer Claude worker history"));
    assert!(!worker.contains("Run the review skill"));
    assert!(worker.contains(r#"href="/conversation?id=session&amp;branch=main""#));
}

#[tokio::test]
async fn codex_navigation_distinguishes_workers_from_side_requests() {
    let store = Sqlite::memory().await.unwrap();
    let mut main = codex_call("main", 1, "session", "user", "/root", None);
    main.call.as_mut().unwrap().outcome = reply_with_id("initial-response", "First main reply");
    let mut replay = codex_call("replay", 6, "session", "user", "/root", None);
    replay.call.as_mut().unwrap().request.messages.extend([
        Message::text(Role::Assistant, "First main reply"),
        Message::text(Role::User, "Final main question"),
    ]);
    store
        .ingest(vec![
            main,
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
            replay,
        ])
        .await
        .unwrap();
    let router = viewer_router(&store).await;

    let html = page(&router, "/conversation?id=session").await;
    assert!(html.contains(">Main conversation</h1>"));
    for id in ["replay", "child", "nested", "orphan"] {
        assert!(html.contains(&format!("amp;branch={id}\"")));
    }
    assert!(!html.contains("amp;branch=title\""));
    assert_eq!(html.matches("First main reply").count(), 1);
    assert!(html.contains("Final main question"));
    assert!(!html.contains("trajectory-metrics-title"));
    assert!(!html.contains("est. tokens"));

    let child = page(&router, "/conversation?id=session&branch=child").await;
    assert!(child.contains(">/root/check</h1>"));
    assert!(!child.contains("First main reply"));
}

#[tokio::test]
async fn transcript_displays_thread_labels() {
    let store = Sqlite::memory().await.unwrap();
    let mut main = codex_call("main", 1, "session", "user", "/root", None);
    let labels = &mut main.call.as_mut().unwrap().thread.as_mut().unwrap().labels;
    labels.insert("source".into(), "user".into());
    let mut worker = codex_call(
        "worker",
        2,
        "worker-thread",
        "subagent",
        "Reviewer",
        Some("session"),
    );
    let labels = &mut worker
        .call
        .as_mut()
        .unwrap()
        .thread
        .as_mut()
        .unwrap()
        .labels;
    labels.insert("source".into(), "subagent".into());
    labels.insert("kind".into(), "thread_spawn".into());
    labels.insert("agent_path".into(), "/root/reviewer".into());
    store.ingest(vec![main, worker]).await.unwrap();
    let router = viewer_router(&store).await;

    let main = page(&router, "/conversation?id=session").await;
    assert!(main.contains("Thread labels"));
    assert!(main.contains(r#"<dt class="thread-label-key">source</dt>"#));
    assert!(main.contains(r#"<dd class="thread-label-value">user</dd>"#));

    let worker = page(&router, "/conversation?id=session&branch=worker").await;
    for (key, value) in [
        ("agent_path", "/root/reviewer"),
        ("kind", "thread_spawn"),
        ("name", "Reviewer"),
        ("source", "subagent"),
    ] {
        assert!(worker.contains(&format!(
            r#"<dt class="thread-label-key">{key}</dt><dd class="thread-label-value">{value}</dd>"#
        )));
    }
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
    let call = bundle.call.as_mut().unwrap();
    if source == "thread_title" {
        call.kind = CallKind::Auxiliary;
    } else {
        call.thread = Some(ThreadMetadata {
            labels: BTreeMap::from([("name".into(), name.into())]),
            parent_thread_id: parent.map(|id| format!("codex:{id}")),
            user_thread_matches_session: (source == "user").then_some(thread == "session"),
            ..ThreadMetadata::new(format!("codex:{thread}"))
        });
    }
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

async fn viewer_router(store: &Sqlite) -> Router {
    Router::builder()
        .with(Viewer::new(store.clone()).await)
        .layer(topcoat::router::LayerFn::new(None::<&str>, viewer_headers))
        .page(conversation_page)
        .page(transcript)
        .page(request_page)
        .page(session_page)
        .route(download_atif)
        .build()
}

fn get(path: &str) -> Request<Body> {
    Request::get(path).body(Body::empty()).unwrap()
}

async fn page(router: &Router, path: &str) -> String {
    let response = router.handle(get(path)).await;
    assert_eq!(response.status(), StatusCode::OK, "GET {path}");
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    String::from_utf8(bytes.to_vec()).unwrap()
}

fn assert_conversation_renders(html: &str) {
    assert!(!html.contains("href=\"#conversation-reply\""));
    assert!(!html.contains("Latest response"));
    assert!(!html.contains("History link"));
    assert!(!html.contains("Replayed reply"));
    let system = html.find(r#"data-role="System""#).unwrap();
    assert!(html[system..].contains("Persistent system instructions"));
    let developer = html.find(r#"data-role="Developer""#).unwrap();
    let user = html.find(r#"data-role="User""#).unwrap();
    assert!(system < developer && developer < user);
    assert!(html[developer..user].contains("Additional developer policy"));
    assert!(!html.contains(r#"data-role="Tool""#));
    assert!(!html.contains("future-native-payload"));
    assert!(!html.contains("native-only-payload"));
    assert!(html.contains("Tool definitions (2)"));
    assert!(html.contains("Look up a value"));
    assert!(html.contains("Inspect nested content"));
    assert!(html.contains(r#"<code class="tool-name">inspect</code>"#));
    assert!(!html.contains(r#"<code class="tool-name">inspect (responses)</code>"#));
    assert!(!html.contains(r#""type": "additional_tools""#));
    let (_, reply) = html
        .split_once(r#"<details id="conversation-reply""#)
        .unwrap();
    let (attributes, content) = reply.split_once('>').unwrap();
    assert!(attributes.contains(r#"open="open""#));
    assert!(content.starts_with(r#"<summary id="conversation-outcome""#));
    assert!(content.contains(r#"<span class="message-role">Assistant</span>"#));
    assert!(content.contains("hello back"));
    assert!(content.contains(r#"aria-label="Arguments for lookup""#));
    assert!(content.contains(r#"aria-label="Arguments for inspect""#));
    assert!(content.contains("call_lookup"));
    assert!(!content.contains("native-reply-payload"));
}

#[tokio::test]
async fn conversation_reply_is_an_open_disclosure_without_a_header_link() {
    let store = Sqlite::memory().await.unwrap();
    let wire_request = serde_json::json!({
        "model": "test",
        "instructions": "Persistent system instructions",
        "tools": [
            {"type":"function", "name":"lookup", "description":"Look up a value", "parameters":{"type":"object"}}
        ],
        "tool_choice": {"type":"function", "namespace":"review", "name":"inspect"},
        "input": [
            {"type":"additional_tools", "role":"developer", "tools":[
                {"type":"namespace", "name":"review", "tools":[
                    {"type":"function", "name":"inspect", "description":"Inspect nested content", "parameters":{"type":"object"}}
                ]}
            ]},
            {"role":"developer", "content":[
                {"type":"input_text", "text":"Additional developer policy"},
                {"type":"future_item", "payload":"future-native-payload"}
            ]},
            {"type":"future_tool_item", "role":"tool", "payload":"native-only-payload"},
            {"role":"user", "content":"hello"}
        ]
    });
    let translator = Translator::default();
    let model_request = translator
        .decode_http_request(
            Request::post("/v1/responses")
                .body(bytes::Bytes::from(wire_request.to_string()))
                .unwrap(),
        )
        .unwrap()
        .into_body();
    let with_call = |id: &str, sequence, outcome| {
        let Bundle {
            mut request,
            attempts,
            ..
        } = captured_prompt(id, sequence, "hello", 100, None);
        request.conversation.as_mut().unwrap().conversation = id.into();
        Bundle {
            request,
            attempts,
            call: Some(
                CallRecord::builder()
                    .id(id)
                    .sequence(sequence)
                    .request(model_request.clone())
                    .outcome(outcome)
                    .build(),
            ),
        }
    };
    let wire = serde_json::json!({
        "id": "reply", "model": "test", "status": "completed", "output": [
            {"type":"message","role":"assistant","content":[{"type":"output_text","text":"hello back"}]},
            {"type":"function_call","id":"fc_lookup","call_id":"call_lookup","name":"lookup","arguments":"{}"},
            {"type":"function_call","id":"fc_inspect","call_id":"call_inspect","name":"inspect","namespace":"review","arguments":"{}"},
            {"type":"mcp_call","name":"inspect","output":"native-reply-payload <example>"}
        ]
    });
    let response = http::Response::new(Body::from(wire.to_string()));
    let response = translator
        .decode_response(response, Protocol::Responses)
        .await
        .unwrap();
    let ModelResponseBody::Complete(response) = response.into_body() else {
        panic!("expected a buffered Responses reply");
    };
    store
        .ingest(vec![
            with_call("complete", 1, CallOutcome::complete(response)),
            with_call("interrupted", 2, CallOutcome::interrupted(None)),
        ])
        .await
        .unwrap();
    let router = viewer_router(&store).await;
    assert_conversation_renders(&page(&router, "/conversation?id=complete").await);
    for path in [
        "/conversation?id=interrupted",
        "/conversation/atif?id=interrupted",
    ] {
        assert_eq!(
            router.handle(get(path)).await.status(),
            StatusCode::NOT_FOUND
        );
    }
    let html = page(&router, "/transcript?id=complete").await;
    assert!(html.contains(r#"<li class="data-value wrap-anywhere"><code>inspect</code></li>"#));
    assert!(html.contains(concat!(
        r#"<dt class="field-label">Tool choice</dt>"#,
        r#"<dd class="data-value wrap-anywhere">inspect</dd>"#,
    )));
}

#[tokio::test]
async fn conversation_snapshot_cache_reloads_after_a_commit() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("trace.db");
    let with_call = |id, sequence| bundle(id, sequence, vec![Message::text(Role::User, "hello")]);
    {
        let store = Sqlite::open(&path).await.unwrap();
        store.ingest(vec![with_call("first", 1)]).await.unwrap();
    }
    let viewer = Viewer::new(Sqlite::open_read_only(&path).await.unwrap()).await;
    let key = ConversationKey::from_session(crate::OWNER, "session").unwrap();
    let first = viewer.conversation(&key).await.unwrap();
    assert_eq!(first.transcript.snapshot().calls().len(), 1);
    let cached = viewer.conversation(&key).await.unwrap();
    assert!(std::sync::Arc::ptr_eq(&first, &cached));

    let store = Sqlite::open(&path).await.unwrap();
    store.ingest(vec![with_call("second", 2)]).await.unwrap();
    let refreshed = viewer.conversation(&key).await.unwrap();
    assert_eq!(refreshed.transcript.snapshot().calls().len(), 2);
}
