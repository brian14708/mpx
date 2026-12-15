use std::sync::Arc;

use mpx_graph::{CallOutcome, ThreadMetadata, ThreadRole, classify_call};
use mpx_model::{Block, Extensions, Message, ModelResponse, Protocol, Role};
use mpx_store::{Bundle, ConversationKey, Sqlite, StoreBackend as _};

use super::super::test_support::{call_bundle, page, viewer_router};
use super::{Viewer, load};

#[tokio::test]
async fn viewer_exposes_sessions_requests_and_log_only_fallback() {
    use super::super::test_support::{captured_prompt, get};
    use http::StatusCode;

    let store = Sqlite::memory().await.unwrap();
    store
        .ingest(vec![captured_prompt("log-only", 1, "hello", 10, None)])
        .await
        .unwrap();
    let router = viewer_router(&store).await;
    let directory = page(&router, "/sessions").await;
    assert!(directory.contains("/session?id=session"));
    assert!(directory.contains("href=\"/requests\""));

    // Log-only sessions fall back to listing their captured requests instead of a dead end.
    let log_only_session = page(&router, "/session?id=session").await;
    assert!(log_only_session.contains("Log-only session"));
    assert!(log_only_session.contains("/request?id=log-only"));

    // Cross-session requests log and standalone request detail inspector work.
    let reqs = page(&router, "/requests").await;
    assert!(reqs.contains("log-only"));
    let req_detail = page(&router, "/request?id=log-only").await;
    assert!(req_detail.contains("Client Boundary"));
    assert!(req_detail.contains("Upstream Attempts"));

    // Raw body API returns the captured request body JSON preview.
    let body_resp = router
        .handle(get("/api/body?id=log-only&part=request"))
        .await;
    assert_eq!(body_resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn log_only_sessions_and_request_pages_show_fifty_requests() {
    use super::super::test_support::captured_prompt;

    let store = Sqlite::memory().await.unwrap();
    let requests = (1..=51)
        .map(|i| captured_prompt(&format!("request-{i}"), i, "hello", 10, None))
        .collect();
    store.ingest(requests).await.unwrap();
    let router = viewer_router(&store).await;

    let session = page(&router, "/session?id=session").await;
    assert!(session.contains("51 requests"));
    assert_eq!(session.matches(r#"href="/request?id="#).count(), 50);
    assert!(!session.contains(r#"/request?id=request-1""#));

    let first = page(&router, "/requests?session=session").await;
    assert_eq!(first.matches(r#"class="row-link""#).count(), 50);
    assert!(first.contains("before=2&amp;before_id=request-2"));
    let last = page(
        &router,
        "/requests?session=session&before=2&before_id=request-2",
    )
    .await;
    assert_eq!(last.matches(r#"class="row-link""#).count(), 1);
    assert!(last.contains(r#"/request?id=request-1""#));
    assert!(!last.contains(r#"rel="next""#));
}

#[tokio::test]
async fn same_protocol_model_change_shows_the_translation_diagnostic() {
    use mpx_model::{Diagnostic, DiagnosticKind, DiagnosticStage};

    let mut bundle = call_bundle("routed", 1, vec![Message::text(Role::User, "hello")]);
    bundle.attempts[0].event.model = Some("different".into());
    bundle.request.diagnostics.push(
        Diagnostic::builder()
            .stage(DiagnosticStage::UpstreamRequestEncode)
            .kind(DiagnosticKind::Approximated)
            .protocol(Protocol::Responses)
            .path("reasoning.effort")
            .message("effort changed to low")
            .build(),
    );
    let store = Sqlite::memory().await.unwrap();
    store.ingest(vec![bundle]).await.unwrap();
    let router = viewer_router(&store).await;
    let detail = page(&router, "/request?id=routed").await;
    assert!(detail.contains("Same protocol"));
    assert!(detail.contains("upstream_request_encode"));
    assert!(detail.contains(">responses</span>"));
    assert!(detail.contains("reasoning.effort"));
    assert!(detail.contains("effort changed to low"));
}

#[tokio::test]
async fn compaction_links_open_shared_steps_on_the_parent_branch() {
    let rules = Message::system("Standing instructions");
    let item = Block::native(
        Protocol::Messages,
        serde_json::json!({"type": "compaction", "id": "checkpoint", "content": "Progress"}),
        vec![],
    );
    let mut before = call_bundle("before", 1, vec![rules.clone()]);
    before.call.as_mut().unwrap().outcome = CallOutcome::complete(
        ModelResponse::builder()
            .id("before")
            .content([item.clone()])
            .build(),
    );
    let replacement = vec![rules, Message::new(Role::Assistant, [item])];
    let branch = call_bundle("branch", 2, replacement.clone());
    let main = call_bundle("main", 3, replacement);
    let store = Sqlite::memory().await.unwrap();
    store.ingest(vec![before, branch, main]).await.unwrap();
    let router = viewer_router(&store).await;

    let html = page(&router, "/session?id=session&call=branch").await;
    assert!(html.contains("Retry 1"));
    assert!(!html.contains("Rewind 1"));
    let feed = html
        .split_once("x-steps x-list")
        .unwrap()
        .1
        .split_once("id=\"inspect\"")
        .unwrap()
        .0;
    assert!(!feed.contains("Standing instructions"));
    assert!(feed.contains("trajectory=main&amp;step=1\">#1</a>"));
    let original = page(&router, "/session?id=session&trajectory=main&step=1").await;
    assert!(original.contains("Step 1 · system"));
    let markdown = page(&router, "/conversation/markdown?id=session").await;
    assert!(markdown.contains("**Context compacted**\n\nProgress"));
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "exercises projection, navigation, HTML, and calls for one session"
)]
async fn tracing_keeps_subagents_and_compactions_without_empty_attempt_branches() {
    let rules = Message::system("Standing instructions");
    let checkpoint = Block::native(
        Protocol::Messages,
        serde_json::json!({"type": "compaction", "id": "checkpoint", "content": "Progress"}),
        vec![],
    );
    let mut main_thread = ThreadMetadata::new("codex:session");
    main_thread.role = ThreadRole::User {
        matches_session: true,
    };
    main_thread.labels.insert("name".into(), "/root".into());

    let mut before = call_bundle("before", 1, vec![rules.clone()]);
    before.call.as_mut().unwrap().thread = Some(main_thread.clone());
    before.call.as_mut().unwrap().outcome = CallOutcome::complete(
        ModelResponse::builder()
            .id("before")
            .model("test")
            .content([checkpoint.clone()])
            .build(),
    );

    let main_input = vec![
        rules.clone(),
        Message::new(Role::Assistant, [checkpoint]),
        Message::user("Summarize findings"),
    ];
    let mut main = call_bundle("main", 2, main_input.clone());
    main.call.as_mut().unwrap().thread = Some(main_thread.clone());
    main.call.as_mut().unwrap().outcome = CallOutcome::complete(
        ModelResponse::builder()
            .id("main")
            .model("test")
            .content([Block::text("Done")])
            .build(),
    );

    // An interrupted continuation from the same turn has no new user input.
    // It belongs in Calls and exports, but not in branch navigation.
    let mut attempt = call_bundle(
        "attempt",
        3,
        [main_input, vec![Message::text(Role::Assistant, "Done")]].concat(),
    );
    attempt.call.as_mut().unwrap().thread = Some(main_thread);
    attempt.call.as_mut().unwrap().outcome = CallOutcome::Interrupted {
        partial: Some(
            ModelResponse::builder()
                .id("attempt")
                .model("test")
                .content([Block::text("Partial")])
                .build(),
        ),
        error: None,
    };

    let mut worker_thread = ThreadMetadata::new("codex:worker");
    worker_thread.role = ThreadRole::Delegated {
        parent: "codex:session".into(),
    };
    worker_thread
        .labels
        .insert("name".into(), "/root/check".into());
    let mut worker = call_bundle(
        "worker",
        4,
        vec![rules, Message::user("Inspect edge cases")],
    );
    worker.call.as_mut().unwrap().thread = Some(worker_thread);
    worker.call.as_mut().unwrap().outcome = CallOutcome::complete(
        ModelResponse::builder()
            .id("worker")
            .model("test")
            .content([Block::text("Ready")])
            .build(),
    );

    let store = Sqlite::memory().await.unwrap();
    store
        .ingest(vec![before, main, attempt, worker])
        .await
        .unwrap();
    let viewer = Viewer::new(store.clone(), None).await;
    let model = load(&viewer, "session").await.unwrap().unwrap();

    assert!(
        model
            .doc
            .trajectories
            .iter()
            .any(|t| t.steps.iter().any(|step| step.compaction.is_some()))
    );
    let labels: Vec<_> = model
        .tree()
        .into_iter()
        .map(|t| model.branch(t).label.as_str())
        .collect();
    assert!(labels.contains(&"Main conversation"), "{labels:?}");
    assert!(labels.contains(&"/root/check"), "{labels:?}");
    assert!(!labels.contains(&"Interrupted 1"), "{labels:?}");
    assert!(
        !labels.iter().any(|label| label.contains("Rewind")),
        "{labels:?}"
    );

    let html = page(&viewer_router(&store).await, "/session?id=session").await;
    assert!(html.contains("Session branches"));
    assert!(html.contains("Main conversation"));
    assert!(html.contains("/root/check"));
    assert!(html.contains("Context compaction summary"));
    assert!(!html.contains("Interrupted 1"));
    assert!(!html.to_lowercase().contains("rewind"));

    let calls = page(
        &viewer_router(&store).await,
        "/session?id=session&tab=calls",
    )
    .await;
    assert!(calls.contains(r#"data-call-id="attempt"#));
    assert!(calls.contains(r#"data-call-id="worker"#));
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "decodes Responses requests and verifies graph and explorer output"
)]
async fn codex_responses_subagent_metadata_groups_workers_in_tracing() {
    use mpx_codec::Transcoder;
    use serde_json::{Value, json};

    const SESSION: &str = "01900000-0000-7000-8000-000000000001";
    const ROOT_THREAD: &str = "01900000-0000-7000-8000-000000000001";
    const CHILD_THREAD: &str = "01900000-0000-7000-8000-000000000002";

    let decode_call = |id: &str, sequence: u64, body: Value, headers: &[(&str, &str)]| -> Bundle {
        let raw = http::Request::post("/v1/responses")
            .header("content-type", "application/json")
            .body(serde_json::to_vec(&body).unwrap())
            .unwrap();
        let request = Transcoder::default()
            .decode_json_request(raw)
            .unwrap()
            .into_body();
        let mut bundle = call_bundle(id, sequence, Vec::new());
        bundle.request.conversation = ConversationKey::from_session(crate::OWNER, SESSION);
        let call = bundle.call.as_mut().unwrap();
        call.request = request;
        let _ = classify_call(SESSION, headers, Some(call));
        bundle
    };

    let root_turn_metadata = json!({
        "session_id": SESSION,
        "thread_id": ROOT_THREAD,
        "turn_id": "root-turn",
        "thread_source": "user",
        "agent_name": "/root"
    })
    .to_string();
    let child_turn_metadata = json!({
        "session_id": SESSION,
        "thread_id": CHILD_THREAD,
        "turn_id": "child-turn",
        "parent_thread_id": ROOT_THREAD,
        "thread_source": "subagent",
        "subagent_kind": "thread_spawn",
        "agent_name": "/root/review",
        "agent_nickname": "Reviewer"
    })
    .to_string();

    for body_only in [true, false] {
        let (root_metadata, child_metadata) = if body_only {
            (
                json!({
                    "x-codex-installation-id": "install",
                    "originator": "codex_cli_rs",
                    "session_id": SESSION,
                    "thread_id": ROOT_THREAD,
                    "turn_id": "root-turn",
                    "x-codex-window-id": format!("{ROOT_THREAD}:0"),
                    "x-codex-turn-metadata": root_turn_metadata
                }),
                json!({
                    "x-codex-installation-id": "install",
                    "originator": "codex_cli_rs",
                    "session_id": SESSION,
                    "thread_id": CHILD_THREAD,
                    "turn_id": "child-turn",
                    "x-openai-subagent": "collab_spawn",
                    "x-codex-parent-thread-id": ROOT_THREAD,
                    "x-codex-window-id": format!("{CHILD_THREAD}:0"),
                    "x-codex-turn-metadata": child_turn_metadata
                }),
            )
        } else {
            (
                json!({"session_id": SESSION}),
                json!({"session_id": SESSION}),
            )
        };
        let root_body = json!({
            "model": "test",
            "input": "Main prompt",
            "client_metadata": root_metadata
        });
        let child_body = json!({
            "model": "test",
            "input": "Inspect edge cases",
            "client_metadata": child_metadata
        });
        let root_headers: Vec<_> = if body_only {
            Vec::new()
        } else {
            vec![("x-codex-turn-metadata", root_turn_metadata.as_str())]
        };
        let child_headers: Vec<_> = if body_only {
            Vec::new()
        } else {
            vec![
                ("x-codex-turn-metadata", child_turn_metadata.as_str()),
                ("x-openai-subagent", "collab_spawn"),
                ("x-codex-parent-thread-id", ROOT_THREAD),
            ]
        };

        let mut root = decode_call("root", 1, root_body, &root_headers);
        root.call.as_mut().unwrap().outcome = CallOutcome::complete(
            ModelResponse::builder()
                .id("root")
                .model("test")
                .content([Block::text("Root complete")])
                .build(),
        );
        let mut worker = decode_call("worker", 2, child_body, &child_headers);
        worker.call.as_mut().unwrap().outcome = CallOutcome::complete(
            ModelResponse::builder()
                .id("worker")
                .model("test")
                .content([Block::text("Worker complete")])
                .build(),
        );

        let root_thread = root.call.as_ref().unwrap().thread.as_ref().unwrap();
        assert_eq!(root_thread.id, format!("codex:{ROOT_THREAD}"));
        assert_eq!(
            root_thread.role,
            ThreadRole::User {
                matches_session: true
            }
        );
        let worker_thread = worker.call.as_ref().unwrap().thread.as_ref().unwrap();
        assert_eq!(worker_thread.id, format!("codex:{CHILD_THREAD}"));
        assert_eq!(
            worker_thread.role,
            ThreadRole::Delegated {
                parent: format!("codex:{ROOT_THREAD}")
            }
        );

        let store = Sqlite::memory().await.unwrap();
        store.ingest(vec![root, worker]).await.unwrap();
        let viewer = Viewer::new(store.clone(), None).await;
        let model = load(&viewer, SESSION).await.unwrap().unwrap();
        let graph = model.graph();
        let root_graph_thread = graph.thread("root").unwrap();
        assert_eq!(
            root_graph_thread.id(),
            Some("codex:01900000-0000-7000-8000-000000000001")
        );
        let worker_graph_thread = graph.thread("worker").unwrap();
        assert_eq!(
            worker_graph_thread.id(),
            Some("codex:01900000-0000-7000-8000-000000000002")
        );
        let delegation = worker_graph_thread
            .delegation()
            .expect("worker linked to its parent thread");
        assert_eq!(delegation.parent.id(), root_graph_thread.id());

        let worker_trajectory = model
            .doc
            .trajectories
            .iter()
            .find(|trajectory| trajectory.trajectory.parent_reason.as_deref() == Some("subagent"))
            .expect("projected subagent trajectory");
        assert_eq!(
            worker_trajectory.trajectory.title.as_deref(),
            Some("Reviewer")
        );
        let parent_id = worker_trajectory
            .trajectory
            .parent_trajectory_id
            .as_deref()
            .expect("subagent parent");
        assert!(model.doc.trajectories.iter().any(|trajectory| {
            trajectory.trajectory_id == parent_id
                && trajectory.trajectory.parent_trajectory_id.is_none()
        }));

        let labels: Vec<_> = model
            .tree()
            .into_iter()
            .map(|trajectory| model.branch(trajectory).label.as_str())
            .collect();
        assert!(labels.contains(&"Main conversation"), "{labels:?}");
        assert!(labels.contains(&"Reviewer"), "{labels:?}");

        let html = page(
            &viewer_router(&store).await,
            &format!("/session?id={SESSION}"),
        )
        .await;
        assert!(html.contains("Session branches"));
        assert!(html.contains("Reviewer"));
        assert!(html.contains("Worker complete") || html.contains("Inspect edge cases"));
    }
}

#[tokio::test]
async fn rewind_tips_stay_out_of_trajectory_navigation() {
    let prompt = Message::user("hello");
    let reply = |id: &str, text: &str| {
        CallOutcome::complete(
            ModelResponse::builder()
                .id(id)
                .model("test")
                .content([Block::text(text)])
                .build(),
        )
    };
    let mut rewound = call_bundle("rewound", 1, vec![prompt.clone()]);
    rewound.call.as_mut().unwrap().outcome = reply("rewound", "old reply");
    let mut current = call_bundle("current", 2, vec![prompt, Message::user("new direction")]);
    current.call.as_mut().unwrap().outcome = reply("current", "new reply");
    for bundle in [&mut rewound, &mut current] {
        bundle.call.as_mut().unwrap().thread = Some(ThreadMetadata::new("codex:session"));
    }
    let store = Sqlite::memory().await.unwrap();
    store.ingest(vec![rewound, current]).await.unwrap();

    let viewer = Viewer::new(store.clone(), None).await;
    let model = load(&viewer, "session").await.unwrap().unwrap();
    assert!(
        model
            .doc
            .trajectories
            .iter()
            .any(|t| t.trajectory.parent_reason.as_deref() == Some("rewind"))
    );

    let router = viewer_router(&store).await;
    let html = page(&router, "/session?id=session").await;
    assert!(html.contains("new reply"));
    assert!(!html.contains("old reply"));
    assert!(!html.to_lowercase().contains("rewind"));
    assert!(!html.contains("Session branches"));
    assert!(!html.contains("data-tree-toggle"));

    let calls = page(&router, "/session?id=session&tab=calls").await;
    assert!(calls.contains(r#"data-call-id="rewound""#));
    assert!(calls.contains(r#"data-call-id="current""#));

    // Hiding the tip from navigation does not remove it from exports.
    let export = page(&router, "/conversation/atif?id=session&format=v2").await;
    assert!(export.contains("old reply"));
    assert!(export.contains("new reply"));
}

#[tokio::test]
async fn rewind_and_interrupted_branches_need_their_own_user_turn() {
    let task = Message::user("task");
    let working = Message::text(Role::Assistant, "working");
    let reply = |id: &str, text: &str| {
        CallOutcome::complete(
            ModelResponse::builder()
                .id(id)
                .model("test")
                .content([Block::text(text)])
                .build(),
        )
    };
    let mut base = call_bundle("base", 1, vec![task.clone()]);
    base.call.as_mut().unwrap().outcome = reply("base", "working");
    let mut rewound = call_bundle(
        "rewound",
        2,
        vec![task.clone(), working.clone(), Message::user("old branch")],
    );
    rewound.call.as_mut().unwrap().outcome = reply("rewound", "old reply");
    let mut interrupted = call_bundle(
        "interrupted",
        3,
        vec![
            task.clone(),
            working.clone(),
            Message::user("interrupted branch"),
        ],
    );
    interrupted.call.as_mut().unwrap().outcome = CallOutcome::Interrupted {
        partial: Some(
            ModelResponse::builder()
                .id("interrupted")
                .model("test")
                .content([Block::text("We")])
                .build(),
        ),
        error: None,
    };
    let mut current = call_bundle(
        "current",
        4,
        vec![task, working, Message::user("current branch")],
    );
    current.call.as_mut().unwrap().outcome = reply("current", "current reply");

    let mut thread = ThreadMetadata::new("codex:session");
    thread.role = ThreadRole::User {
        matches_session: true,
    };
    for bundle in [&mut base, &mut rewound, &mut interrupted, &mut current] {
        bundle.call.as_mut().unwrap().thread = Some(thread.clone());
    }
    let store = Sqlite::memory().await.unwrap();
    store
        .ingest(vec![base, rewound, interrupted, current])
        .await
        .unwrap();

    let viewer = Viewer::new(store.clone(), None).await;
    let model = load(&viewer, "session").await.unwrap().unwrap();
    let labels: Vec<_> = model
        .tree()
        .into_iter()
        .map(|t| model.branch(t).label.as_str())
        .collect();
    assert!(labels.contains(&"Main conversation"), "{labels:?}");
    assert!(labels.contains(&"Rewind 1"), "{labels:?}");
    assert!(labels.contains(&"Interrupted 1"), "{labels:?}");

    let html = page(&viewer_router(&store).await, "/session?id=session").await;
    assert!(html.contains("Session branches"));
    assert!(html.contains("Main conversation"));
    assert!(html.contains("Rewind 1"));
    assert!(html.contains("Interrupted 1"));
    assert!(html.contains("old branch"));
    assert!(html.contains("interrupted branch"));
}

#[tokio::test]
async fn terminal_failure_shows_the_failed_step_and_its_call() {
    use mpx_model::{ApiError, ApiErrorKind};
    use mpx_store::Outcome;

    let mut failed = call_bundle("failure", 1, vec![Message::user("hello")]);
    failed.call.as_mut().unwrap().outcome = CallOutcome::Error {
        error: ApiError::new(ApiErrorKind::BadResponse, "upstream unavailable"),
    };
    for event in [&mut failed.request.event, &mut failed.attempts[0].event] {
        event.outcome = Outcome::Error;
        event.http.status = Some(503);
    }
    let store = Sqlite::memory().await.unwrap();
    store.ingest(vec![failed]).await.unwrap();
    let router = viewer_router(&store).await;
    let html = page(&router, "/session?id=session&call=failure").await;
    assert!(html.contains("Step error"));
    assert!(html.contains("upstream unavailable"));
    assert!(html.contains("step=2&amp;call=failure"));
    assert!(html.contains("failed"));
    let markdown = page(&router, "/conversation/markdown?id=session").await;
    assert!(markdown.contains("**Error**\n\nupstream unavailable"));
}

#[tokio::test]
async fn failed_call_remains_inspectable_without_creating_a_branch_after_compaction() {
    use mpx_graph::ThreadMetadata;
    use mpx_model::{ApiError, ApiErrorKind};
    use mpx_store::Outcome;

    let prompt = vec![Message::text(Role::User, "hello")];
    let mut failed = call_bundle("failure", 1, prompt.clone());
    let mut retry = call_bundle("success", 2, prompt);
    let checkpoint = Block::native(
        Protocol::Responses,
        serde_json::json!({"type": "compaction", "id": "checkpoint", "encrypted_content": "opaque"}),
        vec![],
    );
    retry.call.as_mut().unwrap().outcome = CallOutcome::complete(
        ModelResponse::builder()
            .id("success")
            .content([checkpoint.clone()])
            .build(),
    );
    let mut resumed = call_bundle(
        "resumed",
        3,
        vec![Message::new(Role::Assistant, [checkpoint])],
    );
    for bundle in [&mut failed, &mut retry, &mut resumed] {
        bundle.call.as_mut().unwrap().thread = Some(ThreadMetadata::new("codex:session"));
    }
    failed.call.as_mut().unwrap().outcome = CallOutcome::Error {
        error: ApiError::new(ApiErrorKind::BadResponse, "upstream unavailable"),
    };
    for event in [&mut failed.request.event, &mut failed.attempts[0].event] {
        event.outcome = Outcome::Error;
        event.http.status = Some(503);
    }
    let store = Sqlite::memory().await.unwrap();
    store.ingest(vec![failed, retry, resumed]).await.unwrap();
    let router = viewer_router(&store).await;

    let session = page(&router, "/session?id=session").await;
    assert!(!session.contains("data-tree-toggle"));
    assert!(session.contains("1 error"));
    assert!(session.contains("outcome=error"));
    let calls = page(&router, "/session?id=session&tab=calls").await;
    let mut rows = calls
        .split("</a>")
        .filter(|row| row.contains("data-call-id="));
    let failure_row = rows.next().unwrap();
    assert!(failure_row.contains(r#"data-call-id="failure""#));
    assert!(failure_row.contains(r#"data-role="Error""#));
    assert!(failure_row.contains("503"));
    assert!(rows.next().unwrap().contains(r#"data-call-id="success""#));
    assert!(rows.next().unwrap().contains(r#"data-call-id="resumed""#));
    assert!(rows.next().is_none());
    let details = page(
        &router,
        "/session?id=session&tab=calls&call=failure&pane=boundary",
    )
    .await;
    assert!(details.contains("Client Boundary"));

    let export = page(&router, "/conversation/atif?id=session&format=v2").await;
    let trajectories: Vec<_> = export
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .filter(|record| record["type"] == "trajectory")
        .collect();
    assert_eq!(trajectories.len(), 1);
    assert_eq!(trajectories[0]["trajectory_id"], "codex:session");
}

#[tokio::test]
async fn session_previews_and_call_metadata_cross_page_boundaries() {
    use super::super::test_support::captured_prompt;
    use mpx_model::{Diagnostic, DiagnosticKind, DiagnosticStage, Protocol};

    let store = Sqlite::memory().await.unwrap();
    let logs = (0..1_000)
        .map(|i| captured_prompt(&format!("log-{i}"), 1, "x", 1, None))
        .collect();
    store.ingest(logs).await.unwrap();
    let router = viewer_router(&store).await;
    let preview = page(&router, "/session?id=session").await;
    assert!(preview.contains("1000 requests"));
    assert!(preview.contains("/requests?session=session"));

    // All timestamps tie, so only the request ID advances the cursor.
    let mut first = call_bundle("first", 1, vec![Message::text(Role::User, "hello")]);
    first.request.diagnostics.push(
        Diagnostic::builder()
            .stage(DiagnosticStage::UpstreamResponseDecode)
            .kind(DiagnosticKind::Dropped)
            .protocol(Protocol::Responses)
            .path("response.extra")
            .message("omitted field")
            .build(),
    );
    store.ingest(vec![first]).await.unwrap();
    let calls = page(&router, "/session?id=session&tab=calls").await;
    assert_eq!(chart_points(&calls)[0]["input"], 10);
    assert!(calls.contains(">warn</span>"));
    assert!(calls.contains("1 warning"));
    assert!(calls.contains("tab=calls&amp;flags=warning"));
}

fn exchange() -> Vec<Bundle> {
    let prompt = Message::text(
        Role::User,
        "Run the tests for the session explorer and summarize the results.",
    );
    let mut first = call_bundle("invocation", 1, vec![prompt.clone()]);
    let reply = ModelResponse::builder()
        .id("reply")
        .model("test")
        .content(vec![
            Block::text("I'll run the focused suite first."),
            Block::tool_call("test-tool", "shell", r#"{"command":"cargo test"}"#),
        ])
        .build();
    let result = Message::builder()
        .role(Role::Tool)
        .content(vec![Block::ToolResult(mpx_model::ToolResultBlock {
            call_id: "test-tool".into(),
            name: Some("shell".into()),
            output: mpx_model::ToolOutput::text("21 tests passed"),
            status: mpx_model::ToolResultStatus::Success,
            extensions: Extensions::new(),
        })])
        .build();
    let mut second = call_bundle("observation", 2, vec![prompt, reply.to_message(), result]);
    first.call.as_mut().unwrap().outcome = CallOutcome::complete(reply);
    second.call.as_mut().unwrap().outcome = CallOutcome::complete(
        ModelResponse::builder()
            .id("done")
            .model("test")
            .content(vec![Block::text("All 21 tests passed.")])
            .build(),
    );
    vec![first, second]
}

#[tokio::test]
async fn antigravity_commands_use_the_reported_exit_code() {
    assert_command_results(
        Protocol::GenerateContent,
        None,
        &[
            (
                "failed",
                "run_command",
                "Command exited with code 1.\r\n\r\nSyntaxError",
                Some(true),
            ),
            (
                "pipeline",
                "run_command",
                "Command exited with code 0.\n\ncurl: (23)",
                Some(false),
            ),
            (
                "pending",
                "run_command",
                "Command is running.\nCommand exited with code 1.",
                None,
            ),
        ],
    )
    .await;
}

#[tokio::test]
async fn codex_commands_use_the_reported_exit_code() {
    assert_command_results(
        Protocol::Responses,
        Some("codex-tui/0.177.4"),
        &[
            (
                "exec-result",
                "exec",
                r#"{"chunk_id":"abc","wall_time_seconds":0.5,"exit_code":1,"output":"error\n"}"#,
                Some(true),
            ),
            (
                "wait-result",
                "wait",
                r#"{"chunk_id":"abc","wall_time_seconds":0.5,"exit_code":-1,"output":"error"}"#,
                Some(true),
            ),
            (
                "native-result",
                "write_stdin",
                "Chunk ID: abc\nWall time: 0.1 seconds\nProcess exited with code 2\nOutput:\nerror",
                Some(true),
            ),
            (
                "native-success",
                "exec_command",
                "Wall time: 0.1 seconds\nProcess exited with code 0\nOutput:\nProcess exited with code 1",
                Some(false),
            ),
            (
                "still-running",
                "wait",
                r#"{"chunk_id":"abc","wall_time_seconds":0.5,"session_id":42,"output":""}"#,
                None,
            ),
            ("custom-value", "exec", r#"{"exit_code":1}"#, None),
        ],
    ).await;
}

async fn assert_command_results(
    protocol: Protocol,
    user_agent: Option<&str>,
    results: &[(&str, &str, &str, Option<bool>)],
) {
    let prompt = Message::text(Role::User, "Run the commands");
    let reply = ModelResponse::builder()
        .id("reply")
        .model("test")
        .content(
            results
                .iter()
                .map(|(id, tool, _, _)| Block::tool_call(*id, *tool, "{}"))
                .collect::<Vec<_>>(),
        )
        .build();
    let result = Message::builder()
        .role(Role::Tool)
        .protocol(protocol)
        .content(
            results
                .iter()
                .map(|(id, _, text, _)| Block::tool_result(*id, mpx_model::ToolOutput::text(*text)))
                .collect::<Vec<_>>(),
        )
        .build();
    let mut first = call_bundle("invocation", 1, vec![prompt.clone()]);
    let mut second = call_bundle("observation", 2, vec![prompt, reply.to_message(), result]);
    first.call.as_mut().unwrap().outcome = CallOutcome::complete(reply);
    second.call.as_mut().unwrap().user_agent = user_agent.map(str::to_owned);
    let store = Sqlite::memory().await.unwrap();
    store.ingest(vec![first, second]).await.unwrap();
    let router = viewer_router(&store).await;

    let html = page(&router, "/session?id=session").await;
    let headers: Vec<_> = html
        .split(r#"class="x-action-head""#)
        .skip(1)
        .filter_map(|card| card.split_once("</div>").map(|(header, _)| header))
        .collect();
    let model = load(&Viewer::new(store, None).await, "session")
        .await
        .unwrap()
        .unwrap();
    let actions = &model.doc.trajectories[0].steps[1].actions;
    assert_eq!(actions.len(), results.len());
    for (action, &(id, _, _, failed)) in actions.iter().zip(results) {
        assert_eq!(action.errored, failed, "{id}");
        let href_param = format!("action={id}\"");
        let header = headers
            .iter()
            .find(|header| header.contains(&href_param))
            .unwrap();
        assert_eq!(
            header.contains(">Failed</span>"),
            failed == Some(true),
            "{id}"
        );
    }
    assert!(!html.contains(">Error</span>"));
    let calls = page(&router, "/session?id=session&tab=calls").await;
    assert!(!calls.contains(r#"data-role="Error""#));
}

#[tokio::test]
async fn retry_with_identical_tool_result_shares_the_tool_step() {
    let store = Sqlite::memory().await.unwrap();
    let mut bundles = exchange();
    let messages = bundles[1].call.as_ref().unwrap().request.messages.clone();
    let mut retry = call_bundle("retry", 3, messages);
    retry.call.as_mut().unwrap().outcome = CallOutcome::complete(
        ModelResponse::builder()
            .id("again")
            .model("test")
            .content(vec![Block::text("Passed.")])
            .build(),
    );
    bundles.push(retry);
    store.ingest(bundles).await.unwrap();
    let viewer = Viewer::new(store, None).await;
    let model = load(&viewer, "session").await.unwrap().unwrap();
    let branch = &model.doc.trajectories[1];
    assert_eq!(branch.trajectory.parent_reason.as_deref(), Some("retry"));
    assert_eq!(branch.trajectory.parent_step_id, Some(2));
    assert_eq!(branch.steps.len(), 1);
    let action = &model.doc.trajectories[0].steps[1].actions[0];
    assert!(super::locator(&action.extensions, "result_locator").is_some());
}

#[tokio::test]
async fn interrupted_attempts_stay_in_calls_and_exports_outside_conversation_navigation() {
    let task = Message::user("task");
    let working = Message::new(Role::Assistant, [Block::text("working")]);
    let mut first = call_bundle("first", 1, vec![task.clone()]);
    first.call.as_mut().unwrap().outcome = CallOutcome::complete(
        ModelResponse::builder()
            .id("first")
            .model("test")
            .content([Block::text("working")])
            .build(),
    );
    let mut interrupted = call_bundle("interrupted", 2, vec![task.clone(), working.clone()]);
    interrupted.call.as_mut().unwrap().outcome = CallOutcome::Interrupted {
        partial: Some(
            ModelResponse::builder()
                .id("interrupted")
                .model("test")
                .content([Block::text("We")])
                .build(),
        ),
        error: None,
    };
    let mut done = call_bundle(
        "done",
        3,
        vec![task, working, Message::user("change direction")],
    );
    done.call.as_mut().unwrap().outcome = CallOutcome::complete(
        ModelResponse::builder()
            .id("done")
            .model("test")
            .content([Block::text("finished")])
            .build(),
    );
    for bundle in [&mut first, &mut interrupted, &mut done] {
        bundle.call.as_mut().unwrap().thread = Some(ThreadMetadata::new("codex:session"));
    }
    let dir = tempfile::tempdir().unwrap();
    let store = Sqlite::open(dir.path().join("trace.sqlite3"))
        .await
        .unwrap();
    store.ingest(vec![first, interrupted, done]).await.unwrap();
    let router = viewer_router(&store).await;
    let export = "/conversation/atif?id=session&format=v2";
    let before = page(&router, export).await;
    assert!(before.contains("#interrupted-1"));
    let html = page(&router, "/session?id=session").await;
    assert!(html.contains("finished"));
    assert!(!html.contains("Interrupted 1"));
    assert!(!html.contains("#interrupted-1"));
    assert!(!html.contains("Session branches"));
    let calls = page(&router, "/session?id=session&tab=calls").await;
    assert!(calls.contains(r#"data-call-id="interrupted""#));
    assert!(!calls.contains("Interrupted 1"));
    assert_eq!(page(&router, export).await, before);
}

#[tokio::test]
async fn interrupted_only_session_still_opens_its_requests() {
    let store = Sqlite::memory().await.unwrap();
    let mut bundle = call_bundle("stopped", 1, vec![Message::user("task")]);
    bundle.call.as_mut().unwrap().outcome = CallOutcome::interrupted(None);
    bundle.request.event.outcome = mpx_store::Outcome::Interrupted;
    store.ingest(vec![bundle]).await.unwrap();
    let router = viewer_router(&store).await;
    let html = page(&router, "/session?id=session").await;
    assert!(html.contains("/request?id=stopped"));
    assert!(!html.contains("Session branches"));
}

#[tokio::test]
async fn explorer_links_invocation_and_result_to_their_own_records() {
    let store = Sqlite::memory().await.unwrap();
    store.ingest(exchange()).await.unwrap();
    let router = viewer_router(&store).await;
    let home = page(&router, "/").await;
    assert!(home.contains("Search session IDs"));
    assert!(
        page(&router, "/sessions?q=SESSION")
            .await
            .contains("/session?id=session")
    );
    assert!(
        page(&router, "/sessions?q=nope")
            .await
            .contains("No matching sessions")
    );
    let html = page(&router, "/session?id=session&step=2&action=test-tool").await;
    let points = chart_points(&html);
    assert_eq!(points[1]["index"], 2);
    assert_eq!(points[1]["kind"], "Tool");
    assert!(points.iter().all(|p| p.get("input").is_none()));
    assert!(html.contains("Tool request · Call #1"));
    assert!(html.contains("Tool result · Call #2"));
    assert!(html.contains(">Step 2 · shell</h2>"));
    assert!(html.contains("<pre>21 tests passed</pre>"));
    assert!(html.contains(">Model call</a>"));
    assert!(!html.contains("CallRecord") && !html.contains("ATIF"));
    for (id, label, content) in [
        ("invocation", "Tool request", "cargo test"),
        ("observation", "Tool result", "21 tests passed"),
    ] {
        let path = format!("/session?id=session&step=2&action=test-tool&call={id}");
        let html = page(&router, &path).await;
        let source = html
            .split_once(&format!("<span>{label}</span>"))
            .unwrap()
            .1
            .split_once("</pre>")
            .unwrap()
            .0;
        assert!(source.contains("data-copy-pre=") && source.contains(content));
        assert!(html.contains("Model input"));
        assert!(!html.contains("/request?"));
        let raw = page(&router, &format!("{path}&raw=1")).await;
        assert!(raw.contains("Run the tests") && raw.contains(content));
    }
    assert!(
        page(&router, "/session?id=session&call=absent")
            .await
            .contains("This model call is unavailable.")
    );
    let calls = page(&router, "/session?id=session&tab=calls").await;
    assert!(calls.contains(r#"data-start-ns="1""#));
    assert!(calls.contains(r#"data-start-ns="2""#));
    assert_eq!(calls.matches(r#"data-duration-ns="1""#).count(), 2);
    assert!(calls.find("call=invocation").unwrap() < calls.find("call=observation").unwrap());
    assert!(!calls.contains("id=\"tree\""));
}

#[tokio::test]
async fn calls_keep_the_reading_branch_but_open_their_own_source() {
    let store = Sqlite::memory().await.unwrap();
    let mut bundles = exchange();
    bundles.push(call_bundle(
        "other",
        5,
        vec![Message::text(Role::User, "Different task")],
    ));
    store.ingest(bundles).await.unwrap();
    let router = viewer_router(&store).await;
    let html = page(
        &router,
        "/session?id=session&trajectory=other&tab=calls&call=observation",
    )
    .await;
    let panel = html.split_once("id=\"inspect\"").unwrap().1;
    assert!(panel.contains("trajectory=other&amp;tab=calls&amp;call=invocation"));
    assert!(panel.contains("trajectory=other&amp;tab=calls&amp;call=other"));
    assert!(
        panel
            .split_once(">Overview</a>")
            .unwrap()
            .0
            .contains("trajectory=observation&amp;step=")
    );
}

#[tokio::test]
async fn all_roles_have_collapsible_prompts() {
    let store = Sqlite::memory().await.unwrap();
    let long = format!("{}end of prompt", "界".repeat(310));
    let messages = vec![
        Message::text(Role::System, "line one\ntwo\nthree\nfour"),
        Message::text(Role::User, "short prompt"),
        Message::text(Role::User, long.clone()),
    ];
    store
        .ingest(vec![call_bundle("first", 1, messages)])
        .await
        .unwrap();
    let html = page(&viewer_router(&store).await, "/session?id=session").await;
    assert!(html.matches(r#"<details class="x-prompt">"#).count() >= 3);
    assert!(html.contains(r#"<span class="x-preview">short prompt</span>"#));
    assert!(html.contains(&long));
    assert!(!html.contains("id=\"tree\""));
    assert!(!html.contains("data-inspecting="));
}

#[tokio::test]
async fn search_and_discovery_results_are_visible_in_the_viewer_and_markdown() {
    use mpx_model::{SearchResult, Tool, ToolOutput, WebSearchResultBlock};

    let mut bundle = call_bundle(
        "search",
        1,
        vec![
            Message::user("check"),
            Message::new(
                Role::Assistant,
                [Block::tool_call("discover", "tool_search", "{}")],
            ),
            Message::new(
                Role::Tool,
                [Block::tool_result(
                    "discover",
                    ToolOutput::Discovery(vec![Tool::function(
                        "check_forecast",
                        "forecast",
                        serde_json::json!({}),
                    )]),
                )],
            ),
        ],
    );
    let search = Block::WebSearchResult(WebSearchResultBlock {
        call_id: None,
        query: Some("weather".into()),
        results: vec![
            SearchResult::builder()
                .url("https://example.com/weather")
                .build(),
        ],
        extensions: Extensions::new(),
    });
    bundle.call.as_mut().unwrap().outcome = CallOutcome::complete(
        ModelResponse::builder()
            .id("search")
            .content([search])
            .build(),
    );
    let store = Sqlite::memory().await.unwrap();
    store.ingest(vec![bundle]).await.unwrap();
    let router = viewer_router(&store).await;
    for path in ["/session?id=session", "/conversation/markdown?id=session"] {
        let body = page(&router, path).await;
        assert!(body.contains("check_forecast"));
        assert!(body.contains("https://example.com/weather"));
    }
}

#[tokio::test]
async fn inspector_fragment_and_markdown_export_work() {
    let store = Sqlite::memory().await.unwrap();
    store.ingest(exchange()).await.unwrap();
    let router = viewer_router(&store).await;

    // Fragment endpoint returns inspector HTML without full document wrapper.
    let frag = page(
        &router,
        "/session/inspect?id=session&step=2&action=test-tool&call=invocation&pane=boundary",
    )
    .await;
    assert!(!frag.contains("<!DOCTYPE html>"));
    assert!(frag.contains(">Model call #1</h2>"));
    assert!(!frag.contains("tabindex="));
    assert!(frag.contains("Client Boundary"));
    assert!(frag.contains("Upstream Attempts"));

    // Diagnostics pane renders cleanly.
    let diag = page(
        &router,
        "/session/inspect?id=session&step=2&call=invocation&pane=diagnostics",
    )
    .await;
    assert!(diag.contains("No translation diagnostics"));

    let panel = page(
        &router,
        "/session/inspect?id=session&tab=calls&call=invocation&pane=diagnostics",
    )
    .await;
    assert!(panel.contains("call=observation&amp;pane=diagnostics"));

    // Stale trajectory ID (an older call in the same trajectory) resolves gracefully instead of 404ing.
    let stale = page(
        &router,
        "/session?id=session&trajectory=invocation&tab=calls",
    )
    .await;
    assert!(stale.contains("data-mode=\"calls\""));
    assert!(stale.contains("Model calls"));

    let md = page(&router, "/conversation/markdown?id=session").await;
    assert!(md.contains("# Session `session`"));
    assert!(md.contains("#### Tool `shell`"));
}

#[tokio::test]
async fn projection_refreshes_after_an_external_commit() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("trace.sqlite3");
    let store = Sqlite::open(&path).await.unwrap();
    let mut data = exchange();
    let second = data.pop().unwrap();
    store.ingest(data).await.unwrap();
    let viewer = Viewer::new(Sqlite::open_read_only(&path).await.unwrap(), None).await;
    let before = load(&viewer, "session").await.unwrap().unwrap();
    assert!(Arc::ptr_eq(
        &before,
        &load(&viewer, "session").await.unwrap().unwrap()
    ));
    store.ingest(vec![second]).await.unwrap();
    let after = load(&viewer, "session").await.unwrap().unwrap();
    assert_eq!(after.graph().calls().len(), 2);
    assert!(!Arc::ptr_eq(&before, &after));
}

#[tokio::test]
async fn session_directory_hides_request_outcomes() {
    use super::super::test_support::captured_prompt;
    let store = Sqlite::memory().await.unwrap();
    let mut interrupted = captured_prompt("interrupted-request", 1, "test", 20, None);
    interrupted.request.event.outcome = mpx_store::Outcome::Interrupted;
    let mut error = captured_prompt("error-request", 2, "test", 20, None);
    error.request.event.outcome = mpx_store::Outcome::Error;
    store.ingest(vec![interrupted, error]).await.unwrap();
    let router = viewer_router(&store).await;

    let sessions = page(&router, "/sessions").await;
    assert!(sessions.contains(r#"data-session="session""#));
    for marker in [
        ">Issues</span>",
        " failed</span>",
        " interrupted</span>",
        "data-error=",
    ] {
        assert!(!sessions.contains(marker), "{marker}");
    }
    for (outcome, id) in [
        ("error", "error-request"),
        ("interrupted", "interrupted-request"),
    ] {
        let requests = page(&router, &format!("/requests?outcome={outcome}")).await;
        assert!(requests.contains(&format!("/request?id={id}")));
    }
    assert!(
        page(&router, "/requests?model=missing")
            .await
            .contains("Clear filters")
    );
}

fn chart_points(html: &str) -> Vec<serde_json::Value> {
    let index = html
        .split_once("<template data-points=\"true\">")
        .unwrap()
        .1
        .split_once("</template>")
        .unwrap()
        .0;
    serde_json::from_str(index).unwrap()
}

#[tokio::test]
async fn viewer_estimates_saved_attempts_consistently_without_rewriting_the_trace() {
    use mpx_catalog::{ModelsDev, Pricing};
    use mpx_model::Usage;

    let pricing = ModelsDev::parse(
        br#"{"openrouter":{"models":{
        "vendor/model-v1.2-small":{"cost":{"input":0.05,"cache_read":0.018,"output":0.48}}
    }}}"#,
    )
    .unwrap()
    .pricing
    .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("trace.sqlite3");
    let store = Sqlite::open(&path).await.unwrap();
    let mut bundle = call_bundle("custom", 1, vec![Message::user("hello")]);
    let event = &mut bundle.attempts[0].event;
    event.model = Some("model-v1.2-small-suffix".into());
    event.protocol = Some(Protocol::ChatCompletions.as_str().into());
    event.provider = Some("openai".into());
    event.http.url = Some("https://gateway.example/v1/chat/completions".into());
    event.usage = Usage::builder()
        .input_tokens(1_000_000)
        .cached_input_tokens(1_000_000)
        .output_tokens(1_000_000)
        .build();
    crate::trace::price_bundle(&Pricing::default(), &mut bundle);
    store.ingest(vec![bundle.clone()]).await.unwrap();
    let reader = Sqlite::open_read_only(&path).await.unwrap();
    let router = super::super::viewer_router(reader, Some(pricing)).await;
    let export = "/conversation/atif?id=session&format=v2";
    let before = page(&router, export).await;
    let label = "$0.548";
    let assert_cost = |html: &str, expected: &str, path: &str| {
        assert!(html.contains(expected), "{path}");
        assert!(!html.contains("OpenRouter estimate"), "{path}");
    };
    for path in ["/session?id=session", "/session?id=session&tab=calls"] {
        let html = page(&router, path).await;
        assert_cost(&html, label, path);
        assert!(
            chart_points(&html).iter().any(|p| p["cost"] == 0.548),
            "{path}"
        );
    }
    let sessions = page(&router, "/sessions").await;
    assert_cost(&sessions, label, "/sessions");
    let requests = page(&router, "/requests?session=session").await;
    assert_eq!(requests.matches(label).count(), 2);
    assert_cost(&requests, label, "/requests?session=session");
    for path in [
        "/request?id=custom",
        "/session/inspect?id=session&call=custom&pane=boundary",
    ] {
        let detail = page(&router, path).await;
        assert_cost(&detail, label, path);
        assert!(detail.contains("vendor/model-v1.2-small"));
    }
    assert_eq!(page(&router, export).await, before);
    let (req, attempts) = store
        .request_metadata(crate::OWNER, "custom")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(req.event.cost.unwrap().unavailable, 1);
    assert!(attempts[0].estimate.is_none());
    assert!(
        page(&viewer_router(&store).await, "/session?id=session")
            .await
            .contains("Unavailable")
    );

    // IDs can be reused after pruning. The new usage must displace a cached estimate.
    assert_eq!(store.prune(crate::OWNER, 2, 1).await.unwrap(), 1);
    bundle.attempts[0].event.usage.output_tokens = Some(0);
    store.ingest(vec![bundle]).await.unwrap();
    let updated = page(&router, "/session?id=session").await;
    assert_cost(&updated, "$0.068", "/session?id=session");
    assert!(!updated.contains(label));
}

#[tokio::test]
async fn long_trajectories_page_the_html_but_search_and_chart_the_whole_branch() {
    let store = Sqlite::memory().await.unwrap();
    let messages = (1..=107)
        .map(|i| {
            if i % 2 == 1 {
                Message::user(format!("Question {i}"))
            } else {
                Message::assistant(format!("Answer {i}"))
            }
        })
        .collect();
    store
        .ingest(vec![call_bundle("long", 1, messages)])
        .await
        .unwrap();
    let router = viewer_router(&store).await;
    let html = page(&router, "/session?id=session").await;
    assert_eq!(html.matches("class=\"x-step\"").count(), 50);
    assert!(html.contains("Answer 50"));
    assert!(!html.contains("Question 51"));
    assert!(!html.contains("Question 107"));
    assert!(html.contains("aria-label=\"Last page\""));
    let points = chart_points(&html);
    assert!(points.len() > 107);
    assert_eq!(points[106]["index"], 107);

    let second = page(&router, "/session/feed?id=session&page=2").await;
    assert_eq!(second.matches("class=\"x-step\"").count(), 50);
    assert!(!second.contains("Answer 50"));
    assert!(second.contains("Question 51"));
    assert!(second.contains("Answer 100"));
    assert!(!second.contains("Question 101"));

    let linked = page(&router, "/session?id=session&step=107").await;
    assert!(linked.contains("Question 107"));
    assert!(linked.contains("data-page=\"3\""));
    assert!(!linked.contains("Answer 2<"));
    let filtered = page(&router, "/session/feed?id=session&search=QUESTION&page=2").await;
    assert!(!filtered.contains("<!DOCTYPE html>"));
    assert!(filtered.contains("Question 107"));
    assert!(!filtered.contains("Answer 106"));
    assert_eq!(filtered.matches("class=\"x-step\"").count(), 4);

    let base = "/session/inspect?id=session&tab=calls&call=long";
    let last = page(&router, base).await;
    assert_eq!(last.matches(r#"class="inspect-message""#).count(), 50);
    assert!(last.contains("Answer 58"));
    assert!(!last.contains("Question 57"));
    assert!(last.contains("Question 107"));
    let middle = page(&router, &format!("{base}&messages=2")).await;
    assert_eq!(middle.matches(r#"class="inspect-message""#).count(), 50);
    assert!(middle.contains("Answer 8") && middle.contains("Question 57"));
    assert!(!middle.contains("Answer 58"));
    let first = page(&router, &format!("{base}&messages=1")).await;
    assert_eq!(first.matches(r#"class="inspect-message""#).count(), 7);
    assert!(first.contains("Answer 2<"));
    assert!(!first.contains("Answer 8"));
    let raw = page(&router, &format!("{base}&raw=1")).await;
    assert!(raw.contains("Answer 2") && raw.contains("Question 107"));
}

#[tokio::test]
async fn call_pages_keep_global_numbers_and_reuse_only_the_current_projection() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("trace.sqlite3");
    let store = Sqlite::open(&path).await.unwrap();
    let bundles = (1..=52)
        .map(|i| {
            call_bundle(
                &format!("request-{i}"),
                i,
                vec![Message::user(format!("task {i}"))],
            )
        })
        .collect();
    store.ingest(bundles).await.unwrap();
    let router = viewer_router(&Sqlite::open_read_only(&path).await.unwrap()).await;
    let html = page(&router, "/session?id=session&tab=calls&call=request-51").await;
    assert_eq!(html.matches("data-call-id=").count(), 2);
    assert!(html.contains(">#51</span>"));
    let revision = html
        .split_once("data-revision=\"")
        .unwrap()
        .1
        .split_once('"')
        .unwrap()
        .0;
    let next = format!("/session/feed?id=session&tab=calls&page=1&revision={revision}");
    let cached = page(&router, &next).await;
    assert_eq!(cached.matches("data-call-id=").count(), 50);
    assert!(!cached.contains("data-points="));
    store
        .ingest(vec![call_bundle(
            "new",
            53,
            vec![Message::user("new input")],
        )])
        .await
        .unwrap();
    let changed = page(&router, &next).await;
    assert!(changed.contains("data-points="));
    assert!(changed.contains("\"index\":53"));
}

#[tokio::test]
async fn filters_search_closed_tool_details_and_escape_the_chart_index() {
    let store = Sqlite::memory().await.unwrap();
    let mut bundles = exchange();
    let id = "a</template><b>escaped</b>&";
    bundles[0].call.as_mut().unwrap().id = id.to_owned();
    bundles[0].request.request_id = id.to_owned();
    store.ingest(bundles).await.unwrap();
    let router = viewer_router(&store).await;
    let html = page(
        &router,
        "/session/feed?id=session&flags=tools&search=TESTS%20PASSED",
    )
    .await;
    assert_eq!(html.matches("class=\"x-step\"").count(), 1);
    assert!(html.contains("cargo test"));
    let index = html.split_once("</template>").unwrap().0;
    assert!(index.contains("a&lt;/template&gt;&lt;b&gt;escaped&lt;/b&gt;&amp;"));
    let empty = page(&router, "/session/feed?id=session&flags=error,tools").await;
    assert!(!empty.contains("class=\"x-step\""));
}
