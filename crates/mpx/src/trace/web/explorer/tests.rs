use std::sync::Arc;

use mpx_graph::CallOutcome;
use mpx_protocol::{ContentBlock, Extensions, Message, ModelResponse, Protocol, Role};
use mpx_store::{Bundle, Sqlite, StoreBackend as _};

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

    // Unused legacy routes remain 404.
    for path in ["/transcript?id=log-only", "/download?id=log-only"] {
        assert_eq!(
            router.handle(get(path)).await.status(),
            StatusCode::NOT_FOUND,
            "{path}"
        );
    }
}

#[tokio::test]
async fn failed_call_remains_inspectable_without_creating_a_branch() {
    use mpx_graph::ThreadMetadata;
    use mpx_protocol::{ApiError, ApiErrorKind};
    use mpx_store::Outcome;

    let prompt = vec![Message::text(Role::User, "hello")];
    let mut failed = call_bundle("failure", 1, prompt.clone());
    let mut retry = call_bundle("success", 2, prompt);
    for bundle in [&mut failed, &mut retry] {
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
    store.ingest(vec![failed, retry]).await.unwrap();
    let router = viewer_router(&store).await;

    let session = page(&router, "/session?id=session").await;
    assert!(!session.contains("data-tree-toggle"));
    assert!(session.contains("1 error"));
    let calls = page(&router, "/session?id=session&tab=calls").await;
    let mut rows = calls
        .split("</a>")
        .filter(|row| row.contains("data-call-id="));
    let failure_row = rows.next().unwrap();
    assert!(failure_row.contains(r#"data-call-id="failure""#));
    assert!(failure_row.contains(r#"data-error="true""#));
    assert!(failure_row.contains("503"));
    assert!(rows.next().unwrap().contains(r#"data-call-id="success""#));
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
    use mpx_protocol::{Diagnostic, DiagnosticKind, DiagnosticStage, Protocol};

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
    assert!(calls.contains(r#"data-input="10""#));
    assert!(calls.contains(r#"data-warning="true""#));
    assert!(calls.contains("1 warn"));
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
            ContentBlock::text("I'll run the focused suite first."),
            ContentBlock::tool_call("test-tool", "shell", r#"{"command":"cargo test"}"#),
        ])
        .build();
    let result = Message::builder()
        .role(Role::Tool)
        .content(vec![ContentBlock::ToolResult {
            call_id: "test-tool".into(),
            name: Some("shell".into()),
            content: vec![ContentBlock::text("21 tests passed")],
            discovered_tools: None,
            is_error: Some(false),
            extensions: Extensions::new(),
        }])
        .build();
    let mut second = call_bundle("observation", 2, vec![prompt, reply.to_message(), result]);
    first.call.as_mut().unwrap().outcome = CallOutcome::complete(reply);
    second.call.as_mut().unwrap().outcome = CallOutcome::complete(
        ModelResponse::builder()
            .id("done")
            .model("test")
            .content(vec![ContentBlock::text("All 21 tests passed.")])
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
                .map(|(id, tool, _, _)| ContentBlock::tool_call(*id, *tool, "{}"))
                .collect(),
        )
        .build();
    let result = Message::builder()
        .role(Role::Tool)
        .protocol(protocol)
        .content(
            results
                .iter()
                .map(|(id, _, text, _)| {
                    ContentBlock::tool_result(*id, vec![ContentBlock::text(*text)])
                })
                .collect(),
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
    let model = load(&Viewer::new(store).await, "session")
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
            .content(vec![ContentBlock::text("Passed.")])
            .build(),
    );
    bundles.push(retry);
    store.ingest(bundles).await.unwrap();
    let viewer = Viewer::new(store).await;
    let model = load(&viewer, "session").await.unwrap().unwrap();
    let branch = &model.doc.trajectories[1];
    assert_eq!(branch.trajectory.parent_reason.as_deref(), Some("retry"));
    assert_eq!(branch.trajectory.parent_step_id, Some(2));
    assert_eq!(branch.steps.len(), 1);
    let action = &model.doc.trajectories[0].steps[1].actions[0];
    assert!(super::locator(&action.extensions, "result_locator").is_some());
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
    assert!(
        html.split('>')
            .any(|tag| tag.contains(r#"data-index="2""#) && tag.contains(r#"data-actions="1""#))
    );
    assert!(!html.contains("data-input="));
    assert!(html.contains("Tool request · Call #1"));
    assert!(html.contains("Tool result · Call #2"));
    assert!(html.contains(">Model call</a>"));
    assert!(!html.contains("CallRecord") && !html.contains("ATIF"));
    for (id, label, content) in [
        ("invocation", "Tool request", "cargo test"),
        ("observation", "Tool result", "21 tests passed"),
    ] {
        let path = format!("/session?id=session&step=2&action=test-tool&call={id}");
        let html = page(&router, &path).await;
        let highlight = html
            .split_once("x-highlight")
            .unwrap()
            .1
            .split_once("</pre>")
            .unwrap()
            .0;
        assert!(highlight.contains(label) && highlight.contains(content));
        assert!(html.contains("Model input"));
        assert!(!html.contains("/request?"));
        assert!(!html.contains("/transcript?"));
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
    let legacy = page(&router, "/session?id=session&tab=requests&trajectory=other").await;
    assert!(legacy.contains("data-mode=\"steps\""));
    assert!(
        !legacy
            .split_once("Session views")
            .unwrap()
            .1
            .split_once("</nav>")
            .unwrap()
            .0
            .contains(">Requests</a>")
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
async fn inspector_fragment_and_markdown_export_work() {
    use super::super::test_support::get;
    use http::StatusCode;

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
    assert!(!stale.contains("data-live"));
    assert_eq!(
        router
            .handle(get("/session/version?id=session"))
            .await
            .status(),
        StatusCode::NOT_FOUND,
    );

    // Markdown export returns readable transcript.
    let md_resp = router
        .handle(get("/conversation/markdown?id=session"))
        .await;
    assert_eq!(md_resp.status(), StatusCode::OK);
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
    let viewer = Viewer::new(Sqlite::open_read_only(&path).await.unwrap()).await;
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
