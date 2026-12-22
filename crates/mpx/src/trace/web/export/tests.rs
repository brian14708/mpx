use std::{collections::BTreeMap, io::Read as _};

use http::{StatusCode, header};
use mpx_graph::{CallKind, CallOutcome, MessageGraph, ThreadMetadata, ThreadRole};
use mpx_model::{Block, Message, ModelResponse, Role};
use mpx_store::{
    Bundle, Conversation, ConversationKey, HttpHeader, HttpMetadata, RawBody, RawExchange, Sqlite,
    StoreBackend as _,
};
use serde_json::{Value, json};
use topcoat::router::{Router, to_bytes};

use crate::trace::{
    export_atif,
    web::test_support::{call_bundle as bundle, captured_prompt, get, page, viewer_router},
};

const ATIF_PATH: &str = "/conversation/atif?id=session";
const CODEX_SUMMARY_PREFIX: &str = concat!(
    "Another language model started to solve this problem and produced a summary of its thinking process. ",
    "You also have access to the state of the tools that were used by that language model. ",
    "Use this to build on the work that has already been done and avoid duplicating work. ",
    "Here is the summary produced by the other language model, use the information in this summary to assist with your own analysis:\n",
);

#[tokio::test]
async fn downloads_match_direct_exports_and_refresh_after_a_commit() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("traces.sqlite3");
    let writer = Sqlite::open(&path).await.unwrap();
    let reader = Sqlite::open_read_only(&path).await.unwrap();
    let prompt = format!(
        "{}full ending",
        "x".repeat(mpx_atif::v2::DEFAULT_INLINE_LIMIT_BYTES)
    );
    writer
        .ingest(vec![bundle(
            "first",
            1,
            vec![Message::user(prompt.clone())],
        )])
        .await
        .unwrap();
    let router = viewer_router(&reader).await;
    let atif = format!("{ATIF_PATH}&format=v2");
    let events = format!("{ATIF_PATH}&format=v2-events");
    let markdown = "/conversation/markdown?id=session";
    let preview = page(&router, &atif).await;
    let full = page(&router, &events).await;
    assert!(!preview.contains("full ending"));
    assert!(full.contains("full ending"));

    assert!(
        page(&router, "/session?id=session")
            .await
            .contains("full ending")
    );
    assert_eq!(page(&router, &atif).await, preview);
    assert_eq!(page(&router, &events).await, full);
    assert!(page(&router, markdown).await.contains(&prompt));
    let archive = router
        .handle(get(&format!("{ATIF_PATH}&format=v2-archive")))
        .await;
    let bytes = to_bytes(archive.into_body(), usize::MAX).await.unwrap();
    let archive = mpx_atif::v2::read_archive_tar_zst(bytes.as_ref()).unwrap();
    assert!(archive.blobs.values().any(|blob| blob == prompt.as_bytes()));
    assert_eq!(
        archive.events.unwrap(),
        mpx_atif::v2::read_events_jsonl(full.as_bytes()).unwrap()
    );

    writer
        .ingest(vec![bundle("second", 2, vec![Message::user("new input")])])
        .await
        .unwrap();
    for url in [atif.as_str(), events.as_str(), markdown] {
        assert!(page(&router, url).await.contains("new input"));
    }
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "one fixture verifies raw and gzip WARC downloads and errors"
)]
async fn warc_download_streams_gateway_and_attempt_http_records() {
    let store = Sqlite::memory().await.unwrap();
    let mut bundle = bundle("request", 1, vec![Message::user("hello")]);
    bundle.request.event.http = HttpMetadata {
        method: Some("POST".into()),
        url: Some("https://api.example/v1/chat".into()),
        version: Some("1.1".into()),
        status: Some(200),
        request_headers: Some(vec![
            HttpHeader {
                name: "host".into(),
                value: "api.example".into(),
            },
            HttpHeader {
                name: "authorization".into(),
                value: "[redacted]".into(),
            },
        ]),
        response_headers: Some(vec![HttpHeader {
            name: "content-type".into(),
            value: "application/json".into(),
        }]),
        ..HttpMetadata::default()
    };
    bundle.request.raw = Some(RawExchange {
        request: Some(RawBody {
            bytes: b"gateway-request".to_vec(),
            complete: true,
        }),
        response: Some(RawBody {
            bytes: b"gateway-response".to_vec(),
            complete: false,
        }),
    });
    bundle.attempts[0].event = bundle.request.event.clone();
    bundle.attempts[0].raw = Some(RawExchange {
        request: Some(RawBody {
            bytes: b"upstream-request".to_vec(),
            complete: true,
        }),
        response: Some(RawBody {
            bytes: b"upstream-response".to_vec(),
            complete: true,
        }),
    });
    store.ingest(vec![bundle]).await.unwrap();
    let router = viewer_router(&store).await;
    let session = page(&router, "/session?id=session").await;
    assert!(session.contains("/conversation/warc?id=session"));
    assert!(session.contains("HTTP archive (.warc)"));
    assert!(session.contains("HTTP archive (.warc.gz)"));
    assert!(session.contains("gzip=true"));

    let response = router.handle(get("/conversation/warc?id=session")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let headers = response.headers();
    assert_eq!(headers[header::CONTENT_TYPE], "application/warc");
    assert_eq!(
        headers[header::CONTENT_DISPOSITION],
        r#"attachment; filename="session.warc""#
    );
    let size = headers[header::CONTENT_LENGTH]
        .to_str()
        .unwrap()
        .parse::<usize>()
        .unwrap();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(body.len(), size);
    assert!(body.starts_with(b"WARC/1.1\r\n"));
    assert_eq!(count(&body, b"WARC-Type: warcinfo\r\n"), 1);
    assert_eq!(count(&body, b"WARC-Type: request\r\n"), 2);
    assert_eq!(count(&body, b"WARC-Type: response\r\n"), 2);
    assert_eq!(count(&body, b"WARC-Truncated: unspecified\r\n"), 1);
    for needle in [
        b"gateway-request".as_slice(),
        b"gateway-response",
        b"upstream-request",
        b"upstream-response",
        b"POST /v1/chat HTTP/1.1\r\n",
        b"WARC-Target-URI: https://api.example/v1/chat\r\n",
        b"authorization: [redacted]\r\n",
    ] {
        assert!(
            body.windows(needle.len()).any(|window| window == needle),
            "missing {}",
            String::from_utf8_lossy(needle)
        );
    }

    let response = router
        .handle(get("/conversation/warc?id=session&gzip=true"))
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    let headers = response.headers();
    assert_eq!(headers[header::CONTENT_TYPE], "application/warc");
    assert_eq!(
        headers[header::CONTENT_DISPOSITION],
        r#"attachment; filename="session.warc.gz""#
    );
    let size = headers[header::CONTENT_LENGTH]
        .to_str()
        .unwrap()
        .parse::<usize>()
        .unwrap();
    let compressed = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(compressed.len(), size);
    assert!(compressed.starts_with(&[0x1f, 0x8b]));
    assert_eq!(gunzip(&compressed).as_slice(), body.as_ref());

    assert_eq!(
        router
            .handle(get("/conversation/warc?id=missing"))
            .await
            .status(),
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        router.handle(get("/conversation/warc?id=")).await.status(),
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        router
            .handle(get("/conversation/warc?id=session&gzip=maybe"))
            .await
            .status(),
        StatusCode::BAD_REQUEST
    );
}

#[tokio::test]
async fn warc_download_allows_a_restored_session_without_requests() {
    let store = Sqlite::memory().await.unwrap();
    let key = ConversationKey::new("local", "session").unwrap();
    let call = bundle("restored", 1, vec![]).call.unwrap();
    let transcript = MessageGraph::from_calls(&key.conversation, [call]).unwrap();
    store
        .restore(Conversation { key, transcript })
        .await
        .unwrap();
    let router = viewer_router(&store).await;

    let response = router.handle(get("/conversation/warc?id=session")).await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert!(body.starts_with(b"WARC/1.1\r\n"));
    assert_eq!(count(&body, b"WARC-Type: warcinfo\r\n"), 1);
    assert_eq!(count(&body, b"WARC-Type: request\r\n"), 0);
    assert_eq!(count(&body, b"WARC-Type: response\r\n"), 0);

    let response = router
        .handle(get("/conversation/warc?id=session&gzip=true"))
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let decoded = gunzip(&body);
    assert!(decoded.starts_with(b"WARC/1.1\r\n"));
    assert_eq!(count(&decoded, b"WARC-Type: warcinfo\r\n"), 1);
}

fn count(bytes: &[u8], needle: &[u8]) -> usize {
    bytes
        .windows(needle.len())
        .filter(|window| *window == needle)
        .count()
}

fn gunzip(bytes: &[u8]) -> Vec<u8> {
    let mut output = Vec::new();
    flate2::read::MultiGzDecoder::new(bytes)
        .read_to_end(&mut output)
        .unwrap();
    output
}

#[tokio::test]
async fn archives_resolve_uploaded_media_in_the_session_owner_scope() {
    use mpx_model::{ImageBlock, MediaSource};

    let dir = tempfile::tempdir().unwrap();
    let store = Sqlite::memory().await.unwrap();
    let bytes = b"image payload";
    let blob = store
        .put_blob("another-owner", bytes, "image/png", None)
        .await
        .unwrap();
    let digest = blob.digest.clone().unwrap();
    let image = Block::Image(ImageBlock::new(MediaSource::blob(blob)));
    store
        .ingest(vec![bundle(
            "first",
            1,
            vec![Message::new(Role::User, [image.clone(), image])],
        )])
        .await
        .unwrap();
    let dest = dir.path().join("session.atif.tar.zst");
    let error = export_atif(&store, "session", Some(&dest), &mut Vec::new())
        .await
        .unwrap_err();
    assert!(error.to_string().contains(&digest));
    assert!(!dest.exists());

    store
        .put_blob(crate::OWNER, bytes, "image/png", None)
        .await
        .unwrap();
    assert!(store.release_blob(crate::OWNER, &digest).await.unwrap());
    store.compact().await.unwrap();
    export_atif(&store, "session", Some(&dest), &mut Vec::new())
        .await
        .unwrap();
    let cli = mpx_atif::v2::read_archive_tar_zst(std::fs::File::open(dest).unwrap()).unwrap();
    assert_eq!(cli.blobs.len(), 1);
    assert_eq!(cli.blobs.values().next().unwrap(), bytes);
    assert!(cli.events.is_some());

    let router = viewer_router(&store).await;
    for cached in [false, true] {
        if cached {
            page(&router, "/session?id=session").await;
        }
        let download = router
            .handle(get(&format!("{ATIF_PATH}&format=v2-archive")))
            .await;
        assert_eq!(download.status(), StatusCode::OK);
        let body = to_bytes(download.into_body(), usize::MAX).await.unwrap();
        let web = mpx_atif::v2::read_archive_tar_zst(body.as_ref()).unwrap();
        assert_eq!(web, cli);
    }
}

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

    let session = page(&router, "/session?id=session").await;
    assert!(session.contains(&format!("{ATIF_PATH}&amp;format=v2")));
    let body = atif_download(&router, "json").await;
    let document: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(document["trajectory_id"], "main");
    assert_session_timestamps(&document);
    assert_exports(&store).await;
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
    for format in ["", "unknown", "atif-v2"] {
        let path = format!("{ATIF_PATH}&format={format}");
        assert_eq!(
            router.handle(get(&path)).await.status(),
            StatusCode::BAD_REQUEST
        );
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

async fn assert_exports(store: &Sqlite) {
    let mut stdout = Vec::new();
    export_atif(store, "session", None, &mut stdout)
        .await
        .unwrap();
    let doc = mpx_atif::v2::read_trajectories_jsonl(stdout.as_slice()).unwrap();
    assert_eq!(doc.sessions[0].session_id, "session");
    stdout.clear();
    let directory = tempfile::tempdir().unwrap();
    let output = directory.path().join("session.atif.tar.zst");
    assert!(
        export_atif(store, "missing", Some(&output), &mut stdout)
            .await
            .is_err()
    );
    assert!(!output.exists());
    export_atif(store, "session", Some(&output), &mut stdout)
        .await
        .unwrap();
    assert_eq!(stdout.len(), 0);
    let archive =
        mpx_atif::v2::read_archive_tar_zst(std::fs::File::open(&output).unwrap()).unwrap();
    assert_eq!(archive.trajectories.trajectories, doc.trajectories);
    assert!(
        export_atif(store, "session", Some(&output), &mut stdout)
            .await
            .is_err()
    );
}

fn assert_session_timestamps(main: &Value) {
    let child = &main["subagent_trajectories"][0];
    for (trajectory, id, timestamp) in [
        (main, "main", "1970-01-01T00:00:00.000000002Z"),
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
            .content(vec![Block::text(text)])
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
        Message::text(Role::User, "Shared history"),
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

    let continuation_url = "/session?id=session&call=resume";
    assert!(
        page(&router, continuation_url)
            .await
            .contains("First resumed reply")
    );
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
    assert!(
        !pinned
            .split_once("id=\"inspect\"")
            .unwrap()
            .1
            .contains("Latest resumed request")
    );
    assert!(
        page(&router, "/session?id=session&call=later")
            .await
            .contains("Latest resumed request")
    );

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
    assert!(linked.contains("1 message carried forward"));
    assert!(linked.contains("Open original step 1"));

    // The v1 audit export includes the submitted context in the boundary observation.
    let body = atif_download(&router, "json").await;
    let latest: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(latest["trajectory_id"], "later");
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
            {"content": "Shared history"},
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

    let session = page(&viewer_router(&store).await, "/session?id=session").await;
    let html = session.split_once("id=\"feed\"").unwrap().1;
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

    let calls = page(&router, "/session?id=session&tab=calls").await;
    for id in ["worker-tip", "worker-other-tip", "one-off"] {
        assert!(calls.contains(&format!("call={id}")));
    }
    let pinned = page(&router, "/session?id=session&call=worker-start").await;
    assert!(pinned.contains("Check the configuration"));
    assert!(
        !pinned
            .split_once("id=\"inspect\"")
            .unwrap()
            .1
            .contains("Check the overrides")
    );
}

#[tokio::test]
async fn subagent_link_uses_the_name_on_the_launch_step() {
    let store = Sqlite::memory().await.unwrap();
    let ([parent, _, _, child], _) = antigravity_calls(&Message::text(
        Role::System,
        "Antigravity system instructions",
    ));
    store.ingest(vec![parent, child]).await.unwrap();
    let router = viewer_router(&store).await;
    let html = page(&router, "/session?id=session").await;
    assert!(html.contains("↳ Reviewer · 3 steps"));
}

#[tokio::test]
async fn antigravity_main_stays_selected_as_subagents_advance() {
    let store = Sqlite::memory().await.unwrap();
    let instructions = Message::text(Role::System, "Antigravity system instructions");
    let (calls, child) = antigravity_calls(&instructions);
    store.ingest(calls.into()).await.unwrap();
    let router = viewer_router(&store).await;

    let parent = page(&router, "/session?id=session").await;
    assert!(parent.contains("Main conversation"));
    assert!(parent.contains(">Reviewer</span>"));
    // The earlier launch history has its own user turn, so it stays navigable
    // as an off-trunk branch. The current main conversation still never owns
    // the Reviewer launch link.
    assert!(parent.contains(">Rewind 1</span>"));
    assert!(!parent.contains(">Interrupted 1</span>"));
    assert!(!parent.contains("↳ Reviewer"));
    assert!(!parent.contains(r#"class="x-snippet">Reviewer</span>"#));
    let worker = page(&router, "/session?id=session&trajectory=child").await;
    assert!(worker.contains("class=\"x-parent\""));
    // The current main branch never launched the worker. Follow the back-link
    // to the submitted invocation on the earlier history.
    let back_link = worker
        .split_once("class=\"x-parent\"")
        .unwrap()
        .1
        .split_once("href=\"")
        .unwrap()
        .1
        .split_once('"')
        .unwrap()
        .0;
    assert!(back_link.contains("step=3&amp;action=launch"));
    let launch = page(&router, &back_link.replace("&amp;", "&")).await;
    assert!(launch.contains("↳ Reviewer · 3 steps"));
    assert!(launch.contains("invoke_subagent"));
    assert!(parent.contains("Summarize the findings"));

    let body = atif_download(&router, "jsonl").await;
    let documents = atif_documents(&body);
    assert_eq!(documents.len(), 2);
    assert_eq!(documents[0]["trajectory_id"], "latest-main");
    assert!(documents[0].get("subagent_trajectories").is_none());
    assert_eq!(documents[1]["trajectory_id"], "launch-parent");
    assert_eq!(
        documents[1]["subagent_trajectories"][0]["trajectory_id"],
        "child"
    );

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
    let pinned = page(&router, "/session?id=session&call=child").await;
    assert!(
        !pinned
            .split_once("id=\"inspect\"")
            .unwrap()
            .1
            .contains("Later worker request")
    );
    assert!(
        page(&router, "/session?id=session&call=child-later")
            .await
            .contains("Later worker request")
    );
    let session = page(&router, "/session?id=session").await;
    assert!(session.contains("Summarize the findings"));
    let (_, heading) = session.split_once(r#"<header class="wb-header">"#).unwrap();
    let (heading, _) = heading.split_once("</header>").unwrap();
    assert!(heading.contains(">Trajectory</a>"));
    assert!(!heading.contains(">Transcript</a>"));
    assert!(!session.contains("conversations-title"));
    assert!(!session.contains("amp;branch="));
}

fn antigravity_calls(instructions: &Message) -> ([Bundle; 4], Message) {
    let launch = Block::tool_call(
        "launch",
        "invoke_subagent",
        r#"{"Prompt":"Review the code.\nCheck edge cases.","Role":"Reviewer","TypeName":"research"}"#,
    );
    let result = Block::ToolResult(mpx_model::ToolResultBlock {
        call_id: "launch".into(),
        name: Some("invoke_subagent".into()),
        output: mpx_model::ToolOutput::text("Subagent started"),
        status: mpx_model::ToolResultStatus::Success,
        extensions: mpx_model::Extensions::new(),
    });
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
    assert!(
        page(&router, "/session?id=session")
            .await
            .contains("Longer Claude worker history")
    );

    let main = bundle(
        "main",
        1,
        vec![Message::text(Role::User, "Run the review skill")],
    );
    store.ingest(vec![main]).await.unwrap();
    let session = page(&router, "/session?id=session").await;
    assert!(session.contains("Run the review skill"));
    assert!(session.contains("trajectory=claude%3Aa1234567890abcdef"));
    let worker = page(
        &router,
        "/session?id=session&trajectory=claude%3Aa1234567890abcdef",
    )
    .await;
    assert!(
        worker
            .split_once("id=\"feed\"")
            .unwrap()
            .1
            .contains("Longer Claude worker history")
    );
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
            codex_call("unnamed", 7, "blank", "subagent", " ", Some("session")),
        ])
        .await
        .unwrap();
    let router = viewer_router(&store).await;

    let html = page(&router, "/session?id=session").await;
    assert!(html.contains("Main conversation"));
    assert!(html.contains(r#"class="truncate">Subagent "#));
    assert!(html.contains(r#"class="truncate">/root/check/nested</span>"#));
    assert!(html.contains("trajectory=codex%3Anested-thread"));
    assert!(html.contains("trajectory=codex%3Athread"));
    assert!(!html.contains("trajectory=title"));
    let nested = page(
        &router,
        "/session?id=session&trajectory=codex%3Anested-thread",
    )
    .await;
    assert!(nested.contains("← /root/check"));
    assert_eq!(html.matches("First main reply</div>").count(), 1);
    assert!(html.contains("Final main question"));
    assert!(!html.contains("trajectory-metrics-title"));
    assert!(!html.contains("est. tokens"));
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
            role: parent.map_or_else(
                || {
                    if source == "user" {
                        ThreadRole::User {
                            matches_session: thread == "session",
                        }
                    } else {
                        ThreadRole::Unspecified
                    }
                },
                |parent| ThreadRole::Delegated {
                    parent: format!("codex:{parent}"),
                },
            ),
            labels: BTreeMap::from([("name".into(), name.into())]),
            ..ThreadMetadata::new(format!("codex:{thread}"))
        });
    }
    bundle
}

#[tokio::test]
async fn targeted_annotations_survive_both_v2_exports() {
    use mpx_store::{AnnotationRecord, AnnotationTarget, ConversationKey};
    let db = Sqlite::memory().await.unwrap();
    db.ingest(vec![codex_call(
        "main", 1, "session", "user", "/root", None,
    )])
    .await
    .unwrap();
    let key = ConversationKey::from_session(crate::OWNER, "session").unwrap();
    let annotations = [
        (AnnotationTarget::Action, "action-a"),
        (AnnotationTarget::Action, "action-b"),
        (AnnotationTarget::Call, "main"),
        (AnnotationTarget::Request, "main"),
        (AnnotationTarget::Session, "session"),
    ]
    .map(|(target, id)| AnnotationRecord {
        target,
        target_id: id.into(),
        namespace: "mpx.eval".into(),
        updated_at: 100,
        data: serde_json::Map::from_iter([("reward".into(), json!(1))]),
    });
    for annotation in &annotations {
        db.put_annotation(&key, annotation).await.unwrap();
    }
    let session = crate::trace::AtifV2Session::load(&db, "session")
        .await
        .unwrap()
        .unwrap();
    let input = [session.as_input()];
    let (doc, _) =
        mpx_atif::v2::project_sessions(&input, &mpx_atif::v2::ProjectOptions::default()).unwrap();
    let events =
        mpx_atif::v2::project_session_events(&input, &mpx_atif::v2::EventsOptions::default())
            .unwrap();
    assert_eq!(events.extensions, doc.extensions);
    assert_eq!(doc.extensions.len(), annotations.len());
    for (row, annotation) in doc.extensions.iter().zip(annotations) {
        assert_eq!(row.session_id.as_deref(), Some("session"));
        let payload = &row.extension;
        if annotation.target == AnnotationTarget::Session {
            assert_eq!(payload.namespace, annotation.namespace);
            assert_eq!(payload.data, annotation.data);
        } else {
            assert_eq!(payload.namespace, "mpx.annotation");
            assert_eq!(json!(payload.data), json!(annotation));
        }
    }
}
