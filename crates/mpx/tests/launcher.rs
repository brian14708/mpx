//! Process-level regression tests for the MPX launcher.

#![cfg(unix)]

use std::{
    convert::Infallible,
    fs, io,
    net::SocketAddr,
    os::unix::fs::PermissionsExt as _,
    path::Path,
    process::Stdio,
    time::{Duration, Instant},
};

use bytes::Bytes;
use http::{Request, Response, StatusCode, header};
use http_body_util::{BodyExt as _, Full};
use hyper::{body::Incoming, server::conn::http1, service::service_fn};
use hyper_util::{
    client::legacy::Client,
    rt::{TokioExecutor, TokioIo},
};
use mpx_atif::v2;
use mpx_store::Sqlite;
use nix::{
    sys::signal::{Signal, kill},
    unistd::Pid,
};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncBufReadExt as _, AsyncReadExt as _, AsyncWriteExt as _, BufReader},
    net::TcpListener,
    sync::{mpsc, oneshot},
};

const BUFFERED_RESPONSE: &str = r#"{"id":"msg_buf","type":"message","role":"assistant","model":"test","content":[{"type":"text","text":"buffered answer"}],"stop_reason":"end_turn","usage":{"input_tokens":12,"output_tokens":4}}"#;

const UPSTREAM_KEY: &str = "gateway-upstream-key";

const STREAMED_RESPONSE: &str = r#"event: message_start
data: {"type":"message_start","message":{"id":"msg_stream","type":"message","role":"assistant","model":"test","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":12,"output_tokens":1}}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"streamed answer"}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":5}}

event: message_stop
data: {"type":"message_stop"}

"#;

#[derive(Debug)]
struct CapturedRequest {
    path: String,
    api_key: Option<String>,
    model: Option<String>,
    stream: bool,
    prompt: Option<String>,
}

#[test]
fn pid_directed_interrupt_reaches_the_agent() -> Result<(), Box<dyn std::error::Error>> {
    let directory = tempfile::tempdir()?;
    let state = directory.path().join("mpx");
    fs::create_dir(&state)?;
    fs::write(
        state.join("models.json"),
        r#"{
            "anthropic": {"models": {"test": {"cost": {"input": 1, "output": 1}}}},
            "openai": {"models": {"test": {"cost": {"input": 1, "output": 1}}}},
            "google": {"models": {"test": {"cost": {"input": 1, "output": 1}}}}
        }"#,
    )?;
    let agent = directory.path().join("codex");
    let ready = directory.path().join("ready");
    fs::write(
        &agent,
        "#!/bin/sh\ntrap 'exit 42' INT\n: > \"$MPX_TEST_READY\"\nread -r line\n",
    )?;
    fs::set_permissions(agent, fs::Permissions::from_mode(0o700))?;
    let inherited_path = std::env::var_os("PATH").unwrap_or_default();
    let path = std::env::join_paths(
        std::iter::once(directory.path().to_owned()).chain(std::env::split_paths(&inherited_path)),
    )?;
    let mut launcher = std::process::Command::new(env!("CARGO_BIN_EXE_mpx"))
        .args(["run", "codex", "--key-env", "MPX_TEST_KEY"])
        .env("XDG_STATE_HOME", directory.path())
        .env("MPX_TEST_READY", &ready)
        .env("MPX_TEST_KEY", "test-key")
        .env("PATH", path)
        .stdin(Stdio::piped())
        .spawn()?;
    let result = (|| {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !ready.exists() {
            if launcher.try_wait()?.is_some() || Instant::now() >= deadline {
                return Err(io::Error::other("test agent did not start").into());
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        kill(Pid::from_raw(i32::try_from(launcher.id())?), Signal::SIGINT)?;
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(status) = launcher.try_wait()? {
                return Ok(status);
            }
            if Instant::now() >= deadline {
                return Err(io::Error::other("launcher did not shut down after SIGINT").into());
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    })();
    let status = match result {
        Ok(status) => status,
        Err(error) => {
            let _ = launcher.kill();
            let _ = launcher.wait();
            return Err(error);
        }
    };
    assert_eq!(status.code(), Some(42));
    Ok(())
}

#[tokio::test]
async fn launcher_captures_and_exports_buffered_and_streamed_model_calls()
-> Result<(), Box<dyn std::error::Error>> {
    let directory = tempfile::tempdir()?;
    let helper = std::env::current_exe()?;
    let path = setup_fake_agent(
        directory.path(),
        "claude",
        "#!/bin/sh\nexec \"$MPX_TEST_HELPER\" --ignored --exact gateway_capture_child --nocapture\n",
    )?;
    let trace_db = directory.path().join("capture.sqlite3");
    let listener = TcpListener::bind(("127.0.0.1", 0)).await?;
    let upstream = listener.local_addr()?;
    let (captured, mut captured_rx) = mpsc::unbounded_channel();
    let (stop, stop_rx) = oneshot::channel();
    let server = tokio::spawn(serve_upstream(listener, captured, stop_rx));

    let mut run = tokio::process::Command::new(env!("CARGO_BIN_EXE_mpx"));
    run.args([
        "run",
        "claude",
        "--model",
        "anthropic/test",
        "--upstream",
        &format!("http://{upstream}"),
        "--key-env",
        "MPX_TEST_UPSTREAM_KEY",
        "--trace-db",
    ])
    .arg(&trace_db)
    .arg("--no-otel")
    .env("XDG_STATE_HOME", directory.path())
    .env("MPX_TEST_UPSTREAM_KEY", UPSTREAM_KEY)
    .env("MPX_TEST_HELPER", &helper)
    .env("PATH", &path);
    run_checked(&mut run).await?;

    let mut observed = collect_upstream_requests(&mut captured_rx).await?;
    assert_captured(&mut observed);

    let session = trace_list_session(&trace_db).await?;
    assert_atif_exports(
        &trace_db,
        &session,
        &directory.path().join("capture.atif.tar.zst"),
    )
    .await?;

    let _ = stop.send(());
    let joined = tokio::time::timeout(Duration::from_secs(5), server).await??;
    joined?;
    Ok(())
}

async fn collect_upstream_requests(
    captured_rx: &mut mpsc::UnboundedReceiver<CapturedRequest>,
) -> Result<Vec<CapturedRequest>, Box<dyn std::error::Error>> {
    let mut observed = Vec::new();
    for _ in 0..2 {
        observed.push(
            tokio::time::timeout(Duration::from_secs(5), captured_rx.recv())
                .await?
                .ok_or_else(|| io::Error::other("upstream request was not captured"))?,
        );
    }
    assert!(captured_rx.try_recv().is_err());
    Ok(observed)
}

fn assert_captured(observed: &mut [CapturedRequest]) {
    observed.sort_by_key(|request| request.stream);
    for request in observed.iter() {
        assert_eq!(request.path, "/v1/messages");
        assert_eq!(request.api_key.as_deref(), Some(UPSTREAM_KEY));
        assert_eq!(request.model.as_deref(), Some("test"));
    }
    assert_eq!(
        observed
            .iter()
            .map(|request| (request.stream, request.prompt.as_deref()))
            .collect::<Vec<_>>(),
        [
            (false, Some("buffered question")),
            (true, Some("streamed question")),
        ]
    );
}

async fn trace_list_session(trace_db: &Path) -> Result<String, Box<dyn std::error::Error>> {
    let mut list = tokio::process::Command::new(env!("CARGO_BIN_EXE_mpx"));
    list.args(["trace", "list"]).arg(trace_db);
    let list = run_checked(&mut list).await?;
    let sessions = String::from_utf8(list.stdout)?;
    Ok(sessions
        .lines()
        .nth(1)
        .and_then(|line| line.split('\t').next())
        .ok_or_else(|| io::Error::other(format!("no trace session in {sessions:?}")))?
        .to_owned())
}

async fn assert_atif_exports(
    trace_db: &Path,
    session: &str,
    archive_path: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut export = tokio::process::Command::new(env!("CARGO_BIN_EXE_mpx"));
    export
        .args(["trace", "export"])
        .arg(session)
        .arg(trace_db)
        .args(["--format", "v1"]);
    let v1 = run_checked(&mut export).await?;
    let v1: Vec<Value> = String::from_utf8(v1.stdout)?
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    let first = v1
        .first()
        .ok_or_else(|| io::Error::other("v1 export produced no trajectories"))?;
    assert_eq!(first["schema_version"], "ATIF-v1.8");
    assert!(
        v1.iter()
            .all(|document| document["schema_version"] == "ATIF-v1.8")
    );
    let v1 = serde_json::to_string(&v1)?;
    assert_contains_answers(&v1, "v1 export");

    let mut export = tokio::process::Command::new(env!("CARGO_BIN_EXE_mpx"));
    export
        .args(["trace", "export"])
        .arg(session)
        .arg(trace_db)
        .args(["--format", "v2-events"]);
    let events = run_checked(&mut export).await?.stdout;
    let events = v2::read_events_jsonl(events.as_slice())?;
    assert_eq!(events.meta.schema_version, v2::SCHEMA_VERSION);
    let mut events_json = Vec::new();
    v2::write_events_jsonl(&events, &mut events_json)?;
    let events_json = String::from_utf8(events_json)?;
    assert_contains_answers(&events_json, "v2 events");

    let mut export = tokio::process::Command::new(env!("CARGO_BIN_EXE_mpx"));
    export
        .args(["trace", "export"])
        .arg(session)
        .arg(trace_db)
        .arg("--output")
        .arg(archive_path);
    run_checked(&mut export).await?;
    let archive = v2::read_archive_tar_zst(fs::File::open(archive_path)?)?;
    assert_eq!(archive.trajectories.meta.schema_version, v2::SCHEMA_VERSION);
    let events = archive
        .events
        .as_ref()
        .ok_or_else(|| io::Error::other("archive does not contain ATIF event records"))?;
    let mut trajectories_json = Vec::new();
    v2::write_trajectories_jsonl(&archive.trajectories, &mut trajectories_json)?;
    let mut events_json = Vec::new();
    v2::write_events_jsonl(events, &mut events_json)?;
    for json in [
        String::from_utf8(trajectories_json)?,
        String::from_utf8(events_json)?,
    ] {
        assert_contains_answers(&json, "archive");
    }
    let (consolidated, _) = v2::consolidate_events(events, &v2::ConsolidateOptions::default())?;
    let mut consolidated_json = Vec::new();
    v2::write_trajectories_jsonl(&consolidated, &mut consolidated_json)?;
    let consolidated = String::from_utf8(consolidated_json)?;
    assert_contains_answers(&consolidated, "consolidated archive");
    Ok(())
}

fn assert_contains_answers(json: &str, label: &str) {
    assert!(
        json.contains("buffered answer"),
        "{label} omitted buffered answer: {json}"
    );
    assert!(
        json.contains("streamed answer"),
        "{label} omitted streamed answer: {json}"
    );
}

#[tokio::test]
#[ignore = "invoked by launcher_captures_and_exports_buffered_and_streamed_model_calls"]
async fn gateway_capture_child() -> Result<(), Box<dyn std::error::Error>> {
    let base = std::env::var("ANTHROPIC_BASE_URL")?;
    let token = std::env::var("ANTHROPIC_AUTH_TOKEN")?;
    let client = Client::builder(TokioExecutor::new()).build_http::<Full<Bytes>>();
    for (stream, prompt, answer) in [
        (false, "buffered question", "buffered answer"),
        (true, "streamed question", "streamed answer"),
    ] {
        let payload = json!({
            "model": "test",
            "max_tokens": 32,
            "stream": stream,
            "messages": [{"role": "user", "content": prompt}],
        });
        let request = Request::builder()
            .method("POST")
            .uri(format!("{base}/v1/messages"))
            .header(header::CONTENT_TYPE, "application/json")
            .header(header::AUTHORIZATION, format!("Bearer {token}"))
            .body(Full::new(Bytes::from(payload.to_string())))?;
        let response = client.request(request).await?;
        assert_eq!(response.status(), StatusCode::OK);
        let body = response.into_body().collect().await?.to_bytes();
        let body = String::from_utf8_lossy(&body);
        assert!(body.contains(answer), "missing {answer:?} in {body}");
    }
    Ok(())
}

#[tokio::test]
async fn trace_serve_responds_and_exits_cleanly_on_sigterm()
-> Result<(), Box<dyn std::error::Error>> {
    let directory = tempfile::tempdir()?;
    let trace_db = directory.path().join("serve.sqlite3");
    Sqlite::open(&trace_db).await?;
    let mut serve = tokio::process::Command::new(env!("CARGO_BIN_EXE_mpx"));
    serve
        .args(["trace", "serve", "--path"])
        .arg(&trace_db)
        .args(["--host", "127.0.0.1", "--port", "0"])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let mut child = serve.spawn()?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| io::Error::other("trace viewer stderr was not captured"))?;
    let mut lines = BufReader::new(stderr).lines();
    let url = loop {
        let line = tokio::time::timeout(Duration::from_secs(5), lines.next_line())
            .await??
            .ok_or_else(|| io::Error::other("trace viewer exited before logging its URL"))?;
        if let Some(start) = line.find("http://") {
            let url = &line[start..];
            let end = url
                .find(|character: char| character.is_whitespace() || character == '\x1b')
                .unwrap_or(url.len());
            break url[..end].to_owned();
        }
    };
    let address = url
        .strip_prefix("http://")
        .and_then(|url| url.strip_suffix('/'))
        .ok_or_else(|| io::Error::other(format!("unexpected trace viewer URL {url:?}")))?
        .parse::<SocketAddr>()?;
    let mut stream = tokio::net::TcpStream::connect(address).await?;
    stream
        .write_all(
            format!("GET / HTTP/1.1\r\nHost: {address}\r\nConnection: close\r\n\r\n").as_bytes(),
        )
        .await?;
    let mut response = [0; 1024];
    let read = tokio::time::timeout(Duration::from_secs(5), stream.read(&mut response)).await??;
    assert!(
        response[..read].starts_with(b"HTTP/1.1 200"),
        "{}",
        String::from_utf8_lossy(&response[..read])
    );
    kill(
        Pid::from_raw(i32::try_from(child.id().ok_or_else(|| {
            io::Error::other("trace viewer exited before SIGTERM")
        })?)?),
        Signal::SIGTERM,
    )?;
    let status = tokio::time::timeout(Duration::from_secs(5), child.wait()).await??;
    assert_eq!(status.code(), Some(0));
    Ok(())
}

async fn serve_upstream(
    listener: TcpListener,
    captured: mpsc::UnboundedSender<CapturedRequest>,
    mut stop: oneshot::Receiver<()>,
) -> io::Result<()> {
    let mut connections = tokio::task::JoinSet::new();
    loop {
        tokio::select! {
            _ = &mut stop => break,
            accepted = listener.accept() => {
                let (socket, _) = accepted?;
                let captured = captured.clone();
                connections.spawn(async move {
                    let service = service_fn(move |request| {
                        capture_upstream_request(request, captured.clone())
                    });
                    http1::Builder::new()
                        .serve_connection(TokioIo::new(socket), service)
                        .await
                });
            }
        }
    }
    connections.abort_all();
    while connections.join_next().await.is_some() {}
    Ok(())
}

async fn capture_upstream_request(
    request: Request<Incoming>,
    captured: mpsc::UnboundedSender<CapturedRequest>,
) -> Result<Response<Full<Bytes>>, Infallible> {
    let path = request.uri().path().to_owned();
    let api_key = request
        .headers()
        .get("x-api-key")
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    let body = request.into_body().collect().await.unwrap().to_bytes();
    let body: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    let stream = body["stream"].as_bool().unwrap_or(false);
    let content = &body["messages"][0]["content"];
    let prompt = content
        .as_str()
        .or_else(|| content[0]["text"].as_str())
        .map(str::to_owned);
    let _ = captured.send(CapturedRequest {
        path,
        api_key,
        model: body["model"].as_str().map(str::to_owned),
        stream,
        prompt,
    });
    let (content_type, body) = if stream {
        ("text/event-stream", STREAMED_RESPONSE)
    } else {
        ("application/json", BUFFERED_RESPONSE)
    };
    Ok(Response::builder()
        .header(header::CONTENT_TYPE, content_type)
        .body(Full::new(Bytes::from_static(body.as_bytes())))
        .unwrap())
}

async fn run_checked(
    command: &mut tokio::process::Command,
) -> Result<std::process::Output, Box<dyn std::error::Error>> {
    command.kill_on_drop(true);
    let output = tokio::time::timeout(Duration::from_secs(20), command.output()).await??;
    if !output.status.success() {
        return Err(io::Error::other(format!(
            "command failed with {}\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        ))
        .into());
    }
    Ok(output)
}

fn setup_fake_agent(
    directory: &Path,
    name: &str,
    script: &str,
) -> Result<std::ffi::OsString, Box<dyn std::error::Error>> {
    let state = directory.join("mpx");
    fs::create_dir_all(&state)?;
    fs::write(
        state.join("models.json"),
        r#"{
            "anthropic": {"models": {"test": {"cost": {"input": 1, "output": 1}}}},
            "openai": {"models": {"test": {"cost": {"input": 1, "output": 1}}}},
            "google": {"models": {"test": {"cost": {"input": 1, "output": 1}}}}
        }"#,
    )?;
    let agent = directory.join(name);
    fs::write(&agent, script)?;
    fs::set_permissions(agent, fs::Permissions::from_mode(0o700))?;
    let inherited_path = std::env::var_os("PATH").unwrap_or_default();
    Ok(std::env::join_paths(
        std::iter::once(directory.to_owned()).chain(std::env::split_paths(&inherited_path)),
    )?)
}

#[test]
fn non_zero_child_exit_code_is_propagated() -> Result<(), Box<dyn std::error::Error>> {
    let directory = tempfile::tempdir()?;
    let path = setup_fake_agent(directory.path(), "codex", "#!/bin/sh\nexit 17\n")?;
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_mpx"))
        .args(["run", "codex", "--key-env", "MPX_TEST_KEY"])
        .env("XDG_STATE_HOME", directory.path())
        .env("MPX_TEST_KEY", "test-key")
        .env("PATH", path)
        .output()?;
    assert_eq!(output.status.code(), Some(17));
    Ok(())
}

#[test]
fn missing_api_key_and_invalid_agent_exit_with_error() -> Result<(), Box<dyn std::error::Error>> {
    let directory = tempfile::tempdir()?;
    let path = setup_fake_agent(directory.path(), "codex", "#!/bin/sh\nexit 0\n")?;

    let missing_key = std::process::Command::new(env!("CARGO_BIN_EXE_mpx"))
        .args(["run", "codex", "--key-env", "MPX_TEST_UNSET_KEY"])
        .env_remove("MPX_TEST_UNSET_KEY")
        .env("XDG_STATE_HOME", directory.path())
        .env("PATH", &path)
        .output()?;
    assert!(!missing_key.status.success());
    let stderr = String::from_utf8_lossy(&missing_key.stderr);
    assert!(stderr.contains("MPX_TEST_UNSET_KEY"), "stderr: {stderr}");

    let invalid_agent = std::process::Command::new(env!("CARGO_BIN_EXE_mpx"))
        .args(["run", "not-a-real-agent"])
        .output()?;
    assert!(!invalid_agent.status.success());
    Ok(())
}

#[test]
fn trace_and_pricing_subcommands_smoke_test() -> Result<(), Box<dyn std::error::Error>> {
    let directory = tempfile::tempdir()?;
    let path = setup_fake_agent(directory.path(), "codex", "#!/bin/sh\nexit 0\n")?;
    let trace_db = directory.path().join("smoke.sqlite3");

    let run = std::process::Command::new(env!("CARGO_BIN_EXE_mpx"))
        .args([
            "run",
            "codex",
            "--key-env",
            "MPX_TEST_KEY",
            "--trace-db",
            trace_db.to_str().unwrap(),
        ])
        .env("XDG_STATE_HOME", directory.path())
        .env("MPX_TEST_KEY", "test-key")
        .env("PATH", path)
        .output()?;
    assert!(
        run.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(trace_db.is_file());

    let list = std::process::Command::new(env!("CARGO_BIN_EXE_mpx"))
        .args(["trace", "list", trace_db.to_str().unwrap()])
        .output()?;
    assert!(list.status.success());
    assert!(String::from_utf8_lossy(&list.stdout).contains("SESSION ID\tMODEL"));

    let pricing_help = std::process::Command::new(env!("CARGO_BIN_EXE_mpx"))
        .args(["pricing", "--help"])
        .output()?;
    assert!(pricing_help.status.success());
    assert!(String::from_utf8_lossy(&pricing_help.stdout).contains("refresh"));
    Ok(())
}
