//! Per-launch loopback OTLP endpoint. No exporter or collector daemon is required.
mod decode;
use crate::{OWNER, agent::Agent};
use bytes::Bytes;
use decode::{ArchiveBuilder, Batch, decode};
use http::{Request, Response, StatusCode};
use http_body_util::{BodyExt, Full, Limited};
use hyper::{body::Incoming, server::conn::http1, service::service_fn};
use hyper_util::rt::TokioIo;
use mpx_graph::{Event, TraceContext};
use mpx_store::{ConversationKey, OtlpArchive, Sqlite};
use std::{
    collections::{BTreeMap, HashMap},
    convert::Infallible,
    ffi::OsString,
    io::Read,
    sync::Arc,
    time::Duration,
};
use subtle::ConstantTimeEq;
use tokio::{
    net::TcpListener,
    process::Command,
    sync::{mpsc, oneshot, watch},
    task::{JoinHandle, JoinSet},
    time::timeout,
};

type SpanKey = ([u8; 16], [u8; 8]);

const QUEUE_CAPACITY: usize = 8;
const MAX: usize = 4 * 1024 * 1024;

#[derive(Default)]
struct Delivery {
    events: Vec<Event>,
    archives: Vec<OtlpArchive>,
}

#[derive(Clone, Default)]
pub(crate) struct ScopeIndex {
    conversations: Vec<String>,
    // None marks a shared span. A retry cannot make it unique again.
    span_owners: HashMap<SpanKey, Option<String>>,
}

impl ScopeIndex {
    pub(crate) fn record(&mut self, conversation: &str, span: Option<SpanKey>) -> bool {
        let added = !self.conversations.iter().any(|id| id == conversation);
        if added {
            self.conversations.push(conversation.to_owned());
        }
        let Some(key) = span else { return added };
        let owner = match self.span_owners.get(&key) {
            None => Some(conversation.to_owned()),
            Some(Some(id)) if id != conversation => None,
            _ => return added,
        };
        self.span_owners.insert(key, owner);
        true
    }

    fn resolve<'a>(
        &'a self,
        trace: Option<TraceContext>,
        session: Option<&str>,
        launch: &'a str,
    ) -> &'a str {
        if let Some(trace) = trace {
            for span in [trace.span_id, trace.parent_span_id].into_iter().flatten() {
                if let Some(Some(owner)) = self.span_owners.get(&(trace.trace_id, span)) {
                    return owner;
                }
            }
        }
        // An unknown explicit session must never inherit another conversation.
        match (session, self.conversations.as_slice()) {
            (Some(id), conversations) => conversations
                .iter()
                .find(|s| *s == id)
                .map_or(launch, String::as_str),
            (None, [only]) => only,
            _ => launch,
        }
    }

    fn route<'a>(
        &'a self,
        launch: &'a str,
        agent: &str,
        batches: impl IntoIterator<Item = Batch>,
    ) -> BTreeMap<&'a str, Delivery> {
        let mut deliveries = BTreeMap::<_, Delivery>::new();
        for batch in batches {
            // Preserve session and batch boundaries so retries keep stable archive IDs.
            let mut archives = BTreeMap::<_, ArchiveBuilder>::new();
            for record in batch {
                let id = self.resolve(record.event.trace, record.session.as_deref(), launch);
                deliveries.entry(id).or_default().events.push(record.event);
                archives
                    .entry((id, record.session))
                    .or_default()
                    .push(record.source);
            }
            for ((id, _), archive) in archives {
                let delivery = deliveries.entry(id).or_default();
                archive.finish(agent, &mut delivery.archives);
            }
        }
        deliveries
    }
}

pub(crate) type Scopes = watch::Sender<ScopeIndex>;

pub(crate) struct Collector {
    endpoint: String,
    secret: String,
    pub scopes: Scopes,
    stop: oneshot::Sender<()>,
    task: JoinHandle<()>,
}

impl Collector {
    pub(crate) async fn start(agent: Agent, db: Sqlite, launch: String) -> std::io::Result<Self> {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await?;
        let prefix = format!("/{launch}");
        let endpoint = format!("http://{}{prefix}", listener.local_addr()?);
        let secret = uuid::Uuid::new_v4().to_string();
        let (stop, stopped) = oneshot::channel();
        let (scopes, scope) = watch::channel(ScopeIndex::default());
        let agent = match agent {
            Agent::Claude => "claude",
            Agent::Codex => "codex",
            Agent::Agy => "antigravity",
        };
        let (tx, rx) = mpsc::channel(QUEUE_CAPACITY);
        let server = Server {
            agent,
            prefix,
            secret: secret.clone(),
            tx,
        };
        let task = tokio::spawn(async move {
            tokio::join!(
                serve(listener, server, stopped),
                drain(db, launch, scope, agent, rx)
            );
        });
        Ok(Self {
            endpoint,
            secret,
            scopes,
            stop,
            task,
        })
    }

    pub(crate) async fn finish(self) {
        drop(self.scopes);
        let _ = self.stop.send(());
        let mut task = self.task;
        match timeout(Duration::from_secs(5), &mut task).await {
            Ok(Ok(())) => (),
            Ok(Err(e)) => tracing::warn!("OTLP task failed: {e}"),
            Err(_) => {
                task.abort();
                tracing::warn!("OTLP drain timed out");
            }
        }
    }

    pub(crate) fn configure(&self, agent: Agent, cmd: &mut Command, args: &mut Vec<OsString>) {
        let url = &self.endpoint;
        let token = &self.secret;
        if matches!(agent, Agent::Codex) {
            // Drop conflicting child overrides, leaving all other -c settings intact.
            strip_exporters(args);
            let pos = crate::agent::codex_scope(args);
            let mut flags = Vec::new();
            for (name, path) in [("exporter", "logs"), ("trace_exporter", "traces")] {
                flags.push(OsString::from("-c"));
                flags.push(format!(r#"otel.{name}={{otlp-http={{endpoint="{url}/v1/{path}",protocol="binary",headers={{x-mpx-otel="{token}"}}}}}}"#).into());
            }
            for name in ["log_user_prompt", "log_agent_responses"] {
                flags.extend(["-c".into(), format!("otel.{name}=false").into()]);
            }
            args.splice(pos..pos, flags);
            return;
        }
        let prefix = if matches!(agent, Agent::Agy) {
            cmd.env("ANTIGRAVITY_OTEL_ENABLED", "true")
                .env("ANTIGRAVITY_OTEL_EXPORTER_OTLP_INSECURE", "true");
            "ANTIGRAVITY_"
        } else {
            cmd.env("CLAUDE_CODE_ENABLE_TELEMETRY", "1")
                .env("CLAUDE_CODE_ENHANCED_TELEMETRY_BETA", "1")
                .env("CLAUDE_CODE_PROPAGATE_TRACEPARENT", "1")
                .env("OTEL_LOG_USER_PROMPTS", "0")
                .env("OTEL_LOG_TOOL_CONTENT", "0")
                .env("OTEL_METRICS_EXPORTER", "none")
                .env_remove("ENABLE_BETA_TRACING_DETAILED")
                .env_remove("BETA_TRACING_ENDPOINT");
            ""
        };
        for signal in ["LOGS", "TRACES"] {
            let key = format!("{prefix}OTEL_EXPORTER_OTLP_{signal}");
            cmd.env(format!("{prefix}OTEL_{signal}_EXPORTER"), "otlp")
                .env(
                    format!("{key}_ENDPOINT"),
                    format!("{url}/v1/{}", signal.to_lowercase()),
                )
                .env(format!("{key}_PROTOCOL"), "http/protobuf")
                .env(format!("{key}_HEADERS"), format!("x-mpx-otel={token}"));
        }
    }
}

fn strip_exporters(args: &mut Vec<OsString>) {
    let mut pos = 0;
    while pos < args.len() && args[pos] != "--" {
        let arg = args[pos].to_str().unwrap_or_default();
        let pair = matches!(arg, "--config" | "-c");
        let value = if pair {
            args.get(pos + 1).and_then(|v| v.to_str())
        } else {
            arg.strip_prefix("--config=")
                .or_else(|| arg.strip_prefix("-c="))
                .or_else(|| arg.strip_prefix("-c"))
        };
        if value
            .and_then(|s| s.split_once('='))
            .is_some_and(|(key, _)| {
                let key = key.trim();
                let setting = key.strip_prefix("otel.").and_then(|k| k.split('.').next());
                matches!(
                    setting,
                    Some("exporter" | "trace_exporter" | "log_user_prompt" | "log_agent_responses")
                )
            })
        {
            args.drain(pos..=pos + usize::from(pair));
        } else {
            pos += 1 + usize::from(pair);
        }
    }
}

struct Server {
    agent: &'static str,
    prefix: String,
    secret: String,
    tx: mpsc::Sender<Batch>,
}

async fn serve(listener: TcpListener, server: Server, mut stop: oneshot::Receiver<()>) {
    let server = Arc::new(server);
    let mut workers = JoinSet::new();
    loop {
        tokio::select! {
            _ = &mut stop => break,
            _ = workers.join_next(), if !workers.is_empty() => (),
            result = listener.accept(), if workers.len() < 8 => {
                let Ok((socket, _)) = result else { break };
                workers.spawn(connection(socket, server.clone()));
            }
        }
    }
    while workers.join_next().await.is_some() {}
}

async fn connection(socket: tokio::net::TcpStream, server: Arc<Server>) {
    let service = service_fn(move |req| {
        let server = server.clone();
        async move {
            let status = receive(&server, req).await.err().unwrap_or(StatusCode::OK);
            Ok::<_, Infallible>(
                Response::builder()
                    .status(status)
                    .header("content-type", "application/x-protobuf")
                    .body(Full::new(Bytes::new()))
                    .expect("static response headers"),
            )
        }
    });
    let connection = http1::Builder::new()
        .keep_alive(false)
        .serve_connection(TokioIo::new(socket), service);
    let _ = timeout(Duration::from_secs(4), connection).await;
}

async fn receive(server: &Server, req: Request<Incoming>) -> Result<(), StatusCode> {
    if req.method() != http::Method::POST {
        return Err(StatusCode::METHOD_NOT_ALLOWED);
    }
    let auth = req
        .headers()
        .get("x-mpx-otel")
        .ok_or(StatusCode::UNAUTHORIZED)?;
    if !bool::from(auth.as_bytes().ct_eq(server.secret.as_bytes())) {
        return Err(StatusCode::UNAUTHORIZED);
    }
    let traces = match req.uri().path().strip_prefix(&server.prefix) {
        Some("/v1/logs") => false,
        Some("/v1/traces") => true,
        _ => return Err(StatusCode::NOT_FOUND),
    };
    let gzip = match req
        .headers()
        .get("content-encoding")
        .and_then(|h| h.to_str().ok())
    {
        None => false,
        Some(v) if v.eq_ignore_ascii_case("identity") => false,
        Some(v) if v.eq_ignore_ascii_case("gzip") => true,
        _ => return Err(StatusCode::UNSUPPORTED_MEDIA_TYPE),
    };
    let slot = server
        .tx
        .try_reserve()
        .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?;
    let bytes = Limited::new(req.into_body(), MAX)
        .collect()
        .await
        .map_err(|_| StatusCode::PAYLOAD_TOO_LARGE)?
        .to_bytes();
    let mut buf = Vec::new();
    let data = if gzip {
        flate2::read::MultiGzDecoder::new(&bytes[..])
            .take(MAX as u64 + 1)
            .read_to_end(&mut buf)
            .map_err(|_| StatusCode::BAD_REQUEST)?;
        if buf.len() > MAX {
            return Err(StatusCode::PAYLOAD_TOO_LARGE);
        }
        &buf[..]
    } else {
        &bytes[..]
    };
    let batch = decode(server.agent, traces, data).map_err(|_| StatusCode::BAD_REQUEST)?;
    if !batch.is_empty() {
        slot.send(batch);
    }
    Ok(())
}

async fn drain(
    db: Sqlite,
    launch: String,
    mut scopes: watch::Receiver<ScopeIndex>,
    agent: &str,
    mut rx: mpsc::Receiver<Batch>,
) {
    let mut received = 0;
    // Leave early deliveries in the bounded channel so a full queue returns
    // 503. If the gateway closes without a call, drain under the launch ID.
    let _ = scopes
        .wait_for(|index| !index.conversations.is_empty())
        .await;
    loop {
        let mut batches = Vec::new();
        if rx.recv_many(&mut batches, QUEUE_CAPACITY).await == 0 {
            break;
        }
        let index = scopes.borrow().clone();
        received += batches.iter().map(Vec::len).sum::<usize>();
        if let Err(err) = save(&db, index.route(&launch, agent, batches)).await {
            tracing::warn!("OTLP storage failed: {err}");
        }
    }
    if received == 0 {
        tracing::warn!("no usable {agent} telemetry reached MPX");
    } else {
        tracing::debug!(received, "OTLP drained");
    }
}

async fn save(db: &Sqlite, deliveries: BTreeMap<&str, Delivery>) -> mpx_store::Result<()> {
    for (conversation, Delivery { events, archives }) in deliveries {
        let key = ConversationKey {
            owner: OWNER.into(),
            conversation: conversation.into(),
        };
        db.append_telemetry(&key, &events, &archives).await?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use hyper_util::{client::legacy::Client, rt::TokioExecutor};
    use mpx_store::StoreBackend as _;
    use opentelemetry_proto::tonic::{
        collector::logs::v1::ExportLogsServiceRequest,
        common::v1::{AnyValue, KeyValue, any_value::Value as Any},
        logs::v1::{LogRecord, ResourceLogs, ScopeLogs},
    };
    use prost::Message as _;
    use std::io::Write as _;

    fn field(key: &str, value: &str) -> KeyValue {
        KeyValue {
            key: key.into(),
            value: Some(AnyValue {
                value: Some(Any::StringValue(value.into())),
            }),
            ..Default::default()
        }
    }

    fn fixture(name: &str, key: &str) -> Vec<u8> {
        let log = LogRecord {
            attributes: vec![
                field("event.name", name),
                field(key, "id-1"),
                field("prompt", "secret-prompt"),
                field("output", "secret-output"),
                field("request_id", "sk-secret-key"),
            ],
            body: field("", "secret-body").value,
            time_unix_nano: 100,
            ..Default::default()
        };
        ExportLogsServiceRequest {
            resource_logs: vec![ResourceLogs {
                scope_logs: vec![ScopeLogs {
                    log_records: vec![log],
                    ..Default::default()
                }],
                ..Default::default()
            }],
        }
        .encode_to_vec()
    }

    #[test]
    fn redirect_only_child_exporter_overrides() {
        let mut args = [
            "-c",
            "otel.exporter='none'",
            "--config=otel.trace_exporter.otlp-http.endpoint='old'",
            "exec",
            "-c=otel.log_user_prompt=true",
            "-c",
            "otel.environment='dev'",
            "--",
            "-c",
            "otel.exporter='prompt'",
        ]
        .map(OsString::from)
        .to_vec();
        strip_exporters(&mut args);
        assert_eq!(
            args,
            [
                "exec",
                "-c",
                "otel.environment='dev'",
                "--",
                "-c",
                "otel.exporter='prompt'"
            ]
        );
    }

    #[test]
    fn sensitive_event_names_are_excluded_from_replay() {
        let batch = decode("codex", false, &fixture("sk-secret-key", "call_id")).unwrap();
        assert!(batch.is_empty());
    }

    #[test]
    fn vendor_fields_survive_sanitized_replay() {
        // Claude Code 2.1.346, Codex 0.177.4 and agy 1.5.30.
        for (agent, name, key) in [
            ("claude", "tool_result", "tool_use_id"),
            ("codex", "codex.tool_result", "call_id"),
            (
                "antigravity",
                "antigravity.gen_ai.usage",
                "antigravity.execution_id",
            ),
        ] {
            let batch = decode(agent, false, &fixture(name, key)).unwrap();
            assert_eq!(batch.len(), 1);
            let attributes = &batch[0].event.attributes;
            assert_eq!(attributes.get(key).and_then(|v| v.as_str()), Some("id-1"));
            let index = ScopeIndex::default();
            let deliveries = index.route("launch", agent, [batch]);
            let Delivery { events, archives } = &deliveries["launch"];
            assert_eq!(archives.len(), 1);
            assert!(archives[0].id.starts_with("otel.logs."));
            let bytes = &archives[0].payload;
            assert!(!String::from_utf8_lossy(bytes).contains("secret"));
            let replayed = decode(agent, false, bytes).unwrap();
            assert_eq!(replayed[0].event, events[0]);
        }
    }

    #[tokio::test]
    async fn captured_spans_replay_without_sensitive_fields() {
        use opentelemetry_proto::tonic::{
            collector::trace::v1::ExportTraceServiceRequest,
            trace::v1::{ResourceSpans, ScopeSpans, Span, Status},
        };

        let span = Span {
            name: "codex.tool_result".into(),
            trace_id: vec![1; 16],
            span_id: vec![2; 8],
            start_time_unix_nano: 100,
            end_time_unix_nano: 150,
            attributes: vec![field("call_id", "id-1"), field("prompt", "secret-prompt")],
            status: Some(Status {
                code: 2,
                message: "secret-error".into(),
            }),
            ..Default::default()
        };
        let data = ExportTraceServiceRequest {
            resource_spans: vec![ResourceSpans {
                scope_spans: vec![ScopeSpans {
                    spans: vec![span],
                    ..Default::default()
                }],
                ..Default::default()
            }],
        }
        .encode_to_vec();
        let db = Sqlite::memory().await.unwrap();
        let batch = decode("codex", true, &data).unwrap();
        save(&db, ScopeIndex::default().route("launch", "codex", [batch]))
            .await
            .unwrap();

        let key = ConversationKey::from_session(OWNER, "launch").unwrap();
        let archives = db.otlp_archives(&key).await.unwrap();
        assert_eq!(archives.len(), 1);
        let archive = &archives[0];
        assert_eq!(archive.signal, "traces");
        assert!(!String::from_utf8_lossy(&archive.payload).contains("secret"));
        let replay = decode(&archive.agent, true, &archive.payload).unwrap();
        assert_eq!(replay.len(), 1);
        assert_eq!(
            db.events(&key).await.unwrap(),
            vec![replay[0].event.clone()]
        );
    }

    #[tokio::test]
    async fn mixed_export_scopes_archived_and_normalized_events() {
        let db = Sqlite::memory().await.unwrap();
        let mut data = Vec::new();
        for id in ["first", "second"] {
            let mut request = ExportLogsServiceRequest::decode(
                fixture("codex.tool_result", "call_id").as_slice(),
            )
            .unwrap();
            request.resource_logs[0].scope_logs[0].log_records[0]
                .attributes
                .push(field("conversation.id", id));
            request.encode(&mut data).unwrap();
        }
        let batch = decode("codex", false, &data).unwrap();
        let mut index = ScopeIndex::default();
        index.record("first", None);
        save(&db, index.route("launch", "codex", [batch]))
            .await
            .unwrap();
        for (conversation, expected) in [("first", "first"), ("launch", "second")] {
            let key = ConversationKey {
                owner: OWNER.into(),
                conversation: conversation.into(),
            };
            let archives = db.otlp_archives(&key).await.unwrap();
            assert_eq!(archives.len(), 1);
            let archive = &archives[0];
            let decoded = decode(&archive.agent, false, &archive.payload).unwrap();
            assert_eq!(decoded.len(), 1);
            let saved = db.events(&key).await.unwrap();
            assert_eq!(saved.len(), 1);
            assert_eq!(decoded[0].event, saved[0]);
            let attributes = &saved[0].attributes;
            assert_eq!(
                attributes.get("conversation.id").and_then(|v| v.as_str()),
                Some(expected)
            );
        }
    }

    #[tokio::test]
    async fn otlp_routes_require_the_launch_session() {
        let db = Sqlite::memory().await.unwrap();
        let collector = Collector::start(Agent::Claude, db, "launch".into())
            .await
            .unwrap();
        let origin = collector.endpoint.strip_suffix("/launch").unwrap();
        let client = Client::builder(TokioExecutor::new()).build_http::<Full<Bytes>>();
        for signal in ["logs", "traces"] {
            for (prefix, expected) in [
                ("/launch", StatusCode::OK),
                ("", StatusCode::NOT_FOUND),
                ("/other", StatusCode::NOT_FOUND),
                ("/launch-extra", StatusCode::NOT_FOUND),
            ] {
                let request = Request::post(format!("{origin}{prefix}/v1/{signal}"))
                    .header("x-mpx-otel", &collector.secret)
                    .body(Full::new(Bytes::new()))
                    .unwrap();
                assert_eq!(client.request(request).await.unwrap().status(), expected);
            }
        }
        collector.finish().await;
    }

    #[tokio::test]
    async fn early_deliveries_are_bounded_and_drain_without_a_call() {
        let db = Sqlite::memory().await.unwrap();
        let collector = Collector::start(Agent::Codex, db.clone(), "launch".into())
            .await
            .unwrap();
        let client = Client::builder(TokioExecutor::new()).build_http::<Full<Bytes>>();
        let data = Bytes::from(fixture("codex.tool_result", "call_id"));
        for i in 0..=QUEUE_CAPACITY {
            let request = Request::post(format!("{}/v1/logs", collector.endpoint))
                .header("x-mpx-otel", &collector.secret)
                .body(Full::new(data.clone()))
                .unwrap();
            let status = client.request(request).await.unwrap().status();
            assert_eq!(
                status,
                if i == QUEUE_CAPACITY {
                    StatusCode::SERVICE_UNAVAILABLE
                } else {
                    StatusCode::OK
                }
            );
        }
        collector.finish().await;
        let key = ConversationKey {
            owner: OWNER.into(),
            conversation: "launch".into(),
        };
        assert_eq!(db.events(&key).await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn authenticated_gzip_delivery_before_first_call_is_idempotent() {
        let db = Sqlite::memory().await.unwrap();
        let collector = Collector::start(Agent::Codex, db.clone(), "launch".into())
            .await
            .unwrap();
        let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        gz.write_all(&fixture("codex.tool_result", "call_id"))
            .unwrap();
        let data = Bytes::from(gz.finish().unwrap());
        let client = Client::builder(TokioExecutor::new()).build_http::<Full<Bytes>>();
        for token in ["wrong", &collector.secret, &collector.secret] {
            let request = Request::post(format!("{}/v1/logs", collector.endpoint))
                .header("x-mpx-otel", token)
                .header("content-encoding", "gzip")
                .body(Full::new(data.clone()))
                .unwrap();
            let status = client.request(request).await.unwrap().status();
            assert_eq!(
                status,
                if token == "wrong" {
                    StatusCode::UNAUTHORIZED
                } else {
                    StatusCode::OK
                }
            );
        }
        let mut scope_index = ScopeIndex::default();
        scope_index.record("conversation", None);
        collector.scopes.send(scope_index).unwrap();
        collector.finish().await;
        let key = ConversationKey {
            owner: OWNER.into(),
            conversation: "conversation".into(),
        };
        assert_eq!(db.events(&key).await.unwrap().len(), 1);
        let archives = db.otlp_archives(&key).await.unwrap();
        assert_eq!(archives.len(), 1);
        ExportLogsServiceRequest::decode(archives[0].payload.as_slice()).unwrap();
        assert_eq!(
            db.conversation(&key)
                .await
                .unwrap()
                .transcript
                .events()
                .len(),
            1
        );
        mpx_store::StoreBackend::delete_conversation(&db, &key)
            .await
            .unwrap();
        assert_eq!(db.events(&key).await.unwrap(), Vec::new());
        assert_eq!(db.otlp_archives(&key).await.unwrap(), Vec::new());
    }

    #[test]
    fn custom_attributes_survive_without_semantic_allowlist() {
        let log = LogRecord {
            attributes: vec![
                field("event.name", "antigravity.step.completed"),
                field("antigravity.step.type", "PLANNER_RESPONSE"),
                field("custom.note", "hello world"),
                field("prompt", "secret-prompt"),
                field("api_key", "sk-secret-key"),
            ],
            time_unix_nano: 200,
            ..Default::default()
        };
        let bytes = ExportLogsServiceRequest {
            resource_logs: vec![ResourceLogs {
                scope_logs: vec![ScopeLogs {
                    log_records: vec![log],
                    ..Default::default()
                }],
                ..Default::default()
            }],
        }
        .encode_to_vec();
        let batch = decode("antigravity", false, &bytes).unwrap();
        assert_eq!(batch.len(), 1);
        let Event {
            name,
            signal,
            attributes,
            ..
        } = &batch[0].event;
        assert_eq!(name.as_deref(), Some("antigravity.step.completed"));
        assert_eq!(*signal, Some(mpx_graph::Signal::Instant));
        assert_eq!(attributes["antigravity.step.type"], "PLANNER_RESPONSE");
        assert_eq!(attributes["custom.note"], "hello world");
        assert!(!attributes.contains_key("prompt"));
        assert!(!attributes.contains_key("api_key"));
    }

    #[test]
    fn span_matches_take_priority_over_session_ids() {
        let mut index = ScopeIndex::default();
        index.record("conv-a", Some(([1; 16], [2; 8])));
        let trace = TraceContext {
            trace_id: [1; 16],
            span_id: Some([2; 8]),
            parent_span_id: None,
            flags: 1,
        };
        // 1. Exact gateway trace/span match wins even if explicit session differs.
        assert_eq!(
            index.resolve(Some(trace), Some("other"), "launch"),
            "conv-a"
        );
        // 2. Exact known conversation ID matches; conflicting explicit ID stays in launch.
        assert_eq!(index.resolve(None, Some("conv-a"), "launch"), "conv-a");
        assert_eq!(index.resolve(None, Some("other"), "launch"), "launch");
        // 3. Sole gateway conversation when unambiguous (no session ID).
        assert_eq!(index.resolve(None, None, "launch"), "conv-a");
        // 4. Ambiguous multiple conversations -> launch.
        index.record("conv-b", None);
        assert_eq!(index.resolve(None, None, "launch"), "launch");
    }

    #[test]
    fn shared_spans_remain_ambiguous_after_retries() {
        let trace = TraceContext {
            trace_id: [1; 16],
            span_id: Some([2; 8]),
            parent_span_id: None,
            flags: 1,
        };
        for order in [["a", "b", "a"], ["b", "a", "b"]] {
            let mut index = ScopeIndex::default();
            for id in order {
                index.record(id, Some(([1; 16], [2; 8])));
            }
            for id in ["a", "b"] {
                assert_eq!(index.resolve(Some(trace), Some(id), "launch"), id);
            }
            assert_eq!(index.resolve(Some(trace), None, "launch"), "launch");
        }
    }

    #[tokio::test]
    async fn archive_replay_matches_each_conversation() {
        let db = Sqlite::memory().await.unwrap();
        let mut index = ScopeIndex::default();
        index.record("a", Some(([1; 16], [2; 8])));
        index.record("b", Some(([1; 16], [3; 8])));
        let log_records = [2, 3, 4]
            .map(|i| LogRecord {
                event_name: "test".into(),
                trace_id: vec![1; 16],
                span_id: vec![i; 8],
                ..Default::default()
            })
            .to_vec();
        let data = ExportLogsServiceRequest {
            resource_logs: vec![ResourceLogs {
                scope_logs: vec![ScopeLogs {
                    log_records,
                    ..Default::default()
                }],
                ..Default::default()
            }],
        }
        .encode_to_vec();
        let batches = (0..2).map(|_| decode("codex", false, &data).unwrap());
        save(&db, index.route("launch", "codex", batches))
            .await
            .unwrap();
        for id in ["a", "b", "launch"] {
            let key = ConversationKey::from_session(OWNER, id).unwrap();
            let archives = db.otlp_archives(&key).await.unwrap();
            assert_eq!(archives.len(), 1);
            let replay = decode("codex", false, &archives[0].payload).unwrap();
            let events = db.events(&key).await.unwrap();
            assert_eq!(events.len(), 1);
            assert_eq!(
                replay.into_iter().map(|e| e.event).collect::<Vec<_>>(),
                events
            );
        }
    }
}
