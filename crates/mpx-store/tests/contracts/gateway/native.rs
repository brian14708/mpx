//! Native passthrough capture contracts.

use mpx_tower::transport::Body;
use std::{
    convert::Infallible,
    sync::{Arc, Mutex},
};

use bytes::Bytes;
use http::{Request, Response, StatusCode, header};
use http_body_util::{BodyExt as _, Full};
use mpx_graph::{CallKind, CallOutcome};
use mpx_protocol::{ApiErrorKind, CacheWrite, CacheWriteHint, ContentBlock, Protocol, Translator};
use mpx_store::{
    Bundle, ConversationKey, Outcome, Recorder, RecorderConfig, RequestQuery, Sqlite, StoreBackend,
    StreamEnd,
};
use mpx_tower::{
    CaptureProvider, CaptureScope, ClientLayer, IngressLayer, Passthrough, StoreCapture, Upstream,
};
use tower::{Layer, ServiceExt as _, service_fn};

use super::{STREAM_REQUEST, scope};

fn passthrough_client<T>(
    transport: T,
    translator: &Translator,
    upstream: &str,
) -> <ClientLayer as Layer<T>>::Service
where
    ClientLayer: Layer<T>,
{
    ClientLayer::new()
        .with_translator(translator.clone())
        .default_upstream(Upstream::passthrough(
            upstream.parse().expect("valid upstream URL"),
        ))
        .layer(transport)
}

#[tokio::test]
async fn bundle_sink_receives_native_responses_options() -> Result<(), mpx_protocol::BoxError> {
    const REPLY: &[u8] = br#"{"id":"resp_1","model":"served","status":"completed","output":[],"usage":{"input_tokens":8500,"output_tokens":200,"input_tokens_details":{"cached_tokens":500,"cache_write_tokens":7000}}}"#;
    let db = Sqlite::memory().await?;
    let recorder = Recorder::new(db.clone(), RecorderConfig::default())?;
    let transport = service_fn(|request: Request<Body>| async {
        request.into_body().collect().await?;
        Ok::<_, mpx_protocol::BoxError>(
            Response::builder()
                .header(header::CONTENT_TYPE, "application/json")
                .body(Full::new(Bytes::from_static(REPLY)))?,
        )
    });
    let translator = Translator::default();
    let client = passthrough_client(transport, &translator, "https://api.openai.com");
    let captured = Arc::new(Mutex::new(Vec::new()));
    let evidence = Arc::clone(&captured);
    let sink_recorder = recorder.clone();
    let gateway = IngressLayer::new(translator)
        .stream_passthrough_requests()
        .with_store_capture(StoreCapture::from_sink(move |bundle| {
            let [attempt] = bundle.attempts.as_slice() else {
                panic!("expected one attempt")
            };
            let event = &attempt.event;
            assert_eq!(
                event.protocol.as_deref(),
                Some(Protocol::Responses.as_str())
            );
            assert_eq!(event.provider.as_deref(), Some("openai"));
            assert_eq!(event.model.as_deref(), Some("gpt-6.2-sol"));
            assert_eq!(event.response_model.as_deref(), Some("served"));
            assert_eq!(attempt.sent_tier.as_deref(), Some("priority"));
            assert_eq!(event.service_tier, None);
            assert_eq!(event.usage.input_tokens, Some(1_000));
            assert_eq!(event.usage.cache_writes, [CacheWrite::new(7_000, None)]);
            let gateway_body = bundle
                .request
                .raw
                .as_ref()
                .unwrap()
                .request
                .as_ref()
                .unwrap();
            let upstream_body = attempt.raw.as_ref().unwrap().request.as_ref().unwrap();
            assert!(gateway_body.complete);
            assert_eq!(gateway_body, upstream_body);
            evidence.lock().unwrap().push(attempt.cache_write_hint);
            assert!(sink_recorder.try_record(bundle));
        }))
        .layer(client);
    for body in [
        br#"{"model":"gpt-6.2-sol","input":"hello","service_tier":"priority","prompt_cache_options":{"ttl":"12h"}}"#.as_slice(),
        br#"{"model":"gpt-6.2-sol","service_tier":"priority","prompt_cache_options":{"ttl":"12h"},"input":[{"role":"user","content":[{"type":"input_text","text":"hello","prompt_cache_breakpoint":{"mode":"explicit","ttl":"30m"}}]}]}"#,
    ] {
        let request = native_request("/v1/responses", "openai", body, Some(scope()))?;
        let response = gateway.clone().oneshot(request).await?;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.into_body().collect().await?.to_bytes(), REPLY);
    }
    assert_eq!(recorder.shutdown().await.committed, 2);
    assert_eq!(
        *captured.lock().unwrap(),
        [
            CacheWriteHint::Uniform { seconds: 43200 },
            CacheWriteHint::Mixed
        ]
    );
    let bundles = db.bundles("owner", RequestQuery::default()).await?;
    for hint in [
        CacheWriteHint::Uniform { seconds: 43200 },
        CacheWriteHint::Mixed,
    ] {
        assert!(bundles.iter().any(|bundle| {
            let attempt = &bundle.attempts[0];
            attempt.cache_write_hint == hint && attempt.sent_tier.as_deref() == Some("priority")
        }));
    }
    Ok(())
}

#[tokio::test]
async fn native_usage_forwards_original_frames() -> Result<(), mpx_protocol::BoxError> {
    use StreamEnd::{ClientCancelled, Complete, ObservationIncomplete, ProviderError};
    use http_body::Frame;
    use http_body_util::StreamBody;

    const MESSAGES: &[u8] = br#"{"id":"msg_1","type":"message","role":"assistant","model":"served","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":0}}"#;
    const RESPONSES: &[u8] = br#"data: {"type":"response.created","response":{"id":"resp_1","model":"served","output":[]}}

data: {"type":"response.completed","response":{"id":"resp_1","model":"served","status":"completed","output":[],"usage":{"input_tokens":4,"output_tokens":5}}}

"#;
    const PARTIAL: &[u8] = br#"data: {"type":"message_start","message":{"id":"msg_1","model":"served","usage":{"input_tokens":3,"output_tokens":0}}}

data: {invalid}

"#;
    const FAILED: &[u8] = br#"data: {"type":"message_start","message":{"id":"msg_1","model":"served","usage":{"input_tokens":3,"output_tokens":0}}}

event: error
data: {"type":"error","error":{"type":"overloaded_error","message":"overloaded"}}

"#;
    const JSON: &str = "application/json";
    const SSE: &str = "text/event-stream";
    let oversized = [
        PARTIAL.split(|byte| *byte == b'\n').next().unwrap(),
        b"\n\n: ",
        &[b'x'; 512],
        b"\n\n",
    ]
    .concat();
    for (provider, reply, content_type, tokens, end) in [
        ("anthropic", MESSAGES, JSON, (3, 0), None),
        ("openai", RESPONSES, SSE, (4, 5), Some(Complete)),
        ("openai", RESPONSES, JSON, (4, 5), Some(Complete)),
        (
            "anthropic",
            PARTIAL,
            SSE,
            (3, 0),
            Some(ObservationIncomplete),
        ),
        ("anthropic", PARTIAL, SSE, (3, 0), Some(ClientCancelled)),
        ("anthropic", FAILED, SSE, (3, 0), Some(ProviderError)),
        (
            "anthropic",
            &oversized,
            SSE,
            (3, 0),
            Some(ObservationIncomplete),
        ),
    ] {
        let reply = Bytes::copy_from_slice(reply);
        let route = if provider == "openai" {
            "/v1/responses"
        } else {
            "/v1/messages"
        };
        let db = Sqlite::memory().await?;
        let recorder = Recorder::new(db.clone(), RecorderConfig::default())?;
        let transport = service_fn({
            let reply = reply.clone();
            move |_: Request<Body>| {
                let reply = reply.clone();
                async move {
                    let frames = futures_util::stream::iter((0..reply.len()).step_by(7).map(
                        move |offset| {
                            Ok::<_, Infallible>(Frame::data(
                                reply.slice(offset..(offset + 7).min(reply.len())),
                            ))
                        },
                    ));
                    Response::builder()
                        .header(header::CONTENT_TYPE, content_type)
                        .body(StreamBody::new(frames))
                }
            }
        });
        let translator = Translator::builder().max_sse_event_bytes(256).build();
        let client = passthrough_client(transport, &translator, "https://example.test");
        let gateway = IngressLayer::new(translator)
            .with_store_capture(StoreCapture::new(recorder.clone()).with_limits(1, 1))
            .layer(client);
        let request = native_request(route, provider, br#"{"model":"submitted"}"#, Some(scope()))?;
        let response = gateway.oneshot(request).await?;
        assert_eq!(response.status(), StatusCode::OK);
        let cancelled = end == Some(ClientCancelled);
        let actual = read_native_reply(response.into_body(), cancelled).await?;
        if cancelled {
            assert!(reply.starts_with(&actual));
        } else {
            assert_eq!(actual, reply);
        }
        assert_eq!(recorder.shutdown().await.committed, 1);
        let bundles = db.bundles("owner", RequestQuery::default()).await?;
        assert_eq!(bundles.len(), 1);
        assert_native_usage(&bundles[0], tokens, end);
    }
    Ok(())
}

fn assert_native_usage(bundle: &Bundle, (input, output): (u64, u64), end: Option<StreamEnd>) {
    let attempt = &bundle.attempts[0];
    assert!(attempt.raw.is_none());
    let (outcome, error) = match end {
        Some(StreamEnd::ProviderError) => (Outcome::Error, Some(ApiErrorKind::Overloaded.as_str())),
        Some(StreamEnd::ClientCancelled) => (Outcome::Interrupted, None),
        _ => (Outcome::Complete, None),
    };
    for event in [&bundle.request.event, &attempt.event] {
        assert_eq!(event.http.status, Some(200));
        assert_eq!(event.outcome, outcome);
        assert_eq!(event.error.as_deref(), error);
        assert_eq!(event.stream_end, end);
    }
    assert_eq!(attempt.event.model.as_deref(), Some("submitted"));
    assert_eq!(attempt.event.response_model.as_deref(), Some("served"));
    let usage = &attempt.event.usage;
    assert_eq!(
        (usage.input_tokens, usage.output_tokens),
        (Some(input), Some(output))
    );
    assert_eq!(
        attempt.usage_incomplete,
        !matches!(end, None | Some(StreamEnd::Complete))
    );
}

const CLAUDE_REQUEST: &[u8] =
    br#"{"model":"example","max_tokens":10,"messages":[{"role":"user","content":"hi"}]}"#;
const CLAUDE_REPLY: &[u8] = br#"{"id":"msg_1","type":"message","role":"assistant","model":"example","content":[{"type":"text","text":"hello"}],"stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":2}}"#;

type Bundles = Arc<Mutex<Vec<Bundle>>>;

/// A passthrough gateway over `transport` that collects every captured bundle.
fn native_gateway<T>(
    transport: T,
) -> (
    mpx_tower::Ingress<<ClientLayer as Layer<T>>::Service>,
    Bundles,
)
where
    ClientLayer: Layer<T>,
{
    let bundles = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&bundles);
    let translator = Translator::default();
    let client = passthrough_client(transport, &translator, "http://example.test");
    let gateway = IngressLayer::new(translator)
        .stream_passthrough_requests()
        .with_store_capture(
            StoreCapture::from_sink(move |bundle| sink.lock().unwrap().push(bundle))
                .with_fallback_session("launch"),
        )
        .layer(client);
    (gateway, bundles)
}

fn native_request(
    route: &str,
    provider: &str,
    body: &'static [u8],
    conversation: Option<ConversationKey>,
) -> Result<Request<Full<Bytes>>, http::Error> {
    let mut request = Request::post(route).body(Full::new(Bytes::from_static(body)))?;
    request.extensions_mut().insert(Passthrough);
    request
        .extensions_mut()
        .insert(CaptureProvider(provider.into()));
    request.extensions_mut().insert(CaptureScope {
        owner: "owner".into(),
        conversation,
    });
    Ok(request)
}

async fn read_native_reply(mut body: Body, cancel: bool) -> mpx_protocol::Result<Bytes> {
    if !cancel {
        return Ok(body.collect().await?.to_bytes());
    }
    let mut captured = bytes::BytesMut::new();
    while let Some(frame) = body.frame().await {
        if let Ok(data) = frame?.into_data() {
            captured.extend_from_slice(&data);
            if captured.windows(2).any(|bytes| bytes == b"\n\n") {
                break;
            }
        }
    }
    Ok(captured.freeze())
}

#[tokio::test]
async fn native_observation_builds_trajectories_without_changing_streams()
-> Result<(), mpx_protocol::BoxError> {
    const PREFIX: &str = concat!(
        "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"example\",\"usage\":{\"input_tokens\":3,\"output_tokens\":0}}}\n\n",
        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"hello\"}}\n\n",
        "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
    );
    const TERMINAL: &str = concat!(
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n\n",
        "data: {\"type\":\"message_stop\"}\n\n",
    );
    let db = Sqlite::memory().await?;
    let recorder = Recorder::new(db.clone(), RecorderConfig::default())?;
    let translator = Translator::default();
    let transport = service_fn(|request: Request<Body>| async move {
        let truncated = request.uri().query().is_some();
        assert_eq!(
            request.into_body().collect().await.unwrap().to_bytes(),
            STREAM_REQUEST
        );
        let wire = if truncated {
            PREFIX.into()
        } else {
            format!("{PREFIX}{TERMINAL}")
        };
        Response::builder()
            .header(header::CONTENT_TYPE, "text/event-stream")
            .body(Full::new(Bytes::from(wire)))
    });
    let client = passthrough_client(transport, &translator, "http://example.test");
    let gateway = IngressLayer::new(translator)
        .stream_passthrough_requests()
        .with_store_capture(StoreCapture::new(recorder.clone()))
        .layer(client);
    for (route, class, wire) in [
        (
            "/v1/messages",
            Some("auxiliary"),
            format!("{PREFIX}{TERMINAL}"),
        ),
        ("/v1/messages?truncate=1", None, PREFIX.into()),
    ] {
        let mut request = native_request(route, "anthropic", STREAM_REQUEST, Some(scope()))?;
        if let Some(class) = class {
            request
                .headers_mut()
                .insert("x-claude-code-request-class", class.parse()?);
        }
        let response = gateway.clone().oneshot(request).await?;
        assert_eq!(
            response.into_body().collect().await?.to_bytes(),
            wire.as_bytes()
        );
    }
    assert_eq!(recorder.shutdown().await.committed, 2);
    let bundles = db.bundles("owner", RequestQuery::default()).await?;
    assert_eq!(bundles.len(), 2);
    assert!(
        bundles
            .iter()
            .any(|bundle| bundle.call.as_ref().unwrap().kind == CallKind::Auxiliary)
    );
    let truncated = bundles
        .iter()
        .find(|bundle| bundle.request.event.stream_end == Some(StreamEnd::UpstreamTruncated))
        .unwrap();
    assert_eq!(
        truncated.attempts[0].event.stream_end,
        Some(StreamEnd::UpstreamTruncated)
    );
    assert!(matches!(
        truncated.call.as_ref().unwrap().outcome,
        CallOutcome::Interrupted {
            partial: Some(_),
            ..
        }
    ));
    let conversation = db.conversation(&scope()).await?;
    assert!(
        conversation
            .transcript
            .thread(&truncated.request.request_id)?
            .is_some()
    );
    assert_eq!(
        conversation
            .transcript
            .tips()?
            .map(mpx_graph::Thread::tip)
            .collect::<Vec<_>>(),
        Vec::<&str>::new()
    );
    assert_eq!(
        db.usage_summary("owner", RequestQuery::default())
            .await?
            .input_tokens,
        Some(6)
    );
    Ok(())
}

#[tokio::test]
async fn native_capture_keeps_body_sessions_and_hashes_only_storage_keys()
-> Result<(), mpx_protocol::BoxError> {
    const RESPONSES_REQUEST: &[u8] =
        br#"{"model":"example","input":"hi","metadata":{"session_id":"responses"}}"#;
    const RESPONSES_REPLY: &[u8] = br#"{
        "id":"r1","model":"example","status":"completed",
        "output":[{"id":"m1","type":"message","role":"assistant",
            "content":[{"type":"output_text","text":"hello"}]}]
    }"#;
    const GEMINI_ROUTE: &str = "/v1beta/models/example:generateContent";
    const GEMINI_REQUEST: &[u8] = br#"{
        "contents":[{"role":"user","parts":[{"text":"hi"}]}],"labels":{"session_id":"gemini"}
    }"#;
    const NATIVE_GEMINI_REQUEST: &[u8] = br#"{
        "contents":[{"role":"user","parts":[{"text":"hi"}]}],"labels":{"session_id":"gemini-native"},
        "generationConfig":{"candidateCount":2}
    }"#;
    const GEMINI_REPLY: &[u8] = br#"{
        "candidates":[{"content":{"role":"model","parts":[{"text":"hello"}]},"finishReason":"STOP"}],
        "usageMetadata":{"promptTokenCount":3,"candidatesTokenCount":2,"totalTokenCount":5}
    }"#;
    const CLAUDE_SESSION: &str = "sha256:client-session";
    let (gateway, bundles) = native_gateway(service_fn(|request: Request<Body>| async move {
        let reply = match request.uri().path() {
            "/v1/responses" => RESPONSES_REPLY,
            "/v1/messages" => CLAUDE_REPLY,
            _ => GEMINI_REPLY,
        };
        let _ = request.into_body().collect().await?;
        Ok::<_, mpx_protocol::Error>(Response::new(Full::new(Bytes::from_static(reply))))
    }));
    for (route, provider, wire, reply) in [
        (
            "/v1/responses",
            "openai",
            RESPONSES_REQUEST,
            RESPONSES_REPLY,
        ),
        (GEMINI_ROUTE, "gemini", GEMINI_REQUEST, GEMINI_REPLY),
        ("/v1/messages", "anthropic", CLAUDE_REQUEST, CLAUDE_REPLY),
        (GEMINI_ROUTE, "gemini", NATIVE_GEMINI_REQUEST, GEMINI_REPLY),
    ] {
        let mut request = native_request(route, provider, wire, None)?;
        if provider == "openai" {
            request
                .headers_mut()
                .insert("thread-id", "fallback-thread".parse()?);
            request
                .extensions_mut()
                .insert(mpx_tower::CaptureProtocol(Protocol::Responses));
        } else if provider == "anthropic" {
            request
                .headers_mut()
                .insert("x-claude-code-session-id", CLAUDE_SESSION.parse()?);
            request
                .headers_mut()
                .insert("x-claude-code-agent-id", "worker".parse()?);
        }
        let response = gateway.clone().oneshot(request).await?;
        assert_eq!(response.into_body().collect().await?.to_bytes(), reply);
    }
    let [responses, gemini, claude, native_only] = std::mem::take(&mut *bundles.lock().unwrap())
        .try_into()
        .expect("one capture per request");
    assert_session(&responses, "responses");
    assert_session(&gemini, "gemini");
    assert_session(&claude, CLAUDE_SESSION);
    assert_gemini_session_hint(&native_only);
    assert_eq!(gemini.attempts[0].event.usage.input_tokens, Some(3));

    assert_hashed_claude_observation(claude).await?;
    Ok(())
}

fn assert_gemini_session_hint(native_only: &Bundle) {
    assert_eq!(
        native_only.request.conversation.as_ref(),
        ConversationKey::from_session("owner", "gemini-native").as_ref()
    );
    assert_eq!(
        native_only.request.transcript_omission.as_deref(),
        Some("request_decode")
    );
    assert_eq!(native_only.request.event.model.as_deref(), Some("example"));
    assert_eq!(
        native_only.attempts[0].event.model.as_deref(),
        Some("example")
    );
    assert!(native_only.call.is_none());
}

fn assert_session(bundle: &Bundle, session: &str) {
    assert_eq!(
        bundle.request.conversation.as_ref(),
        ConversationKey::from_session("owner", session).as_ref()
    );
    assert!(matches!(
        bundle.call.as_ref().unwrap().outcome,
        CallOutcome::Complete { .. }
    ));
}

async fn assert_hashed_claude_observation(claude: Bundle) -> mpx_store::Result<()> {
    let db = Sqlite::memory().await?;
    let key = claude.request.conversation.clone().unwrap();
    let request_id = claude.request.request_id.clone();
    let captured = claude.call.as_ref().unwrap().clone();
    assert_eq!(captured.thread.as_ref().unwrap().id, "claude:worker");
    assert_eq!(captured.agent.as_deref(), Some("claude"));
    assert_eq!(claude.request.call_kind, Some(captured.kind));
    db.ingest(vec![claude]).await?;
    let snapshot = db.conversation(&key).await?;
    assert_eq!(
        snapshot.transcript.snapshot().call(&request_id)?,
        Some(captured)
    );
    let stored_session = key.conversation;
    let requests = db
        .requests(
            "owner",
            RequestQuery {
                session_id: Some(stored_session.clone()),
                ..RequestQuery::default()
            },
        )
        .await?;
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].request_id, request_id);
    assert_eq!(
        db.session_summary("owner", &stored_session)
            .await?
            .unwrap()
            .requests,
        1
    );
    Ok(())
}

/// Compressed and unsuccessful native responses skip live decoding and are decoded from
/// their raw capture when the request finishes.
// Multi-threaded so capture finalization runs through `block_in_place`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_capture_decodes_compressed_and_error_responses_from_raw_bytes()
-> Result<(), mpx_protocol::BoxError> {
    use std::io::Write as _;

    let mut gzip = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    gzip.write_all(CLAUDE_REPLY)?;
    let compressed = Response::builder()
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::CONTENT_ENCODING, "gzip")
        .body(Full::new(Bytes::from(gzip.finish()?)))?;
    let failed = Response::builder()
        .status(StatusCode::BAD_REQUEST)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Full::new(Bytes::from_static(
            br#"{"type":"error","error":{"type":"invalid_request_error","message":"bad"}}"#,
        )))?;

    let outcome = async |reply: Response<Full<Bytes>>| -> Result<_, mpx_protocol::BoxError> {
        let (gateway, bundles) = native_gateway(service_fn(move |request: Request<Body>| {
            let reply = reply.clone();
            async move {
                let _ = request.into_body().collect().await?;
                Ok::<_, mpx_protocol::Error>(reply)
            }
        }));
        let request = native_request("/v1/messages", "anthropic", CLAUDE_REQUEST, None)?;
        let _ = gateway
            .oneshot(request)
            .await?
            .into_body()
            .collect()
            .await?;
        let [bundle] = std::mem::take(&mut *bundles.lock().unwrap())
            .try_into()
            .expect("one captured exchange");
        Ok(bundle.call.map(|call| call.outcome))
    };

    let Some(CallOutcome::Complete { response, .. }) = outcome(compressed).await? else {
        panic!("expected a complete call");
    };
    assert!(matches!(
        response.content.as_slice(),
        [ContentBlock::Text { text, .. }] if text == "hello"
    ));
    assert!(matches!(
        outcome(failed).await?,
        Some(CallOutcome::Error { .. })
    ));
    Ok(())
}
