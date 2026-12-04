//! Capture flows through the public Tower integration.

use std::{
    convert::Infallible,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering::Relaxed},
    },
};

use bytes::Bytes;
use http::{Method, Request, Response, StatusCode, header, uri::PathAndQuery};
use http_body_util::{BodyExt as _, Full};
use mpx_protocol::{
    ApiErrorKind, Body, CacheWrite, CacheWriteHint, ContentBlock, Endpoint, EventStream, Message,
    ModelRequest, ModelResponse, ModelResponseBody, Protocol, Role, Route, StopReason, StreamEvent,
    Translator,
};
use mpx_store::{
    AttemptLog, Bundle, CallOutcome, ConversationKey, Outcome, ReadLimits, Recorder,
    RecorderConfig, RequestLog, RequestQuery, Sqlite, StoreBackend,
};
use mpx_tower::{
    CaptureProvider, CaptureScope, ClientLayer, IngressLayer, StoreCapture, Upstream,
    UpstreamService,
};
use tower::{Layer, ServiceExt as _, service_fn};

const REQUEST: &[u8] =
    br#"{"model":"example","messages":[{"role":"user","content":"private-prompt"}]}"#;
const STREAM_REQUEST: &[u8] =
    br#"{"model":"example","stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
const REPLY: &[u8] = br#"{"id":"c1","object":"chat.completion","model":"example","choices":[{"index":0,"message":{"role":"assistant","content":"private-answer"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}"#;
const STREAM: &[u8] = concat!(
    "data: {\"id\":\"s1\",\"model\":\"example\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"ok\"},\"finish_reason\":null}]}\n\n",
    "data: {\"id\":\"s1\",\"model\":\"example\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
    "data: {\"id\":\"s1\",\"model\":\"example\",\"choices\":[],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":3,\"total_tokens\":4}}\n\n",
    "data: [DONE]\n\n"
).as_bytes();

#[tokio::test]
async fn streamed_served_tier_and_cache_write_lifetimes_survive_export()
-> Result<(), mpx_protocol::BoxError> {
    const SSE: &[u8] = br#"data: {"type":"message_start","message":{"id":"msg_1","model":"served","usage":{"input_tokens":3,"speed":"fast","cache_creation_input_tokens":11,"cache_creation":{"ephemeral_5m_input_tokens":4,"ephemeral_1h_input_tokens":6}}}}

data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":"hello"}}

data: {"type":"content_block_stop","index":0}

data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2,"service_tier":"standard","cache_creation_input_tokens":11}}

data: {"type":"message_stop"}

"#;
    let db = Sqlite::memory()?;
    let recorder = Recorder::new(Arc::new(db.clone()), RecorderConfig::default())?;
    let transport = service_fn(|_: Request<Body>| async {
        Response::builder()
            .header(header::CONTENT_TYPE, "text/event-stream")
            .body(Full::new(Bytes::from_static(SSE)))
    });
    let client = ClientLayer::new()
        .default_upstream(Upstream::new(
            Protocol::Messages,
            "https://example.test".parse()?,
        ))
        .layer(transport);
    let gateway = IngressLayer::new(Translator::default())
        .with_store_capture(StoreCapture::new(recorder.clone()))
        .layer(client);
    let response = gateway.oneshot(request(STREAM_REQUEST)).await?;
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = response.into_body().collect().await?.to_bytes();
    assert_eq!(recorder.shutdown().await.committed, 1);

    let query = RequestQuery::default();
    let bundles = db
        .bundles("owner", query.clone(), ReadLimits::default())
        .await?;
    let bundle = &bundles[0];
    let client_body = bundle
        .request
        .raw
        .as_ref()
        .unwrap()
        .response
        .as_ref()
        .unwrap();
    assert_eq!(client_body.bytes, bytes.as_ref());
    assert!(client_body.complete);
    let upstream_body = bundle.attempts[0]
        .raw
        .as_ref()
        .unwrap()
        .response
        .as_ref()
        .unwrap();
    assert_eq!(upstream_body.bytes, SSE);
    assert!(upstream_body.complete);
    let writes = [
        CacheWrite::new(4, Some(300)),
        CacheWrite::new(6, Some(3600)),
        CacheWrite::new(1, None),
    ];
    for event in [&bundle.request.event, &bundle.attempts[0].event] {
        assert_eq!(event.response_model.as_deref(), Some("served"));
        assert_eq!(event.usage.cache_writes, writes);
    }
    assert_eq!(
        bundle.attempts[0].event.service_tier.as_deref(),
        Some("fast")
    );
    let summaries = db.request_summaries("owner", query.clone()).await?;
    assert_eq!(summaries[0].service_tier.as_deref(), Some("fast"));
    assert_eq!(summaries[0].usage.cache_writes, writes);
    assert_eq!(
        db.usage_summary("owner", query).await?.cache_write_tokens,
        Some(11)
    );

    assert_jsonl_round_trip(&bundles).await?;
    Ok(())
}

#[tokio::test]
async fn bundle_sink_receives_native_responses_options() -> Result<(), mpx_protocol::BoxError> {
    const REPLY: &[u8] = br#"{"id":"resp_1","model":"served","status":"completed","output":[],"usage":{"input_tokens":8500,"output_tokens":200,"input_tokens_details":{"cached_tokens":500,"cache_write_tokens":7000}}}"#;
    let db = Sqlite::memory()?;
    let recorder = Recorder::new(Arc::new(db.clone()), RecorderConfig::default())?;
    let transport = service_fn(|request: Request<Body>| async {
        request.into_body().collect().await?;
        Ok::<_, mpx_protocol::BoxError>(
            Response::builder()
                .header(header::CONTENT_TYPE, "application/json")
                .body(Full::new(Bytes::from_static(REPLY)))?,
        )
    });
    let client = ClientLayer::new()
        .default_upstream(Upstream::new(
            Protocol::Passthrough,
            "https://api.openai.com".parse()?,
        ))
        .layer(transport);
    let captured = Arc::new(Mutex::new(Vec::new()));
    let evidence = Arc::clone(&captured);
    let sink_recorder = recorder.clone();
    let gateway = IngressLayer::new(Translator::default())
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
        let request = native_request("/v1/responses", "openai")?.map(|_| Full::new(Bytes::from_static(body)));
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
    let bundles = db
        .bundles("owner", RequestQuery::default(), ReadLimits::default())
        .await?;
    for hint in [
        CacheWriteHint::Uniform { seconds: 43200 },
        CacheWriteHint::Mixed,
    ] {
        assert!(bundles.iter().any(|bundle| {
            let attempt = &bundle.attempts[0];
            attempt.cache_write_hint == hint && attempt.sent_tier.as_deref() == Some("priority")
        }));
    }
    assert_jsonl_round_trip(&bundles).await?;
    Ok(())
}

#[tokio::test]
async fn retry_cache_writes_are_captured_per_attempt() -> Result<(), mpx_protocol::BoxError> {
    const FIRST: &[u8] = br#"data: {"type":"message_start","message":{"id":"first","model":"served","usage":{"input_tokens":3,"output_tokens":0,"cache_creation_input_tokens":6,"cache_creation":{"ephemeral_5m_input_tokens":0,"ephemeral_1h_input_tokens":6}}}}

data: {"type":"error","error":{"type":"overloaded_error","message":"overloaded"}}

"#;
    const SECOND: &[u8] = br#"{"id":"second","model":"served","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":2,"cache_creation_input_tokens":4,"cache_creation":{"ephemeral_5m_input_tokens":4,"ephemeral_1h_input_tokens":0}}}"#;
    let db = Sqlite::memory()?;
    let recorder = Recorder::new(Arc::new(db.clone()), RecorderConfig::default())?;
    let dispatches = Arc::new(AtomicUsize::new(0));
    let transport = service_fn(move |_: Request<Body>| {
        let first = dispatches.fetch_add(1, Relaxed) == 0;
        async move {
            let (kind, data) = if first {
                ("text/event-stream", FIRST)
            } else {
                ("application/json", SECOND)
            };
            Response::builder()
                .header(header::CONTENT_TYPE, kind)
                .header("retry-after-ms", "0")
                .body(Full::new(Bytes::from_static(data)))
        }
    });
    let client = ClientLayer::new()
        .default_upstream(Upstream::new(
            Protocol::Messages,
            "https://example.test".parse()?,
        ))
        .layer(transport);
    let gateway = IngressLayer::new(Translator::default())
        .with_store_capture(StoreCapture::new(recorder.clone()))
        .layer(client);
    let response = gateway.oneshot(request(REQUEST)).await?;
    assert_eq!(response.status(), StatusCode::OK);
    response.into_body().collect().await?;
    assert_eq!(recorder.shutdown().await.committed, 1);
    let bundles = db
        .bundles("owner", RequestQuery::default(), ReadLimits::default())
        .await?;
    let [bundle] = bundles.as_slice() else {
        panic!("expected one request")
    };
    let [first, second] = bundle.attempts.as_slice() else {
        panic!("expected two attempts")
    };
    assert_eq!(
        first.event.usage.cache_writes,
        [
            CacheWrite::new(0, Some(300)),
            CacheWrite::new(6, Some(3600))
        ]
    );
    assert_eq!(
        second.event.usage.cache_writes,
        [
            CacheWrite::new(4, Some(300)),
            CacheWrite::new(0, Some(3600))
        ]
    );
    assert_eq!(first.event.outcome, Outcome::Error);
    assert_eq!(second.event.outcome, Outcome::Complete);
    Ok(())
}

#[tokio::test]
async fn captures_outbound_cache_lifetimes_without_raw_bodies() -> Result<(), mpx_protocol::BoxError>
{
    const REPLY: &[u8] = br#"{"id":"msg_1","type":"message","role":"assistant","model":"served","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":4,"output_tokens":20,"cache_creation_input_tokens":24806}}"#;
    let db = Sqlite::memory()?;
    let recorder = Recorder::new(Arc::new(db.clone()), RecorderConfig::default())?;
    let transport = service_fn(|_: Request<Body>| async {
        Response::builder()
            .header(header::CONTENT_TYPE, "application/json")
            .body(Full::new(Bytes::from_static(REPLY)))
    });
    let client = ClientLayer::new()
        .default_upstream(Upstream::new(
            Protocol::Messages,
            "https://api.anthropic.com".parse()?,
        ))
        .layer(transport);
    let gateway = IngressLayer::new(Translator::default())
        .with_store_capture(StoreCapture::new(recorder.clone()).with_limits(1, 1))
        .layer(client);
    let hour = serde_json::json!({"type": "ephemeral", "ttl": "1h"});
    let five_minutes = serde_json::json!({"type": "ephemeral", "ttl": "5m"});
    let default = serde_json::json!({"type": "ephemeral"});
    let cases = [
        (
            "one-hour",
            &hour,
            &hour,
            CacheWriteHint::Uniform { seconds: 3600 },
        ),
        (
            "five-minute",
            &default,
            &five_minutes,
            CacheWriteHint::Uniform { seconds: 300 },
        ),
        ("mixed", &hour, &default, CacheWriteHint::Mixed),
    ];
    for (model, system_control, message_control, _) in cases {
        let body = serde_json::json!({
            "model": model,
            "max_tokens": 32,
            "system": [{"type": "text", "text": "Policy", "cache_control": system_control}],
            "messages": [{
                "role": "user",
                "content": [{"type": "text", "text": "Hi", "cache_control": message_control}],
            }],
        });
        let mut request = request(b"").map(|_| Full::new(Bytes::from(body.to_string())));
        *request.uri_mut() = "/v1/messages".parse()?;
        let response = gateway.clone().oneshot(request).await?;
        assert_eq!(response.status(), StatusCode::OK);
        response.into_body().collect().await?;
    }
    assert_eq!(recorder.shutdown().await.committed, 3);
    let bundles = db
        .bundles("owner", RequestQuery::default(), ReadLimits::default())
        .await?;
    for (model, _, _, hint) in cases {
        let bundle = bundles
            .iter()
            .find(|bundle| bundle.request.event.model.as_deref() == Some(model))
            .unwrap();
        assert_eq!(
            bundle.attempts[0].event.usage.cache_writes,
            [CacheWrite::new(24_806, None)],
            "{model}",
        );
        assert_eq!(bundle.attempts[0].cache_write_hint, hint, "{model}");
        assert!(bundle.attempts[0].raw.is_none(), "{model}");
    }
    Ok(())
}

async fn assert_jsonl_round_trip(bundles: &[Bundle]) -> mpx_store::Result<()> {
    let mut jsonl = Vec::new();
    for bundle in bundles {
        mpx_store::write_bundle(&mut jsonl, bundle)?;
    }
    let copy = Sqlite::memory()?;
    mpx_store::import_jsonl(&copy, "owner", &mut jsonl.as_slice()).await?;
    assert_eq!(
        copy.bundles("owner", RequestQuery::default(), ReadLimits::default())
            .await?,
        bundles
    );
    Ok(())
}

fn scope() -> ConversationKey {
    ConversationKey {
        owner: "owner".into(),
        conversation: "conversation".into(),
    }
}

fn request(raw: &'static [u8]) -> Request<Full<Bytes>> {
    request_with_body(Bytes::from_static(raw))
}

fn request_with_body(raw: Bytes) -> Request<Full<Bytes>> {
    let mut request = Request::post("/v1/chat/completions")
        .header(header::AUTHORIZATION, "outside-allowlist")
        .header(
            "traceparent",
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
        )
        .body(Full::new(raw))
        .unwrap();
    request.extensions_mut().insert(CaptureScope {
        owner: "owner".into(),
        conversation: Some(scope()),
    });
    request
}

#[tokio::test]
async fn session_ids_group_captured_requests() -> Result<(), mpx_protocol::BoxError> {
    let db = Sqlite::memory()?;
    let recorder = Recorder::new(Arc::new(db.clone()), RecorderConfig::default())?;
    let gateway = IngressLayer::new(Translator::default())
        .with_store_capture(StoreCapture::new(recorder.clone()))
        .layer(service_fn(|_: Request<ModelRequest>| async {
            let response = ModelResponse::builder()
                .id("c1")
                .model("example")
                .content(vec![ContentBlock::text("reply")])
                .stop_reason(StopReason::EndTurn)
                .build();
            Ok::<_, Infallible>(Response::new(ModelResponseBody::Complete(response)))
        }));
    let session_scope = CaptureScope {
        owner: "owner".into(),
        conversation: None,
    };
    let mut from_header = request(REQUEST);
    from_header
        .headers_mut()
        .insert("x-session-id", "session-1".parse()?);
    from_header.extensions_mut().insert(session_scope.clone());
    let mut from_body =
        request(br#"{"model":"example","messages":[],"metadata":{"session_id":"session-1"}}"#);
    from_body.extensions_mut().insert(session_scope.clone());
    let mut from_responses = request(
        br#"{"model":"example","input":"hello","client_metadata":{"session_id":"session-1"}}"#,
    );
    *from_responses.uri_mut() = "/v1/responses".parse()?;
    from_responses
        .headers_mut()
        .insert("session-id", "session-1".parse()?);
    from_responses
        .headers_mut()
        .insert("thread-id", "thread-1".parse()?);
    from_responses
        .extensions_mut()
        .insert(session_scope.clone());
    let mut explicit = request(REQUEST);
    explicit
        .headers_mut()
        .insert("x-session-id", "session-1".parse()?);
    let mut local = Request::get("/v1/models")
        .header("session-id", "session-1")
        .body(Full::new(Bytes::new()))?;
    local.extensions_mut().insert(session_scope);
    for request in [from_header, from_body, from_responses, explicit, local] {
        let response = gateway.clone().oneshot(request).await?;
        assert_eq!(response.status(), StatusCode::OK);
        let _ = response.into_body().collect().await?;
    }
    assert_eq!(recorder.shutdown().await.committed, 5);

    let key = ConversationKey::from_session("owner", "session-1").unwrap();
    assert_eq!(key.conversation, "session-1");
    let bundles = db
        .bundles("owner", RequestQuery::default(), ReadLimits::default())
        .await?;
    let mut session_calls = 0;
    for bundle in bundles {
        match bundle.request.event.operation.as_deref() {
            Some("list_models") => {
                assert_eq!(bundle.request.conversation.as_ref(), Some(&key));
                assert!(bundle.call.is_none());
            }
            Some("generate") if bundle.request.conversation.as_ref() == Some(&key) => {
                let call = bundle.call.unwrap();
                assert_eq!(call.request.session_id.as_deref(), Some("session-1"));
                session_calls += 1;
            }
            Some("generate") => {
                assert_eq!(bundle.request.conversation, Some(scope()));
                assert!(bundle.call.is_some());
            }
            operation => panic!("unexpected operation: {operation:?}"),
        }
    }
    assert_eq!(session_calls, 3);
    assert_eq!(db.conversations("owner", None, 10).await?.len(), 2);
    Ok(())
}

#[tokio::test]
async fn retried_requests_preserve_capture_metadata_and_round_trip()
-> Result<(), mpx_protocol::BoxError> {
    const RETRY_REPLY: &[u8] = b"{ \"error\": { \"message\": \"provider-private\" } }\n";
    let db = Sqlite::memory()?;
    let recorder = Recorder::new(Arc::new(db.clone()), RecorderConfig::default())?;
    let dispatches = Arc::new(Mutex::new(Vec::new()));
    let reported_dispatches = Arc::clone(&dispatches);
    let transport = service_fn(move |upstream: Request<Body>| {
        let dispatches = Arc::clone(&reported_dispatches);
        async move {
            let bytes = upstream.into_body().collect().await?.to_bytes();
            let request: serde_json::Value = serde_json::from_slice(&bytes)?;
            assert_eq!(request["messages"][0]["content"], "provider-prompt");
            let ordinal = {
                let mut dispatches = dispatches.lock().unwrap();
                dispatches.push(bytes);
                dispatches.len() - 1
            };
            let (status, body) = if ordinal == 0 {
                (StatusCode::TOO_MANY_REQUESTS, RETRY_REPLY)
            } else {
                (StatusCode::OK, REPLY)
            };
            Ok::<_, mpx_protocol::BoxError>(
                Response::builder()
                    .status(status)
                    .header("retry-after-ms", "0")
                    .body(Full::new(Bytes::from_static(body)))?,
            )
        }
    });
    let client = ClientLayer::new()
        .default_upstream(Upstream::new(
            Protocol::ChatCompletions,
            "https://example.test".parse()?,
        ))
        .layer(transport);
    let upstream = service_fn(move |mut request: Request<ModelRequest>| {
        request.body_mut().messages[0] = Message::text(Role::User, "provider-prompt");
        client.clone().oneshot(request)
    });
    let gateway = IngressLayer::new(Translator::default())
        .with_store_capture(StoreCapture::new(recorder.clone()))
        .layer(upstream);
    let response = gateway.oneshot(request(REQUEST)).await?;
    assert_eq!(response.status(), StatusCode::OK);
    let response_bytes = response.into_body().collect().await?.to_bytes();
    assert_eq!(response_bytes.as_ref(), REPLY);
    assert_eq!(recorder.shutdown().await.committed, 1);

    let query = RequestQuery::default();
    let bundles = db
        .bundles("owner", query.clone(), ReadLimits::default())
        .await?;
    let [bundle] = bundles.as_slice() else {
        panic!("expected one captured request");
    };
    let (request, attempts) = db
        .request("owner", &bundle.request.request_id)
        .await?
        .unwrap();
    assert_eq!(attempts, bundle.attempts);
    assert_eq!(attempts.len(), 2);
    assert_eq!(request, bundle.request);
    assert_retry_metadata(&request, &attempts);
    let rows = serde_json::to_string(&db.requests("owner", query).await?)?;
    for secret in [
        "private-prompt",
        "private-answer",
        "outside-allowlist",
        "provider-private",
    ] {
        assert!(!rows.contains(secret), "captured {secret}");
    }
    assert!(!serde_json::to_string(&attempts)?.contains("outside-allowlist"));
    let raw = request.raw.unwrap();
    assert_eq!(raw.request.unwrap().bytes, REQUEST);
    assert_eq!(raw.response.unwrap().bytes, response_bytes.as_ref());
    let dispatches = dispatches.lock().unwrap().clone();
    assert_eq!(dispatches.len(), 2);
    for ((attempt, dispatch), reply) in attempts.iter().zip(dispatches).zip([RETRY_REPLY, REPLY]) {
        let raw = attempt.raw.as_ref().unwrap();
        let request = raw.request.as_ref().unwrap();
        assert_eq!(request.bytes, dispatch.as_ref());
        assert!(request.complete);
        let response = raw.response.as_ref().unwrap();
        assert_eq!(response.bytes, reply);
        assert!(response.complete);
    }
    assert_eq!(
        bundle.call.as_ref().unwrap().request.messages,
        [Message::text(Role::User, "private-prompt")]
    );

    assert_eq!(
        db.call(&scope(), &request.request_id, ReadLimits::default())
            .await?,
        bundle.call
    );

    assert_jsonl_round_trip(&bundles).await?;
    Ok(())
}

fn assert_retry_metadata(request: &RequestLog, attempts: &[AttemptLog]) {
    assert_eq!(request.event.http.status, Some(200));
    assert_eq!(request.event.outcome, Outcome::Complete);
    assert_eq!(request.event.usage.output_tokens, Some(2));
    let trace = request.event.trace.unwrap();
    assert_eq!(
        trace.trace_id,
        0x4bf9_2f35_77b3_4da6_a3ce_929d_0e0e_4736_u128.to_be_bytes()
    );
    assert_eq!(trace.flags, 1);
    assert_eq!(trace.span_id, None);
    assert_eq!(attempts[0].event.outcome, Outcome::Error);
    assert_eq!(attempts[0].event.http.status, Some(429));
    assert_eq!(attempts[1].event.outcome, Outcome::Complete);
    assert!(
        attempts
            .iter()
            .all(|attempt| attempt.event.trace == Some(trace))
    );
}

#[tokio::test]
async fn rejected_requests_capture_http_bodies() -> Result<(), mpx_protocol::BoxError> {
    let db = Sqlite::memory()?;
    let recorder = Recorder::new(Arc::new(db.clone()), RecorderConfig::default())?;
    let gateway = IngressLayer::new(Translator::default())
        .with_store_capture(StoreCapture::new(recorder.clone()))
        .layer(service_fn(|_: Request<ModelRequest>| async {
            Err::<Response<ModelResponseBody>, _>(std::io::Error::other(
                "malformed JSON was dispatched",
            ))
        }));

    let invalid = b"not JSON: \xff";
    let malformed = gateway.oneshot(request(invalid)).await?;
    assert_eq!(malformed.status(), StatusCode::BAD_REQUEST);
    let error_body = malformed.into_body().collect().await?.to_bytes();
    assert_eq!(recorder.shutdown().await.committed, 1);
    let logs = db.requests("owner", RequestQuery::default()).await?;
    let [rejected] = logs.as_slice() else {
        panic!("expected one rejected request");
    };
    assert_eq!(rejected.event.http.status, Some(400));
    let (rejected, attempts) = db.request("owner", &rejected.request_id).await?.unwrap();
    assert_eq!(attempts, [] as [AttemptLog; 0]);
    let raw = rejected.raw.unwrap();
    let request_body = raw.request.unwrap();
    assert_eq!(request_body.bytes, invalid);
    assert!(request_body.complete);
    assert_eq!(raw.response.unwrap().bytes, error_body.as_ref());
    Ok(())
}

#[tokio::test]
async fn buffered_upstream_preserves_client_streaming_and_explicit_zero_usage()
-> Result<(), mpx_protocol::BoxError> {
    const OUTPUT: &[u8] = br#"{
        "id": "c1",
        "model": "example",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "completion_tokens_details": {"reasoning_tokens": 0}
        }
    }"#;

    let db = Sqlite::memory()?;
    let recorder = Recorder::new(Arc::new(db.clone()), RecorderConfig::default())?;
    let transport = service_fn(|_: Request<Body>| async {
        Ok::<_, Infallible>(Response::new(Full::new(Bytes::from_static(OUTPUT))))
    });
    let client = ClientLayer::new()
        .default_upstream(Upstream::new(
            Protocol::ChatCompletions,
            "https://example.test".parse()?,
        ))
        .layer(transport);
    let gateway = IngressLayer::new(Translator::default())
        .with_store_capture(StoreCapture::new(recorder.clone()))
        .layer(client);

    let reply = gateway.oneshot(request(STREAM_REQUEST)).await?;
    assert_eq!(reply.status(), StatusCode::OK);
    assert_eq!(reply.headers()[header::CONTENT_TYPE], "text/event-stream");
    let _ = reply.into_body().collect().await?;
    assert_eq!(recorder.shutdown().await.committed, 1);
    let log = &db.requests("owner", RequestQuery::default()).await?[0];
    assert!(log.event.streaming);
    let (_, attempts) = db.request("owner", &log.request_id).await?.unwrap();
    for usage in [&log.event.usage, &attempts[0].event.usage] {
        assert_eq!(usage.cached_input_tokens, Some(0));
        assert_eq!(usage.reported_cache_writes(), Some(0));
        assert_eq!(usage.reasoning_tokens, Some(0));
    }
    Ok(())
}

#[tokio::test]
async fn buffered_encoding_failure_keeps_partial_response_and_error()
-> Result<(), mpx_protocol::BoxError> {
    let db = Sqlite::memory()?;
    let recorder = Recorder::new(Arc::new(db.clone()), RecorderConfig::default())?;
    let service = service_fn(|_: Request<ModelRequest>| async {
        let reply = ModelResponse::builder()
            .id("large")
            .model("example")
            .content(vec![
                ContentBlock::text("first"),
                ContentBlock::text("x".repeat(2048)),
            ])
            .build();
        let stream = EventStream::from_events(reply.into_stream_events());
        Ok::<_, Infallible>(Response::new(ModelResponseBody::Stream(stream)))
    });
    let gateway = IngressLayer::new(Translator::builder().max_response_bytes(1024).build())
        .with_store_capture(StoreCapture::new(recorder.clone()))
        .layer(service);

    let reply = gateway.oneshot(request(REQUEST)).await?;
    assert_eq!(reply.status(), StatusCode::BAD_GATEWAY);
    let body = reply.into_body().collect().await?.to_bytes();
    let body: serde_json::Value = serde_json::from_slice(&body)?;
    assert_eq!(recorder.shutdown().await.committed, 1);
    let log = &db.requests("owner", RequestQuery::default()).await?[0];
    let call = db
        .call(&scope(), &log.request_id, ReadLimits::default())
        .await?
        .unwrap();
    let CallOutcome::Interrupted {
        partial: Some(response),
        error: Some(error),
    } = call.outcome
    else {
        panic!("expected a partial response with its encoding error");
    };
    assert_eq!(response.stop_reason, StopReason::Incomplete);
    assert_eq!(response.content[0], ContentBlock::text("first"));
    assert_eq!(error.kind, ApiErrorKind::BadResponse);
    assert_eq!(
        body["error"]["message"].as_str(),
        Some(error.message.as_str())
    );
    Ok(())
}

#[tokio::test]
async fn stream_completion_interruption_and_unpolled_drop_finalize_once()
-> Result<(), mpx_protocol::BoxError> {
    let db = Sqlite::memory()?;
    let recorder = Recorder::new(Arc::new(db.clone()), RecorderConfig::default())?;
    let dispatches = Arc::new(AtomicUsize::new(0));
    let transport = service_fn(move |_: Request<Body>| {
        let index = dispatches.fetch_add(1, Relaxed);
        async move {
            let frames = if index == 1 {
                &STREAM[..STREAM.iter().position(|&byte| byte == b'\n').unwrap() + 2]
            } else {
                STREAM
            };
            let mut response = Response::new(Full::new(Bytes::from_static(frames)));
            response
                .headers_mut()
                .insert(header::CONTENT_TYPE, "text/event-stream".parse().unwrap());
            Ok::<_, Infallible>(response)
        }
    });
    let client = ClientLayer::new()
        .default_upstream(Upstream::new(
            Protocol::ChatCompletions,
            "https://example.test".parse()?,
        ))
        .layer(transport);
    let gateway = IngressLayer::new(Translator::default())
        .with_store_capture(StoreCapture::new(recorder.clone()))
        .layer(client);
    let answer = gateway.clone().oneshot(request(STREAM_REQUEST)).await?;
    let _ = answer.into_body().collect().await?;
    let partial = gateway.clone().oneshot(request(STREAM_REQUEST)).await?;
    let _ = partial.into_body().collect().await;
    drop(gateway.oneshot(request(STREAM_REQUEST)).await?);

    assert_eq!(recorder.shutdown().await.committed, 3);
    let committed = db.requests("owner", RequestQuery::default()).await?;
    assert_eq!(committed[0].event.outcome, Outcome::Interrupted);
    assert_eq!(committed[1].event.error.as_deref(), Some("interrupted"));
    assert_eq!(committed[2].event.outcome, Outcome::Complete);
    assert_eq!(committed[0].event.time_to_first_token_ns, None);
    assert_eq!(committed[1].event.time_per_output_token_ns, None);
    let complete = &committed[2];
    let (_, attempts) = db.request("owner", &complete.request_id).await?.unwrap();
    for event in [&complete.event, &attempts[0].event] {
        let token = event
            .time_to_first_token_ns
            .expect("expected first-token timing");
        assert!(token <= event.duration_ns);
        assert_eq!(event.usage.output_tokens, Some(3));
        let expected = (event.duration_ns - token) / 2;
        assert_eq!(event.time_per_output_token_ns, Some(expected));
    }
    let snapshot = db.conversation(&scope(), ReadLimits::default()).await?;
    assert_eq!(snapshot.nodes.len(), 1);
    let outcomes: Vec<_> = committed
        .iter()
        .map(|log| snapshot.call(&log.request_id).unwrap().unwrap().outcome)
        .collect();
    assert!(matches!(
        &outcomes[0],
        CallOutcome::Interrupted {
            partial: None,
            error: None
        }
    ));
    assert!(matches!(&outcomes[1],
        CallOutcome::Interrupted { partial: Some(response), error: Some(error) }
            if error.kind == ApiErrorKind::Interrupted
                && response.stop_reason == StopReason::Incomplete
                && response.content.iter().any(|block| matches!(block,
                    ContentBlock::Text { text, .. } if text == "ok"))
    ));
    assert!(matches!(&outcomes[2], CallOutcome::Complete { .. }));
    let (_, partial_attempts) = db
        .request("owner", &committed[1].request_id)
        .await?
        .unwrap();
    let upstream_prefix = &STREAM[..STREAM.iter().position(|&byte| byte == b'\n').unwrap() + 2];
    let upstream_body = partial_attempts
        .last()
        .unwrap()
        .raw
        .as_ref()
        .unwrap()
        .response
        .as_ref()
        .unwrap();
    assert_eq!(upstream_body.bytes, upstream_prefix);
    let (unpolled, _) = db
        .request("owner", &committed[0].request_id)
        .await?
        .unwrap();
    let unpolled = unpolled.raw.unwrap().response.unwrap();
    assert!(!unpolled.complete);
    assert_eq!(unpolled.bytes, [] as [u8; 0]);
    Ok(())
}

#[tokio::test]
async fn multipart_passthrough_retains_bytes_and_boundary() -> Result<(), mpx_protocol::BoxError> {
    const CONTENT_TYPE: &str = "multipart/mixed; boundary=\"mpx-test\"";
    const MULTIPART: &[u8] = b"--mpx-test\r\nContent-Type: text/plain\r\n\r\nhello\r\n--mpx-test\r\nContent-Type: application/octet-stream\r\n\r\n\0\xff\r\n--mpx-test--\r\n";
    let db = Sqlite::memory()?;
    let recorder = Recorder::new(Arc::new(db.clone()), RecorderConfig::default())?;
    let translator = Translator::builder()
        .routes(vec![Route::new(|parts| {
            (parts.method == Method::POST && parts.uri.path() == "/files").then(|| {
                Endpoint::passthrough(
                    Protocol::Messages,
                    Method::POST,
                    PathAndQuery::from_static("/v1/files"),
                )
                .unwrap()
            })
        })])
        .build();
    let upstream = UpstreamService::new(
        service_fn(|_: Request<Body>| async {
            Response::builder()
                .header(header::CONTENT_TYPE, CONTENT_TYPE)
                .body(Full::new(Bytes::from_static(MULTIPART)))
        }),
        translator.clone(),
    )
    .default_upstream(Upstream::new(
        Protocol::Messages,
        "https://example.test".parse()?,
    ));
    let gateway = IngressLayer::new(translator)
        .with_store_capture(StoreCapture::new(recorder.clone()))
        .layer(upstream);
    let mut request = Request::post("/files").body(Full::new(Bytes::new()))?;
    request.extensions_mut().insert(CaptureScope {
        owner: "owner".into(),
        conversation: None,
    });

    let response = gateway.oneshot(request).await?;
    assert_eq!(response.headers()[header::CONTENT_TYPE], CONTENT_TYPE);
    assert_eq!(
        response.into_body().collect().await?.to_bytes().as_ref(),
        MULTIPART
    );
    assert_eq!(recorder.shutdown().await.committed, 1);
    let bundles = db
        .bundles("owner", RequestQuery::default(), ReadLimits::default())
        .await?;
    let bundle = &bundles[0];
    let attempt = &bundle.attempts[0];
    for (event, raw) in [
        (&bundle.request.event, &bundle.request.raw),
        (&attempt.event, &attempt.raw),
    ] {
        assert_eq!(event.http.response_content_types, [CONTENT_TYPE]);
        let body = raw.as_ref().unwrap().response.as_ref().unwrap();
        assert_eq!(body.bytes, MULTIPART);
        assert!(body.complete);
    }
    Ok(())
}

#[tokio::test]
async fn concurrent_exchanges_share_the_capture_budget() -> Result<(), mpx_protocol::BoxError> {
    let db = Sqlite::memory()?;
    let recorder = Recorder::new(Arc::new(db.clone()), RecorderConfig::default())?;
    let transport = service_fn(|_: Request<Body>| async {
        Ok::<_, Infallible>(Response::new(Full::new(Bytes::from_static(REPLY))))
    });
    let client = ClientLayer::new()
        .default_upstream(Upstream::new(
            Protocol::ChatCompletions,
            "https://example.test".parse()?,
        ))
        .layer(transport);
    let gateway = IngressLayer::new(Translator::default())
        .with_store_capture(StoreCapture::new(recorder.clone()).with_limits(8192, 8192))
        .layer(client);

    // Keep all four exchanges open while both requests have reached the upstream.
    let responses = tokio::try_join!(
        gateway.clone().oneshot(request(REQUEST)),
        gateway.oneshot(request(REQUEST)),
    )?;
    for response in <[_; 2]>::from(responses) {
        assert_eq!(response.status(), StatusCode::OK);
        response.into_body().collect().await?;
    }
    assert_eq!(recorder.shutdown().await.committed, 2);
    let bundles = db
        .bundles("owner", RequestQuery::default(), ReadLimits::default())
        .await?;
    assert_eq!(bundles.len(), 2);
    for bundle in bundles {
        assert!(bundle.call.is_some());
        for raw in [bundle.request.raw.as_ref(), bundle.attempts[0].raw.as_ref()] {
            let exchange = raw.unwrap();
            assert_eq!(exchange.request.as_ref().unwrap().bytes, REQUEST);
            assert_eq!(exchange.response.as_ref().unwrap().bytes, REPLY);
        }
    }
    Ok(())
}

#[tokio::test]
async fn capture_retains_requests_at_the_gateway_body_limit() -> Result<(), mpx_protocol::BoxError>
{
    const BODY_LIMIT: usize = 16 * 1024 * 1024;
    let prefix = br#"{"model":"example","messages":[{"role":"user","content":""#;
    let suffix = br#""}]}"#;
    let mut body = Vec::with_capacity(BODY_LIMIT);
    body.extend_from_slice(prefix);
    body.resize(BODY_LIMIT - suffix.len(), b'x');
    body.extend_from_slice(suffix);
    let body = Bytes::from(body);

    let db = Sqlite::memory()?;
    let recorder = Recorder::new(Arc::new(db.clone()), RecorderConfig::default())?;
    let transport = service_fn(|_: Request<Body>| async {
        Ok::<_, Infallible>(Response::new(Full::new(Bytes::from_static(REPLY))))
    });
    let client = ClientLayer::new()
        .default_upstream(Upstream::new(
            Protocol::ChatCompletions,
            "https://example.test".parse()?,
        ))
        .layer(transport);
    let gateway = IngressLayer::new(Translator::default())
        .with_store_capture(StoreCapture::new(recorder.clone()))
        .layer(client);

    let response = gateway.oneshot(request_with_body(body.clone())).await?;
    assert_eq!(response.status(), StatusCode::OK);
    response.into_body().collect().await?;
    assert_eq!(recorder.shutdown().await.committed, 1);
    let mut bundles = db
        .bundles("owner", RequestQuery::default(), ReadLimits::default())
        .await?;
    let bundle = bundles.pop().unwrap();
    assert!(bundle.call.is_some());
    for raw in [bundle.request.raw.as_ref(), bundle.attempts[0].raw.as_ref()] {
        let captured = raw.unwrap().request.as_ref().unwrap();
        assert!(captured.complete);
        assert!(captured.bytes == body.as_ref());
    }
    let counted = db
        .fold_session_attempt_requests("owner", "conversation", 0, |count, capture| {
            let (_, request) = capture.read()?;
            assert_eq!(request.bytes.len(), BODY_LIMIT);
            *count += 1;
            Ok(())
        })
        .await?;
    assert_eq!(counted, 1);
    Ok(())
}

#[tokio::test]
async fn raw_size_limit_keeps_attempt_metadata_and_normalized_call()
-> Result<(), mpx_protocol::BoxError> {
    let db = Sqlite::memory()?;
    let recorder = Recorder::new(Arc::new(db.clone()), RecorderConfig::default())?;
    let transport = service_fn(|_: Request<Body>| async {
        let mut response = vec![b' '; 4096];
        response.extend_from_slice(REPLY);
        Ok::<_, Infallible>(Response::new(Full::new(Bytes::from(response))))
    });
    let client = ClientLayer::new()
        .default_upstream(Upstream::new(
            Protocol::ChatCompletions,
            "https://example.test".parse()?,
        ))
        .layer(transport);
    let gateway = IngressLayer::new(Translator::default())
        .with_store_capture(StoreCapture::new(recorder.clone()).with_limits(2048, 4096))
        .layer(client);

    let reply = gateway.oneshot(request(REQUEST)).await?;
    assert_eq!(reply.status(), StatusCode::OK);
    let body = reply.into_body().collect().await?.to_bytes();
    assert_eq!(&body[4096..], REPLY);
    assert_eq!(recorder.shutdown().await.committed, 1);
    let bundles = db
        .bundles("owner", RequestQuery::default(), ReadLimits::default())
        .await?;
    let bundle = &bundles[0];
    assert!(bundle.call.is_some());
    assert!(bundle.request.raw.is_none());
    assert_eq!(bundle.request.raw_omission.as_deref(), Some("size_limit"));
    let attempt = &bundle.attempts[0];
    assert_eq!(attempt.event.outcome, Outcome::Complete);
    assert!(attempt.raw.is_none());
    assert_eq!(attempt.raw_omission.as_deref(), Some("size_limit"));
    Ok(())
}

#[tokio::test]
async fn stream_transcript_limit_keeps_response_and_metadata() -> Result<(), mpx_protocol::BoxError>
{
    let db = Sqlite::memory()?;
    let recorder = Recorder::new(Arc::new(db.clone()), RecorderConfig::default())?;
    let service = service_fn(|_: Request<ModelRequest>| async {
        let reply = ModelResponse::builder()
            .id("large")
            .model("example")
            .content(vec![ContentBlock::text("x".repeat(4096))])
            .build();
        let stream = EventStream::from_events(reply.into_stream_events());
        Ok::<_, Infallible>(Response::new(ModelResponseBody::Stream(stream)))
    });
    let gateway = IngressLayer::new(Translator::default())
        .with_store_capture(StoreCapture::new(recorder.clone()).with_limits(2048, 8192))
        .layer(service);

    let reply = gateway.oneshot(request(STREAM_REQUEST)).await?;
    let bytes = reply.into_body().collect().await?.to_bytes();
    assert!(
        bytes
            .windows(4096)
            .any(|chunk| chunk.iter().all(|&byte| byte == b'x'))
    );
    assert_eq!(recorder.shutdown().await.committed, 1);
    let bundles = db
        .bundles("owner", RequestQuery::default(), ReadLimits::default())
        .await?;
    let bundle = &bundles[0];
    assert_eq!(bundle.request.event.outcome, Outcome::Complete);
    assert_eq!(
        bundle.request.transcript_omission.as_deref(),
        Some("size_limit")
    );
    assert!(bundle.call.is_none());
    Ok(())
}

#[tokio::test]
async fn empty_stream_blocks_do_not_record_first_token() -> Result<(), mpx_protocol::BoxError> {
    let db = Sqlite::memory()?;
    let recorder = Recorder::new(Arc::new(db.clone()), RecorderConfig::default())?;
    let service = service_fn(|_: Request<ModelRequest>| async {
        let events = EventStream::from_events(vec![
            StreamEvent::MessageStart {
                id: "empty".into(),
                model: "example".into(),
                extra: None,
            },
            StreamEvent::BlockStart {
                index: 0,
                block: ContentBlock::text(""),
            },
            StreamEvent::BlockStop { index: 0 },
            StreamEvent::Ping,
            StreamEvent::MessageStop {
                stop_reason: StopReason::EndTurn,
            },
        ]);
        Ok::<_, Infallible>(Response::new(ModelResponseBody::Stream(events)))
    });
    let gateway = IngressLayer::new(Translator::default())
        .with_store_capture(StoreCapture::new(recorder.clone()))
        .layer(service);
    let reply = gateway.oneshot(request(STREAM_REQUEST)).await?;
    let _ = reply.into_body().collect().await?;
    assert_eq!(recorder.shutdown().await.committed, 1);
    let logs = db.requests("owner", RequestQuery::default()).await?;
    assert_eq!(logs[0].event.time_to_first_token_ns, None);
    assert_eq!(logs[0].event.time_per_output_token_ns, None);
    Ok(())
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn native_usage_forwards_original_frames() -> Result<(), mpx_protocol::BoxError> {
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
    let oversized = [
        PARTIAL.split(|byte| *byte == b'\n').next().unwrap(),
        b"\n\n: ",
        &[b'x'; 512],
        b"\n\n",
    ]
    .concat();
    for (provider, reply, content_type, expected, partial, cancel, error) in [
        (
            "anthropic",
            MESSAGES,
            "application/json",
            (3, 0),
            false,
            false,
            None,
        ),
        (
            "openai",
            RESPONSES,
            "text/event-stream",
            (4, 5),
            false,
            false,
            None,
        ),
        (
            "anthropic",
            PARTIAL,
            "text/event-stream",
            (3, 0),
            true,
            false,
            None,
        ),
        (
            "anthropic",
            PARTIAL,
            "text/event-stream",
            (3, 0),
            true,
            true,
            None,
        ),
        (
            "anthropic",
            FAILED,
            "text/event-stream",
            (3, 0),
            true,
            false,
            Some(ApiErrorKind::Overloaded),
        ),
        (
            "anthropic",
            oversized.as_slice(),
            "text/event-stream",
            (3, 0),
            true,
            false,
            None,
        ),
    ] {
        let reply = Bytes::copy_from_slice(reply);
        let route = if provider == "openai" {
            "/v1/responses"
        } else {
            "/v1/messages"
        };
        let db = Sqlite::memory()?;
        let recorder = Recorder::new(Arc::new(db.clone()), RecorderConfig::default())?;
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
        let client = ClientLayer::new()
            .with_translator(translator.clone())
            .default_upstream(Upstream::new(
                Protocol::Passthrough,
                "https://example.test".parse()?,
            ))
            .layer(transport);
        let gateway = IngressLayer::new(translator)
            .with_store_capture(StoreCapture::new(recorder.clone()).with_limits(1, 1))
            .layer(client);
        let request = native_request(route, provider)?;
        let response = gateway.oneshot(request).await?;
        assert_eq!(response.status(), StatusCode::OK);
        let actual = read_native_reply(response.into_body(), cancel).await?;
        if cancel {
            assert!(reply.starts_with(&actual));
        } else {
            assert_eq!(actual, reply);
        }
        assert_eq!(recorder.shutdown().await.committed, 1);
        let bundles = db
            .bundles("owner", RequestQuery::default(), ReadLimits::default())
            .await?;
        let request = &bundles[0].request.event;
        let attempt = &bundles[0].attempts[0];
        assert!(attempt.raw.is_none());
        assert_eq!(attempt.event.http.status, Some(200));
        assert_eq!(
            attempt.event.error.as_deref(),
            error.map(ApiErrorKind::as_str)
        );
        assert_eq!(
            attempt.event.outcome,
            if error.is_some() {
                Outcome::Error
            } else if cancel {
                Outcome::Interrupted
            } else {
                Outcome::Complete
            }
        );
        assert_eq!(request.http.status, Some(200));
        assert_eq!(request.error, attempt.event.error);
        assert_eq!(request.outcome, attempt.event.outcome);
        assert_eq!(attempt.event.model.as_deref(), Some("submitted"));
        assert_eq!(attempt.event.response_model.as_deref(), Some("served"));
        assert_eq!(attempt.event.usage.input_tokens, Some(expected.0));
        assert_eq!(attempt.event.usage.output_tokens, Some(expected.1));
        assert_eq!(attempt.usage_incomplete, partial);
    }
    Ok(())
}

fn native_request(route: &str, provider: &str) -> Result<Request<Full<Bytes>>, http::Error> {
    let mut request =
        Request::post(route).body(Full::new(Bytes::from_static(br#"{"model":"submitted"}"#)))?;
    request
        .extensions_mut()
        .insert(Endpoint::from(Protocol::Passthrough));
    request
        .extensions_mut()
        .insert(CaptureProvider(provider.into()));
    request.extensions_mut().insert(CaptureScope {
        owner: "owner".into(),
        conversation: Some(scope()),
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
