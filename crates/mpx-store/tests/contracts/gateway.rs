//! Capture flows through the public Tower integration.

use mpx_tower::transport::Body;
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
use mpx_graph::{CallKind, CallOutcome};
use mpx_protocol::{
    ApiErrorKind, CacheWrite, CacheWriteHint, ContentBlock, Endpoint, EventStream, Message,
    ModelRequest, ModelResponse, ModelResponseBody, Protocol, Role, Route, StopReason, StreamEvent,
    Translator,
};
use mpx_store::{
    AttemptLog, ConversationKey, Outcome, Recorder, RecorderConfig, RequestLog, RequestQuery,
    Sqlite, StoreBackend, StreamEnd,
};
use mpx_tower::{CaptureScope, ClientLayer, IngressLayer, StoreCapture, Upstream, UpstreamService};
use tower::{Layer, ServiceExt as _, service_fn};

mod native;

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
    let db = Sqlite::memory().await?;
    let recorder = Recorder::new(db.clone(), RecorderConfig::default())?;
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
    let response = gateway.oneshot(request(
        br#"{"model":"claude-sonnet-4-8","stream":true,"messages":[{"role":"user","content":"hi"}]}"#,
    )).await?;
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = response.into_body().collect().await?.to_bytes();
    assert_eq!(recorder.shutdown().await.committed, 1);

    let query = RequestQuery::default();
    let bundles = db.bundles("owner", query.clone()).await?;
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

    Ok(())
}

#[tokio::test]
async fn retry_cache_writes_are_captured_per_attempt() -> Result<(), mpx_protocol::BoxError> {
    const FIRST: &[u8] = br#"data: {"type":"message_start","message":{"id":"first","model":"served","usage":{"input_tokens":3,"output_tokens":0,"cache_creation_input_tokens":6,"cache_creation":{"ephemeral_5m_input_tokens":0,"ephemeral_1h_input_tokens":6}}}}

data: {"type":"error","error":{"type":"overloaded_error","message":"overloaded"}}

"#;
    const SECOND: &[u8] = br#"{"id":"second","model":"served","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":2,"cache_creation_input_tokens":4,"cache_creation":{"ephemeral_5m_input_tokens":4,"ephemeral_1h_input_tokens":0}}}"#;
    let db = Sqlite::memory().await?;
    let recorder = Recorder::new(db.clone(), RecorderConfig::default())?;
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
    let response = gateway.oneshot(request(
        br#"{"model":"claude-sonnet-4-8","messages":[{"role":"user","content":"private-prompt"}]}"#,
    )).await?;
    assert_eq!(response.status(), StatusCode::OK);
    response.into_body().collect().await?;
    assert_eq!(recorder.shutdown().await.committed, 1);
    let bundles = db.bundles("owner", RequestQuery::default()).await?;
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
    let db = Sqlite::memory().await?;
    let recorder = Recorder::new(db.clone(), RecorderConfig::default())?;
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
            "claude-opus-4-8",
            &hour,
            &hour,
            CacheWriteHint::Uniform { seconds: 3600 },
        ),
        (
            "claude-sonnet-4-8",
            &default,
            &five_minutes,
            CacheWriteHint::Uniform { seconds: 300 },
        ),
        ("claude-opus-5-5", &hour, &default, CacheWriteHint::Mixed),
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
    let bundles = db.bundles("owner", RequestQuery::default()).await?;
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

fn scope() -> ConversationKey {
    ConversationKey {
        owner: "owner".into(),
        conversation: "conversation".into(),
    }
}

fn request(raw: &[u8]) -> Request<Full<Bytes>> {
    let mut request = Request::post("/v1/chat/completions")
        .header(header::AUTHORIZATION, "outside-allowlist")
        .header(
            "traceparent",
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
        )
        .body(Full::new(Bytes::copy_from_slice(raw)))
        .unwrap();
    request.extensions_mut().insert(CaptureScope {
        owner: "owner".into(),
        conversation: Some(scope()),
    });
    request
}

#[tokio::test]
async fn session_ids_group_captured_requests() -> Result<(), mpx_protocol::BoxError> {
    let db = Sqlite::memory().await?;
    let recorder = Recorder::new(db.clone(), RecorderConfig::default())?;
    let gateway = IngressLayer::new(Translator::default())
        .with_store_capture(StoreCapture::new(recorder.clone()).with_fallback_session("launch"))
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
    local.extensions_mut().insert(session_scope.clone());
    let mut fallback = request(REQUEST);
    fallback.extensions_mut().insert(session_scope);
    for request in [
        from_header,
        from_body,
        from_responses,
        explicit,
        local,
        fallback,
    ] {
        let response = gateway.clone().oneshot(request).await?;
        assert_eq!(response.status(), StatusCode::OK);
        let _ = response.into_body().collect().await?;
    }
    assert_eq!(recorder.shutdown().await.committed, 6);

    let bundles = db.bundles("owner", RequestQuery::default()).await?;
    let mut session_calls = 0;
    let mut fallback_calls = 0;
    for bundle in bundles {
        let conversation = bundle.request.conversation.unwrap();
        assert_eq!(conversation.owner, "owner");
        match (
            bundle.request.event.operation.as_deref(),
            conversation.conversation.as_str(),
        ) {
            (Some("list_models"), "session-1") => assert!(bundle.call.is_none()),
            (Some("generate"), "session-1") => {
                let call = bundle.call.unwrap();
                assert_eq!(call.request.session_id.as_deref(), Some("session-1"));
                session_calls += 1;
            }
            (Some("generate"), "launch") => {
                assert!(bundle.call.unwrap().request.session_id.is_none());
                fallback_calls += 1;
            }
            (Some("generate"), "conversation") => {
                assert!(bundle.call.is_some());
            }
            (operation, conversation) => panic!("unexpected {operation:?} for {conversation}"),
        }
    }
    assert_eq!((session_calls, fallback_calls), (3, 1));
    assert_eq!(db.session_summaries("owner", None, 10).await?.len(), 3);
    Ok(())
}

#[tokio::test]
async fn retried_requests_preserve_capture_metadata_and_round_trip()
-> Result<(), mpx_protocol::BoxError> {
    const RETRY_REPLY: &[u8] = b"{ \"error\": { \"message\": \"provider-private\" } }\n";
    let db = Sqlite::memory().await?;
    let recorder = Recorder::new(db.clone(), RecorderConfig::default())?;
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
    assert_chat_reply_semantics(&response_bytes, REPLY);
    assert_eq!(recorder.shutdown().await.committed, 1);

    let query = RequestQuery::default();
    let bundles = db.bundles("owner", query.clone()).await?;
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
    for (ordinal, (attempt, dispatch)) in attempts.iter().zip(dispatches).enumerate() {
        let raw = attempt.raw.as_ref().unwrap();
        let request = raw.request.as_ref().unwrap();
        assert_eq!(request.bytes, dispatch.as_ref());
        assert!(request.complete);
        let response = raw.response.as_ref().unwrap();
        if ordinal == 0 {
            let error: serde_json::Value = serde_json::from_slice(&response.bytes)?;
            assert_eq!(error["error"]["message"], "provider-private");
        } else {
            assert_chat_reply_semantics(&response.bytes, REPLY);
        }
        assert!(response.complete);
    }
    assert_eq!(
        bundle.call.as_ref().unwrap().request.messages,
        [Message::text(Role::User, "private-prompt")]
    );

    assert_eq!(db.call(&scope(), &request.request_id).await?, bundle.call);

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
    let db = Sqlite::memory().await?;
    let recorder = Recorder::new(db.clone(), RecorderConfig::default())?;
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

    let db = Sqlite::memory().await?;
    let recorder = Recorder::new(db.clone(), RecorderConfig::default())?;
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
    let db = Sqlite::memory().await?;
    let recorder = Recorder::new(db.clone(), RecorderConfig::default())?;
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
    let call = db.call(&scope(), &log.request_id).await?.unwrap();
    let CallOutcome::Interrupted {
        partial: Some(response),
        error: Some(error),
    } = call.outcome
    else {
        panic!("expected a partial response with its encoding error");
    };
    assert_eq!(response.stop_reason.value(), Some(&StopReason::Incomplete));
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
    let db = Sqlite::memory().await?;
    let recorder = Recorder::new(db.clone(), RecorderConfig::default())?;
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
    let [cancelled, interrupted, complete] = committed.as_slice() else {
        panic!("expected three recorded streams");
    };
    assert_eq!(cancelled.event.outcome, Outcome::Interrupted);
    assert_eq!(interrupted.event.error.as_deref(), Some("interrupted"));
    assert_eq!(complete.event.outcome, Outcome::Complete);
    assert_eq!(cancelled.event.stream_end, Some(StreamEnd::ClientCancelled));
    assert_eq!(
        interrupted.event.stream_end,
        Some(StreamEnd::UpstreamTruncated)
    );
    assert_eq!(complete.event.stream_end, Some(StreamEnd::Complete));
    assert_eq!(cancelled.event.time_to_first_token_ns, None);
    assert_eq!(interrupted.event.time_per_output_token_ns, None);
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
    let conversation = db.conversation(&scope()).await?;
    let snapshot = conversation.transcript.snapshot();
    assert_eq!(snapshot.nodes().count(), 1);
    let outcome = |log: &RequestLog| snapshot.call(&log.request_id).unwrap().unwrap().outcome;
    assert!(matches!(
        outcome(cancelled),
        CallOutcome::Interrupted {
            partial: None,
            error: None
        }
    ));
    assert!(matches!(outcome(interrupted),
        CallOutcome::Interrupted { partial: Some(response), error: Some(error) }
            if error.kind == ApiErrorKind::Interrupted
                && response.stop_reason.value() == Some(&StopReason::Incomplete)
                && response.content.iter().any(|block| matches!(block,
                    ContentBlock::Text { text, .. } if text == "ok"))
    ));
    assert!(matches!(outcome(complete), CallOutcome::Complete { .. }));
    let (_, partial_attempts) = db.request("owner", &interrupted.request_id).await?.unwrap();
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
    let (unpolled, _) = db.request("owner", &cancelled.request_id).await?.unwrap();
    let unpolled = unpolled.raw.unwrap().response.unwrap();
    assert!(!unpolled.complete);
    assert_eq!(unpolled.bytes.as_slice(), b"");
    Ok(())
}

#[tokio::test]
async fn multipart_passthrough_retains_bytes_and_boundary() -> Result<(), mpx_protocol::BoxError> {
    const CONTENT_TYPE: &str = "multipart/mixed; boundary=\"mpx-test\"";
    const MULTIPART: &[u8] = b"--mpx-test\r\nContent-Type: text/plain\r\n\r\nhello\r\n--mpx-test\r\nContent-Type: application/octet-stream\r\n\r\n\0\xff\r\n--mpx-test--\r\n";
    let db = Sqlite::memory().await?;
    let recorder = Recorder::new(db.clone(), RecorderConfig::default())?;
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
    let bundles = db.bundles("owner", RequestQuery::default()).await?;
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
    let db = Sqlite::memory().await?;
    let recorder = Recorder::new(db.clone(), RecorderConfig::default())?;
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
        let body = response.into_body().collect().await?.to_bytes();
        assert_chat_reply_semantics(&body, REPLY);
    }
    assert_eq!(recorder.shutdown().await.committed, 2);
    let bundles = db.bundles("owner", RequestQuery::default()).await?;
    assert_eq!(bundles.len(), 2);
    for bundle in bundles {
        assert!(bundle.call.is_some());
        for raw in [bundle.request.raw.as_ref(), bundle.attempts[0].raw.as_ref()] {
            let exchange = raw.unwrap();
            assert_eq!(exchange.request.as_ref().unwrap().bytes, REQUEST);
            assert_chat_reply_semantics(&exchange.response.as_ref().unwrap().bytes, REPLY);
        }
    }
    let count = db
        .fold_session_attempt_requests("owner", "conversation", 0, |count, mut attempt| {
            Box::pin(async move {
                let (_, request) = attempt.read().await?;
                assert!(request.complete);
                assert_eq!(request.bytes, REQUEST);
                *count += 1;
                Ok(())
            })
        })
        .await?;
    assert_eq!(count, 2);
    Ok(())
}

#[tokio::test]
async fn raw_size_limit_keeps_attempt_metadata_and_normalized_call()
-> Result<(), mpx_protocol::BoxError> {
    let db = Sqlite::memory().await?;
    let recorder = Recorder::new(db.clone(), RecorderConfig::default())?;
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
        .with_store_capture(StoreCapture::new(recorder.clone()).with_limits(2048, 4096))
        .layer(client);

    let mut large_request = vec![b' '; 4096];
    large_request.extend_from_slice(REQUEST);
    let reply = gateway.oneshot(request(&large_request)).await?;
    assert_eq!(reply.status(), StatusCode::OK);
    let body = reply.into_body().collect().await?.to_bytes();
    assert_chat_reply_semantics(&body, REPLY);
    assert_eq!(recorder.shutdown().await.committed, 1);
    let bundles = db.bundles("owner", RequestQuery::default()).await?;
    let bundle = &bundles[0];
    assert!(bundle.call.is_some());
    assert!(bundle.request.raw.is_none());
    assert_eq!(bundle.request.raw_omission.as_deref(), Some("size_limit"));
    let attempt = &bundle.attempts[0];
    assert_eq!(attempt.event.outcome, Outcome::Complete);
    assert!(attempt.raw.is_some());
    assert!(attempt.raw_omission.is_none());
    Ok(())
}

fn assert_chat_reply_semantics(actual: &[u8], expected: &[u8]) {
    let mut actual: serde_json::Value = serde_json::from_slice(actual).expect("reply is JSON");
    let expected: serde_json::Value =
        serde_json::from_slice(expected).expect("expected reply is JSON");
    // `created` is generated when the provider omitted it during normalization.
    actual
        .as_object_mut()
        .expect("reply is an object")
        .remove("created");
    assert_eq!(actual, expected);
}

#[tokio::test]
async fn stream_transcript_limit_keeps_response_and_metadata() -> Result<(), mpx_protocol::BoxError>
{
    let db = Sqlite::memory().await?;
    let recorder = Recorder::new(db.clone(), RecorderConfig::default())?;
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
    let bundles = db.bundles("owner", RequestQuery::default()).await?;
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
async fn translated_compaction_is_tagged_before_projection() -> Result<(), mpx_protocol::BoxError> {
    const COMPACT: &[u8] = br#"{"model":"example","messages":[{"role":"user","content":"You are performing a CONTEXT CHECKPOINT COMPACTION. Create a summary."}]}"#;
    let db = Sqlite::memory().await?;
    let recorder = Recorder::new(db.clone(), RecorderConfig::default())?;
    let service = service_fn(|_: Request<ModelRequest>| async {
        let response = ModelResponse::builder()
            .id("summary")
            .model("example")
            .content(vec![ContentBlock::text("Progress")])
            .build();
        Ok::<_, Infallible>(Response::new(ModelResponseBody::Complete(response)))
    });
    let projected = Arc::new(AtomicUsize::new(0));
    let capture = StoreCapture::new(recorder.clone()).with_projection({
        let projected = Arc::clone(&projected);
        move |call| {
            assert_eq!(call.kind, CallKind::Compaction);
            assert_eq!(call.agent.as_deref(), Some("codex"));
            projected.fetch_add(1, Relaxed) == 0
        }
    });
    let gateway = IngressLayer::new(Translator::default())
        .with_store_capture(capture)
        .layer(service);

    for _ in 0..2 {
        let response = gateway.clone().oneshot(request(COMPACT)).await?;
        assert_eq!(response.status(), StatusCode::OK);
        response.into_body().collect().await?;
    }
    assert_eq!(recorder.shutdown().await.committed, 2);
    let bundles = db.bundles("owner", RequestQuery::default()).await?;
    let captured = bundles.iter().find(|bundle| bundle.call.is_some()).unwrap();
    assert_eq!(captured.call.as_ref().unwrap().kind, CallKind::Compaction);
    assert_eq!(
        db.call(&scope(), &captured.request.request_id).await?,
        captured.call
    );
    let omitted = bundles.iter().find(|bundle| bundle.call.is_none()).unwrap();
    assert_eq!(
        omitted.request.transcript_omission.as_deref(),
        Some("projection")
    );
    assert_eq!(omitted.request.call_kind, Some(CallKind::Compaction));
    Ok(())
}

#[tokio::test]
async fn empty_stream_blocks_do_not_record_first_token() -> Result<(), mpx_protocol::BoxError> {
    let db = Sqlite::memory().await?;
    let recorder = Recorder::new(db.clone(), RecorderConfig::default())?;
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
                stop_reason: StopReason::EndTurn.into(),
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
