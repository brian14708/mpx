//! Capture flows through the public Tower integration.
#![cfg(feature = "sqlite")]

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
    ApiErrorKind, Body, CacheWrite, ContentBlock, Endpoint, EventStream, Message, ModelRequest,
    ModelResponse, ModelResponseBody, Protocol, Role, Route, StopReason, StreamEvent, Translator,
};
use mpx_store::{
    AttemptLog, CallOutcome, ConversationKey, HTTP_RESPONSE_CONTENT_TYPE, LogValue, Outcome,
    ReadLimits, Recorder, RecorderConfig, RequestQuery, Sqlite, StoreBackend,
};
use mpx_tower::{CaptureScope, ClientLayer, IngressLayer, StoreCapture, Upstream, UpstreamService};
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
    const SSE: &[u8] = br#"data: {"type":"message_start","message":{"id":"msg_1","model":"served","usage":{"input_tokens":3,"cache_creation_input_tokens":11,"cache_creation":{"ephemeral_5m_input_tokens":4,"ephemeral_1h_input_tokens":6}}}}

data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":"hello"}}

data: {"type":"content_block_stop","index":0}

data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2,"service_tier":"standard"}}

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
        assert_eq!(event.service_tier.as_deref(), Some("standard"));
        assert_eq!(event.usage.cache_writes, writes);
    }
    let summaries = db.request_summaries("owner", query.clone()).await?;
    assert_eq!(summaries[0].service_tier.as_deref(), Some("standard"));
    assert_eq!(summaries[0].usage.cache_writes, writes);
    assert_eq!(
        db.usage_summary("owner", query.clone())
            .await?
            .cache_write_tokens,
        Some(11)
    );

    let mut jsonl = Vec::new();
    mpx_store::write_bundle(&mut jsonl, bundle)?;
    let copy = Sqlite::memory()?;
    mpx_store::import_jsonl(&copy, "owner", &mut jsonl.as_slice()).await?;
    assert_eq!(
        copy.bundles("owner", query, ReadLimits::default()).await?,
        bundles
    );
    Ok(())
}

fn scope() -> ConversationKey {
    ConversationKey {
        owner: "owner".into(),
        conversation: "conversation".into(),
        namespace: "test".into(),
    }
}

fn request(raw: &'static [u8]) -> Request<Full<Bytes>> {
    let mut request = Request::post("/v1/chat/completions")
        .header(header::AUTHORIZATION, "outside-allowlist")
        .header(
            "traceparent",
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
        )
        .body(Full::new(Bytes::from_static(raw)))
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
    let mut explicit = request(REQUEST);
    explicit
        .headers_mut()
        .insert("x-session-id", "session-1".parse()?);
    let mut local = Request::get("/v1/models")
        .header("session-id", "session-1")
        .body(Full::new(Bytes::new()))?;
    local.extensions_mut().insert(session_scope);
    for request in [from_header, from_body, explicit, local] {
        let response = gateway.clone().oneshot(request).await?;
        assert_eq!(response.status(), StatusCode::OK);
        let _ = response.into_body().collect().await?;
    }
    assert_eq!(recorder.shutdown().await.committed, 4);

    let key =
        ConversationKey::from_session("owner", "session-1", Protocol::ChatCompletions).unwrap();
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
    assert_eq!(session_calls, 2);
    assert_eq!(db.conversations("owner", None, 10).await?.len(), 2);
    Ok(())
}

#[tokio::test]
async fn retries_and_rejected_requests_capture_http_bodies() -> Result<(), mpx_protocol::BoxError> {
    let db = Sqlite::memory()?;
    let recorder = Recorder::new(Arc::new(db.clone()), RecorderConfig::default())?;
    let attempts = Arc::new(AtomicUsize::new(0));
    let transport = service_fn(move |_: Request<Body>| {
        let number = attempts.fetch_add(1, Relaxed);
        async move {
            let response = if number == 0 {
                Response::builder()
                    .status(StatusCode::TOO_MANY_REQUESTS)
                    .header("retry-after-ms", "0")
                    .body(Full::new(Bytes::from_static(
                        br#"{"error":{"message":"provider-private"}}"#,
                    )))?
            } else {
                Response::new(Full::new(Bytes::from_static(REPLY)))
            };
            Ok::<_, http::Error>(response)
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
    let reply = gateway.clone().oneshot(request(REQUEST)).await?;
    assert_eq!(reply.status(), StatusCode::OK);
    assert_eq!(
        reply.into_body().collect().await?.to_bytes().as_ref(),
        REPLY
    );
    let invalid = b"not JSON: \xff";
    let malformed = gateway.oneshot(request(invalid)).await?;
    assert_eq!(malformed.status(), StatusCode::BAD_REQUEST);
    let error_body = malformed.into_body().collect().await?.to_bytes();
    assert_eq!(recorder.shutdown().await.committed, 2);
    let logs = db.requests("owner", RequestQuery::default()).await?;
    let request = logs
        .iter()
        .find(|log| log.event.status == Some(200))
        .unwrap();
    assert_eq!(request.event.outcome, Outcome::Complete);
    assert_eq!(request.event.usage.output, Some(2));
    let trace = request.event.trace.unwrap();
    assert_eq!(
        trace.trace_id,
        0x4bf9_2f35_77b3_4da6_a3ce_929d_0e0e_4736_u128.to_be_bytes()
    );
    assert_eq!(trace.flags, 1);
    assert_eq!(trace.span_id, None);
    let (_, attempts) = db.request("owner", &request.request_id).await?.unwrap();
    assert_eq!(attempts.len(), 2);
    assert_eq!(attempts[0].event.outcome, Outcome::Error);
    assert_eq!(attempts[1].event.outcome, Outcome::Complete);
    assert!(attempts.iter().all(|attempt| attempt.raw.is_some()));
    assert!(
        attempts
            .iter()
            .all(|attempt| attempt.event.trace == Some(trace))
    );
    assert!(
        db.call(&scope(), &request.request_id, ReadLimits::default())
            .await?
            .is_some()
    );
    let rows = serde_json::to_string(&logs)?;
    for secret in [
        "private-prompt",
        "private-answer",
        "outside-allowlist",
        "provider-private",
    ] {
        assert!(!rows.contains(secret), "captured {secret}");
    }
    assert!(!serde_json::to_string(&attempts)?.contains("outside-allowlist"));
    let rejected = logs
        .iter()
        .find(|log| log.event.status == Some(400))
        .unwrap();
    let (rejected, rejected_attempts) = db.request("owner", &rejected.request_id).await?.unwrap();
    assert_eq!(rejected_attempts, [] as [AttemptLog; 0]);
    let rejected = rejected.raw.unwrap();
    let request_body = rejected.request.unwrap();
    assert_eq!(request_body.bytes, invalid);
    assert!(request_body.complete);
    assert_eq!(rejected.response.unwrap().bytes, error_body.as_ref());
    Ok(())
}

#[tokio::test]
async fn raw_bodies_capture_actual_dispatches_and_round_trip() -> Result<(), mpx_protocol::BoxError>
{
    const RETRY_REPLY: &[u8] = b"{ \"error\": { \"message\": \"try again\" } }\n";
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
    assert_eq!(recorder.shutdown().await.committed, 1);

    let query = RequestQuery::default();
    let bundles = db
        .bundles("owner", query.clone(), ReadLimits::default())
        .await?;
    let bundle = &bundles[0];
    let (request, attempts) = db
        .request("owner", &bundle.request.request_id)
        .await?
        .unwrap();
    assert_eq!(attempts, bundle.attempts);
    assert_eq!(attempts.len(), 2);
    assert_eq!(request, bundle.request);
    let raw = request.raw.unwrap();
    assert_eq!(raw.request.unwrap().bytes, REQUEST);
    assert_eq!(raw.response.unwrap().bytes, response_bytes.as_ref());
    for ((attempt, dispatch), reply) in attempts
        .iter()
        .zip(dispatches.lock().unwrap().iter())
        .zip([RETRY_REPLY, REPLY])
    {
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

    let mut jsonl = Vec::new();
    mpx_store::write_bundle(&mut jsonl, bundle)?;
    let copy = Sqlite::memory()?;
    mpx_store::import_jsonl(&copy, "owner", &mut jsonl.as_slice()).await?;
    assert_eq!(
        copy.bundles("owner", query, ReadLimits::default()).await?,
        bundles
    );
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
        assert_eq!(usage.cache_read, Some(0));
        assert_eq!(usage.cache_write_tokens(), Some(0));
        assert_eq!(usage.reasoning, Some(0));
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
    let first_token = "gen_ai.server.time_to_first_token";
    let tpot = "gen_ai.server.time_per_output_token";
    assert!(!committed[0].event.attributes.contains_key(first_token));
    assert!(!committed[1].event.attributes.contains_key(tpot));
    let complete = &committed[2];
    let (_, attempts) = db.request("owner", &complete.request_id).await?.unwrap();
    for event in [&complete.event, &attempts[0].event] {
        let Some(LogValue::Integer(token)) = event.attributes.get(first_token) else {
            panic!("expected first-token timing");
        };
        let token = u64::try_from(*token)?;
        assert!(token <= event.duration_ns);
        assert_eq!(event.usage.output, Some(3));
        let expected = i64::try_from((event.duration_ns - token) / 2)?;
        assert_eq!(
            event.attributes.get(tpot),
            Some(&LogValue::Integer(expected))
        );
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
    let content_type = LogValue::Array(vec![LogValue::String(CONTENT_TYPE.into())]);
    for (event, raw) in [
        (&bundle.request.event, &bundle.request.raw),
        (&attempt.event, &attempt.raw),
    ] {
        assert_eq!(
            event.attributes.get(HTTP_RESPONSE_CONTENT_TYPE),
            Some(&content_type)
        );
        let body = raw.as_ref().unwrap().response.as_ref().unwrap();
        assert_eq!(body.bytes, MULTIPART);
        assert!(body.complete);
    }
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
    let attributes = &logs[0].event.attributes;
    assert!(!attributes.contains_key("gen_ai.server.time_to_first_token"));
    assert!(!attributes.contains_key("gen_ai.server.time_per_output_token"));
    Ok(())
}
