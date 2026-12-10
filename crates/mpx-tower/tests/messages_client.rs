// Integration tests expose no library API.
#![allow(missing_docs)]

use mpx_tower::transport::{Body, HttpTranslator as _};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use bytes::Bytes;
use futures_util::TryStreamExt;
use http::{Request as HttpRequest, Response as HttpResponse, Uri, header};
use http_body_util::{BodyExt, Full};
use tower::{Layer, ServiceExt, limit::ConcurrencyLimit, service_fn};

use mpx_protocol::{
    BoxError, CacheWrite, ContentBlock, ModelRequest, ModelResponseBody, Protocol, StopReason,
    StreamEvent, Translator,
};
use mpx_tower::{ClientConfig, ClientLayer, Upstream};

const MESSAGES_SUCCESS: &[u8] = br#"{"id":"msg-done","type":"message","role":"assistant","model":"claude-sonnet-4-8","content":[{"type":"text","text":"done"}],"stop_reason":"end_turn","usage":{"input_tokens":5,"output_tokens":7,"service_tier":"standard","cache_creation_input_tokens":2,"cache_creation":{"ephemeral_5m_input_tokens":2}}}"#;

#[tokio::test]
async fn client_replays_hosted_tool_blocks_when_resuming_a_buffered_pause() {
    let paused = serde_json::json!({
        "id": "msg-paused", "type": "message", "role": "assistant", "model": "claude-sonnet-4-8",
        "content": [
            {"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{"query":"weather"}},
            {"type":"web_search_tool_result","tool_use_id":"srvtoolu_1","content":[
                {"type":"web_search_result","title":"Weather","url":"https://example.com/weather",
                "encrypted_content":"opaque","page_age":null}
            ]},
            {"type":"web_search_tool_result","tool_use_id":"srvtoolu_2","content":
                {"type":"web_search_tool_result_error","error_code":"unavailable"}}
        ],
        "stop_reason": "pause_turn", "stop_sequence": null,
        "usage": {"input_tokens": 2, "output_tokens": 3, "service_tier": "priority",
            "cache_creation_input_tokens": 5, "cache_creation": {"ephemeral_5m_input_tokens": 5}}
    });
    let attempts = Arc::new(AtomicUsize::new(0));
    let transport = service_fn({
        let attempts = Arc::clone(&attempts);
        move |request: HttpRequest<Body>| {
            let attempt = attempts.fetch_add(1, Ordering::Relaxed);
            let paused = paused.clone();
            async move {
                assert_eq!(request.uri(), "https://selected.example/v1/messages");
                let bytes = request.into_body().collect().await.unwrap().to_bytes();
                let request: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(request["max_tokens"], 192);
                let messages = request["messages"].as_array().unwrap();
                let body = match attempt {
                    0 => {
                        assert_eq!(messages.len(), 1);
                        Bytes::from(paused.to_string())
                    }
                    1 => {
                        assert_eq!(messages.len(), 2);
                        assert_eq!(
                            messages[1],
                            serde_json::json!({
                                "role": "assistant", "content": paused["content"]
                            })
                        );
                        Bytes::from_static(MESSAGES_SUCCESS)
                    }
                    _ => panic!("unexpected continuation"),
                };
                Ok::<_, BoxError>(HttpResponse::new(Full::new(body)))
            }
        }
    });
    let translator = Translator::builder().default_max_tokens(192).build();
    let client = ClientLayer::new()
        .with_translator(translator.clone())
        .layer(transport);
    let mut request = translator
        .decode_http_request(
            HttpRequest::post("/v1/chat/completions")
                .body(Bytes::from_static(
                    br#"{"model":"claude-sonnet-4-8","messages":[{"role":"user","content":"go"}]}"#,
                ))
                .unwrap(),
        )
        .unwrap();
    request.extensions_mut().insert(Upstream::new(
        Protocol::Messages,
        Uri::from_static("https://selected.example"),
    ));
    let response = client.oneshot(request).await.unwrap();
    let ModelResponseBody::Complete(body) = response.into_body() else {
        panic!("expected complete response");
    };
    assert_eq!(attempts.load(Ordering::Relaxed), 2);
    assert_eq!(body.id, "msg-paused");
    assert_eq!(body.content.len(), 4);
    assert_eq!(body.content.last(), Some(&ContentBlock::text("done")));
    assert_eq!(body.stop_reason.value(), Some(&StopReason::EndTurn));
    assert_eq!(
        (body.usage.input_tokens, body.usage.output_tokens),
        (Some(7), Some(10))
    );
    assert_eq!(
        body.service_tier,
        Some(mpx_protocol::ServiceTier::Standard.into())
    );
    assert_eq!(body.usage.cache_writes, [CacheWrite::new(7, Some(300))]);
}

#[tokio::test]
async fn client_retries_and_resumes_a_stream_with_one_event_lifecycle() {
    const SSE_ERROR: &[u8] =
        b"id: upstream-error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"busy\"}}\n\n";
    const SSE_PAUSE: &[u8] = br#"data: {"type":"message_start","message":{"id":"msg-paused","model":"claude-sonnet-4-8","usage":{"input_tokens":2,"output_tokens":3,"service_tier":"priority","cache_creation_input_tokens":3,"cache_creation":{"ephemeral_1h_input_tokens":3}}}}

data: {"type":"content_block_start","index":0,"content_block":{"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{}}}

data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"query\":\"weather\"}"}}

data: {"type":"content_block_stop","index":0}

data: {"type":"message_delta","delta":{"stop_reason":"pause_turn"},"usage":{"output_tokens":0}}

data: {"type":"message_stop"}

"#;
    let attempts = Arc::new(AtomicUsize::new(0));
    let transport = service_fn({
        let attempts = Arc::clone(&attempts);
        move |request: HttpRequest<Body>| {
            let attempt = attempts.fetch_add(1, Ordering::Relaxed);
            async move {
                let bytes = request.into_body().collect().await.unwrap().to_bytes();
                let request: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(request["stream"], true);
                let (content_type, body) = match attempt {
                    0 => ("text/event-stream", SSE_ERROR),
                    1 => ("text/event-stream", SSE_PAUSE),
                    2 => {
                        assert_eq!(
                            request["messages"][1]["content"][0],
                            serde_json::json!({
                                "type":"server_tool_use","id":"srvtoolu_1","name":"web_search",
                                "input":{"query":"weather"}
                            })
                        );
                        ("application/json", MESSAGES_SUCCESS)
                    }
                    _ => panic!("unexpected attempt"),
                };
                Ok::<_, BoxError>(
                    HttpResponse::builder()
                        .header(header::CONTENT_TYPE, content_type)
                        .header(header::RETRY_AFTER, "0")
                        .body(Full::new(Bytes::from_static(body)))
                        .unwrap(),
                )
            }
        }
    });
    let translator = Translator::default();
    let client = ClientLayer::new()
        .default_upstream(Upstream::new(
            Protocol::Messages,
            Uri::from_static("https://upstream.example"),
        ))
        .with_config(ClientConfig {
            retry_limit: 1,
            continuation_limit: 1,
            ..ClientConfig::default()
        })
        .layer(ConcurrencyLimit::new(transport, 1));
    let request = translator.decode_http_request(HttpRequest::post("/v1/messages")
        .body(Bytes::from_static(br#"{"model":"claude-sonnet-4-8","max_tokens":100,"stream":true,"messages":[{"role":"user","content":"go"}]}"#))
        .unwrap()).unwrap();
    let response = client.oneshot(request).await.unwrap();
    let ModelResponseBody::Stream(mut events) = response.into_body() else {
        panic!("expected streaming response");
    };
    let first = events.try_next().await.unwrap().unwrap();
    assert!(matches!(first, StreamEvent::MessageStart { id, .. } if id == "msg-paused"));
    assert_eq!(attempts.load(Ordering::Relaxed), 2);
    let rest = events.into_events().await.unwrap();
    assert_eq!(attempts.load(Ordering::Relaxed), 3);
    assert!(!rest.iter().any(|event| matches!(
        event,
        StreamEvent::MessageStart { .. } | StreamEvent::Error { .. }
    )));
    assert!(rest.iter().any(|event| matches!(
        event,
        StreamEvent::ServiceTier {
            service_tier: Some(tier)
        } if tier.is(mpx_protocol::ServiceTier::Standard)
    )));
    let indices: Vec<_> = rest
        .iter()
        .filter_map(|event| match event {
            StreamEvent::BlockStart { index, .. } => Some(*index),
            _ => None,
        })
        .collect();
    assert_eq!(indices, [0, 1]);
    assert!(
        matches!(rest.as_slice(), [.., StreamEvent::Usage { usage }, StreamEvent::MessageStop { stop_reason: reason }]
        if reason.value() == Some(&StopReason::EndTurn) && (usage.input_tokens, usage.output_tokens) == (Some(7), Some(7))
            && usage.cache_writes == [CacheWrite::new(3, Some(3600)), CacheWrite::new(2, Some(300))])
    );
}

#[tokio::test]
async fn client_returns_a_transient_stream_error_after_output_begins() {
    let attempts = Arc::new(AtomicUsize::new(0));
    let transport = service_fn({
        let attempts = Arc::clone(&attempts);
        move |_: HttpRequest<Body>| {
            attempts.fetch_add(1, Ordering::Relaxed);
            async {
                let body = Bytes::from_static(br#"data: {"type":"message_start","message":{"id":"msg-start","model":"claude-sonnet-4-8"}}

data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}

data: {"type":"error","error":{"type":"overloaded_error","message":"busy"}}

"#);
                Ok::<_, BoxError>(
                    HttpResponse::builder()
                        .header(header::CONTENT_TYPE, "text/event-stream")
                        .header(header::RETRY_AFTER, "0")
                        .body(Full::new(body))
                        .unwrap(),
                )
            }
        }
    });
    let client = ClientLayer::new()
        .default_upstream(Upstream::new(
            Protocol::Messages,
            Uri::from_static("https://upstream.example"),
        ))
        .layer(transport);
    let request = HttpRequest::new(
        ModelRequest::builder()
            .model("claude-sonnet-4-8")
            .stream(true)
            .build(),
    );
    let response = client.oneshot(request).await.unwrap();
    let ModelResponseBody::Stream(events) = response.into_body() else {
        panic!("expected streaming response");
    };
    assert!(matches!(
        events.into_events().await.unwrap().as_slice(),
        [StreamEvent::MessageStart { .. }, .., StreamEvent::Error { error }] if error.message == "busy"
    ));
    assert_eq!(attempts.load(Ordering::Relaxed), 1);
}

const STREAM_START: &str = r#"data: {"type":"message_start","message":{"id":"msg-start","model":"claude-sonnet-4-8","usage":{"input_tokens":3,"output_tokens":0}}}

data: {"type":"ping"}

"#;

const STREAM_DONE: &str = r#"data: {"type":"message_start","message":{"id":"msg-done","model":"claude-sonnet-4-8"}}

data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"done"}}

data: {"type":"content_block_stop","index":0}

data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}

data: {"type":"message_stop"}

"#;

/// Streams `first` on the first attempt and a complete reply afterwards.
async fn stream_attempts(first: String, config: ClientConfig) -> (Vec<StreamEvent>, usize) {
    let attempts = Arc::new(AtomicUsize::new(0));
    let transport = service_fn({
        let attempts = Arc::clone(&attempts);
        move |_: HttpRequest<Body>| {
            let attempt = attempts.fetch_add(1, Ordering::Relaxed);
            let body = if attempt == 0 {
                first.clone()
            } else {
                STREAM_DONE.to_owned()
            };
            async move {
                Ok::<_, BoxError>(
                    HttpResponse::builder()
                        .header(header::CONTENT_TYPE, "text/event-stream")
                        .header(header::RETRY_AFTER, "0")
                        .body(Full::new(Bytes::from(body)))
                        .unwrap(),
                )
            }
        }
    });
    let client = ClientLayer::new()
        .default_upstream(Upstream::new(
            Protocol::Messages,
            Uri::from_static("https://upstream.example"),
        ))
        .with_config(config)
        .layer(transport);
    let request = HttpRequest::new(
        ModelRequest::builder()
            .model("claude-sonnet-4-8")
            .stream(true)
            .build(),
    );
    let response = client.oneshot(request).await.unwrap();
    let ModelResponseBody::Stream(events) = response.into_body() else {
        panic!("expected streaming response");
    };
    let events = events.into_events().await.unwrap();
    (events, attempts.load(Ordering::Relaxed))
}

fn said_done(events: &[StreamEvent]) -> bool {
    events.iter().any(|event| {
        matches!(event, StreamEvent::BlockDelta { delta: mpx_protocol::BlockDelta::Text(text), .. } if text == "done")
    })
}

#[tokio::test]
async fn client_retries_errors_and_cuts_that_arrive_before_content() {
    let overloaded = format!(
        "{STREAM_START}data: {{\"type\":\"error\",\"error\":{{\"type\":\"overloaded_error\",\"message\":\"busy\"}}}}\n\n"
    );
    for first in [overloaded, STREAM_START.to_owned()] {
        let (events, attempts) = stream_attempts(first.clone(), ClientConfig::default()).await;
        assert_eq!(attempts, 2, "{first}");
        assert!(said_done(&events), "{events:?}");
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, StreamEvent::Error { .. })),
            "{events:?}"
        );
    }
}

#[tokio::test]
async fn client_retries_empty_uncounted_replies_only_when_configured() {
    let empty = format!(
        "{STREAM_START}data: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"end_turn\"}},\"usage\":{{\"output_tokens\":0}}}}\n\ndata: {{\"type\":\"message_stop\"}}\n\n"
    );
    let (events, attempts) = stream_attempts(empty.clone(), ClientConfig::default()).await;
    assert_eq!(attempts, 1);
    assert!(!said_done(&events));
    let config = ClientConfig {
        retry_empty_replies: true,
        ..ClientConfig::default()
    };
    let (events, attempts) = stream_attempts(empty, config).await;
    assert_eq!(attempts, 2);
    assert!(said_done(&events));
}
