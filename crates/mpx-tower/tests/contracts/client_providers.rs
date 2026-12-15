use std::{
    convert::Infallible,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use bytes::Bytes;
use futures_util::TryStreamExt;
use http::{Request, Response, StatusCode, Uri, header};
use http_body_util::Full;
use mpx_codec::{ModelResponseBody, Transcoder};
use mpx_model::{
    Block, BlockDelta, CacheWrite, ModelRequest, Protocol, ServiceTier, StopReason, StreamEvent,
};
use mpx_tower::{
    BoxError, ClientConfig, ClientLayer, ContinuationOrigin, IngressLayer, Upstream,
    UpstreamIdentity,
    transport::{Body, HttpTranscoder as _},
};
use serde_json::{Value, json};
use tower::{Layer, ServiceExt, limit::ConcurrencyLimit, service_fn};

use super::{MESSAGES_SUCCESS, collect_body, collect_json};

#[tokio::test]
async fn client_replays_hosted_tool_blocks_when_resuming_a_buffered_pause() {
    let paused = json!({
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
        move |request: Request<Body>| {
            let attempt = attempts.fetch_add(1, Ordering::Relaxed);
            let paused = paused.clone();
            async move {
                assert_eq!(request.uri(), "https://selected.example/v1/messages");
                let request = collect_json(request.into_body()).await;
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
                            json!({
                                "role": "assistant", "content": paused["content"]
                            })
                        );
                        Bytes::from_static(MESSAGES_SUCCESS)
                    }
                    _ => panic!("unexpected continuation"),
                };
                Ok::<_, BoxError>(Response::new(Full::new(body)))
            }
        }
    });
    let transcoder = Transcoder::builder().default_max_tokens(192).build();
    let client = ClientLayer::new()
        .with_transcoder(transcoder.clone())
        .layer(transport);
    let mut request = transcoder
        .decode_http_request(
            Request::post("/v1/chat/completions")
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
    let mpx_tower::ResponseBody::Model(ModelResponseBody::Complete(body)) = response.into_body()
    else {
        panic!("expected complete response");
    };
    assert_eq!(attempts.load(Ordering::Relaxed), 2);
    assert_eq!(body.id, "msg-paused");
    assert_eq!(body.content.len(), 4);
    assert_eq!(body.content.last(), Some(&Block::text("done")));
    assert_eq!(body.stop_reason.value(), Some(&StopReason::EndTurn));
    assert_eq!(
        (body.usage.input_tokens, body.usage.output_tokens),
        (Some(7), Some(10))
    );
    assert_eq!(body.service_tier, Some(ServiceTier::Standard.into()));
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
        move |request: Request<Body>| {
            let attempt = attempts.fetch_add(1, Ordering::Relaxed);
            async move {
                let request = collect_json(request.into_body()).await;
                assert_eq!(request["stream"], true);
                let (content_type, body) = match attempt {
                    0 => ("text/event-stream", SSE_ERROR),
                    1 => ("text/event-stream", SSE_PAUSE),
                    2 => {
                        assert_eq!(
                            request["messages"][1]["content"][0],
                            json!({
                                "type":"server_tool_use","id":"srvtoolu_1","name":"web_search",
                                "input":{"query":"weather"}
                            })
                        );
                        ("application/json", MESSAGES_SUCCESS)
                    }
                    _ => panic!("unexpected attempt"),
                };
                Ok::<_, BoxError>(
                    Response::builder()
                        .header(header::CONTENT_TYPE, content_type)
                        .header(header::RETRY_AFTER, "0")
                        .body(Full::new(Bytes::from_static(body)))
                        .unwrap(),
                )
            }
        }
    });
    let transcoder = Transcoder::default();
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
    let request = transcoder
        .decode_http_request(
            Request::post("/v1/messages")
                .body(Bytes::from_static(br#"{"model":"claude-sonnet-4-8","max_tokens":100,"stream":true,"messages":[{"role":"user","content":"go"}]}"#))
                .unwrap(),
        )
        .unwrap();
    let response = client.oneshot(request).await.unwrap();
    let mpx_tower::ResponseBody::Model(ModelResponseBody::Stream(mut events)) =
        response.into_body()
    else {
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
        } if tier.is(ServiceTier::Standard)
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
        move |_: Request<Body>| {
            attempts.fetch_add(1, Ordering::Relaxed);
            async {
                let body = Bytes::from_static(br#"data: {"type":"message_start","message":{"id":"msg-start","model":"claude-sonnet-4-8"}}

data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}

data: {"type":"error","error":{"type":"overloaded_error","message":"busy"}}

"#);
                Ok::<_, BoxError>(
                    Response::builder()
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
    let request = Request::new(
        ModelRequest::builder()
            .model("claude-sonnet-4-8")
            .stream(true)
            .build(),
    );
    let response = client.oneshot(request).await.unwrap();
    let mpx_tower::ResponseBody::Model(ModelResponseBody::Stream(events)) = response.into_body()
    else {
        panic!("expected streaming response");
    };
    assert!(matches!(
        events.into_events().await.unwrap().as_slice(),
        [StreamEvent::MessageStart { .. }, .., StreamEvent::Error { error }] if error.message == "busy"
    ));
    assert_eq!(attempts.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn dropping_a_paused_stream_before_its_end_skips_continuation() {
    const PAUSED: &[u8] = br#"data: {"type":"message_start","message":{"id":"msg-paused","model":"claude-sonnet-4-8"}}

data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"paused"}}

data: {"type":"message_delta","delta":{"stop_reason":"pause_turn"},"usage":{"output_tokens":1}}

data: {"type":"message_stop"}

"#;
    let attempts = Arc::new(AtomicUsize::new(0));
    let transport = service_fn({
        let attempts = Arc::clone(&attempts);
        move |_: Request<Body>| {
            let attempt = attempts.fetch_add(1, Ordering::Relaxed);
            async move {
                let body = if attempt == 0 {
                    Bytes::from_static(PAUSED)
                } else {
                    Bytes::from_static(MESSAGES_SUCCESS)
                };
                Ok::<_, BoxError>(
                    Response::builder()
                        .header(header::CONTENT_TYPE, "text/event-stream")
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
        .with_config(ClientConfig {
            retry_limit: 0,
            continuation_limit: 1,
            ..ClientConfig::default()
        })
        .layer(transport);
    let request = Request::new(
        ModelRequest::builder()
            .model("claude-sonnet-4-8")
            .stream(true)
            .build(),
    );
    let response = client.oneshot(request).await.unwrap();
    let mpx_tower::ResponseBody::Model(ModelResponseBody::Stream(mut events)) =
        response.into_body()
    else {
        panic!("expected streaming response");
    };
    assert!(matches!(
        events.try_next().await.unwrap(),
        Some(StreamEvent::MessageStart { .. })
    ));
    assert!(matches!(
        events.try_next().await.unwrap(),
        Some(StreamEvent::BlockStart { .. })
    ));
    assert!(matches!(
        events.try_next().await.unwrap(),
        Some(StreamEvent::BlockDelta {
            delta: BlockDelta::Text(text),
            ..
        }) if text == "paused"
    ));
    drop(events);
    tokio::time::sleep(Duration::from_millis(50)).await;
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
        move |_: Request<Body>| {
            let attempt = attempts.fetch_add(1, Ordering::Relaxed);
            let body = if attempt == 0 {
                first.clone()
            } else {
                STREAM_DONE.to_owned()
            };
            async move {
                Ok::<_, BoxError>(
                    Response::builder()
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
    let request = Request::new(
        ModelRequest::builder()
            .model("claude-sonnet-4-8")
            .stream(true)
            .build(),
    );
    let response = client.oneshot(request).await.unwrap();
    let mpx_tower::ResponseBody::Model(ModelResponseBody::Stream(events)) = response.into_body()
    else {
        panic!("expected streaming response");
    };
    let events = events.into_events().await.unwrap();
    (events, attempts.load(Ordering::Relaxed))
}

fn said_done(events: &[StreamEvent]) -> bool {
    events.iter().any(|event| {
        matches!(event, StreamEvent::BlockDelta { delta: BlockDelta::Text(text), .. } if text == "done")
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

#[tokio::test]
async fn generate_content_continuation_reuses_the_prompt_and_latest_token() {
    let attempts = Arc::new(AtomicUsize::new(0));
    let transport = service_fn({
        let attempts = Arc::clone(&attempts);
        move |request: Request<Body>| {
            let attempt = attempts.fetch_add(1, Ordering::Relaxed);
            async move {
                assert_eq!(
                    request.uri().path(),
                    "/v1beta/models/gemini:generateContent"
                );
                let request = collect_json(request.into_body()).await;
                assert_eq!(
                    request["contents"],
                    json!([{"role":"user","parts":[{"text":"go"}]}])
                );
                assert_eq!(request["generationConfig"]["temperature"], 0.5);
                let (text, finish, token) = match attempt {
                    0 => {
                        assert!(request.get("continuationToken").is_none());
                        assert_eq!(request["generationConfig"]["maxOutputTokens"], 100);
                        ("one", "CONTINUATION", Some("first+/="))
                    }
                    1 => {
                        assert_eq!(request["continuationToken"], "first+/=");
                        assert!(request["generationConfig"].get("maxOutputTokens").is_none());
                        (" two", "CONTINUATION", Some("second+/="))
                    }
                    2 => {
                        assert_eq!(request["continuationToken"], "second+/=");
                        (" three", "STOP", None)
                    }
                    _ => panic!("unexpected continuation attempt"),
                };
                let mut candidate = json!({
                    "content":{"role":"model","parts":[{"text":text}]},
                    "finishReason":finish
                });
                if let Some(token) = token {
                    candidate["continuationToken"] = json!(token);
                }
                let response = json!({
                    "candidates":[candidate],
                    "usageMetadata":{"promptTokenCount":2, "candidatesTokenCount":1}
                });
                Ok::<_, BoxError>(Response::new(Full::new(Bytes::from(response.to_string()))))
            }
        }
    });
    let transcoder = Transcoder::default();
    let client = ClientLayer::new()
        .default_upstream(Upstream::new(
            Protocol::GenerateContent,
            Uri::from_static("https://upstream.example"),
        ))
        .layer(transport);
    let request = transcoder
        .decode_http_request(
            Request::post("/v1beta/models/gemini:generateContent")
                .body(Bytes::from_static(br#"{"contents":[{"role":"user","parts":[{"text":"go"}]}],"generationConfig":{"maxOutputTokens":100,"temperature":0.5}}"#))
                .unwrap(),
        )
        .unwrap();
    let response = client.oneshot(request).await.unwrap();
    let mpx_tower::ResponseBody::Model(ModelResponseBody::Complete(body)) = response.into_body()
    else {
        panic!("expected complete response");
    };
    assert_eq!(attempts.load(Ordering::Relaxed), 3);
    assert_eq!(body.content, ["one", " two", " three"].map(Block::text));
    assert_eq!(body.stop_reason.value(), Some(&StopReason::EndTurn));
    assert_eq!(body.usage.output_tokens, Some(3));
}

#[tokio::test]
async fn native_gemini_streams_continue_and_return_the_final_status() {
    for (protocol, path, body, paused, resumed) in [
        (
            Protocol::GenerateContent,
            "/v1beta/models/gemini:streamGenerateContent?alt=sse",
            br#"{"contents":[{"parts":[{"text":"go"}]}]}"#.as_slice(),
            r#"{"candidates":[{"content":{"parts":[{"text":"one"}]}}]}
{"candidates":[{"finishReason":"CONTINUATION","continuationToken":"resume+/="}]}"#,
            r#"{"candidates":[{"content":{"parts":[{"text":" two"}]},"finishReason":"STOP"}]}"#,
        ),
        (
            Protocol::Interactions,
            "/v1/interactions",
            br#"{"model":"gemini","input":"go","stream":true,"previous_interaction_id":"int_parent","store":true}"#.as_slice(),
            r#"{"event_type":"interaction.created","interaction":{"id":"int_first","model":"gemini","status":"in_progress"}}
{"event_type":"step.start","index":0,"step":{"type":"model_output","content":[{"type":"text","text":"one"}]}}
{"event_type":"interaction.status_update","interaction_id":"int_first","status":"requires_continuation","continuation_token":"resume+/="}"#,
            r#"{"event_type":"interaction.created","interaction":{"id":"int_resumed","model":"gemini","status":"in_progress"}}
{"event_type":"interaction.completed","interaction":{"id":"int_last","status":"completed","steps":[{"type":"model_output","content":[{"type":"text","text":" two"}]}]}}"#,
        ),
    ] {
        let attempts = Arc::new(AtomicUsize::new(0));
        let transport = service_fn({
            let attempts = Arc::clone(&attempts);
            move |request: Request<Body>| {
                let attempt = attempts.fetch_add(1, Ordering::Relaxed);
                async move {
                    assert_eq!(request.uri().path_and_query().unwrap().as_str(), path);
                    let request = collect_json(request.into_body()).await;
                    Ok::<_, Infallible>(gemini_continuation_reply(
                        protocol, attempt, &request, paused, resumed,
                    ))
                }
            }
        });
        let transcoder = Transcoder::default();
        let upstream = Upstream::new(protocol, Uri::from_static("https://upstream.example"));
        let client = ClientLayer::new()
            .default_upstream(upstream.clone())
            .layer(transport);
        let ingress = IngressLayer::new(transcoder);
        #[cfg(feature = "store")]
        let captures = Arc::new(std::sync::Mutex::new(Vec::new()));
        #[cfg(feature = "store")]
        let ingress = ingress.with_store_capture(mpx_tower::StoreCapture::from_sink({
            let captures = Arc::clone(&captures);
            move |bundle| {
                let ordinals = bundle
                    .attempts
                    .iter()
                    .map(|attempt| attempt.ordinal)
                    .collect::<Vec<_>>();
                captures.lock().unwrap().push(ordinals);
            }
        }));
        let service = ingress.layer(client);
        let mut request = Request::post(path)
            .body(Full::new(Bytes::from_static(body)))
            .unwrap();
        if protocol == Protocol::Interactions {
            let identity = UpstreamIdentity("test-account".into());
            request.extensions_mut().insert(identity.clone());
            request.extensions_mut().insert(ContinuationOrigin {
                response_id: "int_parent".into(),
                upstream,
                identity,
            });
        }
        #[cfg(feature = "store")]
        let request = {
            let mut request = request;
            request.extensions_mut().insert(mpx_tower::CaptureScope {
                owner: "owner".into(),
                conversation: None,
            });
            request
        };
        let response = service.oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = collect_body(response.into_body()).await;
        let wire = std::str::from_utf8(&bytes).unwrap();
        assert_eq!(attempts.load(Ordering::Relaxed), 2);
        #[cfg(feature = "store")]
        assert_eq!(*captures.lock().unwrap(), [vec![0, 1]]);
        assert!(wire.contains("\"text\":\"one\""));
        assert!(wire.contains("\"text\":\" two\""));
        assert!(!wire.contains("resume+/="));
        assert!(!wire.contains("upstream-cursor"));
        if protocol == Protocol::Interactions {
            assert_eq!(wire.matches("event: interaction.created").count(), 1);
            assert_eq!(wire.matches("event: interaction.completed").count(), 1);
            assert!(wire.contains("\"id\":\"int_last\""));
            assert!(wire.contains("\"status\":\"completed\""));
        } else {
            assert!(wire.contains("\"finishReason\":\"STOP\""));
        }
    }
}

fn gemini_continuation_reply(
    protocol: Protocol,
    attempt: usize,
    request: &Value,
    paused: &str,
    resumed: &str,
) -> Response<Full<Bytes>> {
    let response = match attempt {
        0 => paused,
        1 if protocol == Protocol::Interactions => {
            assert_eq!(request["continuation_token"], "resume+/=");
            assert_eq!(request["store"], true);
            assert_eq!(request["stream"], true);
            assert!(request.get("input").is_none());
            assert!(request.get("previous_interaction_id").is_none());
            resumed
        }
        1 => {
            assert_eq!(request["continuationToken"], "resume+/=");
            assert_eq!(request["contents"][0]["parts"][0]["text"], "go");
            resumed
        }
        _ => panic!("unexpected continuation attempt"),
    };
    let mut sse = String::new();
    for line in response.lines() {
        sse.push_str("id: upstream-cursor\ndata: ");
        sse.push_str(line);
        sse.push_str("\n\n");
    }
    Response::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .body(Full::new(Bytes::from(sse)))
        .unwrap()
}
