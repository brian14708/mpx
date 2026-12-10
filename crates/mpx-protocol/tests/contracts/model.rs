use mpx_protocol::{
    BlockDelta, CacheWrite, ContentBlock, ModelResponse, ModelResponseBody, Protocol, RefusalCause,
    ResponseAccumulator, StopReason, StreamEvent, Translator, Usage,
};
use mpx_tower::transport::HttpTranslator as _;
use serde_json::{Value, json};

use super::body;

#[test]
fn refusal_stops_serialize_with_their_cause() {
    for (label, cause) in [
        ("content_filter", RefusalCause::ContentFilter),
        ("unspecified", RefusalCause::Unspecified),
    ] {
        let reason = StopReason::Refusal(cause);
        let response = ModelResponse::builder()
            .id("response")
            .model("m")
            .stop_reason(reason.clone())
            .build();
        let encoded = serde_json::to_value(&response).unwrap();
        let stop = json!({"value":{"refusal":label},"text":"refusal"});
        assert_eq!(encoded["stop_reason"], stop);
        assert_eq!(
            serde_json::from_value::<ModelResponse>(encoded).unwrap(),
            response
        );

        let encoded = json!({"type": "message_stop", "stop_reason": stop});
        let event = StreamEvent::MessageStop {
            stop_reason: reason.into(),
        };
        assert_eq!(
            serde_json::from_value::<StreamEvent>(encoded.clone()).unwrap(),
            event
        );
        assert_eq!(serde_json::to_value(event).unwrap(), encoded);
    }
}

#[test]
fn usage_updates_replace_reported_counts() {
    for (first, second, expected) in [(0, 0, 0), (0, 1, 1), (u64::MAX, 0, 0), (u64::MAX, 1, 1)] {
        let mut merged = Usage::builder().input_tokens(first).build();
        let second = Usage::builder().input_tokens(second).build();
        merged.apply_update(&second);
        assert_eq!(merged.input_tokens, Some(expected));
        merged.apply_update(&second);
        assert_eq!(merged.input_tokens, Some(expected));
        merged.apply_update(&Usage::default());
        assert_eq!(merged.input_tokens, Some(expected));
    }
}

#[test]
fn cache_write_reports_replace_and_continuations_sum_by_lifetime() {
    let mut usage = Usage::builder()
        .input_tokens(5)
        .cached_input_tokens(3)
        .cache_writes(vec![CacheWrite::new(10, None)])
        .build();
    let split = Usage::builder()
        .cache_writes(vec![
            CacheWrite::new(4, Some(300)),
            CacheWrite::new(6, Some(3600)),
        ])
        .build();
    usage.apply_update(&split);
    usage.apply_update(&split);
    assert_eq!(usage.cache_writes, split.cache_writes);
    assert_eq!(usage.prompt_tokens(), 18);

    let continuation = Usage::builder()
        .cache_writes(vec![
            CacheWrite::new(2, Some(300)),
            CacheWrite::new(1, Some(900)),
            CacheWrite::new(8, None),
        ])
        .build();
    usage.add_segment(&continuation);
    assert_eq!(
        usage.cache_writes,
        [
            CacheWrite::new(6, Some(300)),
            CacheWrite::new(6, Some(3600)),
            CacheWrite::new(1, Some(900)),
            CacheWrite::new(8, None),
        ]
    );
    assert_eq!(usage.prompt_tokens(), 29);
    usage.apply_update(&Usage::default());
    assert_eq!(usage.cache_creation_input(), 21);
    usage.apply_update(
        &Usage::builder()
            .cache_writes(vec![CacheWrite::new(0, None)])
            .build(),
    );
    assert_eq!(usage.cache_writes, [CacheWrite::new(0, None)]);
    assert_eq!(usage.prompt_tokens(), 8);
}

#[test]
fn accumulator_merges_segments_and_renumbers_independent_indices() {
    let mut accumulator = ResponseAccumulator::new();
    accumulator.extend([
        StreamEvent::MessageStart {
            id: "r".to_owned(),
            model: "m".to_owned(),
            extra: None,
        },
        StreamEvent::BlockStart {
            index: 9,
            block: ContentBlock::text("one"),
        },
        StreamEvent::BlockDelta {
            index: 9,
            delta: BlockDelta::Text(" one".to_owned()),
        },
        StreamEvent::BlockStop { index: 9 },
        StreamEvent::Usage {
            usage: Usage::builder().input_tokens(2).output_tokens(3).build(),
        },
        StreamEvent::MessageStop {
            stop_reason: StopReason::MaxTokens.into(),
        },
    ]);
    accumulator.next_segment();
    accumulator.extend([
        StreamEvent::MessageStart {
            id: "r2".to_owned(),
            model: "m".to_owned(),
            extra: None,
        },
        StreamEvent::BlockStart {
            index: 77,
            block: ContentBlock::text(" continued"),
        },
        StreamEvent::BlockDelta {
            index: 77,
            delta: BlockDelta::Text("!".to_owned()),
        },
        StreamEvent::BlockStop { index: 77 },
        StreamEvent::Usage {
            usage: Usage::builder().input_tokens(4).output_tokens(5).build(),
        },
        StreamEvent::MessageStop {
            stop_reason: StopReason::EndTurn.into(),
        },
    ]);
    let response = accumulator.finish();
    assert_eq!(
        response.content,
        vec![ContentBlock::text("one one continued!")]
    );
    assert_eq!(response.usage.input_tokens, Some(6));
    assert_eq!(response.usage.output_tokens, Some(8));
    assert_eq!(response.stop_reason.value(), Some(&StopReason::EndTurn));
}

#[tokio::test]
async fn cached_usage_keeps_reads_writes_and_generated_tokens_distinct() {
    let cases = [
        (
            Protocol::ChatCompletions,
            json!({
                "id":"chat_1","model":"m",
                "choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],
                "usage":{"prompt_tokens":1000,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":800}}
            }),
            (Some(200), Some(800), None, Some(5)),
        ),
        (
            Protocol::Responses,
            json!({
                "id":"resp_1","model":"m","status":"completed","output":[],
                "usage":{"input_tokens":1000,"output_tokens":5,"input_tokens_details":{"cached_tokens":800}}
            }),
            (Some(200), Some(800), None, Some(5)),
        ),
        (
            Protocol::Messages,
            json!({
                "id":"msg_1","model":"m","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn",
                "usage":{"input_tokens":10,"output_tokens":5,"cache_read_input_tokens":800,"cache_creation_input_tokens":100}
            }),
            (Some(10), Some(800), Some(100), Some(5)),
        ),
        (
            Protocol::GenerateContent,
            json!({
                "candidates":[{"finishReason":"STOP","content":{"role":"model","parts":[{"text":"ok"}]}}],
                "usageMetadata":{"promptTokenCount":1000,"cachedContentTokenCount":800,"candidatesTokenCount":5}
            }),
            (Some(200), Some(800), None, Some(5)),
        ),
    ];
    let translator = Translator::default();
    for (protocol, fixture, expected) in cases {
        let response = translator
            .decode_response(http::Response::new(body(fixture.to_string())), protocol)
            .await
            .expect("fixture decodes");
        let ModelResponseBody::Complete(response) = response.into_body() else {
            panic!("expected a complete response");
        };
        let usage = response.usage;
        assert_eq!(
            (
                usage.input_tokens,
                usage.cached_input_tokens,
                usage.cache_writes.first().map(|write| write.tokens),
                usage.output_tokens,
            ),
            expected,
            "{protocol}"
        );
    }
}

#[tokio::test]
async fn unreported_cache_counts_stay_unknown_across_protocols() {
    let translator = Translator::default();
    let decode = |usage: Value| {
        let translator = translator.clone();
        async move {
            let fixture = json!({
                "id":"msg_1","type":"message","role":"assistant","model":"m",
                "content":[{"type":"text","text":"OK."}],"stop_reason":"end_turn","usage":usage
            });
            let response = translator
                .decode_response(
                    http::Response::new(body(fixture.to_string())),
                    Protocol::Messages,
                )
                .await
                .expect("fixture decodes");
            match response.into_body() {
                ModelResponseBody::Complete(response) => response,
                _ => panic!("expected a complete response"),
            }
        }
    };
    let unknown = decode(json!({"input_tokens":0,"output_tokens":1})).await;
    assert_eq!(unknown.usage.cached_input_tokens, None);
    assert_eq!(unknown.usage.cache_writes, [] as [CacheWrite; 0]);
    let miss = decode(json!({"input_tokens":1200,"output_tokens":1,
        "cache_read_input_tokens":0,"cache_creation_input_tokens":0}))
    .await;
    assert_eq!(miss.usage.cached_input_tokens, Some(0));
    assert_eq!(miss.usage.cache_writes, [CacheWrite::new(0, None)]);

    let encode = |response: ModelResponse, protocol: Protocol| {
        let translator = translator.clone();
        async move {
            let encoded = translator
                .encode_response(
                    http::Response::new(ModelResponseBody::Complete(response)),
                    &mpx_protocol::ClientContext::new(protocol),
                )
                .await
                .expect("response encodes");
            serde_json::from_slice::<Value>(&super::collect_body(encoded.into_body()).await)
                .expect("response is JSON")
        }
    };
    let chat = encode(unknown.clone(), Protocol::ChatCompletions).await;
    assert!(
        chat["usage"].get("prompt_tokens_details").is_none(),
        "{chat}"
    );
    let responses = encode(unknown, Protocol::Responses).await;
    assert!(
        responses["usage"].get("input_tokens_details").is_none(),
        "{responses}"
    );
    let chat = encode(miss, Protocol::ChatCompletions).await;
    assert_eq!(chat["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
}

#[tokio::test]
async fn messages_cache_writes_keep_reported_lifetimes_and_unknown_remainder() {
    let translator = Translator::default();
    let fixture = json!({
        "id":"msg_1","model":"m","content":[],"stop_reason":"end_turn",
        "usage":{
            "input_tokens":10,"output_tokens":5,"service_tier":"standard",
            "cache_creation_input_tokens":120,
            "cache_creation":{"ephemeral_5m_input_tokens":20,"ephemeral_1h_input_tokens":90}
        }
    });
    let response = translator
        .decode_response(
            http::Response::new(body(fixture.to_string())),
            Protocol::Messages,
        )
        .await
        .unwrap();
    let ModelResponseBody::Complete(response) = response.into_body() else {
        panic!("expected a complete response");
    };
    assert_eq!(
        response.service_tier,
        Some(mpx_protocol::ServiceTier::Standard.into())
    );
    assert_eq!(response.usage.prompt_tokens(), 130);
    assert_eq!(
        response.usage.cache_writes,
        [
            CacheWrite::new(20, Some(300)),
            CacheWrite::new(90, Some(3600)),
            CacheWrite::new(10, None),
        ]
    );
    let client = mpx_protocol::ClientContext::new(Protocol::Messages);
    let encoded = translator
        .encode_response(
            http::Response::new(ModelResponseBody::Complete(response)),
            &client,
        )
        .await
        .unwrap();
    let encoded: Value =
        serde_json::from_slice(&super::collect_body(encoded.into_body()).await).unwrap();
    assert_eq!(encoded["usage"], fixture["usage"]);
}

#[tokio::test]
async fn responses_terminal_tier_overrides_the_initial_tier() {
    const SSE: &str = concat!(
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"model\":\"m\",\"service_tier\":\"priority\"}}\n\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"model\":\"m\",\"service_tier\":\"default\",\"output\":[]}}\n\n",
    );
    let translator = Translator::default();
    let wire = http::Response::builder()
        .header(http::header::CONTENT_TYPE, "text/event-stream")
        .body(body(SSE))
        .unwrap();
    let decoded = translator
        .decode_response(wire, Protocol::Responses)
        .await
        .unwrap();
    let ModelResponseBody::Stream(events) = decoded.into_body() else {
        panic!("expected a stream");
    };
    let events = events.into_events().await.unwrap();
    assert!(matches!(
        events.as_slice(),
        [
            StreamEvent::MessageStart { .. },
            StreamEvent::ServiceTier {
                service_tier: Some(initial)
            },
            StreamEvent::ServiceTier {
                service_tier: Some(terminal)
            },
            ..
        ] if initial.is(mpx_protocol::ServiceTier::Priority) && terminal.is(mpx_protocol::ServiceTier::Default)
    ));
    let mut accumulator = ResponseAccumulator::new();
    accumulator.extend(events);
    let response = accumulator.finish();
    assert_eq!(
        response.service_tier,
        Some(mpx_protocol::ServiceTier::Default.into())
    );
    let encoded = translator
        .encode_response(
            http::Response::new(ModelResponseBody::Complete(response)),
            &mpx_protocol::ClientContext::new(Protocol::ChatCompletions),
        )
        .await
        .unwrap();
    let result: Value =
        serde_json::from_slice(&super::collect_body(encoded.into_body()).await).unwrap();
    assert_eq!(result["service_tier"], "default");
}
