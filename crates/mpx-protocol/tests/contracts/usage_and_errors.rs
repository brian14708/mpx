use http::{Response, StatusCode, header};
use mpx_protocol::{
    ApiErrorKind, CacheWrite, ModelResponse, ModelResponseBody, Protocol, RefusalCause, StopReason,
    StreamEvent, Transcoder, Usage,
};
use mpx_tower::transport::HttpTranscoder as _;
use rstest::rstest;
use serde_json::{Value, json};

use super::body;

#[rstest]
#[case::content_filter("content_filter", RefusalCause::ContentFilter)]
#[case::unspecified("unspecified", RefusalCause::Unspecified)]
fn refusal_stops_serialize_with_their_cause(#[case] label: &str, #[case] cause: RefusalCause) {
    let reason = StopReason::Refusal(cause);
    let response = ModelResponse::builder()
        .id("response")
        .model("m")
        .stop_reason(reason)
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

#[rstest]
#[case(0, 0, 0)]
#[case(0, 1, 1)]
#[case(u64::MAX, 0, 0)]
#[case(u64::MAX, 1, 1)]
fn usage_updates_replace_reported_counts(
    #[case] first: u64,
    #[case] second: u64,
    #[case] expected: u64,
) {
    let mut merged = Usage::builder().input_tokens(first).build();
    let second = Usage::builder().input_tokens(second).build();
    merged.apply_update(&second);
    assert_eq!(merged.input_tokens, Some(expected));
    merged.apply_update(&second);
    assert_eq!(merged.input_tokens, Some(expected));
    merged.apply_update(&Usage::default());
    assert_eq!(merged.input_tokens, Some(expected));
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
    assert_eq!(usage.cache_write_tokens(), 21);
    usage.apply_update(
        &Usage::builder()
            .cache_writes(vec![CacheWrite::new(0, None)])
            .build(),
    );
    assert_eq!(usage.cache_writes, [CacheWrite::new(0, None)]);
    assert_eq!(usage.prompt_tokens(), 8);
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
    let transcoder = Transcoder::default();
    for (protocol, fixture, expected) in cases {
        let response = transcoder
            .decode_response(Response::new(body(fixture.to_string())), protocol)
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
    let transcoder = Transcoder::default();
    let decode = |usage: Value| {
        let transcoder = transcoder.clone();
        async move {
            let fixture = json!({
                "id":"msg_1","type":"message","role":"assistant","model":"m",
                "content":[{"type":"text","text":"OK."}],"stop_reason":"end_turn","usage":usage
            });
            let response = transcoder
                .decode_response(Response::new(body(fixture.to_string())), Protocol::Messages)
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
        let transcoder = transcoder.clone();
        async move {
            let encoded = transcoder
                .encode_response(
                    Response::new(ModelResponseBody::Complete(response)),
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

#[rstest]
#[case::chat(
    Protocol::ChatCompletions,
    StatusCode::BAD_REQUEST,
    r#"{"error":{"message":"This model's maximum context length is 8192 tokens.","type":"invalid_request_error","code":"context_length_exceeded"}}"#
)]
#[case::responses(
    Protocol::Responses,
    StatusCode::BAD_REQUEST,
    r#"{"error":{"message":"This model's maximum context length is 8192 tokens","type":"invalid_request_error"}}"#
)]
#[case::messages(
    Protocol::Messages,
    StatusCode::BAD_REQUEST,
    r#"{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 210000 tokens > 200000 maximum"}}"#
)]
#[case::gemini(
    Protocol::GenerateContent,
    StatusCode::BAD_REQUEST,
    r#"{"error":{"code":400,"message":"The input token count (1200000) exceeds the maximum number of tokens allowed (1048576).","status":"INVALID_ARGUMENT"}}"#
)]
#[case::interactions(
    Protocol::Interactions,
    StatusCode::BAD_REQUEST,
    r#"{"error":{"code":"invalid_request","message":"The input token count exceeds the maximum number of tokens allowed."}}"#
)]
#[case::payload_too_large(
    Protocol::ChatCompletions,
    StatusCode::PAYLOAD_TOO_LARGE,
    r#"{"error":{"message":"request too large"}}"#
)]
#[tokio::test]
async fn context_overflow_errors_are_normalized(
    #[case] protocol: Protocol,
    #[case] status: StatusCode,
    #[case] payload: &str,
) {
    let upstream = Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, "application/json")
        .body(body(payload.to_owned()))
        .unwrap();
    let decoded = Transcoder::default()
        .decode_response(upstream, protocol)
        .await
        .unwrap();
    let ModelResponseBody::Error(error) = decoded.body() else {
        panic!("{protocol}: expected an error");
    };
    assert_eq!(
        error.kind,
        ApiErrorKind::ContextLengthExceeded,
        "{protocol}"
    );
}
