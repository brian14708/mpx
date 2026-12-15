use http::{Response, StatusCode, header};
use mpx_codec::{ModelResponseBody, Transcoder};
use mpx_model::{ApiErrorKind, CacheWrite, ModelResponse, Protocol};
use mpx_tower::transport::HttpTranscoder as _;
use rstest::rstest;
use serde_json::{Value, json};

use super::body;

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
                    &mpx_codec::ClientContext::new(protocol),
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

#[tokio::test]
async fn partial_usage_reports_keep_totals_and_replace_explicit_counts() {
    let chat = [
        json!({"choices":[],"usage":{"prompt_tokens":12,"prompt_tokens_details":{"cached_tokens":7},"completion_tokens_details":{"reasoning_tokens":3}}}),
        json!({"choices":[{"index":0,"delta":{"content":"ok"}}],"usage":{"prompt_tokens_details":{"cache_write_tokens":1}}}),
        json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
        json!({"choices":[],"usage":{"completion_tokens":3,"completion_tokens_details":{"reasoning_tokens":0}}}),
    ];
    let gemini = [
        json!({"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]}}],"usageMetadata":{"promptTokenCount":12,"thoughtsTokenCount":2}}),
        json!({"usageMetadata":{"cachedContentTokenCount":7,"candidatesTokenCount":6}}),
        json!({"candidates":[{"finishReason":"STOP"}],"usageMetadata":{"candidatesTokenCount":0}}),
    ];
    for (protocol, frames, expected) in [
        (Protocol::ChatCompletions, &chat[..], (4, 1, 3, 0)),
        (Protocol::GenerateContent, &gemini[..], (5, 0, 2, 2)),
    ] {
        let stream = Response::builder()
            .header(header::CONTENT_TYPE, "text/event-stream")
            .body(body(super::sse_frames(frames)))
            .unwrap();
        let decoded = super::strict_transcoder()
            .decode_response(stream, protocol)
            .await
            .unwrap();
        let ModelResponseBody::Stream(events) = decoded.into_body() else {
            panic!("expected stream")
        };
        let usage = events.into_response().await.unwrap().usage;
        assert_eq!(usage.cached_input_tokens, Some(7));
        assert_eq!(usage.input_tokens, Some(expected.0));
        assert_eq!(usage.cache_write_tokens(), expected.1);
        assert_eq!(usage.output_tokens, Some(expected.2));
        assert_eq!(usage.reasoning_tokens, Some(expected.3));
    }
}
