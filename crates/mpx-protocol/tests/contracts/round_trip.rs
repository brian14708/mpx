use mpx_tower::transport::HttpTranscoder as _;
use std::convert::Infallible;

use bytes::Bytes;
use futures_util::stream;
use http::{Response as HttpResponse, header};
use http_body::Frame;
use http_body_util::StreamBody;
use mpx_protocol::{
    ClientContext, ContentBlock, EnumToken, ModelRequest, ModelResponse, ModelResponseBody,
    Protocol, ResponseAccumulator, Role, Transcoder,
};
use rstest::rstest;
use serde_json::{Value, json};

use super::{body, collect_body, encode_request_json, request, semantic_model, sse_data};

struct WireFixture {
    protocol: Protocol,
    path: &'static str,
    request: &'static [u8],
    response: &'static [u8],
}

const WIRE_FIXTURES: [WireFixture; 5] = [
    WireFixture {
        protocol: Protocol::ChatCompletions,
        path: "/v1/chat/completions",
        request: include_bytes!("../../src/openai_chat/fixtures/request.json"),
        response: include_bytes!("../../src/openai_chat/fixtures/response.json"),
    },
    WireFixture {
        protocol: Protocol::Responses,
        path: "/v1/responses",
        request: include_bytes!("../../src/openai_responses/fixtures/request.json"),
        response: include_bytes!("../../src/openai_responses/fixtures/response.json"),
    },
    WireFixture {
        protocol: Protocol::Messages,
        path: "/v1/messages",
        request: include_bytes!("../../src/anthropic_messages/fixtures/request.json"),
        response: include_bytes!("../../src/anthropic_messages/fixtures/response.json"),
    },
    WireFixture {
        protocol: Protocol::GenerateContent,
        path: "/v1beta/models/m:generateContent",
        request: include_bytes!("../../src/gemini/fixtures/request.json"),
        response: include_bytes!("../../src/gemini/fixtures/response.json"),
    },
    WireFixture {
        protocol: Protocol::Interactions,
        path: "/v1/interactions",
        request: include_bytes!("../../src/interactions/fixtures/request.json"),
        response: include_bytes!("../../src/interactions/fixtures/response.json"),
    },
];

fn wire_fixture(protocol: Protocol) -> &'static WireFixture {
    WIRE_FIXTURES
        .iter()
        .find(|fixture| fixture.protocol == protocol)
        .expect("protocol has a wire fixture")
}

#[rstest]
fn native_requests_round_trip_semantically(
    #[values(
        Protocol::ChatCompletions,
        Protocol::Responses,
        Protocol::Messages,
        Protocol::GenerateContent,
        Protocol::Interactions
    )]
    protocol: Protocol,
) {
    let transcoder = Transcoder::default();
    let fixture = wire_fixture(protocol);
    let expected = Bytes::from_static(fixture.request);
    let wire = http::Request::post(fixture.path)
        .header(header::CONTENT_TYPE, "application/json")
        .body(expected)
        .expect("fixture request is valid");
    let decoded = transcoder
        .decode_http_request(wire)
        .unwrap_or_else(|error| panic!("{protocol} request fails to decode: {error}"));
    let expected = decoded.body().clone();
    let reencoded = transcoder
        .encode_http_request(&decoded, protocol)
        .unwrap_or_else(|error| panic!("{protocol} request fails to reencode: {error}"));
    let actual = transcoder
        .decode_http_request(reencoded.wire)
        .unwrap_or_else(|error| panic!("{protocol} request fails to round trip: {error}"));
    assert_eq!(
        semantic_model(actual.body()),
        semantic_model(&expected),
        "{protocol}"
    );
}

#[rstest]
#[case::chat(
    Protocol::ChatCompletions,
    "/v1/chat/completions",
    r#"{"model":"m","messages":[{"role":"critic","content":"review"}]}"#,
    "/messages/0/role"
)]
#[case::responses(
    Protocol::Responses,
    "/v1/responses",
    r#"{"model":"m","input":[{"type":"message","role":"critic","content":"review"}]}"#,
    "/input/0/role"
)]
#[case::messages(
    Protocol::Messages,
    "/v1/messages",
    r#"{"model":"m","max_tokens":16,"messages":[{"role":"critic","content":"review"}]}"#,
    "/messages/0/role"
)]
#[case::gemini(
    Protocol::GenerateContent,
    "/v1beta/models/m:generateContent",
    r#"{"contents":[{"role":"critic","parts":[{"text":"review"}]}]}"#,
    "/contents/0/role"
)]
fn provider_defined_roles_round_trip(
    #[case] protocol: Protocol,
    #[case] path: &str,
    #[case] input: &str,
    #[case] role_path: &str,
) {
    let transcoder = Transcoder::default();
    let input: Value = serde_json::from_str(input).unwrap();
    let decoded = transcoder
        .decode_http_request(request(path, &input))
        .unwrap_or_else(|error| panic!("{protocol} fails to decode: {error}"));
    assert_eq!(
        decoded.body().messages[0].role,
        EnumToken::unknown("critic"),
        "{protocol}"
    );
    let wire = encode_request_json(&transcoder, &decoded, protocol);
    assert_eq!(
        wire.pointer(role_path),
        Some(&json!("critic")),
        "{protocol}"
    );
}

#[rstest]
#[case::chat(Protocol::ChatCompletions, "/v1/chat/completions", "messages")]
#[case::responses(Protocol::Responses, "/v1/responses", "input")]
fn openai_developer_roles_normalize_to_system_and_replay_in_place(
    #[case] protocol: Protocol,
    #[case] path: &str,
    #[case] field: &str,
) {
    let transcoder = Transcoder::default();
    let turns = json!([
        {"role":"developer","content":"Policy"},
        {"role":"user","content":"Hi"},
        {"role":"system","content":"More instructions"}
    ]);
    let mut decoded = transcoder
        .decode_http_request(request(path, &json!({"model":"m",(field):turns})))
        .unwrap();
    let model = serde_json::to_value(decoded.body()).unwrap();
    assert_eq!(
        model["messages"][0]["role"],
        json!({"value":"system","text":"developer"})
    );
    assert_eq!(
        model["messages"][2]["role"],
        json!({"value":"system","text":"system"})
    );
    let restored: ModelRequest = serde_json::from_value(model).unwrap();
    assert_eq!(&restored, decoded.body());
    let wire = encode_request_json(&transcoder, &decoded, protocol);
    let roles: Vec<_> = wire[field]
        .as_array()
        .unwrap()
        .iter()
        .map(|turn| turn["role"].as_str().unwrap())
        .collect();
    assert_eq!(roles, ["developer", "user", "system"], "{protocol}");

    decoded.body_mut().messages[0].role = EnumToken::with_text(Role::User, "developer");
    let wire = encode_request_json(&transcoder, &decoded, protocol);
    assert_eq!(wire[field][0]["role"], "user", "{protocol}");
}

fn assert_enum_request_round_trip(
    protocol: Protocol,
    input: &Value,
    tokens: &[(&str, Option<&str>, &str)],
    wire_fields: &[(&str, &str)],
) {
    let path = wire_fixture(protocol).path;
    let transcoder = Transcoder::default();
    let decoded = transcoder
        .decode_http_request(request(path, input))
        .unwrap_or_else(|error| panic!("{protocol} request fails to decode: {error}"));
    let model = serde_json::to_value(decoded.body()).unwrap();
    for &(pointer, value, text) in tokens {
        assert_eq!(
            model.pointer(pointer),
            Some(&json!({"value":value,"text":text})),
            "{protocol} model {pointer}"
        );
    }
    let restored: ModelRequest = serde_json::from_value(model).unwrap();
    assert_eq!(&restored, decoded.body(), "{protocol} model round trip");

    let wire = encode_request_json(&transcoder, &decoded, protocol);
    for &(pointer, text) in wire_fields {
        assert_eq!(
            wire.pointer(pointer).and_then(Value::as_str),
            Some(text),
            "{protocol} wire {pointer}"
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn enum_tokens_round_trip() {
    type Assertion<'a> = (&'a str, Option<&'a str>, &'a str);
    type WireAssertion<'a> = (&'a str, &'a str);
    let cases: Vec<(Protocol, Value, Vec<Assertion<'_>>, Vec<WireAssertion<'_>>)> = vec![
        (
            Protocol::ChatCompletions,
            json!({
                "model":"m","reasoning_effort":"vendor_effort","service_tier":"vendor_tier",
                "response_format":{"type":"vendor_format"},
                "messages":[{"role":"user","content":[
                    {"type":"input_audio","input_audio":{"data":"YQ==","format":"mpeg"}},
                    {"type":"image_url","image_url":{"url":"https://example.test/image.png","detail":"vendor_detail"}}
                ]}]
            }),
            vec![
                ("/reasoning/effort", None, "vendor_effort"),
                ("/service_tier", None, "vendor_tier"),
                ("/output_format/kind", None, "vendor_format"),
                ("/messages/0/content/0/format", Some("mp3"), "mpeg"),
                ("/messages/0/content/1/detail", None, "vendor_detail"),
            ],
            vec![
                ("/reasoning_effort", "vendor_effort"),
                ("/service_tier", "vendor_tier"),
                ("/messages/0/content/0/input_audio/format", "mp3"),
                ("/messages/0/content/1/image_url/detail", "vendor_detail"),
            ],
        ),
        (
            Protocol::Responses,
            json!({"model":"m","input":"hi","reasoning":{"effort":"ultra","summary":"vendor_summary"}}),
            vec![
                ("/reasoning/effort", Some("max"), "ultra"),
                ("/reasoning/summary", None, "vendor_summary"),
            ],
            vec![
                ("/reasoning/effort", "max"),
                ("/reasoning/summary", "vendor_summary"),
            ],
        ),
        (
            Protocol::Responses,
            json!({"model":"m","input":"hi","reasoning":{"effort":"ultra","summary":"hidden"}}),
            vec![
                ("/reasoning/effort", Some("max"), "ultra"),
                ("/reasoning/summary", Some("none"), "hidden"),
            ],
            vec![("/reasoning/effort", "max"), ("/reasoning/summary", "none")],
        ),
        (
            Protocol::Messages,
            json!({
                "model":"m","max_tokens":128,"messages":[{"role":"user","content":"hi"}],
                "thinking":{"type":"adaptive","display":"vendor_display"},
                "output_config":{"effort":"vendor_effort"}
            }),
            vec![
                ("/reasoning/effort", None, "vendor_effort"),
                ("/reasoning/summary", None, "vendor_display"),
            ],
            vec![
                ("/thinking/display", "vendor_display"),
                ("/output_config/effort", "vendor_effort"),
            ],
        ),
        (
            Protocol::GenerateContent,
            json!({
                "contents":[{"role":"user","parts":[{"text":"hi"}]},{"role":"model","parts":[{"text":"hello"}]}],
                "tools":[{"functionDeclarations":[{"name":"lookup","parametersJsonSchema":{"type":"object"}}]}],
                "toolConfig":{"functionCallingConfig":{"mode":"ANY"}},
                "generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"},"responseMimeType":"application/json"}
            }),
            vec![
                ("/messages/1/role", Some("assistant"), "model"),
                ("/tool_choice", Some("required"), "ANY"),
                (
                    "/output_format/kind",
                    Some("json_object"),
                    "application/json",
                ),
                ("/reasoning/effort", Some("high"), "HIGH"),
            ],
            vec![("/generationConfig/thinkingConfig/thinkingLevel", "high")],
        ),
        (
            Protocol::GenerateContent,
            json!({
                "contents":[{"role":"user","parts":[{"text":"hi"}]},{"role":"model","parts":[{"text":"hello"}]}],
                "tools":[{"functionDeclarations":[{"name":"lookup","parametersJsonSchema":{"type":"object"}}]}],
                "toolConfig":{"functionCallingConfig":{"mode":"ANY"}},
                "generationConfig":{"thinkingConfig":{"thinkingLevel":"vendor_level"},"responseMimeType":"application/json"}
            }),
            vec![
                ("/messages/1/role", Some("assistant"), "model"),
                ("/tool_choice", Some("required"), "ANY"),
                (
                    "/output_format/kind",
                    Some("json_object"),
                    "application/json",
                ),
                ("/reasoning/effort", None, "vendor_level"),
            ],
            vec![(
                "/generationConfig/thinkingConfig/thinkingLevel",
                "vendor_level",
            )],
        ),
        (
            Protocol::Interactions,
            json!({"model":"m","input":"hi","generation_config":{
                "thinking_level":"HIGH","thinking_summaries":"AUTO","tool_choice":"vendor_choice"
            }}),
            vec![
                ("/reasoning/effort", Some("high"), "HIGH"),
                ("/reasoning/summary", Some("auto"), "AUTO"),
                ("/tool_choice", None, "vendor_choice"),
            ],
            vec![
                ("/generation_config/thinking_level", "high"),
                ("/generation_config/thinking_summaries", "auto"),
            ],
        ),
        (
            Protocol::Interactions,
            json!({"model":"m","input":"hi","generation_config":{
                "thinking_level":"HIGH","thinking_summaries":"vendor_summary","tool_choice":"vendor_choice"
            }}),
            vec![
                ("/reasoning/effort", Some("high"), "HIGH"),
                ("/reasoning/summary", None, "vendor_summary"),
                ("/tool_choice", None, "vendor_choice"),
            ],
            vec![
                ("/generation_config/thinking_level", "high"),
                ("/generation_config/thinking_summaries", "vendor_summary"),
            ],
        ),
    ];
    for (protocol, payload, model_tokens, wire_tokens) in cases {
        assert_enum_request_round_trip(protocol, &payload, &model_tokens, &wire_tokens);
    }
}

#[rstest]
#[tokio::test]
async fn complete_native_response_survives_streaming_and_buffering(
    #[values(
        Protocol::ChatCompletions,
        Protocol::Responses,
        Protocol::Messages,
        Protocol::GenerateContent,
        Protocol::Interactions
    )]
    protocol: Protocol,
) {
    let transcoder = Transcoder::default();
    let fixture = wire_fixture(protocol);
    let expected = Bytes::from_static(fixture.response);
    let client = ClientContext::new(protocol);
    let decoded = transcoder
        .decode_response(HttpResponse::new(body(expected.clone())), protocol)
        .await
        .unwrap_or_else(|error| panic!("{protocol} response fails to decode: {error}"));
    let ModelResponseBody::Complete(expected) = decoded.body() else {
        panic!("{protocol} fixture is not complete")
    };
    let expected = expected.clone();
    let reencoded = transcoder
        .encode_response(decoded, &client)
        .await
        .unwrap_or_else(|error| panic!("{protocol} response fails to reencode: {error}"));
    let actual = transcoder
        .decode_response(reencoded, protocol)
        .await
        .unwrap_or_else(|error| panic!("{protocol} response fails to round trip: {error}"));
    let ModelResponseBody::Complete(actual) = actual.into_body() else {
        panic!("{protocol} round trip is not complete")
    };
    assert_eq!(
        semantic_model(&actual),
        semantic_model(&expected),
        "{protocol}"
    );

    let expected = Bytes::from_static(fixture.response);
    let decoded = transcoder
        .decode_response(HttpResponse::new(body(expected.clone())), protocol)
        .await
        .expect("response decodes");
    let streaming_client =
        ClientContext::new(client.endpoint().clone().with_stream(true)).with_include_usage(true);
    let streamed = transcoder
        .encode_response(decoded, &streaming_client)
        .await
        .unwrap_or_else(|error| panic!("{protocol} response fails to stream: {error}"));
    let (parts, streamed_body) = streamed.into_parts();
    assert_eq!(
        parts.headers[header::CONTENT_TYPE],
        "text/event-stream",
        "{protocol}"
    );
    let streamed_bytes = collect_body(streamed_body).await;
    assert!(!sse_data(&streamed_bytes).await.is_empty(), "{protocol}");
    // Internal bookkeeping must not leak into the SSE stream.
    assert!(
        !streamed_bytes.windows(4).any(|window| window == b"mpx-"),
        "{protocol}"
    );
    let packets = (0..streamed_bytes.len())
        .map(move |offset| Ok::<_, Infallible>(Frame::data(streamed_bytes.slice(offset..=offset))));
    let streamed = HttpResponse::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .body(StreamBody::new(stream::iter(packets)))
        .expect("fixture stream is valid");
    let decoded = transcoder
        .decode_response(streamed, protocol)
        .await
        .unwrap_or_else(|error| panic!("{protocol} SSE fails to decode: {error}"));
    let buffered = transcoder
        .encode_response(decoded, &client)
        .await
        .unwrap_or_else(|error| panic!("{protocol} SSE fails to buffer: {error}"));
    let buffered = collect_body(buffered.into_body()).await;
    // The stream carries the response's content, not its original bytes.
    let content = async |bytes: Bytes| {
        let decoded = transcoder
            .decode_response(HttpResponse::new(body(bytes)), protocol)
            .await
            .expect("buffered response decodes");
        match decoded.into_body() {
            ModelResponseBody::Complete(response) => (response.content, response.stop_reason),
            _ => panic!("{protocol} buffered response is not complete"),
        }
    };
    let (actual, actual_stop) = content(buffered).await;
    let (wanted, wanted_stop) = content(expected).await;
    assert_eq!(actual_stop, wanted_stop, "{protocol}");
    assert_eq!(actual.len(), wanted.len(), "{protocol}");
    for (actual, wanted) in actual.iter().zip(&wanted) {
        if let (ContentBlock::Text { text: actual, .. }, ContentBlock::Text { text: wanted, .. }) =
            (actual, wanted)
        {
            // Native-only fields may surface as a descriptive text fallback.
            assert!(actual.ends_with(wanted.as_str()), "{protocol}");
        }
    }
}

#[test]
fn complete_ir_survives_its_event_sequence() {
    let mut response: ModelResponse =
        serde_json::from_str(include_str!("fixtures/model-response.json"))
            .expect("model response fixture decodes");
    response.citations = vec![
        mpx_protocol::Citation::builder()
            .uri("https://example.test/doc")
            .title("Doc")
            .cited_text("excerpt")
            .build(),
    ];
    let serialized = serde_json::to_value(&response).unwrap();
    assert_eq!(
        serde_json::from_value::<ModelResponse>(serialized).unwrap(),
        response,
    );
    let mut accumulator = ResponseAccumulator::new();
    accumulator.extend(response.to_stream_events());
    assert_eq!(accumulator.finish(), response);
}

#[tokio::test]
async fn native_http_error_preserves_status_and_semantics() {
    let transcoder = Transcoder::default();
    let expected = Bytes::from_static(br#"{"error":{"message":"try again","type":"rate_limit_error","code":"slow","param":"model"},"retry_after_ms":300}"#);
    let wire = HttpResponse::builder()
        .status(http::StatusCode::TOO_MANY_REQUESTS)
        .header(header::CONTENT_TYPE, "application/json")
        .body(body(expected.clone()))
        .expect("response is valid");
    let protocol = Protocol::ChatCompletions;
    let decoded = transcoder
        .decode_response(wire, protocol)
        .await
        .expect("error decodes");
    let ModelResponseBody::Error(expected) = decoded.body() else {
        panic!("expected an error")
    };
    let expected = expected.clone();
    let client = ClientContext::new(protocol);
    let response = transcoder
        .encode_response(decoded, &client)
        .await
        .expect("error encodes");
    assert_eq!(response.status(), http::StatusCode::TOO_MANY_REQUESTS);
    let actual = transcoder
        .decode_response(response, protocol)
        .await
        .expect("encoded error decodes");
    let ModelResponseBody::Error(actual) = actual.body() else {
        panic!("expected an encoded error")
    };
    assert_eq!(actual, &expected);
}

#[test]
fn edits_keep_unmodeled_native_fields_and_apply_the_ir_change() {
    let transcoder = Transcoder::default();
    let original = json!({
        "model":"old","input":[{"role":"user","content":"hello","vendor":{"a":false}}],
        "stream":false,"vendor":[null, 1]
    });
    let mut decoded = transcoder
        .decode_http_request(request("/v1/responses", &original))
        .expect("request decodes");
    decoded.body_mut().model = "new".to_owned();
    let output = transcoder
        .encode_http_request(&decoded, Protocol::Responses)
        .expect("request encodes");
    let actual: Value = serde_json::from_slice(&output.wire.into_body()).expect("request is JSON");
    let mut expected = original;
    expected["model"] = json!("new");
    expected["input"] = json!([{"type":"message","role":"user",
        "content":[{"type":"input_text","text":"hello"}],"vendor":{"a":false}}]);
    assert_eq!(actual, expected);
}

#[tokio::test]
async fn translated_errors_keep_request_id_param_and_retry_delay() {
    let transcoder = Transcoder::default();
    let upstream = br#"{"error":{"code":429,"message":"quota","status":"RESOURCE_EXHAUSTED","details":[{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"12s"}]}}"#;
    let decode = || async {
        let wire = HttpResponse::builder()
            .status(http::StatusCode::TOO_MANY_REQUESTS)
            .header(header::CONTENT_TYPE, "application/json")
            .header("x-request-id", "req_9")
            .body(body(Bytes::from_static(upstream)))
            .expect("response is valid");
        transcoder
            .decode_response(wire, Protocol::GenerateContent)
            .await
            .expect("error decodes")
    };
    let decoded = decode().await;
    let ModelResponseBody::Error(error) = decoded.body() else {
        panic!("expected an error");
    };
    assert_eq!(error.kind, mpx_protocol::ApiErrorKind::RateLimit);
    assert_eq!(error.status, Some(429));
    assert_eq!(error.request_id.as_deref(), Some("req_9"));
    assert_eq!(error.retry_after, Some(std::time::Duration::from_secs(12)));

    let encode = |decoded, protocol| {
        let transcoder = transcoder.clone();
        async move {
            let response = transcoder
                .encode_response(decoded, &ClientContext::new(protocol))
                .await
                .expect("error encodes");
            serde_json::from_slice::<Value>(&collect_body(response.into_body()).await)
                .expect("error is JSON")
        }
    };
    let messages = encode(decoded, Protocol::Messages).await;
    assert_eq!(messages["request_id"], "req_9");
    assert_eq!(messages["error"]["type"], "rate_limit_error");

    let mut decoded = decode().await;
    if let ModelResponseBody::Error(error) = decoded.body_mut() {
        error.param = Some("model".to_owned());
        error.retry_after = Some(std::time::Duration::from_millis(1500));
    }
    let edited = encode(decoded, Protocol::GenerateContent).await;
    assert_eq!(edited["error"]["details"][0]["retryDelay"], "1.500s");
    let mut decoded = decode().await;
    if let ModelResponseBody::Error(error) = decoded.body_mut() {
        error.param = Some("model".to_owned());
    }
    let chat = encode(decoded, Protocol::ChatCompletions).await;
    assert_eq!(chat["error"]["param"], "model");
}
