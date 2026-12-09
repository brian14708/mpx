use mpx_tower::transport::{HttpReply as _, HttpTranslator as _};
use std::convert::Infallible;

use bytes::Bytes;
use futures_util::stream;
use http::{Response as HttpResponse, header};
use http_body::Frame;
use http_body_util::StreamBody;
use mpx_protocol::{
    ClientContext, ContentBlock, ModelResponse, ModelResponseBody, Protocol, ResponseAccumulator,
    Role, Translator,
};
use serde_json::{Value, json};

use super::{body, collect_body, request, semantic_model, sse_data};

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

#[tokio::test]
async fn native_requests_round_trip_semantically() {
    let translator = Translator::default();
    for fixture in WIRE_FIXTURES {
        let protocol = fixture.protocol;
        let expected = Bytes::from_static(fixture.request);
        let wire = http::Request::post(fixture.path)
            .header(header::CONTENT_TYPE, "application/json")
            .body(expected)
            .expect("fixture request is valid");
        let decoded = translator
            .decode_http_request(wire)
            .unwrap_or_else(|error| panic!("{protocol} request fails to decode: {error}"));
        let expected = decoded.body().clone();
        let reencoded = translator
            .encode_http_request(&decoded, protocol)
            .unwrap_or_else(|error| panic!("{protocol} request fails to reencode: {error}"));
        let actual = translator
            .decode_http_request(reencoded.wire)
            .unwrap_or_else(|error| panic!("{protocol} request fails to round trip: {error}"));
        assert_eq!(
            semantic_model(actual.body()),
            semantic_model(&expected),
            "{protocol}"
        );
    }
}

#[test]
fn provider_defined_roles_round_trip() {
    let translator = Translator::default();
    for (protocol, path, input, role_path) in [
        (
            Protocol::ChatCompletions,
            "/v1/chat/completions",
            json!({"model":"m","messages":[{"role":"critic","content":"review"}]}),
            "/messages/0/role",
        ),
        (
            Protocol::Responses,
            "/v1/responses",
            json!({
                "model":"m",
                "input":[{"type":"message","role":"critic","content":"review"}]
            }),
            "/input/0/role",
        ),
        (
            Protocol::Messages,
            "/v1/messages",
            json!({
                "model":"m",
                "max_tokens":16,
                "messages":[{"role":"critic","content":"review"}]
            }),
            "/messages/0/role",
        ),
        (
            Protocol::GenerateContent,
            "/v1beta/models/m:generateContent",
            json!({"contents":[{"role":"critic","parts":[{"text":"review"}]}]}),
            "/contents/0/role",
        ),
    ] {
        let decoded = translator
            .decode_http_request(request(path, &input))
            .unwrap_or_else(|error| panic!("{protocol} fails to decode: {error}"));
        assert_eq!(
            decoded.body().messages[0].role,
            Role::Other("critic".into()),
            "{protocol}"
        );
        let encoded = translator
            .encode_http_request(&decoded, protocol)
            .unwrap_or_else(|error| panic!("{protocol} fails to encode: {error}"));
        let wire: Value = serde_json::from_slice(encoded.wire.body()).unwrap();
        assert_eq!(
            wire.pointer(role_path),
            Some(&json!("critic")),
            "{protocol}"
        );
    }
}

#[test]
fn native_enum_values_round_trip_with_canonical_known_values() {
    let translator = Translator::default();
    for (protocol, path, input, expected) in [
        (
            Protocol::ChatCompletions,
            "/v1/chat/completions",
            json!({"model":"m","messages":[{"role":"user","content":[
                {"type":"input_audio","input_audio":{"data":"YQ==","format":"mpeg"}},
                {"type":"image_url","image_url":{"url":"https://example.test/image.png","detail":"vendor_detail"}}
            ]}],"reasoning_effort":"vendor_effort","service_tier":"vendor_tier"}),
            &[
                ("/reasoning_effort", "vendor_effort"),
                ("/service_tier", "vendor_tier"),
                ("/messages/0/content/0/input_audio/format", "mp3"),
                ("/messages/0/content/1/image_url/detail", "vendor_detail"),
            ][..],
        ),
        (
            Protocol::Responses,
            "/v1/responses",
            json!({"model":"m","input":"hi",
                "reasoning":{"effort":"ultra","summary":"vendor_summary"}}),
            &[
                ("/reasoning/effort", "max"),
                ("/reasoning/summary", "vendor_summary"),
            ][..],
        ),
        (
            Protocol::Messages,
            "/v1/messages",
            json!({"model":"m","max_tokens":128,"messages":[{"role":"user","content":"hi"}],
                "thinking":{"type":"adaptive","display":"vendor_display"},
                "output_config":{"effort":"vendor_effort"}}),
            &[
                ("/thinking/display", "vendor_display"),
                ("/output_config/effort", "vendor_effort"),
            ][..],
        ),
        (
            Protocol::GenerateContent,
            "/v1beta/models/m:generateContent",
            json!({"contents":[{"role":"user","parts":[{"text":"hi"}]}],
                "generationConfig":{"thinkingConfig":{"thinkingLevel":"vendor_level"}}}),
            &[(
                "/generationConfig/thinkingConfig/thinkingLevel",
                "vendor_level",
            )][..],
        ),
        (
            Protocol::Interactions,
            "/v1/interactions",
            json!({"model":"m","input":"hi","generation_config":{
                "thinking_level":"HIGH","thinking_summaries":"vendor_summary"}}),
            &[
                ("/generation_config/thinking_level", "high"),
                ("/generation_config/thinking_summaries", "vendor_summary"),
            ][..],
        ),
    ] {
        let decoded = translator
            .decode_http_request(request(path, &input))
            .unwrap();
        let reasoning = decoded.body().reasoning.as_ref().unwrap();
        let serialized = serde_json::to_value(reasoning).unwrap();
        assert_eq!(
            serde_json::from_value::<mpx_protocol::ReasoningParams>(serialized).unwrap(),
            *reasoning
        );
        let wire = translator
            .encode_http_request(&decoded, protocol)
            .unwrap()
            .wire;
        let actual: Value = serde_json::from_slice(wire.body()).unwrap();
        for (pointer, expected) in expected {
            assert_eq!(
                actual.pointer(pointer).and_then(Value::as_str),
                Some(*expected),
                "{protocol} {pointer}"
            );
        }
    }
}

#[tokio::test]
async fn reencoded_float_extensions_keep_their_value_bits() {
    let translator = Translator::default();
    let original = Bytes::from_static(
        br#"{"model":"m","input":"hi","vendor_float":9696E63,"vendor_precise":0.9993960348052411,"vendor_subnormal":4.9406564584124654e-324,"vendor_negative_zero":-0.0}"#,
    );
    let expected: Value = serde_json::from_slice(&original).unwrap();
    let wire = http::Request::post("/v1/responses")
        .header(header::CONTENT_TYPE, "application/json")
        .body(original)
        .unwrap();
    let decoded = translator
        .decode_http_request(wire)
        .expect("request decodes");
    let encoded = translator
        .encode_http_request(&decoded, Protocol::Responses)
        .expect("request reencodes");
    let actual: Value = serde_json::from_slice(&encoded.wire.into_body()).unwrap();

    for key in [
        "vendor_float",
        "vendor_precise",
        "vendor_subnormal",
        "vendor_negative_zero",
    ] {
        let expected = expected[key].as_f64().unwrap();
        let actual = actual[key].as_f64().unwrap();
        assert_eq!(actual.to_bits(), expected.to_bits(), "{key}");
    }
}

#[tokio::test]
async fn complete_native_response_survives_streaming_and_buffering() {
    let translator = Translator::default();
    for fixture in WIRE_FIXTURES {
        let protocol = fixture.protocol;
        let expected = Bytes::from_static(fixture.response);
        let client = ClientContext::new(protocol);
        let decoded = translator
            .decode_response(HttpResponse::new(body(expected.clone())), protocol)
            .await
            .unwrap_or_else(|error| panic!("{protocol} response fails to decode: {error}"));
        let ModelResponseBody::Complete(expected) = decoded.body() else {
            panic!("{protocol} fixture is not complete")
        };
        let expected = expected.clone();
        let reencoded = translator
            .encode_response(decoded, &client)
            .await
            .unwrap_or_else(|error| panic!("{protocol} response fails to reencode: {error}"));
        let actual = translator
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
        let decoded = translator
            .decode_response(HttpResponse::new(body(expected.clone())), protocol)
            .await
            .expect("response decodes");
        let streaming_client = ClientContext::new(client.endpoint().clone().with_stream(true))
            .with_include_usage(true);
        let streamed = translator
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
        let packets = (0..streamed_bytes.len()).map(move |offset| {
            Ok::<_, Infallible>(Frame::data(streamed_bytes.slice(offset..=offset)))
        });
        let streamed = HttpResponse::builder()
            .header(header::CONTENT_TYPE, "text/event-stream")
            .body(StreamBody::new(stream::iter(packets)))
            .expect("fixture stream is valid");
        let decoded = translator
            .decode_response(streamed, protocol)
            .await
            .unwrap_or_else(|error| panic!("{protocol} SSE fails to decode: {error}"));
        let buffered = translator
            .encode_response(decoded, &client)
            .await
            .unwrap_or_else(|error| panic!("{protocol} SSE fails to buffer: {error}"));
        let buffered = collect_body(buffered.into_body()).await;
        // The stream carries the response's content, not its original bytes.
        let content = async |bytes: Bytes| {
            let decoded = translator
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
            if let (
                ContentBlock::Text { text: actual, .. },
                ContentBlock::Text { text: wanted, .. },
            ) = (actual, wanted)
            {
                // Native-only fields may surface as a descriptive text fallback.
                assert!(actual.ends_with(wanted.as_str()), "{protocol}");
            }
        }
    }
}

#[test]
fn complete_ir_survives_its_event_sequence() {
    let response: ModelResponse =
        serde_json::from_str(include_str!("fixtures/model-response.json"))
            .expect("model response fixture decodes");
    let mut accumulator = ResponseAccumulator::new();
    accumulator.extend(response.to_stream_events());
    assert_eq!(accumulator.finish(), response);
}

#[tokio::test]
async fn native_http_error_preserves_status_and_semantics() {
    let translator = Translator::default();
    let expected = Bytes::from_static(br#"{"error":{"message":"try again","type":"rate_limit_error","code":"slow","param":"model"},"retry_after_ms":300}"#);
    let wire = HttpResponse::builder()
        .status(http::StatusCode::TOO_MANY_REQUESTS)
        .header(header::CONTENT_TYPE, "application/json")
        .body(body(expected.clone()))
        .expect("response is valid");
    let protocol = Protocol::ChatCompletions;
    let decoded = translator
        .decode_response(wire, protocol)
        .await
        .expect("error decodes");
    let ModelResponseBody::Error(expected) = decoded.body() else {
        panic!("expected an error")
    };
    let expected = expected.clone();
    let client = ClientContext::new(protocol);
    let response = translator
        .encode_response(decoded, &client)
        .await
        .expect("error encodes");
    assert_eq!(response.status(), http::StatusCode::TOO_MANY_REQUESTS);
    let actual = translator
        .decode_response(response, protocol)
        .await
        .expect("encoded error decodes");
    let ModelResponseBody::Error(actual) = actual.body() else {
        panic!("expected an encoded error")
    };
    assert_eq!(actual, &expected);
}

#[tokio::test]
async fn edits_keep_unmodeled_native_fields_and_apply_the_ir_change() {
    let translator = Translator::default();
    let original = json!({
        "model":"old","input":[{"role":"user","content":"hello","vendor":{"a":false}}],
        "stream":false,"vendor":[null, 1]
    });
    let mut decoded = translator
        .decode_http_request(request("/v1/responses", &original))
        .expect("request decodes");
    decoded.body_mut().model = "new".to_owned();
    let output = translator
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
async fn editing_a_responses_text_part_retains_its_modeled_provider_fields() {
    let original = json!({
        "id":"resp_x","model":"m","status":"completed","object":"response",
        "output":[{"id":"wire_item","type":"message","role":"assistant","status":"completed",
            "content":[{"type":"output_text","text":"old","annotations":[],"vendor_part":true}],
            "vendor_message":true}],
        "vendor_data":{"flag":true}
    });
    let translator = Translator::default();
    let prepared = translator
        .translate_http_request(
            request("/v1/responses", &json!({"model":"m","input":"hello"})),
            Protocol::Responses,
        )
        .unwrap();
    let mut response = prepared
        .reply
        .decode(HttpResponse::new(body(original.to_string())))
        .await
        .unwrap();
    let ModelResponseBody::Complete(model) = response.body_mut() else {
        panic!("expected a complete model response")
    };
    let ContentBlock::Text { text, .. } = &mut model.content[0] else {
        panic!("expected text")
    };
    *text = "edited".to_owned();
    let response = prepared.reply.encode(response).await.unwrap();
    let value = super::collect_json(response.into_body()).await;
    assert_eq!(value["output"][0]["content"][0]["text"], "edited");
    assert_eq!(value["output"][0]["content"][0]["vendor_part"], true);
    assert_eq!(value["vendor_data"]["flag"], true);
}

#[tokio::test]
async fn reordering_response_parts_does_not_reassign_wire_item_metadata() {
    let original = json!({
        "id":"resp_x","model":"m","status":"completed","object":"response",
        "output":[{"id":"wire_item","type":"message","role":"assistant","status":"completed",
            "content":[{"type":"output_text","text":"first","vendor_part":1},
                {"type":"output_text","text":"second","vendor_part":2}],
            "vendor_message":true}]
    });
    let translator = Translator::default();
    let prepared = translator
        .translate_http_request(
            request("/v1/responses", &json!({"model":"m","input":"hello"})),
            Protocol::Responses,
        )
        .unwrap();
    let mut response = prepared
        .reply
        .decode(HttpResponse::new(body(original.to_string())))
        .await
        .unwrap();
    let ModelResponseBody::Complete(model) = response.body_mut() else {
        panic!("expected a complete model response")
    };
    model.content.swap(0, 1);
    let response = prepared.reply.encode(response).await.unwrap();
    let value = super::collect_json(response.into_body()).await;
    let parts = value["output"][0]["content"].as_array().unwrap();
    assert_eq!(parts[0]["text"], "second");
    assert_eq!(parts[0]["vendor_part"], 2);
    assert_eq!(parts[1]["text"], "first");
    assert_eq!(parts[1]["vendor_part"], 1);
}

#[tokio::test]
async fn translated_errors_keep_request_id_param_and_retry_delay() {
    let translator = Translator::default();
    let upstream = br#"{"error":{"code":429,"message":"quota","status":"RESOURCE_EXHAUSTED","details":[{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"12s"}]}}"#;
    let decode = || async {
        let wire = HttpResponse::builder()
            .status(http::StatusCode::TOO_MANY_REQUESTS)
            .header(header::CONTENT_TYPE, "application/json")
            .header("x-request-id", "req_9")
            .body(body(Bytes::from_static(upstream)))
            .expect("response is valid");
        translator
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
        let translator = translator.clone();
        async move {
            let response = translator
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
