use futures_util::{TryStreamExt as _, stream};
use http::{Response as HttpResponse, header};
use mpx_codec::{ClientContext, ModelResponseBody, Transcoder, WireResponseBody};
use mpx_model::{EnumToken, ModelRequest, Protocol, Role};
use rstest::rstest;
use serde_json::{Value, json};

use super::{decode_request_json, encode_request_json, semantic_model, wire_fixture};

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
    let expected = fixture.request;
    let wire = http::Request::post(fixture.path)
        .header(header::CONTENT_TYPE, "application/json")
        .body(expected)
        .expect("fixture request is valid");
    let decoded = transcoder
        .decode_json_request(wire)
        .unwrap_or_else(|error| panic!("{protocol} request fails to decode: {error}"));
    let reencoded = transcoder
        .encode_request(&decoded, protocol)
        .unwrap_or_else(|error| panic!("{protocol} request fails to reencode: {error}"));
    let actual = transcoder
        .decode_request(reencoded.wire)
        .unwrap_or_else(|error| panic!("{protocol} request fails to round trip: {error}"));
    assert_eq!(
        semantic_model(actual.body()),
        semantic_model(decoded.body()),
        "{protocol}"
    );
}

#[rstest]
#[case(Protocol::ChatCompletions, json!({"model":"m","messages":[{"role":"critic","content":"review"}]}), "/messages/0/role")]
#[case(Protocol::Responses, json!({"model":"m","input":[{"type":"message","role":"critic","content":"review"}]}), "/input/0/role")]
#[case(Protocol::Messages, json!({"model":"m","max_tokens":16,"messages":[{"role":"critic","content":"review"}]}), "/messages/0/role")]
#[case(Protocol::GenerateContent, json!({"contents":[{"role":"critic","parts":[{"text":"review"}]}]}), "/contents/0/role")]
fn provider_defined_roles_round_trip(
    #[case] protocol: Protocol,
    #[case] input: Value,
    #[case] role_path: &str,
) {
    let transcoder = Transcoder::default();
    let decoded = decode_request_json(&transcoder, wire_fixture(protocol).path, &input);
    assert_eq!(
        decoded.body().messages[0].role,
        EnumToken::unknown("critic")
    );
    let wire = encode_request_json(&transcoder, &decoded, protocol);
    assert_eq!(wire.pointer(role_path), Some(&json!("critic")));
}

#[rstest]
#[case(Protocol::ChatCompletions, "messages")]
#[case(Protocol::Responses, "input")]
fn openai_developer_roles_normalize_to_system_and_replay_in_place(
    #[case] protocol: Protocol,
    #[case] field: &str,
) {
    let transcoder = Transcoder::default();
    let input = json!({"model":"m",(field):[
        {"role":"developer","content":"Policy"},
        {"role":"user","content":"Hi"},
        {"role":"system","content":"More instructions"}
    ]});
    let decoded = decode_request_json(&transcoder, wire_fixture(protocol).path, &input);
    let model = serde_json::to_value(decoded.body()).unwrap();
    assert_eq!(
        model["messages"][0]["role"],
        json!({"value":"system","text":"developer"})
    );
    assert_eq!(model["messages"][2]["role"], json!({"value":"system"}));
    let restored: ModelRequest = serde_json::from_value(model).unwrap();
    assert_eq!(&restored, decoded.body());
    let mut decoded = decoded.map(|_| restored);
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

#[track_caller]
fn assert_enum_request_round_trip(
    protocol: Protocol,
    input: &Value,
    tokens: &[(&str, Option<&str>, &str)],
    wire_fields: &[(&str, &str)],
) {
    let transcoder = Transcoder::default();
    let decoded = decode_request_json(&transcoder, wire_fixture(protocol).path, input);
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

    let wire = encode_request_json(&transcoder, &decoded.map(|_| restored), protocol);
    for &(pointer, text) in wire_fields {
        assert_eq!(
            wire.pointer(pointer).and_then(Value::as_str),
            Some(text),
            "{protocol} wire {pointer}"
        );
    }
}

#[test]
fn enum_tokens_round_trip() {
    assert_enum_request_round_trip(
        Protocol::ChatCompletions,
        &json!({
            "model":"m","reasoning_effort":"vendor_effort","service_tier":"vendor_tier",
            "response_format":{"type":"vendor_format"},
            "messages":[{"role":"user","content":[
                {"type":"input_audio","input_audio":{"data":"YQ==","format":"mpeg"}},
                {"type":"image_url","image_url":{"url":"https://example.test/image.png","detail":"vendor_detail"}}
            ]}]
        }),
        &[
            ("/reasoning/effort", None, "vendor_effort"),
            ("/service_tier", None, "vendor_tier"),
            ("/output_format/kind", None, "vendor_format"),
            ("/messages/0/content/0/format", Some("mp3"), "mpeg"),
            ("/messages/0/content/1/detail", None, "vendor_detail"),
        ],
        &[
            ("/reasoning_effort", "vendor_effort"),
            ("/service_tier", "vendor_tier"),
            ("/response_format/type", "vendor_format"),
            ("/messages/0/content/0/input_audio/format", "mp3"),
            ("/messages/0/content/1/image_url/detail", "vendor_detail"),
        ],
    );
    assert_enum_request_round_trip(
        Protocol::Responses,
        &json!({"model":"m","input":"hi","reasoning":{"effort":"ultra","summary":"hidden"}}),
        &[
            ("/reasoning/effort", Some("max"), "ultra"),
            ("/reasoning/summary", Some("none"), "hidden"),
        ],
        &[
            ("/reasoning/effort", "ultra"),
            ("/reasoning/summary", "hidden"),
        ],
    );
    assert_enum_request_round_trip(
        Protocol::Messages,
        &json!({
            "model":"m","max_tokens":128,"messages":[{"role":"user","content":"hi"}],
            "thinking":{"type":"adaptive","display":"vendor_display"},
            "output_config":{"effort":"vendor_effort"}
        }),
        &[
            ("/reasoning/effort", None, "vendor_effort"),
            ("/reasoning/summary", None, "vendor_display"),
        ],
        &[
            ("/thinking/display", "vendor_display"),
            ("/output_config/effort", "vendor_effort"),
        ],
    );
    assert_enum_request_round_trip(
        Protocol::GenerateContent,
        &json!({
            "contents":[{"role":"user","parts":[{"text":"hi"}]},{"role":"model","parts":[{"text":"hello"}]}],
            "tools":[{"functionDeclarations":[{"name":"lookup","parametersJsonSchema":{"type":"object"}}]}],
            "toolConfig":{"functionCallingConfig":{"mode":"ANY"}},
            "generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"},"responseMimeType":"application/json"}
        }),
        &[
            ("/messages/1/role", Some("assistant"), "model"),
            ("/tool_choice", Some("required"), "ANY"),
            (
                "/output_format/kind",
                Some("json_object"),
                "application/json",
            ),
            ("/reasoning/effort", Some("high"), "HIGH"),
        ],
        &[("/generationConfig/thinkingConfig/thinkingLevel", "HIGH")],
    );
    for (summary, display) in [("AUTO", Some("auto")), ("vendor_summary", None)] {
        assert_enum_request_round_trip(
            Protocol::Interactions,
            &json!({"model":"m","input":"hi","generation_config":{
                "thinking_level":"HIGH","thinking_summaries":summary,"tool_choice":"vendor_choice"
            }}),
            &[
                ("/reasoning/effort", Some("high"), "HIGH"),
                ("/reasoning/summary", display, summary),
                ("/tool_choice", None, "vendor_choice"),
            ],
            &[
                ("/generation_config/thinking_level", "HIGH"),
                ("/generation_config/thinking_summaries", summary),
            ],
        );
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
    let client = ClientContext::new(protocol);
    let decoded = transcoder
        .decode_reply(
            HttpResponse::new(WireResponseBody::Json(
                serde_json::from_slice(fixture.response).unwrap(),
            )),
            protocol,
        )
        .unwrap();
    let ModelResponseBody::Complete(expected) = decoded.body() else {
        panic!("expected a complete {protocol} fixture")
    };
    let expected = expected.clone();
    let reencoded = transcoder.encode_reply(decoded, &client).unwrap();
    let round_trip = transcoder.decode_reply(reencoded, protocol).unwrap();
    let ModelResponseBody::Complete(actual) = round_trip.body() else {
        panic!("expected a complete {protocol} response")
    };
    assert_eq!(semantic_model(actual), semantic_model(&expected));

    let streaming_client =
        ClientContext::new(client.endpoint().clone().with_stream(true)).with_include_usage(true);
    let streamed = transcoder
        .encode_reply(round_trip, &streaming_client)
        .unwrap();
    let (parts, stream) = streamed.into_parts();
    assert_eq!(parts.headers[header::CONTENT_TYPE], "text/event-stream");
    let WireResponseBody::Sse(frames) = stream else {
        panic!("expected SSE")
    };
    let frames = frames.try_collect::<Vec<_>>().await.unwrap();
    assert!(
        frames
            .iter()
            .all(|frame| !frame.data.contains("mpx-") && !frame.event.contains("mpx-")),
        "{protocol}"
    );
    let wire = WireResponseBody::sse(stream::iter(frames.into_iter().map(Ok)));
    let decoded = transcoder
        .decode_reply(HttpResponse::from_parts(parts, wire), protocol)
        .unwrap();
    let buffered = transcoder.buffer_stream(decoded, &client).await.unwrap();
    let buffered = transcoder.encode_reply(buffered, &client).unwrap();
    let decoded = transcoder.decode_reply(buffered, protocol).unwrap();
    let ModelResponseBody::Complete(actual) = decoded.into_body() else {
        panic!("expected a complete buffered {protocol} response")
    };
    assert_eq!(actual.stop_reason, expected.stop_reason);
    assert_eq!(
        semantic_model(&actual.content),
        semantic_model(&expected.content)
    );
}

#[test]
fn edits_keep_unmodeled_native_fields_and_apply_the_ir_change() {
    let transcoder = Transcoder::default();
    let original = json!({
        "model":"old","input":[{"role":"user","content":"hello","vendor":{"a":false}}],
        "stream":false,"vendor":[null, 1]
    });
    let mut decoded = decode_request_json(&transcoder, "/v1/responses", &original);
    decoded.body_mut().model = "new".to_owned();
    let actual = encode_request_json(&transcoder, &decoded, Protocol::Responses);
    let mut expected = original;
    expected["model"] = json!("new");
    expected["input"] = json!([{"type":"message","role":"user",
        "content":[{"type":"input_text","text":"hello"}],"vendor":{"a":false}}]);
    assert_eq!(actual, expected);
}
