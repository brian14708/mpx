//! Generates model requests and responses and checks protocol translation and SSE semantics.
#![no_main]

use libfuzzer_sys::fuzz_target;
use mpx_fuzz::{
    block_on, clear_response_extra, flags, protocol, protocol_input::RoundtripInput,
    translator_from_flags,
};
use mpx_protocol::{
    ClientContext, ContentBlock, Endpoint, GenerationBody, Message, ModelRequest, ModelResponse,
    ModelResponseBody, Protocol, RequestContext, ResponseAccumulator, Role, StopReason, Usage,
};
use serde_json::{Value, json, value::to_raw_value};

fn assert_response(actual: &ModelResponse, expected: &ModelResponse) {
    // Messages rewrites foreign response ids to its `msg_` form.
    let bare = |id: &str| id.strip_prefix("msg_").unwrap_or(id).to_owned();
    assert_eq!(bare(&actual.id), bare(&expected.id));
    assert_eq!(actual.model, expected.model);
    assert_eq!(actual.stop_reason, expected.stop_reason);
    assert_eq!(actual.usage.input_tokens, expected.usage.input_tokens);
    assert_eq!(actual.usage.output_tokens, expected.usage.output_tokens);
    let blocks = |response: &ModelResponse| -> Vec<(u8, String, Option<Value>)> {
        response
            .content
            .iter()
            .map(|block| match block {
                ContentBlock::Text { text, .. } => (0, text.clone(), None),
                ContentBlock::ToolCall {
                    name, arguments, ..
                } => (
                    1,
                    name.clone(),
                    Some(arguments.value().expect("generated tool JSON")),
                ),
                block => panic!("unexpected block in supported response: {block:?}"),
            })
            .collect()
    };
    assert_eq!(blocks(actual), blocks(expected));
}

fuzz_target!(|input: RoundtripInput| {
    let origin = protocol(input.origin);
    let target = protocol(input.target);
    let translator = translator_from_flags(input.flags);
    let roundtrip_flags = flags::RoundtripFlags::from_bits_retain(input.flags);
    let value = String::from_utf8_lossy(&input.text);
    let mut request = ModelRequest::builder()
        .model("fuzz-model")
        .session_id("fuzz-session")
        .instructions(vec![ContentBlock::text(format!("instruction {value}"))])
        .messages(vec![
            Message::text(Role::User, format!("question {value}")),
            Message::text(Role::Assistant, format!("answer {value}")),
            Message::text(Role::User, format!("followup {value}")),
        ])
        .stream(roundtrip_flags.contains(flags::RoundtripFlags::STREAM_REQUEST))
        .build();
    request.sampling.max_output_tokens = Some(128);
    let source = http::Request::builder()
        .extension(RequestContext::new(ClientContext::new(origin)))
        .body(request.clone())
        .unwrap();
    let encoded = translator
        .encode_request(&source, origin)
        .expect("model request encodes");
    let (mut parts, body) = encoded.wire.into_parts();
    parts.extensions.clear();
    let wire: Value = serde_json::from_str(body.get()).unwrap();
    let mut vendor_wire = wire.clone();
    vendor_wire["fuzz_vendor_field"] = json!({"text": value});
    let vendor_wire = to_raw_value(&vendor_wire).unwrap();
    let vendor_decoded = translator
        .decode_request(http::Request::from_parts(parts.clone(), vendor_wire))
        .expect("generated request with vendor fields decodes");
    assert_eq!(
        vendor_decoded
            .body()
            .extra
            .as_ref()
            .map(|extra| extra.protocol()),
        Some(origin)
    );
    let wire = to_raw_value(&wire).unwrap();
    let mut decoded = translator
        .decode_request(http::Request::from_parts(parts, wire))
        .expect("generated wire request decodes");
    let expected = decoded.body().clone();
    let reencoded = translator
        .encode_request(&decoded, origin)
        .expect("native request reencodes");
    let actual = translator
        .decode_request(reencoded.wire)
        .expect("re-encoded native request decodes");
    assert_eq!(expected, *actual.body());
    // Unknown native fields are intentionally omitted from this supported-subset test.
    decoded.body_mut().extra = None;
    decoded.body_mut().metadata.clear();
    let encoded = translator
        .encode_request(&decoded, target)
        .expect("supported request translates");
    let (mut parts, body) = encoded.wire.into_parts();
    parts.extensions.clear();
    let decoded = translator
        .decode_request(http::Request::from_parts(parts, body))
        .expect("translated request decodes");
    // Typed extensions are protocol-specific and outside the portable request subset.
    let mut portable_request = request.clone();
    portable_request.metadata.clear();
    portable_request.extensions = Default::default();
    let mut portable_decoded = decoded.body().clone();
    portable_decoded.extensions = Default::default();
    portable_decoded.metadata = request.metadata.clone();
    // Translation may synthesize provider cache controls.
    portable_decoded.prompt_cache = None;
    portable_decoded.extra = None;
    assert_eq!(portable_request, portable_decoded);

    let mut response = ModelResponse::builder()
        .id("fuzz-response")
        .model("fuzz-model")
        .content(vec![ContentBlock::text(format!("output {value}"))])
        .usage(
            Usage::builder()
                .input_tokens(u64::from(input.flags) + 1)
                .output_tokens(u64::from(input.flags) + 2)
                .build(),
        )
        .build();
    if roundtrip_flags.contains(flags::RoundtripFlags::TOOL_RESPONSE) {
        let tool = ContentBlock::tool_call(
            "call-fuzz",
            "lookup",
            json!({
                "value": value,
                "nested": [null, true, 42],
                "large": 9696E63,
                "precise": 0.9993960348052411
            })
            .to_string(),
        );
        if !roundtrip_flags.contains(flags::RoundtripFlags::TOOL_BEFORE_TEXT)
            || origin == Protocol::ChatCompletions
            || target == Protocol::ChatCompletions
        {
            response.content.push(tool);
        } else {
            response.content.insert(0, tool);
        }
        response.stop_reason = StopReason::ToolUse;
    }
    let mut accumulator = ResponseAccumulator::new();
    accumulator.extend(response.to_stream_events());
    assert_eq!(accumulator.finish(), response);

    let native = block_on(translator.encode_generation(
        http::Response::new(ModelResponseBody::Complete(response.clone())),
        &ClientContext::new(origin),
    ))
    .expect("supported response encodes");
    let (parts, GenerationBody::Json(raw)) = native.into_parts() else {
        panic!("expected JSON for a buffered response");
    };
    for streaming in [false, true] {
        let mut decoded = translator
            .decode_generation(
                http::Response::from_parts(parts.clone(), GenerationBody::Json(raw.clone())),
                origin,
            )
            .expect("generated response decodes");
        let native_expected = match decoded.body() {
            ModelResponseBody::Complete(response) => Some(response.clone()),
            _ => None,
        };
        // Native envelope extensions are outside the shared supported subset.
        if let ModelResponseBody::Complete(response) = decoded.body_mut() {
            clear_response_extra(response);
        }
        let client = ClientContext::new(Endpoint::from(target).with_stream(streaming))
            .with_include_usage(true);
        let encoded = block_on(translator.encode_generation(decoded, &client))
            .expect("supported response translates");
        let decoded = translator
            .decode_generation(encoded, target)
            .expect("translated response decodes");
        let actual = match decoded.into_body() {
            ModelResponseBody::Complete(response) => response,
            ModelResponseBody::Stream(events) => {
                let events = block_on(events.into_events()).expect("generated SSE events");
                assert!(
                    !events
                        .iter()
                        .any(|event| matches!(event, mpx_protocol::StreamEvent::Error { .. }))
                );
                let mut accumulator = ResponseAccumulator::new();
                accumulator.extend(events);
                accumulator.finish()
            }
            body => panic!("generated response failed: {body:?}"),
        };
        if origin == target {
            let mut expected = native_expected.expect("complete native response");
            clear_response_extra(&mut expected);
            let mut actual = actual;
            clear_response_extra(&mut actual);
            assert_eq!(expected, actual);
        } else {
            assert_response(&actual, &response);
        }
    }
});
