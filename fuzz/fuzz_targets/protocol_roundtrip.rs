//! Generates model requests and responses and checks protocol translation, replay, and SSE semantics.
#![no_main]

use bytes::Bytes;
use http_body_util::Full;
use libfuzzer_sys::fuzz_target;
use mpx_fuzz::{
    block_on, collect, flags, protocol, protocol_input::RoundtripInput, translator_from_flags,
};
use mpx_protocol::{
    ClientContext, ContentBlock, Endpoint, Message, ModelRequest, ModelResponse, ModelResponseBody,
    Protocol, RequestContext, ResponseAccumulator, Role, StopReason, Usage, prelude::*,
};
use serde_json::{Value, json};

fn text(blocks: &[ContentBlock]) -> String {
    blocks
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Text { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect()
}

fn assert_response(actual: &ModelResponse, expected: &ModelResponse, native: bool) {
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
    if native {
        let tool_ids = |response: &ModelResponse| -> Vec<String> {
            response
                .content
                .iter()
                .filter_map(|block| match block {
                    ContentBlock::ToolCall { id, .. } => Some(id.as_str().to_owned()),
                    _ => None,
                })
                .collect()
        };
        assert_eq!(tool_ids(actual), tool_ids(expected));
    }
}

fuzz_target!(|input: RoundtripInput| {
    let origin = protocol(input.origin);
    let target = protocol(input.target);
    let translator = translator_from_flags(input.flags);
    let roundtrip_flags = flags::RoundtripFlags::from_bits_retain(input.flags);
    let value = String::from_utf8_lossy(&input.text);
    let mut request = ModelRequest::builder()
        .model("fuzz-model")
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
    let mut wire: Value = serde_json::from_slice(&body).unwrap();
    wire["fuzz_vendor_field"] = json!({"text": value});
    let wire = Bytes::from(wire.to_string());
    let mut decoded = translator
        .decode_request(http::Request::from_parts(parts, wire.clone()))
        .expect("generated wire request decodes");
    let replay = translator
        .encode_request(&decoded, origin)
        .expect("native request replays");
    assert_eq!(replay.wire.into_body(), wire);
    decoded.context_mut().disable_replay();
    // Unknown native fields are intentionally omitted from this supported-subset test.
    decoded.body_mut().extra = None;
    let encoded = translator
        .encode_request(&decoded, target)
        .expect("supported request translates");
    let (mut parts, body) = encoded.wire.into_parts();
    parts.extensions.clear();
    let decoded = translator
        .decode_request(http::Request::from_parts(parts, body))
        .expect("translated request decodes");
    assert_eq!(decoded.body().model, request.model);
    assert_eq!(decoded.body().stream, request.stream);
    assert_eq!(
        text(&decoded.body().instructions),
        text(&request.instructions)
    );
    assert_eq!(decoded.body().messages.len(), request.messages.len());
    for (actual, expected) in decoded.body().messages.iter().zip(&request.messages) {
        assert_eq!(actual.role, expected.role);
        assert_eq!(text(&actual.content), text(&expected.content));
    }
    assert_eq!(decoded.body().sampling.max_output_tokens, Some(128));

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
            json!({"value": value, "nested": [null, true, 42]}).to_string(),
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

    let native = block_on(translator.encode_response(
        http::Response::new(ModelResponseBody::Complete(response.clone())),
        &ClientContext::new(origin),
    ))
    .expect("supported response encodes");
    let (parts, body) = native.into_parts();
    let bytes = collect(body).unwrap();
    for streaming in [false, true] {
        let mut decoded = block_on(translator.decode_response(
            http::Response::from_parts(parts.clone(), Full::new(bytes.clone())),
            origin,
        ))
        .expect("generated response decodes");
        decoded.disable_replay();
        // Native envelope extensions are outside the shared supported subset.
        if let ModelResponseBody::Complete(response) = decoded.body_mut() {
            response.extra = None;
            response.usage.extra = None;
            response.visit_blocks_mut(&mut |block| match block {
                ContentBlock::Text { extra, .. } | ContentBlock::ToolCall { extra, .. } => {
                    *extra = None
                }
                _ => {}
            });
        }
        let client = ClientContext::new(Endpoint::from(target).with_stream(streaming))
            .with_include_usage(true);
        let encoded = block_on(translator.encode_response(decoded, &client))
            .expect("supported response translates");
        let (parts, body) = encoded.into_parts();
        let decoded = block_on(translator.decode_response(
            http::Response::from_parts(parts, Full::new(collect(body).unwrap())),
            target,
        ))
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
        assert_response(&actual, &response, origin == target);
    }
});
