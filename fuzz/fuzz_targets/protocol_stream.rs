//! Checks SSE partition invariance, truncated streams, and transport failures.
#![no_main]

use std::io;

use bytes::Bytes;
use futures_util::stream;
use http_body::Frame;
use http_body_util::StreamBody;
use libfuzzer_sys::fuzz_target;
use mpx_fuzz::{
    block_on, client_context, collect, data_ok, find, protocol,
    protocol_input::{CaseKind, ResponsesItems, StreamInput},
    split_offsets, translator_from_flags,
};
use mpx_protocol::{
    ClientContext, ContentBlock, Endpoint, EventStream, ModelResponseBody, Protocol,
    ResponseAccumulator, StopReason, StreamEvent, Translator,
};
use serde_json::Value;

fn decode(
    translator: &Translator,
    upstream: Protocol,
    chunks: Vec<Result<Bytes, io::Error>>,
) -> Vec<StreamEvent> {
    let frames = chunks.into_iter().map(|chunk| chunk.map(Frame::data));
    let raw = http::Response::builder()
        .header("content-type", "text/event-stream")
        .body(StreamBody::new(stream::iter(frames)))
        .unwrap();
    let decoded =
        block_on(translator.decode_response(raw, upstream)).expect("SSE headers are valid");
    let ModelResponseBody::Stream(events) = decoded.into_body() else {
        panic!("expected a decoded stream");
    };
    block_on(events.into_events()).expect("decoder reports SSE errors as events")
}

fn first_event_end(body: &[u8]) -> Option<usize> {
    find(body, b"\n\n")
        .map(|index| index + 2)
        .or_else(|| find(body, b"\r\n\r\n").map(|index| index + 4))
}

fn stopped(events: &[StreamEvent]) -> bool {
    events
        .iter()
        .any(|event| matches!(event, StreamEvent::MessageStop { .. }))
}

fn started(events: &[StreamEvent]) -> bool {
    events
        .iter()
        .any(|event| matches!(event, StreamEvent::MessageStart { .. }))
}

fn errored(events: &[StreamEvent]) -> bool {
    events
        .iter()
        .any(|event| matches!(event, StreamEvent::Error { .. }))
}

fn assert_responses_items(
    translator: &Translator,
    events: Vec<StreamEvent>,
    expected: ResponsesItems,
) {
    assert!(matches!(
        events.last(),
        Some(StreamEvent::MessageStop {
            stop_reason: StopReason::ToolUse
        })
    ));
    let mut accumulator = ResponseAccumulator::new();
    accumulator.extend(events.iter().cloned());
    assert!(accumulator.error().is_none());
    let response = accumulator.finish();
    let [
        ContentBlock::Text { text: first, .. },
        ContentBlock::Text { text: second, .. },
        ContentBlock::ToolCall {
            id,
            name,
            arguments,
            ..
        },
    ] = response.content.as_slice()
    else {
        panic!(
            "expected two text blocks and a tool call, got {:?}",
            response.content
        );
    };
    assert_eq!([first, second], [&expected.text[0], &expected.text[1]]);
    assert_eq!(id.as_str(), "call_1");
    assert_eq!(name, "test");
    assert_eq!(arguments.as_str(), expected.arguments);

    let client = ClientContext::new(Endpoint::from(Protocol::Responses).with_stream(true));
    let response = http::Response::new(ModelResponseBody::Stream(EventStream::from_events(events)));
    let wire =
        block_on(translator.encode_response(response, &client)).expect("Responses stream encodes");
    let wire = collect(wire.into_body()).expect("Responses stream writes");
    let terminal: Value = std::str::from_utf8(&wire)
        .unwrap()
        .lines()
        .rev()
        .find_map(|line| line.strip_prefix("data: "))
        .map(|data| serde_json::from_str(data).unwrap())
        .expect("Responses stream has terminal data");
    assert_eq!(terminal["type"], "response.completed");
    let output = terminal["response"]["output"].as_array().unwrap();
    assert_eq!(
        output.len(),
        2,
        "message parts must stay in the same output item"
    );
    assert_eq!(output[0]["id"], "msg_1");
    let parts = output[0]["content"].as_array().unwrap();
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0]["text"], expected.text[0]);
    assert_eq!(parts[1]["text"], expected.text[1]);
    assert_eq!(output[1]["id"], "fc_1");
    assert_eq!(output[1]["call_id"], "call_1");
    assert_eq!(output[1]["arguments"], expected.arguments);
}

fuzz_target!(|input: StreamInput| {
    let bytes = input.body;
    let body = &bytes[..];
    let mut offsets: Vec<_> = input
        .cuts
        .iter()
        .map(|cut| usize::from(*cut) * body.len() / usize::from(u16::MAX))
        .collect();
    offsets.extend([
        0,
        1,
        2,
        3,
        body.len() / 2,
        body.len().saturating_sub(1),
        body.len(),
    ]);
    let translator = translator_from_flags(input.flags);
    let upstream = protocol(input.upstream);
    let expected = decode(&translator, upstream, vec![Ok(bytes.clone())]);
    let chunks = split_offsets(body, &offsets)
        .into_iter()
        .map(|chunk| Ok(bytes.slice_ref(chunk)))
        .collect();
    let partitioned = decode(&translator, upstream, chunks);
    assert_eq!(partitioned, expected, "SSE chunk boundaries changed events");
    if input.kind == CaseKind::Fixture {
        assert!(stopped(&expected));
    }

    let cut = first_event_end(body).filter(|end| *end < body.len());
    for at in [offsets.first().copied(), cut].into_iter().flatten() {
        let prefix = bytes.slice(..at.min(body.len()));
        let truncated = decode(&translator, upstream, vec![Ok(prefix.clone())]);
        let failed = decode(
            &translator,
            upstream,
            vec![Ok(prefix), Err(io::Error::other("fuzz transport failure"))],
        );
        if started(&truncated) && !stopped(&truncated) {
            assert!(errored(&truncated), "early EOF must fail");
            assert!(errored(&failed), "transport failure must fail");
            assert!(!stopped(&failed), "failed stream completed");
        }
    }

    if let Some(items) = input.responses_items {
        assert_responses_items(&translator, expected, items);
        return;
    }

    let decoded = http::Response::new(ModelResponseBody::Stream(EventStream::from_events(
        expected,
    )));
    let client = client_context(input.client);
    // Malformed wire events can have an invalid lifecycle or tool JSON, and
    // Reject policy can fail lazily while collecting. Inspect those failures.
    if let Some(encoded) = data_ok(block_on(translator.encode_response(decoded, &client))) {
        data_ok(collect(encoded.into_body()));
    }
});
