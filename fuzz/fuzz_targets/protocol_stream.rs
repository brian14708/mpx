//! Checks SSE partition invariance, truncated streams, and transport failures.
#![no_main]

use std::{collections::HashMap, io};

use bytes::Bytes;
use futures_util::stream;
use http_body::Frame;
use http_body_util::StreamBody;
use libfuzzer_sys::fuzz_target;
use mpx_codec::{
    ClientContext, Endpoint, EventStream, ModelResponseBody, Transcoder, WireResponseBody,
};
use mpx_fuzz::{
    block_on, client_context, collect, data_ok, find, protocol,
    protocol_input::{CaseKind, ResponsesItems, StreamInput},
    split_offsets, transcoder_from_flags,
};
use mpx_model::{Block, Protocol, ResponseAccumulator, StopReason, StreamEvent, ToolCallId};
use mpx_tower::transport::{HttpTranscoder as _, SseFramer};
use serde_json::Value;

fn decode_http(
    transcoder: &Transcoder,
    upstream: Protocol,
    chunks: Vec<Result<Bytes, io::Error>>,
) -> Vec<StreamEvent> {
    let frames = chunks.into_iter().map(|chunk| chunk.map(Frame::data));
    let raw = http::Response::builder()
        .header("content-type", "text/event-stream")
        .body(StreamBody::new(stream::iter(frames)))
        .unwrap();
    let decoded =
        block_on(transcoder.decode_response(raw, upstream)).expect("SSE headers are valid");
    into_events(decoded)
}

fn decode_parsed(
    transcoder: &Transcoder,
    upstream: Protocol,
    chunks: impl IntoIterator<Item = Bytes>,
) -> Vec<StreamEvent> {
    let mut framer = SseFramer::new(transcoder.response_limits().max_sse_event_bytes);
    let mut frames = Vec::new();
    let mut observe = |event| {
        frames.push(Ok(event));
        Ok(false)
    };
    let result = chunks
        .into_iter()
        .try_for_each(|chunk| framer.push(chunk, &mut observe).map(|_| ()))
        .and_then(|()| framer.finish(observe).map(|_| ()));
    if let Err(error) = result {
        frames.push(Err(error.into()));
    }
    let payload = WireResponseBody::sse(stream::iter(frames));
    into_events(
        transcoder
            .decode_reply(http::Response::new(payload), upstream)
            .expect("parsed SSE headers are valid"),
    )
}

fn into_events(response: http::Response<ModelResponseBody>) -> Vec<StreamEvent> {
    let ModelResponseBody::Stream(events) = response.into_body() else {
        panic!("expected a decoded stream");
    };
    block_on(events.into_events()).expect("decoder reports SSE errors as events")
}

fn first_event_end(body: &[u8]) -> Option<usize> {
    [b"\n\n".as_slice(), b"\r\n\r\n", b"\r\r", b"\n\r"]
        .into_iter()
        .filter_map(|boundary| find(body, boundary).map(|index| index + boundary.len()))
        .min()
}

fn stopped(events: &[StreamEvent]) -> bool {
    events
        .iter()
        .any(|event| matches!(event, StreamEvent::MessageStop { .. }))
}

fn errored(events: &[StreamEvent]) -> bool {
    events
        .iter()
        .any(|event| matches!(event, StreamEvent::Error { .. }))
}

fn normalize_synthesized_ids(events: &mut [StreamEvent], wire: &[u8]) {
    let mut names: HashMap<ToolCallId, ToolCallId> = HashMap::new();
    for event in events {
        if let StreamEvent::BlockStart {
            block: Block::ToolCall(mpx_model::ToolCallBlock { id, .. }),
            ..
        } = event
            && let Some(suffix) = id.as_str().strip_prefix("call_")
            && suffix.len() == 24
            && suffix.bytes().all(|byte| byte.is_ascii_hexdigit())
            && find(wire, id.as_str().as_bytes()).is_none()
        {
            let next = names.len();
            *id = names
                .entry(id.clone())
                .or_insert_with(|| format!("fuzz-synthesized-{next}").into())
                .clone();
        }
    }
}

fn assert_responses_items(
    transcoder: &Transcoder,
    events: Vec<StreamEvent>,
    expected: ResponsesItems,
) {
    assert!(matches!(
        events.last(),
        Some(StreamEvent::MessageStop { stop_reason }) if stop_reason.value() == Some(&StopReason::ToolUse)
    ));
    let mut accumulator = ResponseAccumulator::new();
    accumulator.extend(events.iter().cloned());
    assert!(accumulator.error().is_none());
    let response = accumulator.finish().unwrap();
    let [
        Block::Text(first),
        Block::Text(second),
        Block::ToolCall(mpx_model::ToolCallBlock {
            id,
            name: mpx_model::ToolName { local: name, .. },
            arguments,
            ..
        }),
    ] = response.content.as_slice()
    else {
        panic!(
            "expected two text blocks and a tool call, got {:?}",
            response.content
        );
    };
    assert_eq!(
        [first.text(), second.text()],
        [expected.text[0].as_str(), expected.text[1].as_str()]
    );
    assert_eq!(id.as_str(), "call_1");
    assert_eq!(name, "test");
    assert_eq!(arguments.as_str(), expected.arguments);

    let client = ClientContext::new(Endpoint::from(Protocol::Responses).with_stream(true));
    let response = http::Response::new(ModelResponseBody::Stream(EventStream::from_events(events)));
    let wire =
        block_on(transcoder.encode_response(response, &client)).expect("Responses stream encodes");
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
    let transcoder = transcoder_from_flags(input.flags);
    let upstream = protocol(input.upstream);
    let expected = decode_http(&transcoder, upstream, vec![Ok(bytes.clone())]);
    let chunks = split_offsets(body, &offsets)
        .into_iter()
        .map(|chunk| bytes.slice_ref(chunk));
    let mut partitioned = decode_parsed(&transcoder, upstream, chunks);
    if partitioned != expected {
        // Missing provider IDs are synthesized independently for each decode.
        let mut expected = expected.clone();
        normalize_synthesized_ids(&mut expected, body);
        normalize_synthesized_ids(&mut partitioned, body);
        assert_eq!(partitioned, expected, "caller framing changed model events");
    }
    if input.kind == CaseKind::Fixture {
        assert!(stopped(&expected));
    }

    let cut = first_event_end(body).filter(|end| *end < body.len());
    for at in [Some(body.len() / 2), cut].into_iter().flatten() {
        let prefix = bytes.slice(..at);
        let truncated = decode_http(&transcoder, upstream, vec![Ok(prefix.clone())]);
        let failed = decode_http(
            &transcoder,
            upstream,
            vec![Ok(prefix), Err(io::Error::other("fuzz transport failure"))],
        );
        if !stopped(&truncated) {
            assert!(errored(&truncated), "early EOF must fail");
            assert!(errored(&failed), "transport failure must fail");
            assert!(!stopped(&failed), "failed stream completed");
        }
    }

    if let Some(items) = input.responses_items {
        assert_responses_items(&transcoder, expected, items);
        return;
    }

    let decoded = http::Response::new(ModelResponseBody::Stream(EventStream::from_events(
        expected,
    )));
    let client = client_context(input.client);
    // Malformed wire events can have an invalid lifecycle or tool JSON, and
    // Reject policy can fail lazily while collecting. Inspect those failures.
    if let Some(encoded) = data_ok(block_on(transcoder.encode_response(decoded, &client))) {
        data_ok(collect(encoded.into_body()));
    }
});
