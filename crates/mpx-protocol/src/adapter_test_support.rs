//! Protocol adapter test helpers that use crate internals.
//!
//! `test_support` is also compiled into the contract tests, against the
//! public API, so helpers needing crate-private items live here.

use serde_json::Value;

use crate::{
    AdapterContext, ClientContext, ModelResponse, ProtocolAdapter, SseEvent, StreamEncoder,
    StreamEvent,
};

/// Encodes `events` and finishes the stream, returning every frame.
pub(crate) fn encode_stream(
    encoder: &mut dyn StreamEncoder,
    events: Vec<StreamEvent>,
) -> Vec<SseEvent> {
    let cx = AdapterContext::default();
    let mut frames = Vec::new();
    for event in events {
        encoder
            .encode(event, &cx, &mut frames)
            .expect("event encodes");
    }
    encoder.finish(&cx, &mut frames).expect("stream finishes");
    frames
}

/// Parses each data frame as JSON, skipping comments and `[DONE]`.
pub(crate) fn json_frames(frames: &[SseEvent]) -> Vec<Value> {
    frames
        .iter()
        .filter(|frame| frame.event != crate::sse::COMMENT_EVENT && frame.data != crate::sse::DONE)
        .map(|frame| serde_json::from_str(&frame.data).expect("frame is JSON"))
        .collect()
}

/// Encodes `response` for a client of the adapter's own protocol.
pub(crate) fn encode_response(adapter: &impl ProtocolAdapter, response: &ModelResponse) -> Value {
    let encoded = adapter
        .encode_response(
            response,
            &ClientContext::new(adapter.protocol()),
            &AdapterContext::default(),
        )
        .expect("response encodes");
    serde_json::from_str(encoded.body().get()).expect("response is JSON")
}
