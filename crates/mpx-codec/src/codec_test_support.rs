//! Protocol codec test helpers that use crate internals.
//!
//! `test_support` is also compiled into the contract tests, against the
//! public API, so helpers needing crate-private items live here.

use serde_json::Value;

use crate::{ClientContext, CodecContext, SseEvent, StreamEncoder};
use mpx_model::{ModelResponse, Protocol, StreamEvent};

/// Encodes `events` and finishes the stream, returning every frame.
pub(crate) fn encode_stream(
    encoder: &mut dyn StreamEncoder,
    events: Vec<StreamEvent>,
) -> Vec<SseEvent> {
    let cx = CodecContext::default();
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

/// Encodes `response` for a client of the codec's own protocol.
pub(crate) fn encode_response(protocol: Protocol, response: &ModelResponse) -> Value {
    let encoded = crate::codec::for_protocol(protocol)
        .encode_response(
            response,
            &ClientContext::new(protocol),
            &CodecContext::default(),
        )
        .expect("response encodes");
    serde_json::from_str(encoded.get()).expect("response is JSON")
}

pub(crate) fn json_body(value: &Value) -> crate::WireResponseBody {
    crate::WireResponseBody::Json(serde_json::value::to_raw_value(value).unwrap())
}

pub(crate) fn reply_json(body: crate::WireResponseBody) -> Value {
    let crate::WireResponseBody::Json(raw) = body else {
        panic!("expected JSON")
    };
    serde_json::from_str(raw.get()).unwrap()
}

pub(crate) fn sse_body(events: impl IntoIterator<Item = SseEvent>) -> crate::WireResponseBody {
    let frames = events.into_iter().map(Ok).collect::<Vec<_>>();
    crate::WireResponseBody::sse(futures_util::stream::iter(frames))
}

pub(crate) async fn frames(body: crate::WireResponseBody) -> Vec<SseEvent> {
    use futures_util::TryStreamExt as _;
    let crate::WireResponseBody::Sse(events) = body else {
        panic!("expected SSE")
    };
    events.try_collect().await.unwrap()
}
