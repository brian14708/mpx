//! Cross-protocol contract suite (Tier 1 of `mpx-protocol`'s 3-tier test layout).
//!
//! 1. `tests/contracts/` (here): cross-protocol behavioral contracts via the public `Transcoder` API.
//! 2. `src/<protocol>/tests.rs`: single-provider wire quirks and direct `Codec` / stream tests.
//! 3. Inline `#[cfg(test)]` in `src/*.rs` (and `src/prompt_cache/tests.rs`): core IR and utility unit tests.

// Integration tests expose no library API.
#![allow(missing_docs)]

mod content;
mod extensibility;
mod http;
mod properties;
mod requests;
mod round_trip;
mod streams;
mod tools;
mod usage_and_errors;

#[path = "../../src/test_support.rs"]
mod test_support;

use ::http::{Response, header};
use bytes::Bytes;
use mpx_protocol::{ClientContext, Endpoint, Protocol, Transcoder};
use mpx_tower::transport as test_transport;
use mpx_tower::transport::HttpTranscoder as _;
use serde::Serialize;
use serde_json::{Map, Value};
use test_support::{
    body, collect_body, collect_json, encode_request_json, request, sse_data, sse_frames, sse_json,
};

/// Projects a normalized model value to the fields that define its behavior.
///
/// Object order does not affect equality. Numbers follow `serde_json::Value`
/// equality, so integer and floating-point representations remain distinct.
/// Protocol-specific extensions, unmodeled wire fields, and Gemini's
/// compatibility seal are outside the cross-protocol model value.
fn semantic_model(value: &impl Serialize) -> Value {
    let mut value = serde_json::to_value(value).expect("model value serializes");
    strip_wire_details(&mut value);
    value
}

fn strip_wire_details(value: &mut Value) {
    match value {
        Value::Array(values) => values.iter_mut().for_each(strip_wire_details),
        Value::Object(object) => {
            normalize_extensions(object);
            normalize_gemini_compatibility_seal(object);
            object.values_mut().for_each(strip_wire_details);
        }
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => {}
    }
}

fn normalize_extensions(object: &mut Map<String, Value>) {
    if object.get("extensions").is_some_and(Value::is_object) {
        object.remove("extensions");
    }
}

fn normalize_gemini_compatibility_seal(object: &mut Map<String, Value>) {
    let compatibility_seal = object.get("seal").is_some_and(|seal| {
        seal.get("value").and_then(Value::as_str) == Some("skip_thought_signature_validator")
    });
    if compatibility_seal {
        object.remove("seal");
    }
}

async fn transcode_json(
    transcoder: &Transcoder,
    upstream: Protocol,
    target: Protocol,
    payload: &Value,
    stream: bool,
) -> Bytes {
    transcode_response(
        transcoder,
        upstream,
        target,
        "application/json",
        payload.to_string(),
        stream,
    )
    .await
}

async fn transcode_sse(
    transcoder: &Transcoder,
    upstream: Protocol,
    target: Protocol,
    frames: impl Into<Bytes>,
    stream: bool,
) -> Bytes {
    transcode_response(
        transcoder,
        upstream,
        target,
        "text/event-stream",
        frames,
        stream,
    )
    .await
}

async fn transcode_response(
    transcoder: &Transcoder,
    upstream: Protocol,
    target: Protocol,
    content_type: &str,
    payload: impl Into<Bytes>,
    stream: bool,
) -> Bytes {
    let response = Response::builder()
        .header(header::CONTENT_TYPE, content_type)
        .body(body(payload))
        .expect("test response is valid");
    let response = transcoder
        .decode_response(response, upstream)
        .await
        .expect("upstream response decodes");
    let client = ClientContext::new(Endpoint::from(target).with_stream(stream));
    let response = transcoder
        .encode_response(response, &client)
        .await
        .expect("client response encodes");
    collect_body(response.into_body()).await
}
