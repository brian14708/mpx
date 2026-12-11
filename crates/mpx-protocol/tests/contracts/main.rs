// Integration tests expose no library API.
#![allow(missing_docs)]

mod adapter_hooks;
mod content_shapes;
mod history_repair;
mod http;
mod model_and_errors;
mod properties;
mod reasoning_and_content;
mod requests;
mod round_trip;
mod streams;
mod tools;

#[path = "../../src/test_support.rs"]
mod test_support;

use ::http::{Request, Response, header};
use bytes::Bytes;
use mpx_protocol::{ClientContext, Endpoint, ModelRequest, Protocol, Translator};
use mpx_tower::transport::{Body, HttpTranslator as _};
use serde::Serialize;
use serde_json::{Map, Value};
use test_support::{body, collect_body, collect_json, request, sse_data, sse_frames, sse_json};

const ALL_PROTOCOLS: [Protocol; 5] = [
    Protocol::ChatCompletions,
    Protocol::Responses,
    Protocol::Messages,
    Protocol::GenerateContent,
    Protocol::Interactions,
];

fn encode_request_json(
    translator: &Translator,
    request: &Request<ModelRequest>,
    target: Protocol,
) -> Value {
    let prepared = translator
        .encode_http_request(request, target)
        .expect("request encodes");
    serde_json::from_slice(prepared.wire.body()).expect("encoded request is JSON")
}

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
    translator: &Translator,
    upstream: Protocol,
    target: Protocol,
    payload: &Value,
    stream: bool,
) -> Bytes {
    let response = Response::builder()
        .header(header::CONTENT_TYPE, "application/json")
        .body(body(payload.to_string()))
        .expect("test response is valid");
    let response = translator
        .decode_response(response, upstream)
        .await
        .expect("upstream response decodes");
    let client = ClientContext::new(Endpoint::from(target).with_stream(stream));
    let response = translator
        .encode_response(response, &client)
        .await
        .expect("client response encodes");
    collect_body(response.into_body()).await
}

async fn transcode_sse(
    translator: &Translator,
    upstream: Protocol,
    target: Protocol,
    frames: impl Into<Bytes>,
    stream: bool,
) -> Bytes {
    let response = Response::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .body(body(frames))
        .expect("test response is valid");
    let response = translator
        .decode_response(response, upstream)
        .await
        .expect("upstream response decodes");
    let client = ClientContext::new(Endpoint::from(target).with_stream(stream));
    let response = translator
        .encode_response(response, &client)
        .await
        .expect("client response encodes");
    collect_body(response.into_body()).await
}
