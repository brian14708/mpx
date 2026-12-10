// Integration tests expose no library API.
#![allow(missing_docs)]

mod adapter_hooks;
mod diagnostics;
mod history_repair;
mod http;
mod model;
mod model_translation;
mod native_content;
mod properties;
mod requests;
mod responses_output;
mod round_trip;
mod streams;
mod tools;
mod translator;

#[path = "../../src/test_support.rs"]
mod test_support;

use ::http::{Response, header};
use bytes::Bytes;
use mpx_protocol::{ClientContext, Endpoint, Protocol, Translator};
use mpx_tower::transport::{Body, HttpTranslator as _};
use serde::Serialize;
use serde_json::{Map, Value};
use test_support::{body, collect_body, collect_json, request, sse_data, sse_frames, sse_json};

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
            normalize_extra(object);
            normalize_extensions(object);
            normalize_gemini_compatibility_seal(object);
            object.values_mut().for_each(strip_wire_details);
        }
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => {}
    }
}

fn normalize_extensions(object: &mut Map<String, Value>) {
    if object.get("model").and_then(Value::as_str).is_some()
        && object.get("extensions").is_some_and(Value::is_object)
    {
        object.remove("extensions");
    }
}

fn normalize_extra(object: &mut Map<String, Value>) {
    let Some(extra) = object.get_mut("extra").and_then(Value::as_object_mut) else {
        return;
    };
    let is_extra = extra
        .get("protocol")
        .and_then(Value::as_str)
        .is_some_and(|protocol| {
            matches!(
                protocol,
                "chat_completions" | "responses" | "messages" | "generate_content" | "interactions"
            )
        })
        && extra
            .keys()
            .all(|key| matches!(key.as_str(), "protocol" | "fields" | "nested"));
    if !is_extra {
        return;
    }
    object.remove("extra");
}

fn normalize_gemini_compatibility_seal(object: &mut Map<String, Value>) {
    let compatibility_seal = object.get("seal").is_some_and(|seal| {
        seal.get("value").and_then(Value::as_str) == Some("skip_thought_signature_validator")
    });
    if compatibility_seal {
        object.remove("seal");
    }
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
