//! Provider contracts through the public codec API.

mod content;
mod history_repair;
mod properties;
mod requests;
mod round_trip;
#[path = "../../src/test_support.rs"]
mod test_support;
mod translation;

use mpx_codec::{LossPolicy, PreparedRequest, Result, Transcoder};
use mpx_model::Protocol;
use serde::Serialize;
use serde_json::{Map, Value};
use test_support::{decode_request_json, encode_request_json, request, strict_transcoder};

struct WireFixture {
    path: &'static str,
    request: &'static [u8],
    response: &'static [u8],
}

const fn wire_fixture(protocol: Protocol) -> WireFixture {
    macro_rules! fixture {
        ($path:literal, $provider:literal) => {
            WireFixture {
                path: $path,
                request: include_bytes!(concat!("../../src/", $provider, "/fixtures/request.json")),
                response: include_bytes!(concat!(
                    "../../src/",
                    $provider,
                    "/fixtures/response.json"
                )),
            }
        };
    }
    match protocol {
        Protocol::ChatCompletions => fixture!("/v1/chat/completions", "openai_chat"),
        Protocol::Responses => fixture!("/v1/responses", "openai_responses"),
        Protocol::Messages => fixture!("/v1/messages", "anthropic_messages"),
        Protocol::GenerateContent => fixture!("/v1beta/models/m:generateContent", "gemini"),
        Protocol::Interactions => fixture!("/v1/interactions", "interactions"),
    }
}

/// Projects a normalized model value to the fields that define its behavior.
///
/// Object order does not affect equality. Numbers follow `serde_json::Value`
/// equality, so integer and floating-point representations remain distinct.
/// Protocol-specific extensions, unmodeled wire fields, and Gemini's
/// Gemini's native seal is outside the cross-protocol model value.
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
            normalize_gemini_seal(object);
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

fn normalize_gemini_seal(object: &mut Map<String, Value>) {
    let native_seal = object.get("seal").is_some_and(|seal| {
        seal.get("value").and_then(Value::as_str) == Some("skip_thought_signature_validator")
    });
    if native_seal {
        object.remove("seal");
    }
}
