//! Seedable, typed inputs for the protocol fuzz targets.
//!
//! Every input starts with a header of selector bytes. The first byte picks a
//! [`CaseKind`], and the payload after the header is used according to that kind.

use std::fmt::Write as _;

use arbitrary::{Arbitrary, Unstructured};
use bytes::Bytes;
use mpx_model::{
    Protocol, ReasoningEffort,
    capability::{ModelCapabilities, ModelMatch},
};
use serde_json::{Value, json};

use crate::{PROTOCOLS, cuts_from_pairs};

/// How an input turns its payload into a wire body.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum CaseKind {
    /// The payload is the wire body.
    Raw = 0,
    /// The selected contract fixture is the wire body; the payload is ignored.
    Fixture = 1,
    /// The selected fixture, extended with payload-derived content.
    Generated = 2,
}

impl CaseKind {
    pub const ALL: [Self; 3] = [Self::Raw, Self::Fixture, Self::Generated];

    fn from_byte(byte: u8) -> Self {
        Self::ALL[usize::from(byte) % Self::ALL.len()]
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::Fixture => "fixture",
            Self::Generated => "generated",
        }
    }
}

/// Contract fixtures for one protocol.
pub struct Fixture {
    pub protocol: Protocol,
    pub name: &'static str,
    pub request: &'static [u8],
    pub response: &'static [u8],
    pub stream: &'static [u8],
}

macro_rules! fixture {
    ($protocol:ident, $name:literal, $module:literal) => {
        Fixture {
            protocol: Protocol::$protocol,
            name: $name,
            request: include_bytes!(concat!(
                "../../crates/mpx-codec/src/",
                $module,
                "/fixtures/request.json"
            )),
            response: include_bytes!(concat!(
                "../../crates/mpx-codec/src/",
                $module,
                "/fixtures/response.json"
            )),
            // The `.sse` files end with a single newline; the contract tests append
            // the blank line that dispatches the final event, so do the same here.
            stream: concat!(
                include_str!(concat!(
                    "../../crates/mpx-codec/src/",
                    $module,
                    "/fixtures/stream.sse"
                )),
                "\n"
            )
            .as_bytes(),
        }
    };
}

/// Contract fixtures, in [`PROTOCOLS`] order.
pub const FIXTURES: [Fixture; PROTOCOLS.len()] = [
    fixture!(ChatCompletions, "chat", "openai_chat"),
    fixture!(Responses, "responses", "openai_responses"),
    fixture!(Messages, "messages", "anthropic_messages"),
    fixture!(GenerateContent, "gemini", "gemini"),
    fixture!(Interactions, "interactions", "interactions"),
];

/// Picks the fixture for the protocol that [`crate::protocol`] picks.
#[must_use]
pub fn fixture(selector: u8) -> &'static Fixture {
    &FIXTURES[usize::from(selector) % FIXTURES.len()]
}

/// Prefixes that Generated stream inputs put before the fixture, picked by the first payload byte.
pub const STREAM_PREFIXES: [&[u8]; 4] = [
    "\u{feff}".as_bytes(),
    ": ignored comment\n".as_bytes(),
    "\u{feff}\u{feff}".as_bytes(),
    ": ignored comment\n\u{feff}".as_bytes(),
];

/// A Responses stream with two content parts and an interleaved function call.
pub const RESPONSES_INTERLEAVED: &str =
    include_str!("../../crates/mpx-codec/tests/contracts/fixtures/responses_interleaved.sse");

/// Selects buffered Responses compaction in the request and response targets.
pub const RESPONSES_COMPACTION: u8 = 0x20;

/// The top two request flag bits select the relationship independently of
/// the wire IDs. An identical ID can refer to different providers' models.
pub const EQUIVALENT: u8 = 0x40;
pub const DIFFERENT: u8 = 0x80;
pub const UNRESOLVED: u8 = 0xc0;

pub fn request_profile(target: Protocol, flags: u8) -> Option<ModelCapabilities> {
    let mut profile = ModelCapabilities::for_protocol(target);
    profile.model_match = match flags & 0xc0 {
        EQUIVALENT => ModelMatch::Equivalent,
        DIFFERENT => ModelMatch::Different,
        UNRESOLVED => ModelMatch::Unknown,
        _ => return None,
    };
    profile.sampling = false;
    profile.reasoning_efforts = [ReasoningEffort::Low].into();
    Some(profile)
}

/// A compacted context with a retained message, an opaque item, and billed usage.
pub const COMPACTION_RESPONSE: &[u8] = br#"{
    "id":"resp_compact","object":"response.compaction","created_at":123,
    "output":[
        {"id":"msg_retained","type":"message","role":"user","status":"completed",
         "content":[{"type":"input_text","text":"retain this"}]},
        {"id":"cmp_1","type":"compaction","encrypted_content":"opaque"}
    ],
    "usage":{"input_tokens":12,"output_tokens":4,"total_tokens":16,
             "input_tokens_details":{"cached_tokens":3},"output_tokens_details":{"reasoning_tokens":2}}
}"#;

/// Selects the structured Responses generator in Generated stream mode.
pub const GENERATE_RESPONSES_ITEMS: u8 = 0x80;

/// Splits a zero-padded `N`-byte header from the payload.
fn header<const N: usize>(data: &[u8]) -> ([u8; N], &[u8]) {
    let mut header = [0; N];
    let len = data.len().min(N);
    header[..len].copy_from_slice(&data[..len]);
    (header, data.get(N..).unwrap_or_default())
}

/// Builds a complete JSON response body.
fn json_body(kind: CaseKind, fixture: &'static [u8], payload: &[u8], protocol: Protocol) -> Bytes {
    match kind {
        CaseKind::Raw => Bytes::copy_from_slice(payload),
        CaseKind::Fixture => Bytes::from_static(fixture),
        CaseKind::Generated => {
            let mut value: Value =
                serde_json::from_slice(fixture).expect("contract fixture is JSON");
            let text = String::from_utf8_lossy(payload);
            value["fuzz_extension"] = json!({"text": text, "number": payload.len()});
            if value["object"] == "response.compaction" {
                value["output"][0]["content"][0]["text"] = json!(text);
                value["output"][1]["encrypted_content"] = json!(text);
                if payload.first().is_some_and(|byte| byte & 1 != 0) {
                    value["output"].as_array_mut().unwrap().reverse();
                }
            }
            // Gemini vendor fields share a namespace with modeled fields.
            if protocol == Protocol::GenerateContent
                && let Some(candidate) = value
                    .get_mut("candidates")
                    .and_then(Value::as_array_mut)
                    .and_then(|candidates| candidates.first_mut())
            {
                candidate["vendorField"] = json!(text);
                candidate["usageMetadata"] = json!({});
            }
            serde_json::to_vec(&value)
                .expect("generated JSON serializes")
                .into()
        }
    }
}

/// Layout: kind, upstream selector, client selector, transcoder flags, payload.
#[derive(Debug)]
pub struct ResponseInput {
    pub kind: CaseKind,
    pub upstream: u8,
    pub client: u8,
    pub flags: u8,
    pub body: Bytes,
}

impl ResponseInput {
    #[must_use]
    pub fn from_bytes(data: &[u8]) -> Self {
        let ([kind, upstream, client, flags], payload) = header(data);
        let kind = CaseKind::from_byte(kind);
        let fixture = fixture(upstream);
        let response =
            if fixture.protocol == Protocol::Responses && flags & RESPONSES_COMPACTION != 0 {
                COMPACTION_RESPONSE
            } else {
                fixture.response
            };
        let body = json_body(kind, response, payload, fixture.protocol);
        Self {
            kind,
            upstream,
            client,
            flags,
            body,
        }
    }
}

/// Layout: kind, upstream selector, client selector, transcoder flags, cut-byte count,
/// cut bytes (little-endian `u16` pairs), payload.
#[derive(Debug)]
pub struct StreamInput {
    pub kind: CaseKind,
    pub upstream: u8,
    pub client: u8,
    pub flags: u8,
    pub cuts: Vec<u16>,
    pub body: Bytes,
    pub responses_items: Option<ResponsesItems>,
}

/// Expected content and arguments for a generated Responses lifecycle.
#[derive(Debug)]
pub struct ResponsesItems {
    pub text: [String; 2],
    pub arguments: String,
}

impl ResponsesItems {
    fn generate(variant: u8, payload: &[u8]) -> (Self, Bytes) {
        let payload = String::from_utf8_lossy(payload);
        let text = [format!("first {payload}"), format!("second {payload}")];
        let arguments = json!({"query": payload}).to_string();
        let split = text[1].floor_char_boundary(text[1].len() / 2);
        let mut frames: Vec<Value> = RESPONSES_INTERLEAVED
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .map(|data| serde_json::from_str(data).expect("Responses fixture is JSON"))
            .collect();
        for frame in &mut frames {
            let part = frame["content_index"].as_u64().unwrap_or(0) as usize;
            match frame["type"].as_str().unwrap_or_default() {
                "response.output_text.delta" => {
                    let delta = if part == 0 {
                        &text[0]
                    } else {
                        &text[1][..split]
                    };
                    frame["delta"] = json!(delta);
                }
                "response.content_part.done" => frame["part"]["text"] = json!(text[part]),
                "response.function_call_arguments.delta" => frame["delta"] = json!(arguments),
                "response.output_item.done" => frame["item"]["arguments"] = json!(arguments),
                "response.completed" => {
                    frame["response"]["output"][0]["content"][0]["text"] = json!(text[0]);
                    frame["response"]["output"][0]["content"][1]["text"] = json!(text[1]);
                    frame["response"]["output"][1]["arguments"] = json!(arguments);
                }
                _ => {}
            }
        }
        if variant & 1 != 0 {
            // Supply the output through the terminal event only.
            frames.retain(|frame| {
                matches!(
                    frame["type"].as_str(),
                    Some("response.created" | "response.completed")
                )
            });
        } else if variant & 2 != 0 {
            let arguments = frames
                .iter()
                .position(|frame| frame["type"] == "response.function_call_arguments.delta")
                .unwrap();
            let text = frames
                .iter()
                .position(|frame| {
                    frame["type"] == "response.output_text.delta" && frame["content_index"] == 1
                })
                .unwrap();
            frames.swap(arguments, text);
        }
        let line_end = if variant & 4 == 0 { "\n" } else { "\r\n" };
        let mut wire = String::new();
        for frame in frames {
            write!(wire, "data: {frame}{line_end}{line_end}").expect("String writes succeed");
        }
        (Self { text, arguments }, wire.into())
    }
}

impl StreamInput {
    #[must_use]
    pub fn from_bytes(data: &[u8]) -> Self {
        let ([kind, upstream, client, flags, count], rest) = header(data);
        let kind = CaseKind::from_byte(kind);
        let (cuts, payload) = rest.split_at(usize::from(count % 16).min(rest.len()));
        let fixture = fixture(upstream);
        let mut responses_items = None;
        let body = match kind {
            CaseKind::Raw => Bytes::copy_from_slice(payload),
            CaseKind::Fixture => Bytes::from_static(fixture.stream),
            CaseKind::Generated => {
                let ([variant], tail) = header(payload);
                if fixture.protocol == Protocol::Responses
                    && variant & GENERATE_RESPONSES_ITEMS != 0
                {
                    let (items, wire) = ResponsesItems::generate(variant, tail);
                    responses_items = Some(items);
                    wire
                } else {
                    let prefix = STREAM_PREFIXES[usize::from(variant) % STREAM_PREFIXES.len()];
                    [prefix, fixture.stream, tail].concat().into()
                }
            }
        };
        Self {
            kind,
            upstream,
            client,
            flags,
            cuts: cuts_from_pairs(cuts),
            body,
            responses_items,
        }
    }
}

/// Layout: origin selector, target selector, roundtrip flags, text.
#[derive(Debug)]
pub struct RoundtripInput {
    pub origin: u8,
    pub target: u8,
    pub flags: u8,
    pub text: Vec<u8>,
}

impl RoundtripInput {
    #[must_use]
    pub fn from_bytes(data: &[u8]) -> Self {
        let ([origin, target, flags], text) = header(data);
        Self {
            origin,
            target,
            flags,
            text: text.to_vec(),
        }
    }
}

macro_rules! arbitrary_input {
    ($($input:ty),+ $(,)?) => {
        $(impl<'a> Arbitrary<'a> for $input {
            fn arbitrary(u: &mut Unstructured<'a>) -> arbitrary::Result<Self> {
                Ok(Self::from_bytes(u.bytes(u.len())?))
            }
        })+
    };
}

arbitrary_input!(ResponseInput, StreamInput, RoundtripInput);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_inputs_are_raw_and_keep_their_payload() {
        for bytes in [vec![], vec![0], vec![0, 3, 2, 1, 0xff, 0, 0xef]] {
            let input = ResponseInput::from_bytes(&bytes);
            assert_eq!(input.kind, CaseKind::Raw);
            assert_eq!(&input.body[..], bytes.get(4..).unwrap_or_default());
        }
    }

    #[test]
    fn fixtures_follow_protocol_order_and_are_well_formed() {
        for (fixture, protocol) in FIXTURES.iter().zip(PROTOCOLS) {
            assert_eq!(fixture.protocol, protocol);
            serde_json::from_slice::<Value>(fixture.response).unwrap();
            assert!(fixture.stream.ends_with(b"\n\n"), "{}", fixture.name);
        }
    }

    #[test]
    fn generated_gemini_case_contains_modeled_field_collision() {
        let input = ResponseInput::from_bytes(&[2, 3, 3, 0, b'x']);
        let body: Value = serde_json::from_slice(&input.body).unwrap();
        assert!(body["candidates"][0]["usageMetadata"].is_object());
        assert_eq!(body["candidates"][0]["vendorField"], "x");
    }
}
