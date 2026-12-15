//! Shared helpers for the mpx fuzz targets.

use std::ops::Range;

use bytes::Bytes;
use http_body_util::BodyExt;
use mpx_codec::{ClientContext, Endpoint, LossPolicy, Transcoder};
use mpx_model::{Extensions, ModelResponse, Protocol};
use mpx_tower::transport::{Body, SseFramer};

pub mod protocol_input;
pub mod redact;
pub mod seeds;

/// Every built-in protocol, indexed by fuzz selector bytes.
pub const PROTOCOLS: [Protocol; 5] = [
    Protocol::ChatCompletions,
    Protocol::Responses,
    Protocol::Messages,
    Protocol::GenerateContent,
    Protocol::Interactions,
];

/// Bit meanings shared by the protocol fuzz inputs and corpus generator.
pub mod flags {
    /// Transcoder option bits.
    pub const REJECT_LOSS: u8 = 1;
    pub const DISABLE_HISTORY_REPAIR: u8 = 2;
    pub const DISABLE_REASONING_SEALS: u8 = 4;
    pub const DISABLE_CONTENT_FALLBACKS: u8 = 8;
    pub const SMALL_SEALED_IDS: u8 = 16;

    /// Selector bit for a streaming endpoint.
    pub const STREAM_SELECTOR: u8 = 0x80;

    /// Roundtrip case bits.
    pub const STREAM_REQUEST: u8 = 32;
    pub const TOOL_RESPONSE: u8 = 64;
    pub const TOOL_BEFORE_TEXT: u8 = 128;
}

/// Picks a protocol from a selector byte.
#[must_use]
pub fn protocol(selector: u8) -> Protocol {
    PROTOCOLS[usize::from(selector) % PROTOCOLS.len()]
}

/// Whether a selector byte requests streaming.
#[must_use]
pub const fn streams(selector: u8) -> bool {
    selector & flags::STREAM_SELECTOR != 0
}

/// Builds the client context a selector byte describes.
#[must_use]
pub fn client_context(selector: u8) -> ClientContext {
    ClientContext::new(Endpoint::from(protocol(selector)).with_stream(streams(selector)))
}

/// Builds a selector byte that picks `PROTOCOLS[index]` and keeps the `high` bits.
///
/// Selector bytes carry flag bits above the protocol, so `high` is rounded up
/// to a multiple of the protocol count before the index is added.
#[must_use]
pub const fn selector(index: usize, high: u8) -> u8 {
    assert!(index < PROTOCOLS.len() && high & 0x1f == 0);
    high.next_multiple_of(PROTOCOLS.len() as u8) + index as u8
}

/// Upstream statuses, indexed by the top three bits of the upstream selector.
pub const STATUSES: [http::StatusCode; 4] = [
    http::StatusCode::BAD_REQUEST,
    http::StatusCode::TOO_MANY_REQUESTS,
    http::StatusCode::INTERNAL_SERVER_ERROR,
    http::StatusCode::OK,
];

/// Picks the upstream status from the top three bits of a selector; high values are `200 OK`.
#[must_use]
pub fn status(selector: u8) -> http::StatusCode {
    STATUSES[usize::from(selector >> 5).min(STATUSES.len() - 1)]
}

/// Builds an upstream selector that picks `PROTOCOLS[index]` and `STATUSES[status]`.
#[must_use]
pub const fn status_selector(index: usize, status: usize) -> u8 {
    selector(index, (status as u8) << 5)
}

/// Builds a transcoder whose options are selected by `bits`.
#[must_use]
pub fn transcoder_from_flags(bits: u8) -> Transcoder {
    Transcoder::builder()
        .loss_policy(if bits & flags::REJECT_LOSS != 0 {
            LossPolicy::Reject
        } else {
            LossPolicy::Warn
        })
        .repair_history(bits & flags::DISABLE_HISTORY_REPAIR == 0)
        .seal_reasoning_in_tool_ids(bits & flags::DISABLE_REASONING_SEALS == 0)
        .content_fallbacks(bits & flags::DISABLE_CONTENT_FALLBACKS == 0)
        .max_sealed_id_bytes(if bits & flags::SMALL_SEALED_IDS != 0 {
            64
        } else {
            2048
        })
        .forward_headers(vec![http::HeaderName::from_static("x-session-id")])
        .build()
}

/// Drives a future whose I/O is entirely in memory.
pub use pollster::block_on;

/// Finds the first occurrence of `needle` in `haystack`.
#[must_use]
pub fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

/// The wire decoder already bounded nesting. Normalization can add container
/// layers around vendor fields, so use the relaxed limit only on our own bytes.
pub fn assert_model_roundtrip<T>(model: &T)
where
    T: serde::Serialize + serde::de::DeserializeOwned + PartialEq + std::fmt::Debug,
{
    let bytes = serde_json::to_vec(model).expect("decoded model serializes");
    let mut reader = serde_json::Deserializer::from_slice(&bytes);
    reader.disable_recursion_limit();
    let restored = T::deserialize(&mut reader).expect("serialized model decodes");
    reader.end().expect("no trailing data");
    assert_eq!(&restored, model);
}

/// Internal keys must never appear on the wire unless the caller supplied
/// them. Compare decoded JSON keys so escapes and ordinary text are harmless.
pub fn assert_no_internal_keys(input: &[u8], output: &[u8]) {
    use serde_json::Value;
    use std::collections::HashSet;

    fn keys(value: &Value, names: &mut HashSet<String>) {
        match value {
            Value::Array(items) => items.iter().for_each(|item| keys(item, names)),
            Value::Object(fields) => {
                for (name, value) in fields {
                    if name.starts_with("__mpx") {
                        names.insert(name.clone());
                    }
                    keys(value, names);
                }
            }
            _ => {}
        }
    }

    if find(output, b"\"__mpx").is_none() {
        return;
    }
    let mut supplied = HashSet::new();
    if let Ok(original) = serde_json::from_slice::<Value>(input) {
        keys(&original, &mut supplied);
    }
    let mut framer = SseFramer::new(usize::MAX);
    let mut collect_event = |event: mpx_codec::SseEvent| {
        if let Ok(encoded) = serde_json::from_str::<Value>(&event.data) {
            keys(&encoded, &mut supplied);
        }
        Ok(false)
    };
    let _ = framer.push(Bytes::copy_from_slice(input), &mut collect_event);
    let _ = framer.finish(&mut collect_event);
    for line in output.split(|&byte| byte == b'\n') {
        // Encoders produce compact JSON or one JSON object per SSE data line.
        let data = line.strip_prefix(b"data:").unwrap_or(line);
        if let Ok(encoded) = serde_json::from_slice::<Value>(data) {
            let mut emitted = HashSet::new();
            keys(&encoded, &mut emitted);
            assert!(
                emitted.is_subset(&supplied),
                "internal key leaked: {emitted:?}"
            );
        }
    }
}

/// Collects an encoded body, preserving failures for the target's oracle.
pub fn collect(body: Body) -> mpx_codec::Result<Bytes> {
    block_on(body.collect()).map(http_body_util::Collected::to_bytes)
}

/// Returns the success value, or asserts the failure is a data error and returns `None`.
pub fn data_ok<T>(result: mpx_codec::Result<T>) -> Option<T> {
    result
        .inspect_err(|error| {
            assert!(
                matches!(
                    error,
                    mpx_codec::Error::Protocol { .. }
                        | mpx_codec::Error::InvalidRequest { .. }
                        | mpx_codec::Error::LossPolicy { .. }
                ),
                "unexpected translation failure: {error}"
            );
        })
        .ok()
}

/// Clears unmodeled provider fields before checking the portable response object.
pub fn clear_response_extra(response: &mut ModelResponse) {
    response.extensions = Extensions::new();
    response.usage.extensions = Extensions::new();
    response.visit_blocks_mut(|mut block| {
        if let Some(extensions) = block.extensions_mut() {
            *extensions = Extensions::new();
        }
    });
}

/// Splits bytes at offsets spanning the entire input, including empty chunks.
#[must_use]
pub fn split_offsets<'a>(data: &'a [u8], cuts: &[usize]) -> Vec<&'a [u8]> {
    let points = cuts.iter().map(|cut| *cut % (data.len() + 1)).collect();
    partition(data.len(), points)
        .map(|range| &data[range])
        .collect()
}

/// Splits UTF-8 text at the supplied cut points, rounded down to char boundaries.
#[must_use]
pub fn split_str<'a>(text: &'a str, cuts: &[u16]) -> Vec<&'a str> {
    let points = cuts
        .iter()
        .map(|cut| text.floor_char_boundary(usize::from(*cut) % (text.len() + 1)))
        .collect();
    partition(text.len(), points)
        .map(|range| &text[range])
        .collect()
}

/// Ranges between sorted, deduplicated `points` covering `0..len`.
fn partition(len: usize, mut points: Vec<usize>) -> impl Iterator<Item = Range<usize>> {
    points.sort_unstable();
    points.dedup();
    points.insert(0, 0);
    points.push(len);
    (1..points.len()).map(move |end| points[end - 1]..points[end])
}

/// Decodes little-endian `u16` cut points from byte pairs.
#[must_use]
pub fn cuts_from_pairs(bytes: &[u8]) -> Vec<u16> {
    bytes
        .chunks(2)
        .map(|pair| u16::from_le_bytes([pair[0], *pair.get(1).unwrap_or(&0)]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn selector_keeps_protocol_and_high_bits() {
        for (index, expected) in PROTOCOLS.into_iter().enumerate() {
            for high in (0..8).map(|bits| bits << 5) {
                let selector = selector(index, high);
                assert_eq!(protocol(selector), expected);
                assert_eq!(selector & 0xe0, high);
            }
            for (status_index, expected_status) in STATUSES.into_iter().enumerate() {
                assert_eq!(
                    status(status_selector(index, status_index)),
                    expected_status
                );
            }
        }
    }
}
