//! Checks normalized-request, unknown-field, and typed-extension serde round trips.
#![no_main]

use std::fmt::Debug;

use libfuzzer_sys::fuzz_target;
use mpx_atif::v2::{ErrorInfo, TruncationInfo};
use mpx_protocol::{
    ApiError, BlobReference, BlockDelta, Citation, Extensions, ModelRequest, ModelResponse,
    PromptCachePolicy, StreamEvent, ToolMetadata,
};
use serde::{Serialize, de::DeserializeOwned};

fn check<T>(bytes: &[u8], kind: &str)
where
    T: Serialize + DeserializeOwned + PartialEq + Debug,
{
    let Ok(value) = serde_json::from_slice::<T>(bytes) else {
        return;
    };
    let encoded = serde_json::to_vec(&value).expect("normalized value serializes");
    let decoded = serde_json::from_slice::<T>(&encoded).expect("serialized value deserializes");
    assert_eq!(decoded, value, "{kind} JSON round trip changed the value");
    assert_eq!(
        serde_json::to_vec(&decoded).expect("round-tripped value serializes"),
        encoded,
        "{kind} JSON round trip changed serialization"
    );
}

fuzz_target!(|data: &[u8]| {
    let Some((&selector, payload)) = data.split_first() else {
        return;
    };
    match selector % 12 {
        0 => check::<ModelRequest>(payload, "model request"),
        1 => check::<ModelResponse>(payload, "model response"),
        2 => check::<StreamEvent>(payload, "stream event"),
        3 => check::<PromptCachePolicy>(payload, "prompt cache"),
        4 => check::<ApiError>(payload, "api error"),
        5 => check::<Extensions>(payload, "extensions"),
        6 => check::<BlockDelta>(payload, "block delta"),
        7 => check::<BlobReference>(payload, "blob reference"),
        8 => check::<TruncationInfo>(payload, "truncation info"),
        9 => check::<Citation>(payload, "citation"),
        10 => check::<ErrorInfo>(payload, "error info"),
        11 => check::<ToolMetadata>(payload, "tool metadata"),
        _ => unreachable!(),
    }
});
