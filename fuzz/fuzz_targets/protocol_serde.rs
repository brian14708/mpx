//! Checks normalized-request, unknown-field, and typed-extension serde round trips.
#![no_main]

use std::fmt::Debug;

use libfuzzer_sys::fuzz_target;
use mpx_atif::v2::{ErrorInfo, TruncationInfo};
use mpx_model::{
    ApiError, BlobReference, Block, BlockDelta, Citation, Extensions, ModelRequest, ModelResponse,
    PromptCachePolicy, ResponseAccumulator, StreamEvent, ToolArguments, ToolMetadata,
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
    match selector % 14 {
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
        12 => check::<Block>(payload, "content block"),
        13 => {
            let text = String::from_utf8_lossy(payload);
            let block = match payload.first().copied().unwrap_or_default() % 12 {
                0 => Block::text(&*text),
                1 => Block::tool_call("a", "f", ToolArguments::json(&*text)),
                2 => Block::tool_call("b", "g", ToolArguments::text(&*text)),
                3 => Block::refusal(&*text),
                4 => Block::json(serde_json::json!(&text)),
                5 => mpx_model::ImageBlock::url(&*text).into(),
                6 => mpx_model::FileBlock::url(&*text).into(),
                7 => mpx_model::AudioBlock::url(&*text).into(),
                8 => mpx_model::ToolResultBlock::success("c", &*text).into(),
                9 => mpx_model::WebSearchResultBlock::new(Vec::new()).into(),
                10 => mpx_model::NativeBlock::new(
                    mpx_model::Protocol::Messages,
                    serde_json::json!(&text),
                )
                .into(),
                _ => Block::Reasoning(mpx_model::ReasoningBlock::new(
                    text.to_string(),
                    text.lines().map(Into::into).collect(),
                )),
            };
            let mut response = ModelResponse::default();
            response.content.push(block.clone());
            let events = serde_json::to_vec(&response.into_stream_events()).unwrap();
            let decoded: Vec<StreamEvent> = serde_json::from_slice(&events).unwrap();
            let acc = decoded.into_iter().collect::<ResponseAccumulator>();
            assert_eq!(acc.finish().unwrap().content, [block]);
        }
        _ => unreachable!(),
    }
});
