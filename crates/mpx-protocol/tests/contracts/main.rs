// Integration tests expose no library API.
#![allow(missing_docs)]

mod adapter_hooks;
mod conversation;
mod history_repair;
mod http;
mod model;
mod model_translation;
mod requests;
mod responses_output;
mod round_trip;
mod streams;
mod tools;
mod translator;

#[path = "../../src/test_support.rs"]
mod test_support;

use std::fmt::Write as _;

use ::http::{Response, header};
use bytes::Bytes;
use mpx_protocol::{Body, ClientContext, Endpoint, Protocol, Translator};
use serde_json::Value;
use test_support::{body, collect_body, request, sse_data};

async fn collect_json(body: Body) -> Value {
    serde_json::from_slice(&collect_body(body).await).expect("test body is valid JSON")
}

fn sse_frames(frames: &[Value]) -> String {
    let mut output = String::new();
    for frame in frames {
        write!(output, "data: {frame}\n\n").expect("String writes succeed");
    }
    output
}

async fn sse_json(bytes: &[u8]) -> Vec<Value> {
    sse_data(bytes)
        .await
        .into_iter()
        .filter(|data| !data.is_empty() && data != "[DONE]")
        .map(|data| serde_json::from_str(&data).expect("SSE data is valid JSON"))
        .collect()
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
