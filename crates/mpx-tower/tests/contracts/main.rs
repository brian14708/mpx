// Integration tests expose no library API.
#![allow(missing_docs)]

mod conformance;
mod gateway_operations;
mod responses_retention;

#[path = "../../../mpx-protocol/src/test_support.rs"]
mod test_support;

use std::fmt::Write as _;

use bytes::Bytes;
use http::Request;
use http_body_util::Full;
use mpx_protocol::Body;
use serde_json::Value;
use test_support::{body, collect_body, request, sse_data};

fn post_json(path: &str, value: &Value) -> Request<Full<Bytes>> {
    request(path, value).map(Full::new)
}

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
