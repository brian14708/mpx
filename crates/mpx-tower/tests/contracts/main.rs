// Integration tests expose no library API.
#![allow(missing_docs)]

mod conformance;
mod gateway_operations;
mod responses_retention;

#[path = "../../../mpx-protocol/src/test_support.rs"]
mod test_support;

use bytes::Bytes;
use http::Request;
use http_body_util::Full;
use mpx_tower::transport::Body;

use serde_json::Value;
use test_support::{body, collect_json, request, sse_frames, sse_json};

fn post_json(path: &str, value: &Value) -> Request<Full<Bytes>> {
    request(path, value).map(Full::new)
}
