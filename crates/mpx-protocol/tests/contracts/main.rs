// Integration tests expose no library API.
#![allow(missing_docs)]

mod adapter_hooks;
mod history_repair;
mod http;
mod model;
mod model_translation;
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
use mpx_protocol::{Body, ClientContext, Endpoint, Protocol, Translator};
use test_support::{body, collect_body, collect_json, request, sse_data, sse_frames, sse_json};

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
