//! HTTP and SSE translation through the public transport API.

mod extensibility;
mod http;
mod reasoning;
mod streams;
#[path = "../support/mod.rs"]
mod support;
mod test_support;
mod tools;
mod usage_and_errors;

use ::http::{Response, header};
use bytes::Bytes;
use mpx_codec::{ClientContext, Endpoint, Transcoder};
use mpx_model::Protocol;
use mpx_tower::transport::HttpTranscoder as _;
use serde_json::Value;
use support::{body, collect_body, collect_json, request};
use test_support::{sse_data, sse_frames, sse_json, strict_transcoder};

const fn wire_stream_fixture(protocol: Protocol) -> &'static str {
    macro_rules! stream {
        ($provider:literal) => {
            concat!(
                include_str!(concat!(
                    "../../../mpx-codec/src/",
                    $provider,
                    "/fixtures/stream.sse"
                )),
                "\n"
            )
        };
    }
    match protocol {
        Protocol::ChatCompletions => stream!("openai_chat"),
        Protocol::Responses => stream!("openai_responses"),
        Protocol::Messages => stream!("anthropic_messages"),
        Protocol::GenerateContent => stream!("gemini"),
        Protocol::Interactions => stream!("interactions"),
    }
}

async fn transcode_json(
    transcoder: &Transcoder,
    upstream: Protocol,
    target: Protocol,
    payload: &Value,
    stream: bool,
) -> Bytes {
    transcode_response(
        transcoder,
        upstream,
        target,
        "application/json",
        payload.to_string(),
        stream,
    )
    .await
}

async fn transcode_sse(
    transcoder: &Transcoder,
    upstream: Protocol,
    target: Protocol,
    frames: impl Into<Bytes>,
    stream: bool,
) -> Bytes {
    transcode_response(
        transcoder,
        upstream,
        target,
        "text/event-stream",
        frames,
        stream,
    )
    .await
}

async fn transcode_response(
    transcoder: &Transcoder,
    upstream: Protocol,
    target: Protocol,
    content_type: &str,
    payload: impl Into<Bytes>,
    stream: bool,
) -> Bytes {
    let response = Response::builder()
        .header(header::CONTENT_TYPE, content_type)
        .body(body(payload))
        .expect("test response is valid");
    let response = transcoder
        .decode_response(response, upstream)
        .await
        .expect("upstream response decodes");
    let client = ClientContext::new(Endpoint::from(target).with_stream(stream));
    let response = transcoder
        .encode_response(response, &client)
        .await
        .expect("client response encodes");
    collect_body(response.into_body()).await
}
