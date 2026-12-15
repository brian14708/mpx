use std::{convert::Infallible, fmt::Write as _};

use eventsource_stream::Eventsource;
use futures_util::{TryStreamExt, stream};
use http::Request;
use mpx_codec::{LossPolicy, Transcoder};
use mpx_model::{ModelRequest, Protocol};
use mpx_tower::transport::{HttpTranscoder as _, PreparedHttpRequest};
use serde_json::Value;

pub(crate) fn strict_transcoder() -> Transcoder {
    Transcoder::builder()
        .loss_policy(LossPolicy::Reject)
        .build()
}

#[track_caller]
pub(crate) fn wire_json(prepared: &PreparedHttpRequest) -> Value {
    serde_json::from_slice(prepared.wire.body()).expect("encoded request is JSON")
}

#[track_caller]
pub(crate) fn encode_request_json(
    transcoder: &Transcoder,
    request: &Request<ModelRequest>,
    target: Protocol,
) -> Value {
    let prepared = transcoder
        .encode_http_request(request, target)
        .unwrap_or_else(|error| panic!("cannot encode {target} request: {error}"));
    wire_json(&prepared)
}

pub(crate) async fn sse_data(bytes: &[u8]) -> Vec<String> {
    stream::iter([Ok::<_, Infallible>(bytes)])
        .eventsource()
        .map_ok(|event| event.data)
        .try_collect()
        .await
        .expect("response is valid SSE")
}

pub(crate) fn sse_frames(frames: &[Value]) -> String {
    let mut output = String::new();
    for frame in frames {
        writeln!(output, "data: {frame}\n").expect("String writes succeed");
    }
    output
}

pub(crate) async fn sse_json(bytes: &[u8]) -> Vec<Value> {
    sse_data(bytes)
        .await
        .into_iter()
        .filter(|data| !data.is_empty() && data != "[DONE]")
        .map(|data| serde_json::from_str(&data).expect("SSE data is valid JSON"))
        .collect()
}
