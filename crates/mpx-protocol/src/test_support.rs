use std::{convert::Infallible, fmt::Write as _};

use crate::test_transport::{Body, HttpTranscoder as _, PreparedHttpRequest};
use bytes::Bytes;
use eventsource_stream::Eventsource;
use futures_util::{TryStreamExt, stream};
use http::{Request, header};
use http_body_util::{BodyExt, Full};
use mpx_protocol::{ModelRequest, Protocol, Transcoder};
use serde_json::Value;

pub(crate) fn request(path: &str, value: &Value) -> Request<Bytes> {
    Request::post(path)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Bytes::from(value.to_string()))
        .expect("test request is valid")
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

#[track_caller]
pub(crate) fn translate(path: &str, input: &Value, target: Protocol) -> Value {
    let prepared = Transcoder::default()
        .translate_http_request(request(path, input), target)
        .unwrap_or_else(|error| panic!("cannot translate {path} to {target}: {error}"));
    wire_json(&prepared)
}

pub(crate) fn body(bytes: impl Into<Bytes>) -> Body {
    Full::new(bytes.into())
        .map_err(|never: Infallible| match never {})
        .boxed()
}

pub(crate) async fn collect_body(body: Body) -> Bytes {
    body.collect().await.expect("test body is valid").to_bytes()
}

pub(crate) async fn sse_data(bytes: &[u8]) -> Vec<String> {
    stream::iter([Ok::<_, Infallible>(bytes)])
        .eventsource()
        .map_ok(|event| event.data)
        .try_collect()
        .await
        .expect("response is valid SSE")
}

pub(crate) async fn collect_json(body: Body) -> Value {
    serde_json::from_slice(&collect_body(body).await).expect("test body is valid JSON")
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
