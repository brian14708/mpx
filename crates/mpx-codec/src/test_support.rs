use http::{Request, header};
use serde_json::Value;

use crate::{LossPolicy, PreparedRequest, Transcoder};
use mpx_model::{ModelRequest, Protocol};

pub(crate) fn strict_transcoder() -> Transcoder {
    Transcoder::builder()
        .loss_policy(LossPolicy::Reject)
        .build()
}

pub(crate) fn request(path: &str, value: &Value) -> Request<String> {
    Request::post(path)
        .header(header::CONTENT_TYPE, "application/json")
        .body(value.to_string())
        .expect("test request is valid")
}

#[track_caller]
pub(crate) fn decode_request_json(
    transcoder: &Transcoder,
    path: &str,
    input: &Value,
) -> Request<ModelRequest> {
    transcoder
        .decode_json_request(request(path, input))
        .unwrap_or_else(|error| panic!("cannot decode {path}: {error}"))
}

#[track_caller]
pub(crate) fn wire_json(prepared: &PreparedRequest) -> Value {
    serde_json::from_str(prepared.wire.body().get()).expect("encoded request is JSON")
}

#[track_caller]
pub(crate) fn encode_request_json(
    transcoder: &Transcoder,
    request: &Request<ModelRequest>,
    target: Protocol,
) -> Value {
    let prepared = transcoder
        .encode_request(request, target)
        .unwrap_or_else(|error| panic!("cannot encode {target} request: {error}"));
    wire_json(&prepared)
}

pub(crate) fn prepare(
    transcoder: &Transcoder,
    request: Request<impl AsRef<[u8]>>,
    target: Protocol,
) -> crate::Result<PreparedRequest> {
    transcoder.encode_request(&transcoder.decode_json_request(request)?, target)
}

#[track_caller]
pub(crate) fn translate(path: &str, input: &Value, target: Protocol) -> Value {
    let prepared = prepare(&Transcoder::default(), request(path, input), target)
        .unwrap_or_else(|error| panic!("cannot translate {path} to {target}: {error}"));
    wire_json(&prepared)
}
