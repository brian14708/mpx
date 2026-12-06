use bytes::Bytes;
use http::{Request, header};
use serde_json::Value;

pub(crate) fn request(path: &str, value: &Value) -> Request<Bytes> {
    Request::post(path)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Bytes::from(value.to_string()))
        .expect("test request is valid")
}
