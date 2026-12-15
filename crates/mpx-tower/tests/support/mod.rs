use std::convert::Infallible;

use bytes::Bytes;
use http::{Request, header};
use http_body_util::{BodyExt, Full};
use mpx_tower::transport::Body;
use serde_json::Value;

pub(crate) fn request(path: &str, value: &Value) -> Request<Bytes> {
    Request::post(path)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Bytes::from(value.to_string()))
        .expect("test request is valid")
}

pub(crate) fn body(bytes: impl Into<Bytes>) -> Body {
    Full::new(bytes.into())
        .map_err(|never: Infallible| match never {})
        .boxed()
}

pub(crate) async fn collect_body(body: Body) -> Bytes {
    body.collect().await.expect("test body is valid").to_bytes()
}

pub(crate) async fn collect_json(body: Body) -> Value {
    serde_json::from_slice(&collect_body(body).await).expect("test body is valid JSON")
}
