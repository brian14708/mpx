use std::convert::Infallible;

use crate::Body;
use ::http::header;
use bytes::Bytes;
use eventsource_stream::Eventsource;
use futures_util::{TryStreamExt, stream};
use http_body_util::{BodyExt, Full};
use serde_json::Value;

pub(crate) fn body(bytes: impl Into<Bytes>) -> Body {
    Full::new(bytes.into())
        .map_err(|never: Infallible| match never {})
        .boxed()
}

pub(crate) fn request(path: &str, value: &Value) -> ::http::Request<Bytes> {
    ::http::Request::post(path)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Bytes::from(value.to_string()))
        .expect("test request is valid")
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
