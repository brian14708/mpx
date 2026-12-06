use bytes::Bytes;
#[cfg(feature = "http-body")]
use http::response;
use http::{HeaderMap, Method, Uri, header, uri::PathAndQuery};
#[cfg(feature = "http-body")]
use http_body::{Body as HttpBody, Frame, SizeHint};
#[cfg(feature = "http-body")]
use http_body_util::BodyExt;
#[cfg(feature = "http-body")]
use std::{
    pin::Pin,
    task::{Context, Poll},
};
#[cfg(feature = "http-body")]
use sync_wrapper::SyncWrapper;

#[cfg(feature = "http-body")]
use crate::{
    ApiError, Body, BoxError, ModelResponseBody,
    http_headers::strip_connection_headers,
    translator::{box_body_error, bytes_body},
};
use crate::{
    Endpoint, Error, NativeRoute, Operation, Protocol, Result,
    http_headers::{request_headers, strip_oauth_betas},
};

pub(crate) fn resolve_endpoint(endpoint: Endpoint, method: &Method, uri: &Uri) -> Result<Endpoint> {
    if matches!(
        endpoint.operation(),
        Operation::Passthrough { target: None }
    ) {
        let path = uri
            .path_and_query()
            .filter(|path| path.path().starts_with('/'))
            .ok_or_else(|| invalid_target(endpoint.protocol()))?;
        return endpoint.with_operation(Operation::Passthrough {
            target: Some(NativeRoute {
                method: method.clone(),
                path: path.clone(),
            }),
        });
    }
    Ok(endpoint)
}

pub(crate) fn encode_request(
    route: &NativeRoute,
    protocol: Protocol,
    stream: bool,
    body: Bytes,
    headers: &HeaderMap,
) -> Result<http::Request<Bytes>> {
    let uri = Uri::builder()
        .path_and_query(without_key_query(&route.path)?)
        .build()
        .map_err(Error::http)?;
    let mut request = http::Request::builder()
        .method(route.method.clone())
        .uri(uri)
        .body(body)
        .map_err(Error::http)?;
    let mut headers = request_headers(headers);
    strip_oauth_betas(&mut headers);
    let outbound = request.headers_mut();
    if protocol == Protocol::Passthrough {
        for (name, value) in &headers {
            if !is_client_identity_header(name.as_str()) {
                outbound.append(name, value.clone());
            }
        }
    } else {
        outbound.insert(
            header::ACCEPT,
            http::HeaderValue::from_static(crate::translator::accept(stream)),
        );
        for name in [
            header::ACCEPT,
            header::CONTENT_TYPE,
            header::CONTENT_ENCODING,
        ] {
            if let Some(value) = headers.get(&name) {
                outbound.insert(name, value.clone());
            }
        }
    }
    Ok(request)
}

/// Returns whether a header describes the client's network or browser origin.
///
/// Proxies in front of the gateway add these; they identify the caller
/// rather than the request and are never relayed to a provider.
fn is_client_identity_header(name: &str) -> bool {
    matches!(
        name,
        "forwarded" | "x-real-ip" | "true-client-ip" | "origin" | "referer" | "via"
    ) || name.starts_with("x-forwarded-")
        || name.starts_with("cf-")
}

/// Removes the `key` query parameter, where Gemini clients send an API key.
fn without_key_query(path: &PathAndQuery) -> Result<PathAndQuery> {
    let Some(query) = path.query() else {
        return Ok(path.clone());
    };
    let is_key = |pair: &&str| {
        let name = pair.split_once('=').map_or(*pair, |(name, _)| name);
        percent_encoding::percent_decode_str(name).decode_utf8_lossy() == "key"
    };
    if !query.split('&').any(|pair| is_key(&pair)) {
        return Ok(path.clone());
    }
    let kept = query
        .split('&')
        .filter(|pair| !is_key(pair))
        .collect::<Vec<_>>()
        .join("&");
    let rebuilt = if kept.is_empty() {
        path.path().to_owned()
    } else {
        format!("{}?{kept}", path.path())
    };
    PathAndQuery::try_from(rebuilt).map_err(|error| Error::Http {
        message: error.to_string(),
    })
}

#[cfg(feature = "http-body")]
pub(crate) fn decode_response<B>(
    parts: response::Parts,
    body: B,
) -> http::Response<ModelResponseBody>
where
    B: HttpBody<Data = Bytes> + Send + 'static,
    B::Error: Into<BoxError>,
{
    http::Response::from_parts(parts, ModelResponseBody::Passthrough(forward_body(body)))
}

/// Boxes a wire body while preserving its frames, trailers, and size hints.
#[cfg(feature = "http-body")]
pub fn forward_body<B>(body: B) -> Body
where
    B: HttpBody<Data = Bytes> + Send + 'static,
    B::Error: Into<BoxError>,
{
    RawBody {
        end: body.is_end_stream(),
        size: body.size_hint(),
        inner: SyncWrapper::new(Box::pin(body)),
    }
    .boxed()
}

// Preserve framing and end-of-body signals without requiring the upstream body to be Sync.
#[cfg(feature = "http-body")]
struct RawBody<B> {
    inner: SyncWrapper<Pin<Box<B>>>,
    end: bool,
    size: SizeHint,
}

#[cfg(feature = "http-body")]
impl<B> HttpBody for RawBody<B>
where
    B: HttpBody<Data = Bytes>,
    B::Error: Into<BoxError>,
{
    type Data = Bytes;
    type Error = Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>>>> {
        let this = self.get_mut();
        let inner = this.inner.get_mut();
        let frame = inner.as_mut().poll_frame(cx);
        this.end = inner.is_end_stream();
        this.size = inner.size_hint();
        frame.map(|frame| frame.map(|frame| frame.map_err(box_body_error)))
    }

    fn is_end_stream(&self) -> bool {
        self.end
    }

    fn size_hint(&self) -> SizeHint {
        self.size
    }
}

#[cfg(feature = "http-body")]
pub(crate) fn encode_response(mut parts: response::Parts, body: Body) -> http::Response<Body> {
    strip_connection_headers(&mut parts.headers);
    // Raw bodies keep their framing headers; only the never-forward list goes.
    let blocked = parts
        .headers
        .keys()
        .filter(|name| crate::response_headers::never_forwarded(name.as_str()))
        .cloned()
        .collect::<Vec<_>>();
    for name in blocked {
        parts.headers.remove(name);
    }
    http::Response::from_parts(parts, body)
}

#[cfg(feature = "http-body")]
pub(crate) fn encode_error(error: &ApiError) -> http::Response<Body> {
    let mut response = http::Response::new(bytes_body(Bytes::from(error.message.clone())));
    *response.status_mut() = error.status();
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        http::HeaderValue::from_static("text/plain; charset=utf-8"),
    );
    response
}

fn invalid_target(protocol: Protocol) -> Error {
    Error::InvalidRequest {
        protocol,
        message: "a passthrough target must use an origin-relative path".to_owned(),
    }
}
