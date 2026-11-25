use bytes::Bytes;
use futures_util::TryStreamExt;
use http::{HeaderMap, Method, Uri, header, response, uri::PathAndQuery};
use http_body::Body as HttpBody;
use http_body_util::{BodyExt, BodyStream, StreamBody};
use sync_wrapper::SyncStream;

use crate::{
    ApiError, Body, BoxError, Endpoint, Error, ModelResponseBody, NativeRoute, Operation, Protocol,
    Result,
    http_headers::{request_headers, strip_connection_headers},
    translator::{box_body_error, bytes_body},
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
    let headers = request_headers(headers);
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
        for name in [header::ACCEPT, header::CONTENT_TYPE] {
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

pub(crate) fn decode_response<B>(
    parts: response::Parts,
    body: B,
) -> http::Response<ModelResponseBody>
where
    B: HttpBody<Data = Bytes> + Send + 'static,
    B::Error: Into<BoxError>,
{
    let frames = TryStreamExt::map_err(BodyStream::new(body), box_body_error);
    let body = BodyExt::boxed(StreamBody::new(SyncStream::new(frames)));
    http::Response::from_parts(parts, ModelResponseBody::Passthrough(body))
}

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
