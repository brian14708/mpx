use http::{HeaderMap, Method, Uri, header, request::Parts, uri::PathAndQuery};

use mpx_protocol::{Endpoint, Error, Protocol, Result, headers::filtered_request_headers};
use percent_encoding::{AsciiSet, NON_ALPHANUMERIC, percent_decode_str, utf8_percent_encode};

const PROTOCOL: Protocol = Protocol::Interactions;

/// Request extension overriding the upstream method and path for native HTTP.
///
/// Insert this before ingress on a passthrough request. To select passthrough
/// explicitly, attach [`crate::Passthrough`] or a passthrough [`Endpoint`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeRoute {
    method: Method,
    path: PathAndQuery,
}

impl NativeRoute {
    /// Sets the outbound HTTP method and origin-relative path and query.
    ///
    /// # Errors
    /// Returns an error if the path does not start with a slash.
    pub fn new(method: Method, path: PathAndQuery) -> Result<Self> {
        if !path.path().starts_with('/') {
            return Err(invalid_target());
        }
        Ok(Self { method, path })
    }
}

pub(super) fn origin_route(method: &Method, uri: &Uri) -> Result<NativeRoute> {
    let path = uri.path_and_query().ok_or_else(invalid_target)?;
    NativeRoute::new(method.clone(), path.clone())
}

fn invalid_target() -> Error {
    Error::invalid_request(
        None,
        "a passthrough target must use an origin-relative path",
    )
}

pub(super) fn encode_request<B>(
    route: &NativeRoute,
    stream: Option<bool>,
    body: B,
    headers: &HeaderMap,
) -> Result<http::Request<B>> {
    let uri = Uri::builder()
        .path_and_query(without_key_query(&route.path)?)
        .build()
        .map_err(|error| Error::Http {
            message: error.to_string(),
        })?;
    let mut request = http::Request::builder()
        .method(route.method.clone())
        .uri(uri)
        .body(body)
        .map_err(|error| Error::Http {
            message: error.to_string(),
        })?;
    let outbound = request.headers_mut();
    if let Some(stream) = stream {
        outbound.insert(
            header::ACCEPT,
            http::HeaderValue::from_static(if stream {
                "text/event-stream"
            } else {
                "application/json"
            }),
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
    } else {
        *outbound = filtered_request_headers(headers);
        outbound.retain(|name, _| !is_client_identity_header(name.as_str()));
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
        percent_decode_str(name).decode_utf8_lossy() == "key"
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

const RESOURCE_ID_ESCAPES: &AsciiSet = &NON_ALPHANUMERIC
    .remove(b'-')
    .remove(b'.')
    .remove(b'_')
    .remove(b'~');

fn resource_id<'a>(method: &Method, path: &'a str) -> Option<(&'a str, bool)> {
    let (_, suffix) = path.rsplit_once("/interactions/")?;
    let (id, cancel) = suffix
        .strip_suffix("/cancel")
        .map_or((suffix, false), |id| (id, true));
    (!id.is_empty()
        && !id.contains('/')
        && matches!(
            (method, cancel),
            (&Method::GET | &Method::DELETE, false) | (&Method::POST, true)
        ))
    .then_some((id, cancel))
}

pub(super) fn detect_resource(parts: &Parts) -> Result<Option<(Endpoint, NativeRoute)>> {
    let Some((id, cancel)) = resource_id(&parts.method, parts.uri.path()) else {
        return Ok(None);
    };
    let id = percent_decode_str(id)
        .decode_utf8()
        .map_err(|_| invalid_resource("expected a UTF-8 interaction id"))?;
    if matches!(id.as_ref(), "." | "..") {
        return Err(invalid_resource("expected an interaction id"));
    }
    let query = parts.uri.query();
    let mut stream = false;
    if parts.method == Method::GET {
        let mut has_cursor = false;
        for pair in query.unwrap_or_default().split('&') {
            let (name, value) = pair.split_once('=').unwrap_or((pair, ""));
            match percent_decode_str(name).decode_utf8_lossy().as_ref() {
                "stream" => stream |= percent_decode_str(value).decode_utf8_lossy() == "true",
                "last_event_id" => has_cursor = true,
                _ => {}
            }
        }
        if has_cursor && !stream {
            return Err(invalid_resource(
                "last_event_id requires streaming retrieval",
            ));
        }
    }
    let mut path = format!(
        "/v1/interactions/{}",
        utf8_percent_encode(&id, RESOURCE_ID_ESCAPES)
    );
    if cancel {
        path.push_str("/cancel");
    }
    if let Some(query) = query {
        path.push('?');
        path.push_str(query);
    }
    let target = PathAndQuery::try_from(path)
        .map_err(|_| invalid_resource("invalid interaction resource path"))?;
    Ok(Some((
        Endpoint::passthrough(PROTOCOL).with_stream(stream),
        NativeRoute::new(parts.method.clone(), target)?,
    )))
}

pub(super) fn validate_resource_body(
    endpoint: &Endpoint,
    route: &NativeRoute,
    has_body: bool,
) -> Result<()> {
    if has_body
        && endpoint.protocol() == PROTOCOL
        && resource_id(&route.method, route.path.path()).is_some()
    {
        return Err(invalid_resource(
            "interaction resource requests do not accept a body",
        ));
    }
    Ok(())
}

fn invalid_resource(message: &str) -> Error {
    Error::invalid_request(PROTOCOL, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_route_requires_an_origin_relative_path() {
        assert!(NativeRoute::new(Method::OPTIONS, PathAndQuery::from_static("*")).is_err());
    }
}
