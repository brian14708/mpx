use http::{HeaderMap, HeaderName, HeaderValue, header};

/// Connection-scoped headers that never cross a proxy hop.
pub(crate) const HOP_BY_HOP: &[&str] = &[
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "proxy-connection",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
];

pub(crate) fn connection_headers(headers: &HeaderMap) -> Vec<HeaderName> {
    headers
        .get_all(header::CONNECTION)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .filter_map(|name| HeaderName::try_from(name.trim()).ok())
        .collect()
}

/// Removes hop-by-hop headers and headers named by the Connection field.
pub fn strip_connection_headers(headers: &mut HeaderMap) {
    for name in connection_headers(headers) {
        headers.remove(name);
    }
    for name in HOP_BY_HOP {
        headers.remove(*name);
    }
}

/// Copies the headers `keep` accepts, minus any named by `Connection`.
pub(crate) fn copy_headers(source: &HeaderMap, keep: impl Fn(&str) -> bool) -> HeaderMap {
    let connection = connection_headers(source);
    let mut headers = HeaderMap::new();
    for (name, value) in source {
        if keep(name.as_str()) && !connection.contains(name) {
            headers.append(name, value.clone());
        }
    }
    headers
}

pub(crate) fn request_headers(inbound: &HeaderMap) -> HeaderMap {
    copy_headers(inbound, |name| !is_forbidden_request_header(name))
}

/// Copies request headers after filtering credentials, OAuth flags, and transport headers.
#[must_use]
pub fn filtered_request_headers(inbound: &HeaderMap) -> HeaderMap {
    let mut headers = request_headers(inbound);
    strip_oauth_betas(&mut headers);
    headers
}

/// Drops beta flags associated with the inbound client's OAuth credentials.
pub(crate) fn strip_oauth_betas(headers: &mut HeaderMap) {
    let betas = headers
        .get_all("anthropic-beta")
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .map(str::trim)
        .filter(|beta| !beta.is_empty() && !beta.starts_with("oauth-"))
        .collect::<Vec<_>>()
        .join(",");
    headers.remove("anthropic-beta");
    if !betas.is_empty()
        && let Ok(value) = HeaderValue::from_str(&betas)
    {
        headers.insert("anthropic-beta", value);
    }
}

/// Upstream credentials come from the transport. Request framing is rebuilt.
pub(crate) fn is_forbidden_request_header(name: &str) -> bool {
    HOP_BY_HOP.contains(&name)
        || matches!(
            name,
            "authorization"
                | "x-api-key"
                | "api-key"
                | "x-goog-api-key"
                | "cookie"
                | "set-cookie"
                | "host"
                | "content-length"
        )
        || name.starts_with("x-gateway-")
}

pub(crate) fn forward_header(source: &HeaderMap, target: &mut HeaderMap, name: &HeaderName) {
    if !target.contains_key(name) {
        for value in source.get_all(name) {
            target.append(name, value.clone());
        }
    }
}
