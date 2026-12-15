//! HTTP header filtering for proxied model requests and responses.
//!
//! Model responses are re-encoded, so only an allowlist passes: provider
//! request identifiers, rate-limit state, and retry hints. Raw passthrough
//! responses keep their headers except the never-forward list, which also
//! applies to model responses.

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
        .flat_map(|value| value.as_bytes().split(|&b| b == b','))
        .filter_map(|token| {
            let trimmed = trim_ascii_whitespace(token);
            if trimmed.is_empty() {
                None
            } else {
                HeaderName::from_bytes(trimmed).ok()
            }
        })
        .collect()
}

const fn trim_ascii_whitespace(mut bytes: &[u8]) -> &[u8] {
    while let Some((&first, rest)) = bytes.split_first() {
        if first.is_ascii_whitespace() {
            bytes = rest;
        } else {
            break;
        }
    }
    while let Some((&last, rest)) = bytes.split_last() {
        if last.is_ascii_whitespace() {
            bytes = rest;
        } else {
            break;
        }
    }
    bytes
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
        .filter(|beta| {
            !beta.is_empty()
                && !beta
                    .get(..6)
                    .is_some_and(|prefix| prefix.eq_ignore_ascii_case("oauth-"))
        })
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
///
/// Opaque passthrough requests retain their content and response encodings,
/// so re-encoded model requests filter those separately.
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

/// Returns whether a header cannot survive re-encoding a model request body.
pub(crate) fn is_forbidden_reencoded_request_header(name: &str) -> bool {
    is_forbidden_request_header(name) || matches!(name, "accept-encoding" | "content-encoding")
}

pub(crate) fn forward_header(source: &HeaderMap, target: &mut HeaderMap, name: &HeaderName) {
    if !target.contains_key(name) {
        for value in source.get_all(name) {
            target.append(name, value.clone());
        }
    }
}

/// Returns whether an upstream response header is never sent to a client.
///
/// These describe the upstream's connection, cookies, sign-in challenges,
/// or browser trust for the upstream's origin, none of which apply to the
/// gateway's address.
pub(crate) fn never_forwarded(name: &str) -> bool {
    HOP_BY_HOP.contains(&name)
        || matches!(
            name,
            "set-cookie"
                | "set-cookie2"
                | "cookie"
                | "authorization"
                | "x-api-key"
                | "api-key"
                | "www-authenticate"
                | "authentication-info"
                | "alt-svc"
                | "strict-transport-security"
                | "content-security-policy"
                | "clear-site-data"
                | "server"
                | "via"
        )
        || ["access-control-", "proxy-", "sec-", "x-gateway-"]
            .iter()
            .any(|prefix| name.starts_with(prefix))
}

/// Returns whether an upstream header passes on a re-encoded model response.
fn model_header(name: &str) -> bool {
    matches!(
        name,
        "x-request-id"
            | "request-id"
            | "x-oneapi-request-id"
            | "openai-processing-ms"
            | "openai-version"
            | "retry-after"
            | "retry-after-ms"
    ) || ["anthropic-ratelimit-", "x-ratelimit-"]
        .iter()
        .any(|prefix| name.starts_with(prefix))
}

/// Selects the upstream headers forwarded with a re-encoded model response.
///
/// Streamed, buffered, and error responses share this allowlist; the encoder
/// writes its own content type and framing.
pub(crate) fn model_headers(upstream: &HeaderMap) -> HeaderMap {
    copy_headers(upstream, |name| {
        model_header(name) && !never_forwarded(name)
    })
}

/// Filters a passthrough reply's headers for forwarding across an HTTP hop.
pub fn passthrough_response_headers(headers: &mut HeaderMap) {
    strip_connection_headers(headers);
    let blocked = headers
        .keys()
        .filter(|name| never_forwarded(name.as_str()))
        .cloned()
        .collect::<Vec<_>>();
    for name in blocked {
        headers.remove(name);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_oauth_betas_is_case_insensitive() {
        let mut headers = HeaderMap::new();
        headers.insert(
            "anthropic-beta",
            HeaderValue::from_static("OAUTH-2025-04-20, prompt-caching-2024-07-31, OAuth-extra"),
        );
        let filtered = filtered_request_headers(&headers);
        assert_eq!(
            filtered.get("anthropic-beta").and_then(|v| v.to_str().ok()),
            Some("prompt-caching-2024-07-31")
        );
    }

    #[test]
    fn connection_header_with_non_ascii_token_still_strips_valid_names() {
        let mut headers = HeaderMap::new();
        headers.insert(
            header::CONNECTION,
            HeaderValue::from_bytes(b"x-secret-hop, \x80bad, x-other-hop").expect("bytes"),
        );
        headers.insert("x-secret-hop", HeaderValue::from_static("1"));
        headers.insert("x-other-hop", HeaderValue::from_static("2"));
        headers.insert("x-keep", HeaderValue::from_static("3"));
        strip_connection_headers(&mut headers);
        assert!(!headers.contains_key("x-secret-hop"));
        assert!(!headers.contains_key("x-other-hop"));
        assert!(headers.contains_key("x-keep"));
    }
}
