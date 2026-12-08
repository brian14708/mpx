//! Upstream response headers that may reach the client.
//!
//! Model responses are re-encoded, so only an allowlist passes: provider
//! request identifiers, rate-limit state, and retry hints. Raw passthrough
//! responses keep their headers except the never-forward list, which also
//! applies to model responses.

use http::HeaderMap;

use crate::http_headers::{HOP_BY_HOP, copy_headers};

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

/// Adds forwarded upstream headers to an encoded response.
pub(crate) fn apply(target: &mut HeaderMap, forwarded: &HeaderMap) {
    for name in forwarded.keys() {
        target.remove(name);
        for value in forwarded.get_all(name) {
            target.append(name.clone(), value.clone());
        }
    }
}

/// Filters a passthrough reply's headers for forwarding across an HTTP hop.
pub fn passthrough_response_headers(headers: &mut HeaderMap) {
    crate::strip_connection_headers(headers);
    let blocked = headers
        .keys()
        .filter(|name| never_forwarded(name.as_str()))
        .cloned()
        .collect::<Vec<_>>();
    for name in blocked {
        headers.remove(name);
    }
}
