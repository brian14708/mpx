//! Session identifiers in common headers, provider aliases, and request bodies.

use crate::{ClientContext, Error, Result, headers::request_headers};
use http::{HeaderMap, HeaderName};
use mpx_model::{ModelRequest, Protocol};
use serde_json::{Map, Value, value::RawValue};

pub(crate) fn session_id_field(fields: &Map<String, Value>) -> Option<String> {
    crate::json::nonempty(fields.get("session_id")?.as_str()?.trim())
}

pub(crate) fn take_session_id(fields: &mut Map<String, Value>) -> Option<String> {
    let session_id = session_id_field(fields)?;
    fields.remove("session_id");
    Some(session_id)
}

/// Resolves the session ID for requests served without decoding a body.
/// With no protocol, only common session headers apply.
///
/// # Errors
/// Returns an error if the applicable headers contain conflicting IDs.
pub fn session_id_from_headers(
    protocol: Option<Protocol>,
    headers: &HeaderMap,
) -> Result<Option<String>> {
    resolve(protocol, &request_headers(headers), Source::Headers)
}

/// Reconciles a provider's session hint with the headers if the full request
/// could not be decoded. Returns `None` if the body has no recognized hint.
///
/// # Errors
/// Returns an error if the body and primary headers disagree.
pub fn session_id_from_wire(
    protocol: Protocol,
    headers: &HeaderMap,
    body: &RawValue,
) -> Result<Option<String>> {
    let hint = match protocol {
        Protocol::GenerateContent => crate::gemini::body_session_hint(body),
        _ => None,
    };
    let Some(hint) = hint else {
        return Ok(None);
    };
    resolve(
        Some(protocol),
        &request_headers(headers),
        Source::Hint(&hint),
    )
}

pub(crate) fn reconcile(client: &mut ClientContext, request: &mut ModelRequest) -> Result<()> {
    let endpoint = client.endpoint();
    let protocol = endpoint.protocol();
    let source = if endpoint.is_local() {
        Source::Local
    } else {
        Source::Decoded(request)
    };
    request.session_id = resolve(Some(protocol), client.headers(), source)?;
    if let Some(id) = request.session_id.as_deref() {
        let family = (!endpoint.is_local()).then_some(protocol);
        client.session_aliases = session_aliases(family, client.headers(), id);
    }
    Ok(())
}

enum Source<'a> {
    Local,
    Headers,
    Hint(&'a str),
    Decoded(&'a ModelRequest),
}

/// Lists the family's primary session headers.
const fn session_headers(protocol: Protocol) -> &'static [&'static str] {
    match protocol {
        Protocol::Responses | Protocol::ChatCompletions => &["session_id", "session-id"],
        Protocol::Messages => &["x-claude-code-session-id", "claude-code-session-id"],
        _ => &[],
    }
}

/// Lists the family's session headers used when no primary session ID is present.
const fn fallback_session_headers(protocol: Protocol) -> &'static [&'static str] {
    match protocol {
        Protocol::Responses => &["thread-id"],
        _ => &[],
    }
}

/// Lists session identifiers a decoded body carries beyond [`ModelRequest::session_id`].
fn body_session_ids(protocol: Protocol, request: &ModelRequest) -> Vec<String> {
    match protocol {
        Protocol::Responses => crate::openai_responses::body_session_ids(request),
        Protocol::Messages => crate::anthropic_messages::body_session_ids(request),
        _ => Vec::new(),
    }
}

fn primary_session_headers(protocol: Option<Protocol>) -> impl Iterator<Item = &'static str> {
    [
        "x-session-id",
        "x-session-affinity",
        "x-deepseek-harness-session-id",
    ]
    .into_iter()
    .chain(protocol.map_or(&[][..], session_headers).iter().copied())
}

// Only rewrite a fallback header when it actually carries the session ID.
// A Responses thread-id can be independent of its primary session.
fn session_aliases(
    protocol: Option<Protocol>,
    headers: &HeaderMap,
    session: &str,
) -> Vec<HeaderName> {
    let fallback = protocol.map_or(&[][..], fallback_session_headers);
    primary_session_headers(protocol)
        .chain(fallback.iter().copied())
        .filter(|&name| {
            name != "x-session-id"
                && headers
                    .get_all(name)
                    .iter()
                    .any(|v| v.to_str().is_ok_and(|value| value.trim() == session))
        })
        .filter_map(|name| HeaderName::from_bytes(name.as_bytes()).ok())
        .collect()
}

/// Primary identifiers must agree. Responses thread IDs are a fallback only.
fn resolve(
    protocol: Option<Protocol>,
    headers: &HeaderMap,
    source: Source<'_>,
) -> Result<Option<String>> {
    let family = protocol.filter(|_| !matches!(source, Source::Local));
    let mut session = match source {
        Source::Hint(value) => Some(value),
        Source::Decoded(request) => request.session_id.as_deref(),
        Source::Local | Source::Headers => None,
    }
    .map(str::trim)
    .filter(|value| !value.is_empty())
    .map(str::to_owned);
    let check = |session: &mut Option<String>, value: &str| {
        let value = value.trim();
        if !value.is_empty() {
            match session.as_deref() {
                Some(current) if current != value => {
                    let message = "conflicting session identifiers".to_owned();
                    return Err(Error::InvalidRequest { protocol, message });
                }
                None => *session = Some(value.to_owned()),
                Some(_) => {}
            }
        }
        Ok(())
    };
    let check_header = |session: &mut Option<String>, name: &str| -> Result<()> {
        for value in headers
            .get_all(name)
            .iter()
            .filter_map(|value| value.to_str().ok())
        {
            check(session, value)?;
        }
        Ok(())
    };
    for name in primary_session_headers(family) {
        check_header(&mut session, name)?;
    }
    if let (Some(protocol), Source::Decoded(request)) = (protocol, source) {
        for value in body_session_ids(protocol, request) {
            check(&mut session, &value)?;
        }
    }
    if session.is_none() {
        for name in family.map_or(&[][..], fallback_session_headers) {
            check_header(&mut session, name)?;
        }
    }
    Ok(session)
}
