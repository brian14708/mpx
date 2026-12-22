//! WARC 1.1 serialization for captured HTTP exchanges.

use std::collections::BTreeMap;

use sha2::{Digest as _, Sha256};

use crate::{Error, HttpHeader, HttpMetadata, RawBody, RequestCompletion, Result};

const CRLF: &[u8] = b"\r\n";
const HEADER_END: &[u8] = b"\r\n\r\n";
const BASE32: &[u8; 32] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";

/// Direction of one HTTP message stored in a WARC record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Direction {
    Request,
    Response,
}

impl Direction {
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Request => "request",
            Self::Response => "response",
        }
    }

    const fn msgtype(self) -> &'static str {
        match self {
            Self::Request => "request",
            Self::Response => "response",
        }
    }

    pub(super) fn parse(value: &str) -> Result<Self> {
        match value {
            "request" => Ok(Self::Request),
            "response" => Ok(Self::Response),
            _ => Err(Error::Invalid("invalid HTTP WARC direction")),
        }
    }
}

/// Encode one captured gateway or upstream HTTP direction as a single WARC record.
pub(super) fn encode_record(
    owner: &str,
    request_id: &str,
    attempt: Option<u32>,
    direction: Direction,
    event: &RequestCompletion,
    body: &RawBody,
    request_present: bool,
) -> Result<Vec<u8>> {
    let block = http_block(direction, &event.http, body);
    let mut out = Vec::with_capacity(block.len() + 512);
    out.extend_from_slice(b"WARC/1.1\r\n");
    warc_header(&mut out, "WARC-Type", direction.as_str())?;
    warc_header(
        &mut out,
        "WARC-Record-ID",
        &record_id(owner, request_id, attempt, direction),
    )?;
    warc_header(&mut out, "WARC-Date", &format_warc_date(event.started_at))?;
    warc_header(&mut out, "Content-Length", &block.len().to_string())?;
    warc_header(
        &mut out,
        "Content-Type",
        &format!("application/http;msgtype={}", direction.msgtype()),
    )?;
    warc_header(
        &mut out,
        "WARC-Target-URI",
        &target_uri(&event.http, owner, request_id),
    )?;
    if let Some(version) = &event.http.version {
        warc_header(&mut out, "MPX-HTTP-Version", &metadata_value(version))?;
    }
    warc_header(&mut out, "WARC-Block-Digest", &sha256_label(&block))?;
    warc_header(&mut out, "WARC-Payload-Digest", &sha256_label(&body.bytes))?;
    if direction == Direction::Response && request_present {
        warc_header(
            &mut out,
            "WARC-Concurrent-To",
            &record_id(owner, request_id, attempt, Direction::Request),
        )?;
    }
    if !body.complete {
        warc_header(&mut out, "WARC-Truncated", "unspecified")?;
    }
    out.extend_from_slice(CRLF);
    out.extend_from_slice(&block);
    out.extend_from_slice(HEADER_END);
    Ok(out)
}

/// Assemble a stored WARC record with the exported MPX extension fields.
///
/// The chunks are already integrity checked by the blob cache and by the
/// sequence digest in `http_warcs`. This function validates the WARC envelope
/// without rehashing the entire HTTP block and payload.
pub(super) fn assemble_export_record(
    chunks: &[&[u8]],
    expected: Direction,
    complete: bool,
    request_id: &str,
    attempt: Option<u32>,
    model: Option<&str>,
    out: &mut Vec<u8>,
) -> Result<()> {
    if chunks.is_empty() {
        return Err(Error::Invalid("empty WARC chunk list"));
    }
    let total = chunks.iter().try_fold(0_usize, |total, chunk| {
        total
            .checked_add(chunk.len())
            .ok_or(Error::Limit("stored WARC bytes"))
    })?;
    let mut header = Vec::new();
    let mut boundary = None;
    for (index, chunk) in chunks.iter().enumerate() {
        for prefix in (1..HEADER_END.len()).rev() {
            if header.ends_with(&HEADER_END[..prefix]) && chunk.starts_with(&HEADER_END[prefix..]) {
                header.truncate(header.len() - prefix);
                boundary = Some((index, HEADER_END.len() - prefix));
                break;
            }
        }
        if boundary.is_some() {
            break;
        }
        if let Some(offset) = find_bytes(chunk, HEADER_END) {
            header.extend_from_slice(&chunk[..offset]);
            boundary = Some((index, offset + HEADER_END.len()));
            break;
        }
        header.extend_from_slice(chunk);
    }
    let Some((body_chunk, body_offset)) = boundary else {
        return Err(Error::Invalid("missing WARC header boundary"));
    };
    let headers = parse_header(&header)?;
    if headers.get("warc-type").map(String::as_str) != Some(expected.as_str()) {
        return Err(Error::Invalid("WARC record type mismatch"));
    }
    validate_content_type(&headers, expected)?;
    if headers.contains_key("warc-truncated") == complete {
        return Err(Error::Invalid("WARC completion marker mismatch"));
    }
    let content_length = headers["content-length"]
        .parse::<usize>()
        .map_err(|_| Error::Invalid("invalid WARC content length"))?;
    let framed = header
        .len()
        .checked_add(HEADER_END.len())
        .and_then(|length| length.checked_add(content_length))
        .and_then(|length| length.checked_add(HEADER_END.len()))
        .ok_or(Error::Invalid("WARC content length overflow"))?;
    if total < framed {
        return Err(Error::Invalid("truncated WARC record"));
    }
    if total > framed {
        return Err(Error::Invalid("unexpected bytes after WARC record"));
    }
    if !chunks_end_with(chunks, HEADER_END) {
        return Err(Error::Invalid("truncated WARC record"));
    }

    out.clear();
    out.reserve(total.saturating_add(512));
    append_projected_header(out, &header, request_id, attempt, model)?;
    out.extend_from_slice(&chunks[body_chunk][body_offset..]);
    for chunk in &chunks[body_chunk + 1..] {
        out.extend_from_slice(chunk);
    }
    Ok(())
}

/// Encode the opening `warcinfo` record for an exported session.
pub(super) fn encode_warcinfo(owner: &str, session_id: &str, date_ns: u64) -> Result<Vec<u8>> {
    let block = format!(
        "software: MPX {}\r\nformat: WARC File Format 1.1\r\nconformsTo: http://iipc.github.io/warc-specifications/specifications/warc-format/warc-1.1/\r\n",
        env!("CARGO_PKG_VERSION")
    );
    let block = block.as_bytes();
    let mut out = Vec::with_capacity(block.len() + 320);
    out.extend_from_slice(b"WARC/1.1\r\n");
    warc_header(&mut out, "WARC-Type", "warcinfo")?;
    warc_header(
        &mut out,
        "WARC-Record-ID",
        &warcinfo_id(owner, session_id, date_ns),
    )?;
    warc_header(&mut out, "WARC-Date", &format_warc_date(date_ns))?;
    warc_header(&mut out, "Content-Length", &block.len().to_string())?;
    warc_header(&mut out, "Content-Type", "application/warc-fields")?;
    warc_header(&mut out, "WARC-Block-Digest", &sha256_label(block))?;
    out.extend_from_slice(CRLF);
    out.extend_from_slice(block);
    out.extend_from_slice(HEADER_END);
    Ok(out)
}

/// Decode and verify one stored WARC record, returning the captured HTTP body.
pub(super) fn decode_record(bytes: &[u8], expected: Direction) -> Result<RawBody> {
    let (_, payload, truncated) = verify_record(bytes, expected)?;
    Ok(RawBody {
        bytes: payload.to_vec(),
        complete: !truncated,
    })
}

/// Verify one serialized WARC HTTP record and return the validated block, payload, and truncation.
pub(super) fn verify_record(bytes: &[u8], expected: Direction) -> Result<(&[u8], &[u8], bool)> {
    let record = parse_record(bytes)?;
    if record.consumed != bytes.len() {
        return Err(Error::Invalid("unexpected bytes after WARC record"));
    }
    if record.header("warc-type") != Some(expected.as_str()) {
        return Err(Error::Invalid("WARC record type mismatch"));
    }
    validate_content_type(&record.headers, expected)?;
    if let Some(digest) = record.header("warc-block-digest") {
        verify_digest(digest, record.block)?;
    }
    let boundary = find_bytes(record.block, HEADER_END)
        .ok_or(Error::Invalid("missing HTTP header boundary"))?;
    validate_http_start(record.block, boundary, expected)?;
    let payload = &record.block[boundary + HEADER_END.len()..];
    if let Some(digest) = record.header("warc-payload-digest") {
        verify_digest(digest, payload)?;
    }
    Ok((
        record.block,
        payload,
        record.header("warc-truncated").is_some(),
    ))
}

fn validate_content_type(headers: &BTreeMap<String, String>, expected: Direction) -> Result<()> {
    let content_type = headers
        .get("content-type")
        .ok_or(Error::Invalid("missing WARC content type"))?;
    let (media_type, parameters) = content_type.split_once(';').unwrap_or((content_type, ""));
    if !media_type.trim().eq_ignore_ascii_case("application/http") {
        return Err(Error::Invalid("unexpected WARC content type"));
    }
    for parameter in parameters
        .split(';')
        .map(str::trim)
        .filter(|p| !p.is_empty())
    {
        let Some((name, value)) = parameter.split_once('=') else {
            return Err(Error::Invalid("malformed WARC content type parameter"));
        };
        if name.trim().eq_ignore_ascii_case("msgtype")
            && !value.trim().eq_ignore_ascii_case(expected.msgtype())
        {
            return Err(Error::Invalid("WARC msgtype mismatch"));
        }
    }
    Ok(())
}

struct ParsedRecord<'a> {
    headers: BTreeMap<String, String>,
    block: &'a [u8],
    consumed: usize,
}

impl ParsedRecord<'_> {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name).map(String::as_str)
    }
}

fn parse_record(bytes: &[u8]) -> Result<ParsedRecord<'_>> {
    let header_end =
        find_bytes(bytes, HEADER_END).ok_or(Error::Invalid("missing WARC header boundary"))?;
    let headers = parse_header(&bytes[..header_end])?;
    let length = headers["content-length"]
        .parse::<usize>()
        .map_err(|_| Error::Invalid("invalid WARC content length"))?;
    let block_start = header_end + HEADER_END.len();
    let block_end = block_start
        .checked_add(length)
        .ok_or(Error::Invalid("WARC content length overflow"))?;
    let record_end = block_end
        .checked_add(HEADER_END.len())
        .ok_or(Error::Invalid("WARC content length overflow"))?;
    if bytes.len() < record_end || &bytes[block_end..record_end] != HEADER_END {
        return Err(Error::Invalid("truncated WARC record"));
    }
    Ok(ParsedRecord {
        headers,
        block: &bytes[block_start..block_end],
        consumed: record_end,
    })
}

fn parse_header(header_bytes: &[u8]) -> Result<BTreeMap<String, String>> {
    let mut lines = Vec::new();
    let mut start = 0;
    let mut index = 0;
    while index < header_bytes.len() {
        match header_bytes[index] {
            b'\r' if header_bytes.get(index + 1) == Some(&b'\n') => {
                lines.push(&header_bytes[start..index]);
                index += 2;
                start = index;
            }
            b'\r' | b'\n' => return Err(Error::Invalid("malformed WARC header line ending")),
            _ => index += 1,
        }
    }
    if start < header_bytes.len() {
        lines.push(&header_bytes[start..]);
    }
    if lines.first().copied() != Some(b"WARC/1.1") {
        return Err(Error::Invalid("unsupported WARC version"));
    }
    let mut headers = BTreeMap::new();
    for line in &lines[1..] {
        let colon = line
            .iter()
            .position(|&byte| byte == b':')
            .ok_or(Error::Invalid("malformed WARC named field"))?;
        let name = std::str::from_utf8(&line[..colon])
            .map_err(|_| Error::Invalid("invalid WARC field name"))?
            .trim()
            .to_ascii_lowercase();
        if name.is_empty() {
            return Err(Error::Invalid("empty WARC field name"));
        }
        let value = std::str::from_utf8(&line[colon + 1..])
            .map_err(|_| Error::Invalid("invalid WARC field value"))?
            .trim()
            .to_owned();
        headers.insert(name, value);
    }
    for required in ["warc-type", "warc-record-id", "warc-date", "content-length"] {
        if !headers.contains_key(required) {
            return Err(Error::Invalid("missing required WARC field"));
        }
    }
    let record_id = &headers["warc-record-id"];
    if !record_id.starts_with('<') || !record_id.ends_with('>') || record_id.len() <= 2 {
        return Err(Error::Invalid("invalid WARC record ID"));
    }
    headers["content-length"]
        .parse::<usize>()
        .map_err(|_| Error::Invalid("invalid WARC content length"))?;
    Ok(headers)
}

fn http_block(direction: Direction, http: &HttpMetadata, body: &RawBody) -> Vec<u8> {
    // The archive uses a textual HTTP/1.x message for every captured version.
    let version = if http.version.as_deref() == Some("1.0") {
        "1.0"
    } else {
        "1.1"
    };
    let mut out = Vec::with_capacity(body.bytes.len() + 512);
    match direction {
        Direction::Request => {
            let method = sanitize_method(http.method.as_deref());
            let target = origin_form(http.url.as_deref());
            out.extend_from_slice(method.as_bytes());
            out.push(b' ');
            out.extend_from_slice(target.as_bytes());
            out.extend_from_slice(b" HTTP/");
            out.extend_from_slice(version.as_bytes());
            out.extend_from_slice(CRLF);
            // The transport may supply Host after capture or use :authority
            // on HTTP/2. The archived HTTP/1.1 request still needs Host.
            if !http
                .request_headers
                .iter()
                .flatten()
                .any(|h| h.name.eq_ignore_ascii_case("host"))
                && let Some(host) = request_host(http)
            {
                append_http_header(&mut out, "host", host);
            }
            if let Some(headers) = &http.request_headers {
                append_headers(&mut out, headers);
            } else {
                append_implicit_request_headers(&mut out, http);
            }
        }
        Direction::Response => {
            let status = http.status.unwrap_or(200);
            let reason = reason_phrase(status);
            out.extend_from_slice(b"HTTP/");
            out.extend_from_slice(version.as_bytes());
            out.push(b' ');
            out.extend_from_slice(format!("{status:03}").as_bytes());
            out.push(b' ');
            out.extend_from_slice(reason.as_bytes());
            out.extend_from_slice(CRLF);
            if let Some(headers) = &http.response_headers {
                append_headers(&mut out, headers);
            } else {
                for content_type in &http.response_content_types {
                    append_http_header(&mut out, "content-type", content_type);
                }
            }
        }
    }
    // Captures contain body bytes after the transport removes chunk framing.
    if frame_body_with_content_length(direction, http) {
        append_http_header(&mut out, "content-length", &body.bytes.len().to_string());
    }
    out.extend_from_slice(CRLF);
    out.extend_from_slice(&body.bytes);
    out
}

fn request_host(http: &HttpMetadata) -> Option<&str> {
    if let Some(host) = http.host.as_deref().filter(|host| !host.is_empty()) {
        return Some(host);
    }
    let (scheme, rest) = http.url.as_deref()?.split_once("://")?;
    if !valid_scheme(scheme) {
        return None;
    }
    let authority = rest.split(['/', '?', '#']).next()?;
    authority.rsplit('@').next().filter(|host| !host.is_empty())
}

fn append_implicit_request_headers(out: &mut Vec<u8>, http: &HttpMetadata) {
    if let Some(user_agent) = &http.user_agent {
        append_http_header(out, "user-agent", user_agent);
    }
    for content_type in &http.request_content_types {
        append_http_header(out, "content-type", content_type);
    }
}

fn append_headers(out: &mut Vec<u8>, headers: &[HttpHeader]) {
    for header in headers {
        if header.name.eq_ignore_ascii_case("content-length")
            || header.name.eq_ignore_ascii_case("transfer-encoding")
            || header.name.eq_ignore_ascii_case("trailer")
        {
            continue;
        }
        append_http_header(out, &header.name, &header.value);
    }
}

fn frame_body_with_content_length(direction: Direction, http: &HttpMetadata) -> bool {
    match direction {
        Direction::Request => true,
        Direction::Response => {
            let method = http.method.as_deref();
            let status = http.status.unwrap_or(200);
            !(method == Some("HEAD")
                || matches!(status, 100..=199 | 204 | 304)
                || (method == Some("CONNECT") && (200..300).contains(&status)))
        }
    }
}

fn append_http_header(out: &mut Vec<u8>, name: &str, value: &str) {
    if name.is_empty()
        || !name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&byte))
    {
        return;
    }
    out.extend_from_slice(name.as_bytes());
    out.extend_from_slice(b": ");
    for character in value.chars() {
        let byte = u8::try_from(u32::from(character)).unwrap_or(b'?');
        out.push(if matches!(byte, b'\r' | b'\n') {
            b' '
        } else {
            byte
        });
    }
    out.extend_from_slice(CRLF);
}

fn sanitize_method(method: Option<&str>) -> String {
    let method: String = method
        .unwrap_or("GET")
        .bytes()
        .filter(|byte| byte.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(byte))
        .map(char::from)
        .collect();
    if method.is_empty() {
        "GET".into()
    } else {
        method
    }
}

fn origin_form(url: Option<&str>) -> String {
    let url = url.unwrap_or("/");
    let path = if has_uri_scheme(url) {
        let after_scheme = url
            .split_once("://")
            .map_or(url, |(_, remainder)| remainder);
        match after_scheme.find(['/', '?', '#']) {
            Some(index) if after_scheme[index..].starts_with('/') => &after_scheme[index..],
            Some(index) => return format!("/{}", sanitize_uri(&after_scheme[index..])),
            None => "/",
        }
    } else if url.starts_with('/') {
        url
    } else if url.is_empty() {
        "/"
    } else {
        return format!("/{}", sanitize_uri(url));
    };
    sanitize_uri(path)
}

fn target_uri(http: &HttpMetadata, owner: &str, request_id: &str) -> String {
    if let Some(url) = http.url.as_deref().filter(|url| has_uri_scheme(url)) {
        return sanitize_uri(url);
    }
    let path = http
        .url
        .as_deref()
        .filter(|url| url.starts_with('/'))
        .unwrap_or("/");
    if let Some(host) = http.host.as_deref().filter(|host| !host.is_empty()) {
        let scheme = http
            .scheme
            .as_deref()
            .filter(|scheme| valid_scheme(scheme))
            .unwrap_or("http");
        return sanitize_uri(&format!("{scheme}://{host}{path}"));
    }
    let owner = encode_component(if owner.is_empty() { "local" } else { owner });
    if path == "/" {
        format!("mpx://{owner}/request/{}", encode_component(request_id))
    } else {
        format!("mpx://{owner}{}", sanitize_uri(path))
    }
}

fn has_uri_scheme(value: &str) -> bool {
    let Some((scheme, _)) = value.split_once(':') else {
        return false;
    };
    valid_scheme(scheme)
}

fn valid_scheme(value: &str) -> bool {
    let mut bytes = value.bytes();
    bytes.next().is_some_and(|byte| byte.is_ascii_alphabetic())
        && bytes.all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'-' | b'.'))
}

fn sanitize_uri(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || b"-._~:/?#[]@!$&'()*+,;=%".contains(&byte) {
            out.push(char::from(byte));
        } else {
            push_percent(&mut out, byte);
        }
    }
    out
}

fn encode_component(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || b"-._~".contains(&byte) {
            out.push(char::from(byte));
        } else {
            push_percent(&mut out, byte);
        }
    }
    out
}

fn push_percent(out: &mut String, byte: u8) {
    use std::fmt::Write as _;

    let _ = write!(out, "%{byte:02X}");
}

const fn reason_phrase(status: u16) -> &'static str {
    match status {
        100 => "Continue",
        101 => "Switching Protocols",
        200 => "OK",
        201 => "Created",
        202 => "Accepted",
        204 => "No Content",
        206 => "Partial Content",
        301 => "Moved Permanently",
        302 => "Found",
        303 => "See Other",
        304 => "Not Modified",
        307 => "Temporary Redirect",
        308 => "Permanent Redirect",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        409 => "Conflict",
        413 => "Content Too Large",
        415 => "Unsupported Media Type",
        422 => "Unprocessable Content",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        _ => "",
    }
}

fn validate_http_start(block: &[u8], header_end: usize, expected: Direction) -> Result<()> {
    let first_end = find_bytes(&block[..header_end], CRLF).unwrap_or(header_end);
    let start = std::str::from_utf8(&block[..first_end])
        .map_err(|_| Error::Invalid("invalid HTTP start line"))?;
    let mut parts = start.split_ascii_whitespace();
    let valid = match expected {
        Direction::Request => {
            parts.next().is_some()
                && parts.next().is_some()
                && parts.next().is_some_and(|version| {
                    version
                        .strip_prefix("HTTP/")
                        .is_some_and(valid_http_version)
                })
        }
        Direction::Response => {
            parts.next().is_some_and(|version| {
                version
                    .strip_prefix("HTTP/")
                    .is_some_and(valid_http_version)
            }) && parts.next().is_some_and(|status| {
                status.len() == 3 && status.bytes().all(|byte| byte.is_ascii_digit())
            })
        }
    };
    if valid {
        Ok(())
    } else {
        Err(Error::Invalid("invalid HTTP start line"))
    }
}

fn valid_http_version(value: &str) -> bool {
    !value.is_empty()
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || byte == b'.')
}

fn warc_header(out: &mut Vec<u8>, name: &str, value: &str) -> Result<()> {
    if name.is_empty()
        || !name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
        || value.bytes().any(|byte| matches!(byte, b'\r' | b'\n'))
    {
        return Err(Error::Invalid("invalid WARC header"));
    }
    out.extend_from_slice(name.as_bytes());
    out.extend_from_slice(b": ");
    out.extend_from_slice(value.as_bytes());
    out.extend_from_slice(CRLF);
    Ok(())
}

fn append_projected_header(
    out: &mut Vec<u8>,
    header: &[u8],
    request_id: &str,
    attempt: Option<u32>,
    model: Option<&str>,
) -> Result<()> {
    let mut start = 0;
    while start < header.len() {
        let end = find_bytes(&header[start..], CRLF).map_or(header.len(), |offset| start + offset);
        let line = &header[start..end];
        let name = line
            .iter()
            .position(|&byte| byte == b':')
            .map_or(line, |colon| &line[..colon]);
        let is_mpx = name.len() >= 4 && name[..3].eq_ignore_ascii_case(b"MPX") && name[3] == b'-';
        let is_http_version = name.eq_ignore_ascii_case(b"MPX-HTTP-Version");
        if !is_mpx || is_http_version {
            out.extend_from_slice(line);
            out.extend_from_slice(CRLF);
        }
        start = end.saturating_add(CRLF.len());
        if end == header.len() {
            break;
        }
    }
    warc_header(out, "MPX-Request-ID", &metadata_value(request_id))?;
    warc_header(
        out,
        "MPX-Exchange",
        if attempt.is_some() {
            "upstream"
        } else {
            "gateway"
        },
    )?;
    if let Some(model) = model.filter(|model| !model.is_empty()) {
        warc_header(out, "MPX-Model", &metadata_value(model))?;
    }
    if let Some(attempt) = attempt {
        warc_header(out, "MPX-Attempt", &attempt.to_string())?;
    }
    out.extend_from_slice(CRLF);
    Ok(())
}

fn metadata_value(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || b"-._~:/@+".contains(&byte) {
            out.push(char::from(byte));
        } else {
            push_percent(&mut out, byte);
        }
    }
    out
}

fn record_id(owner: &str, request_id: &str, attempt: Option<u32>, direction: Direction) -> String {
    let attempt = attempt.map(u32::to_le_bytes);
    let (kind, ordinal): (&[u8], &[u8]) = attempt
        .as_ref()
        .map_or((b"gateway", &[]), |attempt| (b"attempt", attempt));
    derived_record_id(&[
        b"record",
        owner.as_bytes(),
        request_id.as_bytes(),
        kind,
        ordinal,
        direction.as_str().as_bytes(),
    ])
}

fn warcinfo_id(owner: &str, session_id: &str, date_ns: u64) -> String {
    derived_record_id(&[
        b"warcinfo",
        owner.as_bytes(),
        session_id.as_bytes(),
        &date_ns.to_le_bytes(),
    ])
}

fn derived_record_id(parts: &[&[u8]]) -> String {
    let mut hash = Sha256::new();
    for part in parts {
        hash.update((part.len() as u64).to_be_bytes());
        hash.update(part);
    }
    let digest = hash.finalize();
    let mut uuid = [0_u8; 16];
    uuid.copy_from_slice(&digest[..16]);
    uuid[6] = (uuid[6] & 0x0f) | 0x50;
    uuid[8] = (uuid[8] & 0x3f) | 0x80;
    let mut out = String::with_capacity(47);
    out.push_str("<urn:uuid:");
    for (index, byte) in uuid.iter().enumerate() {
        use std::fmt::Write as _;

        if matches!(index, 4 | 6 | 8 | 10) {
            out.push('-');
        }
        let _ = write!(&mut out, "{byte:02x}");
    }
    out.push('>');
    out
}

fn sha256_label(bytes: &[u8]) -> String {
    format!("sha256:{}", base32_encode(&Sha256::digest(bytes)))
}

fn base32_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(5) * 8);
    let mut buffer = 0_u32;
    let mut bits = 0_u32;
    for &byte in bytes {
        buffer = (buffer << 8) | u32::from(byte);
        bits += 8;
        while bits >= 5 {
            bits -= 5;
            out.push(char::from(BASE32[((buffer >> bits) & 31) as usize]));
        }
    }
    if bits > 0 {
        out.push(char::from(BASE32[((buffer << (5 - bits)) & 31) as usize]));
    }
    while out.len() % 8 != 0 {
        out.push('=');
    }
    out
}

fn verify_digest(label: &str, bytes: &[u8]) -> Result<()> {
    let (algorithm, digest) = label
        .split_once(':')
        .ok_or(Error::Invalid("malformed WARC digest"))?;
    if !algorithm.eq_ignore_ascii_case("sha256")
        || !digest.eq_ignore_ascii_case(&base32_encode(&Sha256::digest(bytes)))
    {
        return Err(Error::Invalid("WARC digest mismatch"));
    }
    Ok(())
}

fn format_warc_date(unix_ns: u64) -> String {
    let seconds = unix_ns / 1_000_000_000;
    let nanos = unix_ns % 1_000_000_000;
    let days = (seconds / 86_400).cast_signed();
    let day_seconds = seconds % 86_400;
    let (year, month, day) = civil_from_days(days);
    let hour = day_seconds / 3_600;
    let minute = (day_seconds % 3_600) / 60;
    let second = day_seconds % 60;
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{nanos:09}Z")
}

fn civil_from_days(days_since_epoch: i64) -> (i64, i64, i64) {
    let z = days_since_epoch + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let day_of_era = z - era * 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_prime = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_prime + 2) / 5 + 1;
    let month = month_prime + if month_prime < 10 { 3 } else { -9 };
    (year + i64::from(month <= 2), month, day)
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn chunks_end_with(chunks: &[&[u8]], suffix: &[u8]) -> bool {
    let mut remaining = suffix.len();
    for chunk in chunks.iter().rev() {
        let take = remaining.min(chunk.len());
        let start = remaining - take;
        if chunk[chunk.len() - take..] != suffix[start..remaining] {
            return false;
        }
        remaining = start;
        if remaining == 0 {
            return true;
        }
    }
    remaining == 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{HttpHeader, Outcome};

    fn event() -> RequestCompletion {
        let mut event = RequestCompletion::new(
            1_700_000_000_123_456_789,
            1_700_000_001_987_654_321,
            Outcome::Complete,
        );
        event.http = HttpMetadata {
            method: Some("POST".into()),
            url: Some("https://api.example/v1/responses".into()),
            version: Some("1.1".into()),
            status: Some(200),
            request_content_types: vec!["application/json".into()],
            response_content_types: vec!["text/event-stream".into()],
            user_agent: Some("test-agent".into()),
            request_headers: Some(vec![
                HttpHeader {
                    name: "host".into(),
                    value: "api.example".into(),
                },
                HttpHeader {
                    name: "authorization".into(),
                    value: "[redacted]".into(),
                },
            ]),
            response_headers: Some(vec![HttpHeader {
                name: "content-type".into(),
                value: "text/event-stream".into(),
            }]),
            ..HttpMetadata::default()
        };
        event
    }

    #[test]
    fn archived_requests_supply_host_only_when_missing() {
        let mut http = event().http;
        http.url = Some("https://[::1]:8443/v1/responses".into());
        let explicit = HttpHeader {
            name: "Host".into(),
            value: "custom.example".into(),
        };
        for (headers, expected) in [
            (Some(vec![explicit]), "host: custom.example"),
            (Some(vec![]), "host: [::1]:8443"),
            (None, "host: [::1]:8443"),
        ] {
            http.request_headers = headers;
            let block = http_block(Direction::Request, &http, &RawBody::default());
            let text = String::from_utf8(block).unwrap().to_ascii_lowercase();
            let hosts: Vec<_> = text
                .lines()
                .filter(|line| line.starts_with("host:"))
                .collect();
            assert_eq!(hosts, [expected]);
        }
    }

    #[test]
    fn warc_records_round_trip_bodies_headers_and_truncation() {
        let event = event();
        let request_body = RawBody {
            bytes: b"{\"input\":\"hello\"}".to_vec(),
            complete: true,
        };
        let request = encode_record(
            "owner",
            "request-1",
            Some(0),
            Direction::Request,
            &event,
            &request_body,
            false,
        )
        .unwrap();
        assert!(request.starts_with(b"WARC/1.1\r\n"));
        assert!(contains(
            &request,
            b"Content-Type: application/http;msgtype=request\r\n"
        ));
        assert!(contains(&request, b"HTTP/1.1"));
        assert!(contains(&request, b"POST /v1/responses HTTP"));
        assert!(contains(&request, b"authorization: [redacted]"));
        assert_eq!(
            decode_record(&request, Direction::Request).unwrap(),
            request_body
        );

        let response_body = RawBody {
            bytes: b"partial-event".to_vec(),
            complete: false,
        };
        let response = encode_record(
            "owner",
            "request-1",
            Some(0),
            Direction::Response,
            &event,
            &response_body,
            true,
        )
        .unwrap();
        assert!(contains(&response, b"WARC-Concurrent-To: <"));
        assert!(contains(&response, b"WARC-Truncated: unspecified"));
        assert!(contains(&response, b"200 OK\r\n"));
        assert_eq!(
            parse_record(&request).unwrap().header("warc-date"),
            parse_record(&response).unwrap().header("warc-date")
        );
        assert_eq!(
            decode_record(&response, Direction::Response).unwrap(),
            response_body
        );
        assert!(matches!(
            decode_record(&response, Direction::Request),
            Err(Error::Invalid("WARC record type mismatch"))
        ));
    }

    #[test]
    fn chunked_captures_use_the_captured_body_length() {
        let mut event = event();
        event.http.response_headers = Some(vec![
            HttpHeader {
                name: "Transfer-Encoding".into(),
                value: "chunked".into(),
            },
            HttpHeader {
                name: "Content-Length".into(),
                value: "999".into(),
            },
            HttpHeader {
                name: "Trailer".into(),
                value: "example".into(),
            },
        ]);
        let body = RawBody {
            bytes: b"decoded body".to_vec(),
            complete: false,
        };
        let stored = encode_record(
            "owner",
            "request-1",
            None,
            Direction::Response,
            &event,
            &body,
            false,
        )
        .unwrap();

        let (block, payload, truncated) = verify_record(&stored, Direction::Response).unwrap();
        assert_eq!(
            block,
            b"HTTP/1.1 200 OK\r\ncontent-length: 12\r\n\r\ndecoded body"
        );
        assert_eq!(payload, body.bytes);
        assert!(truncated);
    }

    #[test]
    fn http2_captures_preserve_the_original_version_on_export() {
        let mut event = event();
        event.http.version = Some("2".into());
        let body = RawBody {
            bytes: b"hello".to_vec(),
            complete: true,
        };
        for (direction, start_line) in [
            (
                Direction::Request,
                b"POST /v1/responses HTTP/1.1\r\n".as_slice(),
            ),
            (Direction::Response, b"HTTP/1.1 200 OK\r\n".as_slice()),
        ] {
            let stored =
                encode_record("owner", "request-1", None, direction, &event, &body, false).unwrap();
            let mut exported = Vec::new();
            assemble_export_record(
                &[&stored],
                direction,
                true,
                "request-1",
                None,
                None,
                &mut exported,
            )
            .unwrap();
            let record = parse_record(&exported).unwrap();
            assert_eq!(record.header("mpx-http-version"), Some("2"));
            assert!(record.block.starts_with(start_line));
            assert_eq!(decode_record(&exported, direction).unwrap(), body);
        }
    }

    #[test]
    fn bodyless_responses_omit_content_length() {
        let mut event = event();
        event.http.version = Some("1.0".into());
        event.http.response_headers = Some(vec![HttpHeader {
            name: "Content-Length".into(),
            value: "999".into(),
        }]);
        let body = RawBody {
            bytes: Vec::new(),
            complete: true,
        };
        for (method, status) in [
            ("HEAD", 200),
            ("GET", 103),
            ("GET", 204),
            ("GET", 304),
            ("CONNECT", 200),
        ] {
            event.http.method = Some(method.into());
            event.http.status = Some(status);
            let block = http_block(Direction::Response, &event.http, &body);
            assert_eq!(
                block,
                format!("HTTP/1.0 {status} {}\r\n\r\n", reason_phrase(status)).as_bytes()
            );
        }
    }

    #[test]
    fn warc_records_are_deterministic_and_verify_digests() {
        let event = event();
        let body = RawBody {
            bytes: b"body".to_vec(),
            complete: true,
        };
        let first = encode_record(
            "owner",
            "request-1",
            None,
            Direction::Request,
            &event,
            &body,
            false,
        )
        .unwrap();
        let second = encode_record(
            "owner",
            "request-1",
            None,
            Direction::Request,
            &event,
            &body,
            false,
        )
        .unwrap();
        assert_eq!(first, second);

        let spaced = replace_once(
            &first,
            b"Content-Type: application/http;msgtype=request\r\n",
            b"Content-Type: application/http; MSGTYPE=request\r\n",
        );
        assert_eq!(decode_record(&spaced, Direction::Request).unwrap(), body);
        assert_ne!(
            record_id("owner", "request-1", None, Direction::Request),
            record_id("owner", "request-1", Some(u32::MAX), Direction::Request)
        );
        assert_ne!(
            record_id("owner", "request-1", None, Direction::Request),
            record_id("owner", "request-1", None, Direction::Response)
        );

        let mut tampered = first;
        let position = tampered
            .windows(4)
            .position(|window| window == b"body")
            .unwrap();
        tampered[position] = b'B';
        assert!(decode_record(&tampered, Direction::Request).is_err());
    }

    #[test]
    fn warcinfo_is_a_valid_standalone_record() {
        let bytes = encode_warcinfo("owner", "session", 0).unwrap();
        let record = parse_record(&bytes).unwrap();
        assert_eq!(record.consumed, bytes.len());
        assert_eq!(record.header("warc-type"), Some("warcinfo"));
        assert_eq!(
            record.header("content-type"),
            Some("application/warc-fields")
        );
        assert_eq!(
            record.header("warc-date"),
            Some("1970-01-01T00:00:00.000000000Z")
        );
        verify_digest(record.header("warc-block-digest").unwrap(), record.block).unwrap();
    }

    #[test]
    fn base32_matches_rfc4648_vectors() {
        for (input, expected) in [
            (b"".as_slice(), ""),
            (b"f".as_slice(), "MY======"),
            (b"fo".as_slice(), "MZXQ===="),
            (b"foo".as_slice(), "MZXW6==="),
            (b"foob".as_slice(), "MZXW6YQ="),
            (b"fooba".as_slice(), "MZXW6YTB"),
            (b"foobar".as_slice(), "MZXW6YTBOI======"),
        ] {
            assert_eq!(base32_encode(input), expected);
        }
    }

    #[test]
    fn timestamps_cover_epoch_and_later_dates() {
        assert_eq!(format_warc_date(0), "1970-01-01T00:00:00.000000000Z");
        assert_eq!(
            format_warc_date(1_700_000_000_123_456_789),
            "2023-11-14T22:13:20.123456789Z"
        );
        assert_eq!(
            format_warc_date(1_709_251_199_000_000_000),
            "2024-02-29T23:59:59.000000000Z"
        );
    }

    #[test]
    fn missing_host_uses_a_valid_mpx_target_uri() {
        let mut event = event();
        event.http.url = Some("/v1/responses".into());
        event.http.host = None;
        event.http.scheme = None;
        let body = RawBody {
            bytes: Vec::new(),
            complete: true,
        };
        let bytes = encode_record(
            "owner name",
            "request/1",
            None,
            Direction::Request,
            &event,
            &body,
            false,
        )
        .unwrap();
        let record = parse_record(&bytes).unwrap();
        assert_eq!(
            record.header("warc-target-uri"),
            Some("mpx://owner%20name/v1/responses")
        );
    }

    fn contains(bytes: &[u8], needle: &[u8]) -> bool {
        bytes.windows(needle.len()).any(|window| window == needle)
    }

    fn replace_once(bytes: &[u8], needle: &[u8], replacement: &[u8]) -> Vec<u8> {
        let position = bytes
            .windows(needle.len())
            .position(|window| window == needle)
            .expect("needle present");
        let mut out = Vec::with_capacity(bytes.len() - needle.len() + replacement.len());
        out.extend_from_slice(&bytes[..position]);
        out.extend_from_slice(replacement);
        out.extend_from_slice(&bytes[position + needle.len()..]);
        out
    }
}
