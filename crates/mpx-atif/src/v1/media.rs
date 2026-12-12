use std::borrow::Cow;

use base64::{Engine as _, engine::general_purpose};
use mpx_protocol::MediaSource;
use serde_json::{Value, json};

fn canonical_mime(kind: &str, mime: &str) -> Option<&'static str> {
    let mime = mime.split(';').next()?.trim().to_ascii_lowercase();
    Some(match (kind, mime.as_str()) {
        ("image", "image/jpeg") => "image/jpeg",
        ("image", "image/png") => "image/png",
        ("image", "image/gif") => "image/gif",
        ("image", "image/webp") => "image/webp",
        ("audio", "audio/wav" | "audio/x-wav" | "audio/wave" | "audio/vnd.wave") => "audio/wav",
        ("audio", "audio/mpeg" | "audio/mp3" | "audio/mpga" | "audio/x-mpeg") => "audio/mpeg",
        ("audio", "audio/mp4" | "audio/x-m4a" | "audio/m4a") => "audio/mp4",
        ("audio", "audio/aac" | "audio/x-aac") => "audio/aac",
        ("audio", "audio/ogg") => "audio/ogg",
        ("audio", "audio/flac" | "audio/x-flac") => "audio/flac",
        ("audio", "audio/webm") => "audio/webm",
        ("audio", "audio/aiff" | "audio/x-aiff") => "audio/aiff",
        _ => return None,
    })
}

enum Location<'a> {
    Inline(&'a str),
    Url(&'a str),
}

pub(super) fn part(kind: &str, source: &MediaSource) -> Option<Value> {
    let (location, named_type) = match source {
        MediaSource::Base64 { data, .. } => (Location::Inline(data), None),
        MediaSource::Url { url, .. } => {
            if let Some(data_url) = url.strip_prefix("data:") {
                let (header, data) = data_url.split_once(',')?;
                if !header.ends_with(";base64") {
                    return None;
                }
                let mime = header.split(';').next().filter(|mime| !mime.is_empty());
                (Location::Inline(data), mime)
            } else if url.contains("://") {
                (Location::Url(url), None)
            } else {
                return None;
            }
        }
        _ => return None,
    };
    let mime = named_type
        .map(Cow::Borrowed)
        .or_else(|| source.effective_media_type().map(Cow::Owned));
    let mime = canonical_mime(kind, &mime?)?;
    let path = match location {
        Location::Inline(data) => Cow::Owned(data_uri(mime, data)?),
        Location::Url(url) => Cow::Borrowed(url),
    };
    Some(json!({
        "type": kind, "source": {"path": path, "media_type": mime},
    }))
}

fn data_uri(mime: &str, data: &str) -> Option<String> {
    let data = data.trim();
    if data.is_empty() {
        return None;
    }
    let engine = match (
        data.bytes().any(|byte| matches!(byte, b'-' | b'_')),
        data.ends_with('='),
    ) {
        (false, true) => general_purpose::STANDARD,
        (false, false) => general_purpose::STANDARD_NO_PAD,
        (true, true) => general_purpose::URL_SAFE,
        (true, false) => general_purpose::URL_SAFE_NO_PAD,
    };
    let bytes = engine.decode(data).ok()?;
    let mut uri = format!("data:{mime};base64,");
    general_purpose::STANDARD.encode_string(bytes, &mut uri);
    Some(uri)
}
