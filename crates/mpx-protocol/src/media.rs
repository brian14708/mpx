//! Media helpers shared by the protocol adapters: data URLs, media-type
//! detection, and provider file ownership.

use base64::Engine as _;

use crate::{
    AdapterContext, ContentBlock, DiagnosticKind, Error, MediaSource, ModelRequest, Protocol,
    Result, Role,
};

/// Wraps bare base64 in a data URL, leaving an existing data URL unchanged.
pub(crate) fn ensure_base64_data_url(media_type: &str, data: &str) -> String {
    if data.starts_with("data:") {
        data.to_owned()
    } else {
        format!("data:{media_type};base64,{data}")
    }
}

/// Splits a `data:<mime>[;params],<data>` URL into its media type and data.
pub(crate) fn decode_data_url(url: &str) -> Option<(Option<&str>, &str)> {
    let (metadata, data) = url.strip_prefix("data:")?.split_once(',')?;
    let media_type = metadata
        .split(';')
        .next()
        .map(str::trim)
        .filter(|media_type| !media_type.is_empty());
    Some((media_type, data))
}

/// Infers a media type from a file name's extension.
pub(crate) fn media_type_of_filename(filename: &str) -> Option<&'static str> {
    let (_, extension) = filename.rsplit_once('.')?;
    Some(match extension.to_ascii_lowercase().as_str() {
        "pdf" => "application/pdf",
        "txt" | "log" => "text/plain",
        "md" | "markdown" => "text/markdown",
        "csv" => "text/csv",
        "html" | "htm" => "text/html",
        "xml" => "application/xml",
        "json" => "application/json",
        "doc" => "application/msword",
        "docx" => "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "xlsx" => "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "pptx" => "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "heic" => "image/heic",
        "heif" => "image/heif",
        "mp3" => "audio/mpeg",
        "wav" => "audio/wav",
        "mp4" => "video/mp4",
        "mov" => "video/quicktime",
        "webm" => "video/webm",
        "mpeg" | "mpg" => "video/mpeg",
        _ => return None,
    })
}

/// Infers a media type from the extension of a URL's path.
pub(crate) fn media_type_of_url(url: &str) -> Option<&'static str> {
    if url.starts_with("data:") {
        return None;
    }
    let path = url.split(['?', '#']).next().unwrap_or_default();
    let name = path.rsplit('/').next().unwrap_or_default();
    media_type_of_filename(name)
}

/// Detects PNG, JPEG, GIF, WebP, and PDF from the leading bytes of base64 data.
pub(crate) fn sniff_base64(data: &str) -> Option<&'static str> {
    let head = data.trim_start().as_bytes();
    let head = &head[..head.len().min(64)];
    let head = &head[..head.len() / 4 * 4];
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(head)
        .or_else(|_| base64::engine::general_purpose::URL_SAFE.decode(head))
        .ok()?;
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("image/png")
    } else if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        Some("image/jpeg")
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        Some("image/gif")
    } else if bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WEBP" {
        Some("image/webp")
    } else if bytes.starts_with(b"%PDF-") {
        Some("application/pdf")
    } else {
        None
    }
}

/// Whether a media type names no concrete format.
pub(crate) fn is_unspecific(media_type: &str) -> bool {
    let media_type = media_type.split(';').next().unwrap_or_default().trim();
    media_type.is_empty()
        || media_type.ends_with("/*")
        || matches!(
            media_type.to_ascii_lowercase().as_str(),
            "application/octet-stream" | "binary/octet-stream" | "image" | "file"
        )
}

/// Returns a source's media type, detected from its bytes or its URL when the
/// source names none or only a generic one.
pub(crate) fn effective_media_type(source: &MediaSource) -> Option<String> {
    let (given, detected) = match source {
        MediaSource::Base64 { media_type, data } => (Some(media_type.as_str()), sniff_base64(data)),
        MediaSource::Url { url, media_type } => (
            media_type.as_deref(),
            decode_data_url(url)
                .and_then(|(_, data)| sniff_base64(data))
                .or_else(|| media_type_of_url(url)),
        ),
        MediaSource::File {
            file_id,
            media_type,
            ..
        } => (media_type.as_deref(), media_type_of_url(file_id)),
        MediaSource::Blob(blob) => (
            Some(blob.media_type.as_str()),
            blob.filename
                .as_deref()
                .and_then(media_type_of_filename)
                .or_else(|| blob.uri.as_deref().and_then(media_type_of_url)),
        ),
    };
    match given {
        Some(given) if !is_unspecific(given) => Some(given.to_owned()),
        given => detected
            .map(str::to_owned)
            .or_else(|| given.filter(|given| !given.is_empty()).map(str::to_owned)),
    }
}

/// Whether a media type names a video.
pub(crate) fn is_video(media_type: Option<&str>) -> bool {
    media_type.is_some_and(|media_type| media_type.to_ascii_lowercase().starts_with("video/"))
}

/// Whether a media type is readable text: `text/*`, JSON, or XML.
fn is_text(media_type: &str) -> bool {
    let media_type = media_type.split(';').next().unwrap_or_default().trim();
    media_type.starts_with("text/") || matches!(media_type, "application/json" | "application/xml")
}

/// Returns the words of an inline text file.
pub(crate) fn inline_text(source: &MediaSource, media_type: Option<&str>) -> Option<String> {
    let MediaSource::Base64 { data, .. } = source else {
        return None;
    };
    if !media_type.is_some_and(is_text) {
        return None;
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(data.trim())
        .ok()?;
    String::from_utf8(bytes).ok()
}

/// The text that stands in for a file a target cannot read.
pub(crate) fn omitted_file_note(
    filename: Option<&str>,
    media_type: Option<&str>,
    target: Protocol,
) -> String {
    let name = filename.map_or_else(String::new, |name| format!(" {name}"));
    let kind = media_type.map_or_else(String::new, |kind| format!(" ({kind})"));
    format!("[File{name}{kind} omitted: {target} cannot read this file type.]")
}

/// Whether a URI names a file stored by Google's Gemini Files API or Cloud
/// Storage, which only Gemini can open.
pub(crate) fn is_gemini_file_uri(uri: &str) -> bool {
    if uri.starts_with("gs://") {
        return true;
    }
    let Some(rest) = uri.strip_prefix("https://") else {
        return false;
    };
    let (host, path) = rest.split_once('/').unwrap_or((rest, ""));
    host.eq_ignore_ascii_case("generativelanguage.googleapis.com")
        && path.split('/').any(|segment| segment == "files")
}

/// Splits a base64 data URL into its header (including `;base64`) and payload.
pub(crate) fn split_base64_data_url(url: &str) -> Option<(&str, &str)> {
    url.strip_prefix("data:")?
        .split_once(',')
        .filter(|(head, _)| head.ends_with(";base64"))
}

/// Decodes a client-supplied URL: a base64 data URL becomes inline bytes, a
/// Gemini file URI a Gemini-owned file, and anything else a remote URL.
pub(crate) fn url_source(url: String, media_type: Option<String>) -> MediaSource {
    if let Some((head, data)) = split_base64_data_url(&url) {
        let named = head.trim_end_matches(";base64").split(';').next();
        return MediaSource::Base64 {
            media_type: named
                .filter(|named| !named.is_empty())
                .map(str::to_owned)
                .or(media_type)
                .unwrap_or_else(|| {
                    sniff_base64(data)
                        .unwrap_or("application/octet-stream")
                        .to_owned()
                }),
            data: data.into(),
        };
    }
    if is_gemini_file_uri(&url) {
        return MediaSource::File {
            file_id: url,
            media_type,
            owner: Some(Protocol::GenerateContent),
        };
    }
    MediaSource::Url { url, media_type }
}

/// Whether two protocols reach the same provider file store.
fn same_file_store(owner: Protocol, target: Protocol) -> bool {
    const fn store(protocol: Protocol) -> &'static str {
        match protocol {
            Protocol::ChatCompletions | Protocol::Responses => "openai",
            Protocol::GenerateContent | Protocol::Interactions => "gemini",
            other => other.as_str(),
        }
    }
    store(owner) == store(target)
}

/// The owner of a block's provider file when `target` cannot open it.
fn foreign_owner(block: &ContentBlock, target: Protocol) -> Option<Protocol> {
    let (ContentBlock::Image { source, .. }
    | ContentBlock::File { source, .. }
    | ContentBlock::Audio { source, .. }) = block
    else {
        return None;
    };
    let MediaSource::File {
        owner: Some(owner), ..
    } = source
    else {
        return None;
    };
    // Chat Completions reads images by URL only, never by file identifier.
    let chat_image =
        target == Protocol::ChatCompletions && matches!(block, ContentBlock::Image { .. });
    (!same_file_store(*owner, target) || chat_image).then_some(*owner)
}

/// Replaces provider files `target` cannot open.
///
/// A file in the latest user message is the one the model is asked about, so
/// it fails the request; one in earlier history becomes a text note. Returns
/// `None` when the request needs no change.
pub(crate) fn portable_files(
    req: &ModelRequest,
    target: Protocol,
    cx: &AdapterContext,
) -> Result<Option<ModelRequest>> {
    let mut found = false;
    let mut probe = |block: &ContentBlock| found |= foreign_owner(block, target).is_some();
    for message in &req.messages {
        for block in &message.content {
            probe(block);
            if let ContentBlock::ToolResult { content, .. } = block {
                content.iter().for_each(&mut probe);
            }
        }
    }
    if !found {
        return Ok(None);
    }
    let current = req
        .messages
        .iter()
        .rposition(|message| message.role.is(Role::User));
    if let Some(index) = current {
        for block in &req.messages[index].content {
            if let Some(owner) = foreign_owner(block, target) {
                return Err(Error::InvalidRequest {
                    protocol: Some(target),
                    message: format!(
                        "the latest message refers to a {} file stored by {owner}, which {target} cannot open; send its contents inline or by URL",
                        block.kind()
                    ),
                });
            }
        }
    }
    let mut req = req.clone();
    let mut result = Ok(());
    let mut replace = |block: &mut ContentBlock| {
        if result.is_err() {
            return;
        }
        let Some(owner) = foreign_owner(block, target) else {
            return;
        };
        let kind = block.kind();
        result = cx.diagnose(
            DiagnosticKind::Fallback,
            target,
            format!("content.{kind}"),
            format!("a {kind} file stored by {owner} became a text note"),
        );
        let noun = if kind == "image" { "Image" } else { "File" };
        *block = ContentBlock::text(format!(
            "[{noun} omitted: it is stored by another provider and cannot be read here.]"
        ));
    };
    req.visit_blocks_mut(&mut replace);
    result?;
    Ok(Some(req))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sniffs_common_formats_from_base64() {
        assert_eq!(sniff_base64("iVBORw0KGgoAAAANSUhEUg=="), Some("image/png"));
        assert_eq!(sniff_base64("/9j/4AAQSkZJRgABAQ=="), Some("image/jpeg"));
        assert_eq!(sniff_base64("R0lGODlhAQABAIAAAAAA"), Some("image/gif"));
        assert_eq!(sniff_base64("UklGRiQAAABXRUJQVlA4IA=="), Some("image/webp"));
        assert_eq!(sniff_base64("JVBERi0xLjQK"), Some("application/pdf"));
        assert_eq!(sniff_base64("aGVsbG8="), None);
    }

    #[test]
    fn detects_types_from_urls_and_generic_types() {
        assert_eq!(
            media_type_of_url("https://x.test/a/photo.JPG?size=2#top"),
            Some("image/jpeg")
        );
        assert_eq!(media_type_of_url("https://x.test/a/"), None);
        let source = MediaSource::Base64 {
            media_type: "application/octet-stream".to_owned(),
            data: "iVBORw0KGgoAAAANSUhEUg==".into(),
        };
        assert_eq!(effective_media_type(&source).as_deref(), Some("image/png"));
        let source = MediaSource::Url {
            url: "https://x.test/doc.pdf".to_owned(),
            media_type: None,
        };
        assert_eq!(
            effective_media_type(&source).as_deref(),
            Some("application/pdf")
        );
    }

    #[test]
    fn recognizes_gemini_file_uris() {
        assert!(is_gemini_file_uri(
            "https://generativelanguage.googleapis.com/v1beta/files/abc123"
        ));
        assert!(is_gemini_file_uri("gs://bucket/video.mp4"));
        assert!(!is_gemini_file_uri("https://example.com/files/abc"));
        assert!(matches!(
            url_source("gs://bucket/a.png".to_owned(), None),
            MediaSource::File {
                owner: Some(Protocol::GenerateContent),
                ..
            }
        ));
    }
}
