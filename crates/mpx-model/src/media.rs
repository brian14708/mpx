//! Media type detection for file names, URLs and inline content.

use base64::Engine as _;

use crate::MediaSource;

/// Splits a `data:<mime>[;params],<data>` URL into its media type and data.
#[must_use]
pub fn decode_data_url(url: &str) -> Option<(Option<&str>, &str)> {
    let (metadata, data) = url.strip_prefix("data:")?.split_once(',')?;
    let media_type = metadata
        .split(';')
        .next()
        .map(str::trim)
        .filter(|media_type| !media_type.is_empty());
    Some((media_type, data))
}

/// Infers a media type from a file name's extension.
#[must_use]
pub fn media_type_of_filename(filename: &str) -> Option<&'static str> {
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
#[must_use]
pub fn media_type_of_url(url: &str) -> Option<&'static str> {
    if url.starts_with("data:") {
        return None;
    }
    let path = url.split(['?', '#']).next().unwrap_or_default();
    let name = path.rsplit('/').next().unwrap_or_default();
    media_type_of_filename(name)
}

/// Detects PNG, JPEG, GIF, WebP, and PDF from the leading bytes of base64 data.
#[must_use]
pub fn sniff_base64(data: &str) -> Option<&'static str> {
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
fn is_unspecific(media_type: &str) -> bool {
    let media_type = media_type.split(';').next().unwrap_or_default().trim();
    media_type.is_empty()
        || media_type.ends_with("/*")
        || [
            "application/octet-stream",
            "binary/octet-stream",
            "image",
            "file",
        ]
        .into_iter()
        .any(|generic| media_type.eq_ignore_ascii_case(generic))
}

/// Returns a source's media type, detected from its bytes or its URL when the
/// source names none or only a generic one.
#[must_use]
pub fn effective_media_type(source: &MediaSource) -> Option<String> {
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
#[must_use]
pub fn is_video(media_type: Option<&str>) -> bool {
    media_type.is_some_and(|media_type| {
        media_type
            .as_bytes()
            .get(..b"video/".len())
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case(b"video/"))
    })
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
        assert!(is_video(Some("VIDEO/mp4")));
        assert!(!is_video(Some("image/png")));
    }
}
