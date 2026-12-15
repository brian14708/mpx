use std::borrow::Cow;

use crate::{CodecContext, Error, Result};
use base64::Engine as _;
pub(crate) use mpx_model::media::{
    decode_data_url, effective_media_type, is_video, media_type_of_filename, media_type_of_url,
    sniff_base64,
};
use mpx_model::{Block, DiagnosticKind, MediaSource, ModelRequest, Protocol, Role};

/// Wraps bare base64 in a data URL, leaving an existing data URL unchanged.
pub(crate) fn ensure_base64_data_url(media_type: &str, data: &str) -> String {
    if data.starts_with("data:") {
        data.to_owned()
    } else {
        format!("data:{media_type};base64,{data}")
    }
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
            owner: Some(Protocol::GenerateContent.file_store()),
        };
    }
    MediaSource::Url { url, media_type }
}

/// The owner of a block's provider file when `target` cannot open it.
fn foreign_owner(block: &Block, target: Protocol) -> Option<mpx_model::FileStore> {
    let MediaSource::File {
        owner: Some(owner), ..
    } = block.media_source()?
    else {
        return None;
    };
    // Chat Completions reads images by URL only, never by file identifier.
    let chat_image = target == Protocol::ChatCompletions && matches!(block, Block::Image(_));
    (*owner != target.file_store() || chat_image).then_some(*owner)
}

/// The active request includes tool results. Native blocks that survived
/// projection keep their fallback content dormant.
pub(crate) fn active_blocks(request: &ModelRequest) -> impl Iterator<Item = &Block> {
    request
        .messages
        .iter()
        .flat_map(|message| &message.content)
        .flat_map(|block| {
            let nested = block
                .as_tool_result()
                .map_or(&[][..], |result| result.output.blocks());
            std::iter::once(block).chain(nested)
        })
}

/// Fail for inaccessible files in the latest user message. Older files and
/// tool outputs become text notes, leaving the caller's request unchanged.
pub(crate) fn project_files(
    req: &mut Cow<'_, ModelRequest>,
    target: Protocol,
    cx: &CodecContext,
) -> Result<()> {
    if !active_blocks(req).any(|block| foreign_owner(block, target).is_some()) {
        return Ok(());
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

    let replace = |block: &Block| -> Result<Option<Block>> {
        let Some(owner) = foreign_owner(block, target) else {
            return Ok(None);
        };
        let kind = block.kind();
        cx.diagnose(
            DiagnosticKind::Fallback,
            target,
            format!("content.{kind}"),
            format!("a {kind} file stored by {owner} became a text note"),
        )?;
        let noun = if kind == mpx_model::BlockKind::Image {
            "Image"
        } else {
            "File"
        };
        Ok(Some(Block::text(format!(
            "[{noun} omitted: it is stored by another provider and cannot be read here.]"
        ))))
    };
    for block in req
        .to_mut()
        .messages
        .iter_mut()
        .flat_map(|m| &mut m.content)
    {
        if let Some(note) = replace(block)? {
            *block = note;
        } else if let Block::ToolResult(result) = block
            && let mpx_model::ToolOutput::Content(parts) = &mut result.output
        {
            // Checked tool output cannot contain another tool exchange.
            for index in 0..parts.len() {
                if let Some(note) = replace(&parts[index])? {
                    parts
                        .replace(index, note)
                        .expect("in-bounds text replacement");
                }
            }
        }
    }
    Ok(())
}

/// Google's SDKs can send URL-safe or unpadded data. Normalize it only
/// when the active request contains an affected media source.
pub(crate) fn normalize_inline_media(
    request: &mut Cow<'_, ModelRequest>,
    target: Protocol,
    cx: &CodecContext,
) {
    if !active_blocks(request)
        .filter_map(Block::media_source)
        .any(needs_base64_normalization)
    {
        return;
    }
    let mut changed = false;
    for block in request
        .to_mut()
        .messages
        .iter_mut()
        .flat_map(|message| &mut message.content)
    {
        block.visit_mut(mpx_model::Traversal::Active, &mut |mut block| {
            if let Some(source) = block.media_source_mut() {
                changed |= normalize_base64(source);
            }
        });
    }
    if changed {
        cx.report_lossless(
            DiagnosticKind::Approximated,
            target,
            "messages.content.source",
            "URL-safe or unpadded inline base64 was rewritten as standard base64",
        );
    }
}

fn needs_base64_normalization(source: &MediaSource) -> bool {
    match source {
        MediaSource::Base64 { data, .. } => base64_needs_fix(data),
        MediaSource::Url { url, .. } => {
            split_base64_data_url(url).is_some_and(|(_, payload)| base64_needs_fix(payload))
        }
        MediaSource::File { .. } | MediaSource::Blob(_) => false,
    }
}

fn normalize_base64(source: &mut MediaSource) -> bool {
    match source {
        MediaSource::Base64 { data, .. } => standard_base64(data)
            .map(|fixed| *data = fixed.into())
            .is_some(),
        MediaSource::Url { url, .. } => {
            let Some((head, payload)) = split_base64_data_url(url) else {
                return false;
            };
            let Some(fixed) = standard_base64(payload) else {
                return false;
            };
            *url = format!("data:{head},{fixed}");
            true
        }
        MediaSource::File { .. } | MediaSource::Blob(_) => false,
    }
}

/// Whether `data` uses the URL-safe alphabet or omits padding and can be
/// rewritten as standard base64.
fn base64_needs_fix(data: &str) -> bool {
    // Inline media runs to megabytes: scan bytes with memchr, not chars.
    let bytes = data.as_bytes();
    let url_safe = memchr::memchr2(b'-', b'_', bytes).is_some();
    if !url_safe && data.len() % 4 == 0 {
        return false;
    }
    if url_safe && memchr::memchr2(b'+', b'/', bytes).is_some() {
        return false;
    }
    let trimmed = data.trim_end_matches('=');
    trimmed.len() % 4 != 1
        && trimmed
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'+' | b'/'))
}

/// Returns `data` as standard, padded base64 when it uses the URL-safe
/// alphabet or omits padding; `None` when it is already standard or is
/// neither alphabet.
fn standard_base64(data: &str) -> Option<String> {
    if !base64_needs_fix(data) {
        return None;
    }
    let trimmed = data.trim_end_matches('=');
    let mut fixed = String::with_capacity(trimmed.len() + 3);
    fixed.extend(trimmed.chars().map(|character| match character {
        '-' => '+',
        '_' => '/',
        other => other,
    }));
    while fixed.len() % 4 != 0 {
        fixed.push('=');
    }
    Some(fixed)
}

#[cfg(test)]
mod base64_tests {
    use super::{MediaSource, standard_base64};

    #[test]
    fn url_safe_and_unpadded_base64_become_standard() {
        assert_eq!(standard_base64("ab-_cd").as_deref(), Some("ab+/cd=="));
        assert_eq!(standard_base64("abc").as_deref(), Some("abc="));
        assert_eq!(standard_base64("ab+/"), None);
        assert_eq!(standard_base64("ab-/"), None);
        assert_eq!(standard_base64("a"), None);
        let mut source = MediaSource::Url {
            url: "data:image/png;base64,_-8".to_owned(),
            media_type: None,
        };
        assert!(super::normalize_base64(&mut source));
        assert_eq!(
            source,
            MediaSource::Url {
                url: "data:image/png;base64,/+8=".to_owned(),
                media_type: None,
            }
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_active_files_in_tool_output_are_replaced() {
        use mpx_model::{FileBlock, FileStore, Message, ToolOutput};
        let file = Block::File(FileBlock::new(MediaSource::file(
            FileStore::OpenAi,
            "file1",
        )));
        let native = Block::native(
            Protocol::Messages,
            serde_json::json!({}),
            vec![file.clone()],
        );
        let output = ToolOutput::content(vec![file.clone(), native.clone()]).unwrap();
        let request = ModelRequest::new(
            "m",
            [
                Message::new(Role::Tool, [Block::tool_result("c", output)]),
                Message::user("next"),
            ],
        );
        let cx = CodecContext::default();
        let mut projected = Cow::Borrowed(&request);
        project_files(&mut projected, Protocol::Messages, &cx).unwrap();
        let parts = projected.messages[0].content[0]
            .as_tool_result()
            .unwrap()
            .output
            .blocks();
        assert!(parts[0].as_text().unwrap().text().contains("File omitted"));
        assert_eq!(parts[1], native);
        assert_eq!(cx.diagnostics.emissions(), 1);
        let mut replay = Cow::Borrowed(projected.as_ref());
        project_files(&mut replay, Protocol::Messages, &cx).unwrap();
        assert!(matches!(replay, Cow::Borrowed(_)));
        assert_eq!(
            request.messages[0].content[0]
                .as_tool_result()
                .unwrap()
                .output
                .blocks()[0],
            file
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
                owner: Some(mpx_model::FileStore::Gemini),
                ..
            }
        ));
    }
}
