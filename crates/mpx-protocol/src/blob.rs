//! Content-addressed blob references and UTF-8-safe inline preview truncation.

use std::collections::BTreeMap;

use bon::Builder;
use serde::{Deserialize, Serialize};
use serde_with::{As, DisplayFromStr, PickFirst, Same};

type OptionalInteger = As<Option<PickFirst<(Same, DisplayFromStr)>>>;

/// Content-addressed or URI-addressed reference to an offloaded payload.
///
/// At least one of [`Self::digest`] or [`Self::uri`] should be populated.
/// When present, `digest` and `size_bytes` are computed over the exact
/// unencoded, uncompressed logical bytes matching `media_type`.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct BlobReference {
    /// Content digest URN, typically `"urn:sha256:<64-lowercase-hex>"`.
    #[builder(into)]
    pub digest: Option<String>,
    /// Relative archive/store URI or external URL.
    #[builder(into)]
    pub uri: Option<String>,
    /// IANA MIME type of the logical payload (for example `"text/plain"` or `"image/png"`).
    #[builder(into)]
    pub media_type: String,
    /// Exact unencoded, uncompressed logical byte length matching `media_type`.
    #[serde(default, with = "OptionalInteger")]
    pub size_bytes: Option<u64>,
    /// Optional original filename.
    #[builder(into)]
    pub filename: Option<String>,
}

impl BlobReference {
    /// Formats a 32-byte SHA-256 digest as a canonical `"urn:sha256:<hex>"` URN.
    #[must_use]
    pub fn sha256_urn(digest: &[u8; 32]) -> String {
        use std::fmt::Write as _;

        let mut out = String::with_capacity("urn:sha256:".len() + 64);
        out.push_str("urn:sha256:");
        for byte in digest {
            let _ = write!(&mut out, "{byte:02x}");
        }
        out
    }

    /// Returns whether this reference has a non-empty `media_type` and at least
    /// one of `digest` or `uri`.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        !self.media_type.trim().is_empty()
            && (self
                .digest
                .as_deref()
                .is_some_and(|d| !d.trim().is_empty())
                || self.uri.as_deref().is_some_and(|u| !u.trim().is_empty()))
    }
}

/// Strategy used when producing an inline preview of a truncated field.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TruncationStrategy {
    /// Preserved the leading bytes/characters.
    Head,
    /// Preserved the trailing bytes/characters.
    Tail,
    /// Preserved both leading and trailing excerpts.
    HeadTail,
}

/// Metadata describing an inline-truncated field and its optional full blob.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct TruncationInfo {
    /// Original un-truncated UTF-8 or serialized JSON byte length.
    #[serde(default, with = "OptionalInteger")]
    pub original_bytes: Option<u64>,
    /// Preview extraction strategy.
    pub strategy: Option<TruncationStrategy>,
    /// Optional content-addressed or external blob containing the full payload.
    pub blob: Option<BlobReference>,
}

/// Local field-path truncation map attached directly to an owning object.
///
/// Keys are local paths such as `"text"`, `"reasoning.text"`, or
/// `"arguments.content"` so consolidation never needs to rewrite array indices.
pub type TruncatedFields = BTreeMap<String, TruncationInfo>;

/// Produces a UTF-8-safe inline preview and [`TruncationInfo`] when `text`
/// exceeds `max_bytes`. Returns `None` if `text` already fits within `max_bytes`.
#[must_use]
pub fn truncate_utf8_preview(
    text: &str,
    max_bytes: usize,
    strategy: TruncationStrategy,
) -> Option<(String, TruncationInfo)> {
    if text.len() <= max_bytes {
        return None;
    }
    let preview = match strategy {
        TruncationStrategy::Head => text[..floor_char_boundary(text, max_bytes)].to_owned(),
        TruncationStrategy::Tail => {
            let start = ceil_char_boundary(text, text.len().saturating_sub(max_bytes));
            text[start..].to_owned()
        }
        TruncationStrategy::HeadTail => {
            let half = max_bytes / 2;
            let head_end = floor_char_boundary(text, half);
            let tail_start = ceil_char_boundary(
                text,
                text.len().saturating_sub(max_bytes.saturating_sub(half)),
            );
            if head_end >= tail_start {
                text[..floor_char_boundary(text, max_bytes)].to_owned()
            } else {
                let mut out = String::with_capacity(head_end + (text.len() - tail_start));
                out.push_str(&text[..head_end]);
                out.push_str(&text[tail_start..]);
                out
            }
        }
    };
    let info = TruncationInfo::builder()
        .original_bytes(u64::try_from(text.len()).unwrap_or(u64::MAX))
        .strategy(strategy)
        .build();
    Some((preview, info))
}

fn floor_char_boundary(text: &str, mut index: usize) -> usize {
    index = index.min(text.len());
    while index > 0 && !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

fn ceil_char_boundary(text: &str, mut index: usize) -> usize {
    index = index.min(text.len());
    while index < text.len() && !text.is_char_boundary(index) {
        index += 1;
    }
    index
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blob_reference_sha256_urn_and_validation() {
        let urn = BlobReference::sha256_urn(&[0xab; 32]);
        assert_eq!(urn.len(), "urn:sha256:".len() + 64);
        assert!(urn.starts_with("urn:sha256:abab"));
        let blob = BlobReference::builder()
            .digest(urn)
            .media_type("image/png")
            .size_bytes(42)
            .build();
        assert!(blob.is_valid());
        let invalid = BlobReference::builder().media_type("text/plain").build();
        assert!(!invalid.is_valid());
    }

    #[test]
    fn truncate_utf8_preview_respects_char_boundaries() {
        let text = "hello 🌍 world!";
        assert!(truncate_utf8_preview(text, text.len(), TruncationStrategy::Head).is_none());
        let (head, info) =
            truncate_utf8_preview(text, 8, TruncationStrategy::Head).expect("truncated");
        assert_eq!(head, "hello ");
        assert_eq!(info.original_bytes, Some(text.len() as u64));
        assert_eq!(info.strategy, Some(TruncationStrategy::Head));

        let (tail, _) =
            truncate_utf8_preview(text, 7, TruncationStrategy::Tail).expect("truncated");
        assert_eq!(tail, " world!");

        let (both, _) =
            truncate_utf8_preview(text, 8, TruncationStrategy::HeadTail).expect("truncated");
        assert_eq!(both, "hellrld!");
    }
}
