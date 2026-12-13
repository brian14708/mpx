use std::collections::BTreeMap;

use bon::Builder;
use mpx_protocol::{BlobReference, Extensions};
use serde::{Deserialize, Serialize};
use serde_with::{As, DisplayFromStr, PickFirst, Same};

type OptionalInteger = As<Option<PickFirst<(Same, DisplayFromStr)>>>;

/// Structured error payload for steps, actions, or trajectories.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct ErrorInfo {
    /// Machine-readable error code.
    #[builder(into)]
    pub code: Option<String>,
    /// Human-readable error message.
    #[builder(into)]
    pub message: Option<String>,
    /// Namespaced provider or runtime error details.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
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

/// Produces a UTF-8-safe inline preview and its metadata when the text exceeds the byte limit.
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
        TruncationStrategy::Head => text[..text.floor_char_boundary(max_bytes)].to_owned(),
        TruncationStrategy::Tail => {
            let start = text.ceil_char_boundary(text.len() - max_bytes);
            text[start..].to_owned()
        }
        TruncationStrategy::HeadTail => {
            let half = max_bytes / 2;
            let head_end = text.floor_char_boundary(half);
            let tail_start = text.ceil_char_boundary(text.len() - (max_bytes - half));
            let mut out = String::with_capacity(head_end + (text.len() - tail_start));
            out.push_str(&text[..head_end]);
            out.push_str(&text[tail_start..]);
            out
        }
    };
    let info = TruncationInfo::builder()
        .original_bytes(u64::try_from(text.len()).unwrap_or(u64::MAX))
        .strategy(strategy)
        .build();
    Some((preview, info))
}

#[cfg(test)]
mod tests {
    use super::*;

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
