//! Content-addressed blob references.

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
            && (self.digest.as_deref().is_some_and(|d| !d.trim().is_empty())
                || self.uri.as_deref().is_some_and(|u| !u.trim().is_empty()))
    }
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
}
