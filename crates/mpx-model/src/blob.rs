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

/// A local blob reference cannot be resolved to a canonical archive path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum InvalidBlobReference {
    /// The reference has no usable digest.
    #[error("missing or invalid SHA-256 blob digest")]
    InvalidDigest,
    /// Its local path does not correspond to its digest.
    #[error("archive URI does not match blob digest")]
    PathMismatch,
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

    /// Parse a SHA-256 URN or bare 64-character hexadecimal digest.
    #[must_use]
    pub fn parse_sha256(digest: &str) -> Option<[u8; 32]> {
        let hex = digest.strip_prefix("urn:sha256:").unwrap_or(digest);
        if hex.len() != 64 || !hex.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return None;
        }
        let mut bytes = [0; 32];
        for (index, value) in bytes.iter_mut().enumerate() {
            let start = 2 * index;
            let pair = &hex[start..start + 2];
            *value = u8::from_str_radix(pair, 16).ok()?;
        }
        Some(bytes)
    }

    /// Canonical archive path for a local payload.
    #[must_use]
    pub fn sha256_path(digest: &[u8; 32]) -> String {
        let urn = Self::sha256_urn(digest);
        let hex = &urn["urn:sha256:".len()..];
        format!("blobs/sha256/{}/{hex}", &hex[..2])
    }

    /// Resolve a digest-only reference or a local `blobs/` path. An external
    /// URL or provider file remains external even if it carries a checksum.
    ///
    /// # Errors
    /// Returns an error if a local reference has no SHA-256 identity, the
    /// path is noncanonical, or the path and digest disagree.
    pub fn local_sha256(&self) -> Result<Option<[u8; 32]>, InvalidBlobReference> {
        let local = self.uri.as_deref().filter(|s| !s.trim().is_empty());
        if local.is_some_and(|uri| !uri.starts_with("blobs/")) {
            return Ok(None);
        }
        let digest = self
            .digest
            .as_deref()
            .or_else(|| local?.rsplit('/').next())
            .and_then(Self::parse_sha256)
            .ok_or(InvalidBlobReference::InvalidDigest)?;
        if local.is_some_and(|uri| uri != Self::sha256_path(&digest)) {
            return Err(InvalidBlobReference::PathMismatch);
        }
        Ok(Some(digest))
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
    fn local_sha256_requires_a_consistent_namespace_and_digest() {
        let digest = [0xab; 32];
        let mut reference = BlobReference::builder()
            .uri(BlobReference::sha256_path(&digest))
            .media_type("image/png")
            .build();
        assert_eq!(reference.local_sha256().unwrap(), Some(digest));
        reference.digest = Some(BlobReference::sha256_urn(&[0; 32]));
        assert_eq!(
            reference.local_sha256(),
            Err(InvalidBlobReference::PathMismatch)
        );
        reference.uri = Some("https://example.org/image".into());
        assert_eq!(reference.local_sha256().unwrap(), None);
        reference.uri = None;
        assert_eq!(reference.local_sha256().unwrap(), Some([0; 32]));
        reference.digest = None;
        assert_eq!(
            reference.local_sha256(),
            Err(InvalidBlobReference::InvalidDigest)
        );
    }

    #[test]
    fn blob_reference_sha256_urn_and_validation() {
        let urn = BlobReference::sha256_urn(&[0xab; 32]);
        assert_eq!(urn.len(), "urn:sha256:".len() + 64);
        assert_eq!(BlobReference::parse_sha256(&urn), Some([0xab; 32]));
        assert_eq!(
            BlobReference::parse_sha256(&"AB".repeat(32)),
            Some([0xab; 32])
        );
        for invalid in ["ab".repeat(31), "ä".repeat(32), "+1".repeat(32)] {
            assert_eq!(BlobReference::parse_sha256(&invalid), None);
        }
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
