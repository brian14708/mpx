//! JSON sizing and SHA-256 digest helpers without intermediate allocations.

use std::io::Write;

use serde::Serialize;
use sha2::{Digest, Sha256};

/// Deserialize a supplied field, preserving the distinction between absent and null.
pub fn present_value<'de, T: serde::Deserialize<'de>, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<T>, D::Error> {
    serde::Deserialize::deserialize(deserializer).map(Some)
}

pub(crate) fn is_default<T: Default + PartialEq>(value: &T) -> bool {
    *value == T::default()
}

/// Hash the serialized JSON with SHA-256 and return its encoded byte count.
///
/// # Errors
/// Returns an error if the value cannot be serialized as JSON.
pub fn digest_counted(value: &impl Serialize) -> Result<([u8; 32], usize), serde_json::Error> {
    struct HashWriter(Sha256, usize);
    impl Write for HashWriter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.update(bytes);
            self.1 = self.1.saturating_add(bytes.len());
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let mut hash = std::io::BufWriter::new(HashWriter(Sha256::new(), 0));
    serde_json::to_writer(&mut hash, value)?;
    let hash = hash
        .into_inner()
        .map_err(|error| serde_json::Error::io(error.into_error()))?;
    Ok((hash.0.finalize().into(), hash.1))
}

/// JSON-encoded size of `value`, or `None` once it would exceed `limit` bytes.
///
/// Encoding stops as soon as the limit is crossed.
pub fn encoded_size_within(value: &impl Serialize, limit: usize) -> Option<usize> {
    let mut budget = Budget(limit);
    serde_json::to_writer(&mut budget, value).ok()?;
    Some(limit - budget.0)
}

/// JSON-encoded size of `value`.
///
/// # Errors
/// Returns an error if serialization fails.
pub fn encoded_size(value: &impl Serialize) -> Result<usize, serde_json::Error> {
    let mut budget = Budget(usize::MAX);
    serde_json::to_writer(&mut budget, value)?;
    Ok(usize::MAX - budget.0)
}

struct Budget(usize);

impl Write for Budget {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0 = self
            .0
            .checked_sub(bytes.len())
            .ok_or(std::io::ErrorKind::WriteZero)?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn encoded_size_within_enforces_exact_boundary() {
        let value = json!({"a": 1});
        let exact = encoded_size(&value).expect("size");
        assert_eq!(encoded_size_within(&value, exact), Some(exact));
        assert_eq!(encoded_size_within(&value, exact - 1), None);
    }

    #[test]
    fn digest_counted_matches_encoded_size_and_is_deterministic() {
        let value = json!({"k": "v", "n": 42});
        let (d1, n1) = digest_counted(&value).expect("digest");
        let (d2, n2) = digest_counted(&value).expect("digest");
        assert_eq!(n1, n2);
        assert_eq!(n1, encoded_size(&value).expect("size"));
        assert_eq!(d1, d2);
    }
}
