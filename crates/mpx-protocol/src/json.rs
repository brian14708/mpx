//! JSON sizing and SHA-256 digest helpers without intermediate allocations.

use std::io::Write;

use serde::Serialize;
use serde_json::{Map, Value, value::RawValue};
use sha2::{Digest, Sha256};

use crate::{Error, Protocol, Result};

// A present JSON null is a value. Only a missing field takes Serde's default.
pub(crate) fn present_value<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Option<Value>, D::Error> {
    serde::Deserialize::deserialize(deserializer).map(Some)
}

/// Deserializes provider JSON text, attributing failures to `protocol`.
pub(crate) fn from_str<'de, T: serde::Deserialize<'de>>(
    protocol: Protocol,
    text: &'de str,
) -> Result<T> {
    serde_json::from_str(text).map_err(|error| Error::json(protocol, error))
}

pub(crate) fn from_raw<'de, T: serde::Deserialize<'de>>(
    protocol: Protocol,
    raw: &'de RawValue,
) -> Result<T> {
    from_str(protocol, raw.get())
}

pub(crate) fn to_raw(protocol: Protocol, value: &impl Serialize) -> Result<Box<RawValue>> {
    serde_json::value::to_raw_value(value).map_err(|error| Error::json(protocol, error))
}

pub(crate) fn raw_error_text(raw: &RawValue) -> std::borrow::Cow<'_, str> {
    if raw.get().starts_with('"')
        && let Ok(text) = serde_json::from_str::<String>(raw.get())
    {
        return std::borrow::Cow::Owned(text);
    }
    std::borrow::Cow::Borrowed(raw.get())
}

pub(crate) fn is_default<T: Default + PartialEq>(value: &T) -> bool {
    *value == T::default()
}

/// Removes `key`, stringifying non-string values.
pub(crate) fn take_string(map: &mut Map<String, Value>, key: &str) -> Option<String> {
    map.remove(key).map(|value| match value {
        Value::String(value) => value,
        other => other.to_string(),
    })
}

/// Removes `key`, keeping it only if it holds a string.
pub(crate) fn take_str(map: &mut Map<String, Value>, key: &str) -> Option<String> {
    match map.remove(key) {
        Some(Value::String(value)) => Some(value),
        _ => None,
    }
}

/// Removes `key`, returning its unsigned integer value if it has one.
pub(crate) fn take_opt_u64(map: &mut Map<String, Value>, key: &str) -> Option<u64> {
    map.remove(key).and_then(|value| value.as_u64())
}

pub(crate) fn take_bool(map: &mut Map<String, Value>, key: &str) -> Option<bool> {
    map.remove(key).and_then(|value| value.as_bool())
}

/// Removes `key` if it holds an object; otherwise returns an empty map.
pub(crate) fn take_object(map: &mut Map<String, Value>, key: &str) -> Map<String, Value> {
    match map.remove(key) {
        Some(Value::Object(fields)) => fields,
        _ => Map::new(),
    }
}

/// Removes `key` if it holds an array; otherwise returns an empty vector.
pub(crate) fn take_array(map: &mut Map<String, Value>, key: &str) -> Vec<Value> {
    match map.remove(key) {
        Some(Value::Array(items)) => items,
        _ => Vec::new(),
    }
}

pub(crate) fn array(value: Option<&Value>) -> &[Value] {
    value.and_then(Value::as_array).map_or(&[], Vec::as_slice)
}

pub(crate) fn insert_option(map: &mut Map<String, Value>, key: &str, value: Option<Value>) {
    if let Some(value) = value {
        map.insert(key.to_owned(), value);
    }
}

/// Inserts `source` entries whose keys are not already present in `target`.
pub(crate) fn merge_missing(target: &mut Map<String, Value>, source: Map<String, Value>) {
    for (key, value) in source {
        target.entry(key).or_insert(value);
    }
}

pub(crate) fn nonempty(value: &str) -> Option<String> {
    (!value.is_empty()).then(|| value.to_owned())
}

/// Hash the serialized JSON with SHA-256 and return its encoded byte count.
///
/// # Errors
/// Returns an error if the value cannot be serialized as JSON.
pub fn digest_counted(
    value: &impl Serialize,
) -> std::result::Result<([u8; 32], usize), serde_json::Error> {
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
pub fn encoded_size(value: &impl Serialize) -> std::result::Result<usize, serde_json::Error> {
    let mut budget = Budget(usize::MAX);
    serde_json::to_writer(&mut budget, value)?;
    Ok(usize::MAX - budget.0)
}

pub(crate) fn wire_size(value: &impl Serialize) -> Result<usize> {
    encoded_size(value).map_err(|error| Error::Internal {
        message: error.to_string(),
    })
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
