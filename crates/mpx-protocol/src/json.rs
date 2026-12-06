//! Small helpers for editing open-ended JSON wire objects.

use std::io::Write;

use bytes::Bytes;
use serde::Serialize;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::{Error, Protocol, Result};

/// Deserializes a wire value, attributing failures to `protocol`.
pub(crate) fn from_slice<'de, T: serde::Deserialize<'de>>(
    protocol: Protocol,
    bytes: &'de [u8],
) -> Result<T> {
    serde_json::from_slice(bytes).map_err(|error| Error::json(protocol, error))
}

/// Serializes a wire value, attributing failures to `protocol`.
pub(crate) fn to_bytes(protocol: Protocol, value: &impl Serialize) -> Result<Bytes> {
    serde_json::to_vec(value)
        .map(Bytes::from)
        .map_err(|error| Error::json(protocol, error))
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
