//! Small helpers for editing open-ended JSON wire objects.

use bytes::Bytes;
use serde_json::{Map, Value};

use crate::{Error, Protocol, Result};

/// Deserializes a wire value, attributing failures to `protocol`.
pub(crate) fn from_slice<'de, T: serde::Deserialize<'de>>(
    protocol: Protocol,
    bytes: &'de [u8],
) -> Result<T> {
    serde_json::from_slice(bytes).map_err(|error| Error::json(protocol, error))
}

/// Serializes a wire value, attributing failures to `protocol`.
pub(crate) fn to_bytes(protocol: Protocol, value: &impl serde::Serialize) -> Result<Bytes> {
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
