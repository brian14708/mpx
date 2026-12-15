use crate::{Error, Result};
use mpx_model::Protocol;
use mpx_model::json::encoded_size;
pub(crate) use mpx_model::json::present_value;
use serde::Serialize;
use serde_json::{Map, Value, value::RawValue};

/// Deserializes provider JSON text, attributing failures to `protocol`.
pub(crate) fn from_str<'de, T: serde::Deserialize<'de>>(
    protocol: Protocol,
    text: &'de str,
) -> Result<T> {
    serde_json::from_str(text).map_err(|error| crate::error::json(protocol, &error))
}

pub(crate) fn from_raw<'de, T: serde::Deserialize<'de>>(
    protocol: Protocol,
    raw: &'de RawValue,
) -> Result<T> {
    from_str(protocol, raw.get())
}

pub(crate) fn to_raw(protocol: Protocol, value: &impl Serialize) -> Result<Box<RawValue>> {
    serde_json::value::to_raw_value(value).map_err(|error| crate::error::json(protocol, &error))
}

pub(crate) fn raw_error_text(raw: &RawValue) -> std::borrow::Cow<'_, str> {
    if raw.get().starts_with('"')
        && let Ok(text) = serde_json::from_str::<String>(raw.get())
    {
        return std::borrow::Cow::Owned(text);
    }
    std::borrow::Cow::Borrowed(raw.get())
}

/// Removes `key`, stringifying non-null payloads such as JSON arguments.
pub(crate) fn take_string(map: &mut Map<String, Value>, key: &str) -> Option<String> {
    match map.remove(key)? {
        Value::Null => None,
        Value::String(value) => Some(value),
        other => Some(other.to_string()),
    }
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

pub(crate) fn wire_size(value: &impl Serialize) -> Result<usize> {
    encoded_size(value).map_err(|error| Error::Internal {
        message: error.to_string(),
    })
}
