//! Gemini model-family rules and wire-value conversions.

use std::borrow::Cow;
use std::fmt::Write as _;

use serde_json::{Map, Value};

/// Stands in for a thought signature on a function call Gemini did not make.
///
/// Gemini 3 validates signatures on replayed function calls; this documented
/// sentinel tells it to skip validation for calls from other providers.
pub(super) const SKIP_THOUGHT_SIGNATURE: &str = "skip_thought_signature_validator";

/// Prefix that makes an invalid function name acceptable to Gemini.
const NAME_PREFIX: &str = "_x_";
const MAX_NAME_BYTES: usize = 64;

/// Image types Gemini reads inline.
const IMAGE_TYPES: [&str; 5] = [
    "image/png",
    "image/jpeg",
    "image/webp",
    "image/heic",
    "image/heif",
];

/// Returns the major Gemini generation named by a model ID, if any.
///
/// Accepts `gemini-2.5-pro`, `models/gemini-3-flash`, and Vertex publisher
/// paths. Aliases such as `gemini-flash-latest` name no generation.
pub(crate) fn generation(model: &str) -> Option<u32> {
    let model = model.to_ascii_lowercase();
    let mut rest = model.as_str();
    while let Some(position) = rest.find("gemini-") {
        let preceded_ok = position == 0 || rest.as_bytes()[position - 1] == b'/';
        let tail = &rest[position + "gemini-".len()..];
        let digits = tail.bytes().take_while(u8::is_ascii_digit).count();
        if preceded_ok && digits > 0 {
            return tail[..digits].parse().ok();
        }
        rest = tail;
    }
    None
}

/// Returns whether Gemini accepts multimodal `functionResponse.parts`.
pub(super) fn supports_multimodal_function_responses(model: &str) -> bool {
    generation(model).is_some_and(|generation| generation >= 3)
}

/// Returns whether the model uses `thinkingLevel` rather than a budget.
pub(super) fn uses_thinking_level(model: &str) -> bool {
    generation(model).is_some_and(|generation| generation >= 3)
}

/// Returns whether the model validates function-call thought signatures.
pub(super) fn validates_signatures(model: &str) -> bool {
    generation(model).is_some_and(|generation| generation >= 3)
}

/// Returns whether Gemini reads an inline image of this MIME type.
pub(super) fn accepts_image_type(media_type: &str) -> bool {
    let media_type = media_type
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    !media_type.starts_with("image/") || IMAGE_TYPES.contains(&media_type.as_str())
}

const fn is_name_start(byte: u8) -> bool {
    byte.is_ascii_alphabetic() || byte == b'_'
}

const fn is_name_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b':' | b'-')
}

fn is_valid_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= MAX_NAME_BYTES
        && is_name_start(bytes[0])
        && bytes.iter().copied().all(is_name_byte)
}

/// Rewrites a function name Gemini would reject.
///
/// Gemini requires `^[a-zA-Z_][a-zA-Z0-9_.:-]{0,63}$`. An invalid name gains
/// the `_x_` prefix, and bytes outside the allowed set (and `:` itself) are
/// escaped as `:HH`, so [`restore_function_name`] can invert the rewrite.
/// Names that still exceed 64 bytes are truncated; the boolean is `false`
/// when the rewrite cannot be inverted.
pub(super) fn wire_function_name(name: &str) -> (Cow<'_, str>, bool) {
    if is_valid_name(name) && !name.starts_with(NAME_PREFIX) {
        return (Cow::Borrowed(name), true);
    }
    let mut rewritten = String::with_capacity(name.len() + NAME_PREFIX.len());
    rewritten.push_str(NAME_PREFIX);
    for byte in name.bytes() {
        if is_name_byte(byte) && byte != b':' {
            rewritten.push(char::from(byte));
        } else {
            let _ = write!(rewritten, ":{byte:02x}");
        }
    }
    if rewritten.len() > MAX_NAME_BYTES {
        rewritten.truncate(MAX_NAME_BYTES);
        return (Cow::Owned(rewritten), false);
    }
    (Cow::Owned(rewritten), true)
}

/// Restores a function name rewritten by [`wire_function_name`].
///
/// Also removes Gemini's `default_api` namespace, which models sometimes
/// prepend to client function names.
pub(super) fn restore_function_name(name: &str) -> Cow<'_, str> {
    let name = ["default_api:", "default_api."]
        .iter()
        .find_map(|prefix| name.strip_prefix(prefix).filter(|rest| !rest.is_empty()))
        .unwrap_or(name);
    let Some(escaped) = name.strip_prefix(NAME_PREFIX) else {
        return Cow::Borrowed(name);
    };
    let bytes = escaped.as_bytes();
    let mut restored = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b':'
            && let Some(hex) = escaped.get(index + 1..index + 3)
            && let Ok(byte) = u8::from_str_radix(hex, 16)
        {
            restored.push(byte);
            index += 3;
        } else {
            restored.push(bytes[index]);
            index += 1;
        }
    }
    String::from_utf8(restored).map_or(Cow::Borrowed(name), Cow::Owned)
}

/// Converts Gemini's OpenAPI-subset schema (`parameters`, `responseSchema`)
/// to JSON Schema.
///
/// Type names are lowercased, `nullable: true` becomes a union with `null`,
/// and Gemini-only `propertyOrdering` and `example` keywords are removed.
pub(super) fn legacy_schema_to_json_schema(value: &Value) -> Value {
    match value {
        Value::Object(object) => {
            let mut converted = Map::with_capacity(object.len());
            let nullable = object.get("nullable").and_then(Value::as_bool) == Some(true);
            for (key, value) in object {
                match key.as_str() {
                    "nullable" | "propertyOrdering" | "example" => {}
                    "type" => {
                        converted.insert(key.clone(), lowercase_type(value));
                    }
                    "properties" | "$defs" | "definitions" => {
                        let properties = value.as_object().map_or_else(
                            || value.clone(),
                            |properties| {
                                Value::Object(
                                    properties
                                        .iter()
                                        .map(|(name, schema)| {
                                            (name.clone(), legacy_schema_to_json_schema(schema))
                                        })
                                        .collect(),
                                )
                            },
                        );
                        converted.insert(key.clone(), properties);
                    }
                    "enum" | "required" | "default" | "const" => {
                        converted.insert(key.clone(), value.clone());
                    }
                    _ => {
                        converted.insert(key.clone(), legacy_schema_to_json_schema(value));
                    }
                }
            }
            if nullable {
                add_null_type(&mut converted);
            }
            Value::Object(converted)
        }
        Value::Array(items) => {
            Value::Array(items.iter().map(legacy_schema_to_json_schema).collect())
        }
        other => other.clone(),
    }
}

/// Converts JSON Schema back to Gemini's OpenAPI-subset schema.
///
/// Inverts [`legacy_schema_to_json_schema`] for a client that sent the
/// legacy field: types are uppercased and a union with `null` becomes
/// `nullable: true`. Other unions are left for Gemini to judge.
pub(super) fn json_schema_to_legacy_schema(value: &Value) -> Value {
    match value {
        Value::Object(object) => {
            let mut converted = Map::with_capacity(object.len());
            for (key, value) in object {
                match key.as_str() {
                    "type" => match value {
                        Value::String(kind) => {
                            converted.insert(key.clone(), Value::String(kind.to_ascii_uppercase()));
                        }
                        Value::Array(kinds) => {
                            let named: Vec<_> = kinds
                                .iter()
                                .filter(|kind| kind.as_str() != Some("null"))
                                .collect();
                            if let [Value::String(kind)] = named.as_slice() {
                                converted
                                    .insert(key.clone(), Value::String(kind.to_ascii_uppercase()));
                                if named.len() < kinds.len() {
                                    converted.insert("nullable".to_owned(), Value::Bool(true));
                                }
                            } else {
                                converted.insert(key.clone(), value.clone());
                            }
                        }
                        other => {
                            converted.insert(key.clone(), other.clone());
                        }
                    },
                    "properties" | "$defs" | "definitions" => {
                        let properties = value.as_object().map_or_else(
                            || value.clone(),
                            |properties| {
                                Value::Object(
                                    properties
                                        .iter()
                                        .map(|(name, schema)| {
                                            (name.clone(), json_schema_to_legacy_schema(schema))
                                        })
                                        .collect(),
                                )
                            },
                        );
                        converted.insert(key.clone(), properties);
                    }
                    "enum" | "required" | "default" | "const" => {
                        converted.insert(key.clone(), value.clone());
                    }
                    _ => {
                        converted.insert(key.clone(), json_schema_to_legacy_schema(value));
                    }
                }
            }
            Value::Object(converted)
        }
        Value::Array(items) => {
            Value::Array(items.iter().map(json_schema_to_legacy_schema).collect())
        }
        other => other.clone(),
    }
}

fn lowercase_type(value: &Value) -> Value {
    match value {
        Value::String(kind) => Value::String(kind.to_ascii_lowercase()),
        Value::Array(kinds) => Value::Array(kinds.iter().map(lowercase_type).collect()),
        other => other.clone(),
    }
}

fn add_null_type(schema: &mut Map<String, Value>) {
    let null = Value::String("null".to_owned());
    match schema.get_mut("type") {
        Some(Value::String(kind)) if kind != "null" => {
            let kind = Value::String(std::mem::take(kind));
            schema.insert("type".to_owned(), Value::Array(vec![kind, null]));
        }
        Some(Value::Array(kinds)) if !kinds.contains(&null) => kinds.push(null),
        Some(_) => {}
        None => {
            // A typeless nullable schema (e.g. `anyOf`) admits null explicitly.
            if let Some(Value::Array(any_of)) = schema.get_mut("anyOf") {
                any_of.push(serde_json::json!({"type": "null"}));
            }
        }
    }
}

/// Gemini thinking level for a normalized effort on a Gemini 3+ model.
///
/// Gemini 3 accepts `low` and `high` everywhere, `medium` and `minimal` on
/// Flash models; disabling thinking is not possible, so `none` becomes the
/// least level. `xhigh` exists from Gemini 4.
pub(crate) fn thinking_level(effort: &str, model: &str) -> &'static str {
    let model = model.to_ascii_lowercase();
    let flash = model.contains("flash");
    let generation = generation(&model).unwrap_or(3);
    match effort {
        "none" | "minimal" if flash => "minimal",
        "none" | "minimal" | "low" => "low",
        "medium" if flash || generation > 3 => "medium",
        "xhigh" | "max" if generation >= 4 => "xhigh",
        _ => "high",
    }
}

/// Gemini 2.x `thinkingBudget` for a normalized effort.
///
/// `none` disables thinking (budget 0) except on 2.5 Pro, whose least budget
/// is 128.
pub(super) fn thinking_budget(effort: &str, model: &str) -> i64 {
    if effort == "none" {
        return if model.to_ascii_lowercase().contains("pro") {
            128
        } else {
            0
        };
    }
    crate::tool::budget_of_effort(effort).map_or(-1, i64::from)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn generation_reads_model_ids() {
        assert_eq!(generation("gemini-2.5-pro"), Some(2));
        assert_eq!(generation("models/gemini-3-flash-preview"), Some(3));
        assert_eq!(
            generation("projects/p/locations/l/publishers/google/models/gemini-4-argon"),
            Some(4)
        );
        assert_eq!(generation("gemini-flash-latest"), None);
        assert_eq!(generation("not-gemini-3"), None);
    }

    #[test]
    fn invalid_function_names_round_trip() {
        for name in [
            "123tool",
            "-dash",
            "has space",
            "mcp__srv:tool",
            "_x_already",
            "ünï",
        ] {
            let (wire, exact) = wire_function_name(name);
            assert!(exact);
            assert!(is_valid_name(&wire), "{wire} is valid");
            assert_eq!(restore_function_name(&wire), name);
        }
        assert_eq!(wire_function_name("valid_name").0, "valid_name");
        assert_eq!(restore_function_name("default_api:bash"), "bash");
        assert!(!wire_function_name(&"9".repeat(80)).1);
    }

    #[test]
    fn legacy_schema_becomes_json_schema() {
        let legacy = json!({
            "type": "OBJECT",
            "propertyOrdering": ["a"],
            "properties": {
                "a": {"type": "STRING", "nullable": true, "example": "x"},
                "type": {"type": "ARRAY", "items": {"type": "INTEGER"}}
            },
            "required": ["a"]
        });
        assert_eq!(
            legacy_schema_to_json_schema(&legacy),
            json!({
                "type": "object",
                "properties": {
                    "a": {"type": ["string", "null"]},
                    "type": {"type": "array", "items": {"type": "integer"}}
                },
                "required": ["a"]
            })
        );
    }
}
