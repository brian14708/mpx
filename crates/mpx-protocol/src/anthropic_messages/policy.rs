//! Model-specific Anthropic request policy and wire-shape helpers.

use serde_json::{Map, Value, json};

use crate::{ApiErrorKind, tool::unique_tool_call_id};

/// Model families whose versions select Anthropic request rules.
const FAMILIES: [&str; 5] = ["opus", "sonnet", "haiku", "fable", "mythos"];

/// First Opus model version that accepts instruction turns inside `messages`.
///
/// Message encoding assumes this capability for every model. This threshold is
/// exposed through [`crate::ModelCapabilities`] for routing and diagnostics.
const MID_CONVERSATION_SYSTEM_MESSAGES_SINCE: (u32, u32) = (4, 8);

/// Description given to tools declared only because history calls them.
pub(super) const STUB_TOOL_DESCRIPTION: &str =
    "Called earlier in this conversation; not available now.";

/// Returns the Claude family and version a model identifier names.
///
/// Reads relay spellings such as `claude-opus-4-6`, `anthropic.claude-sonnet-4.6-v1`,
/// and `opus-5.5`; a dated suffix is not read as a minor version.
pub(super) fn claude_line(model: &str) -> Option<(&'static str, u32, u32)> {
    let model = model.to_ascii_lowercase();
    let bytes = model.as_bytes();
    for family in FAMILIES {
        let mut from = 0;
        while let Some(offset) = model[from..].find(family) {
            let start = from + offset;
            from = start + 1;
            if start > 0 && bytes[start - 1].is_ascii_alphanumeric() {
                continue;
            }
            let dash = start + family.len();
            if bytes.get(dash) != Some(&b'-') {
                continue;
            }
            let Some((major, after)) = short_number(bytes, dash + 1) else {
                continue;
            };
            if matches!(bytes.get(after), Some(b'-' | b'.'))
                && let Some((minor, _)) = short_number(bytes, after + 1)
            {
                return Some((family, major, minor));
            }
            if bytes.get(after).is_none_or(|byte| !byte.is_ascii_digit()) {
                return Some((family, major, 0));
            }
        }
    }
    None
}

/// Reads a one- or two-digit number that is not part of a longer digit run.
fn short_number(bytes: &[u8], start: usize) -> Option<(u32, usize)> {
    let digits = bytes
        .get(start..)?
        .iter()
        .take_while(|byte| byte.is_ascii_digit())
        .count();
    if !(1..=2).contains(&digits) {
        return None;
    }
    let value = std::str::from_utf8(&bytes[start..start + digits])
        .ok()?
        .parse()
        .ok()?;
    Some((value, start + digits))
}

/// Selects Messages wire defaults from the Claude model family and version.
pub(crate) fn configure_model(profile: &mut crate::ModelCapabilities, model: &str) {
    use crate::ReasoningLevels;

    let Some((family, major, minor)) = claude_line(model) else {
        return;
    };
    if major == 4 && minor == 6 {
        profile.reasoning_levels = ReasoningLevels::ClaudeMax;
    }
    profile.default_max_output_tokens = match family {
        "opus" | "sonnet" | "haiku" if major >= 4 => 64_000,
        "fable" | "mythos" => 32_000,
        _ => profile.default_max_output_tokens,
    };
    profile.mid_conversation_system_messages =
        family == "opus" && (major, minor) >= MID_CONVERSATION_SYSTEM_MESSAGES_SINCE;
    profile.sampling = !match family {
        "fable" | "mythos" => major == 5,
        "opus" => (major == 4 && minor >= 7) || (major == 5 && (minor == 0 || minor == 5)),
        "sonnet" => major == 5 && (minor == 0 || minor == 5),
        "haiku" => major == 5 && minor == 5,
        _ => false,
    };
}

/// Whether a tool name is accepted by Anthropic.
pub(super) fn valid_tool_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && name
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '-')
}

/// Returns an Anthropic-compatible tool input schema.
///
/// A missing or empty schema becomes an empty object schema. A root without
/// `type: "object"`, or with an `anyOf`, `oneOf`, or `allOf` union, is
/// flattened into one object whose properties merge every branch's; a field
/// stays required only when the root or every branch requires it.
pub(super) fn object_schema(schema: &Value) -> Value {
    let Some(map) = schema.as_object().filter(|map| !map.is_empty()) else {
        return json!({"type":"object","properties":{}});
    };
    let union = ["anyOf", "oneOf", "allOf"]
        .iter()
        .any(|key| map.contains_key(*key));
    if map.get("type").and_then(Value::as_str) == Some("object") && !union {
        return schema.clone();
    }
    let mut map = map.clone();
    flatten_object(&mut map, 0);
    Value::Object(map)
}

fn flatten_object(schema: &mut Map<String, Value>, depth: usize) {
    let mut properties = crate::json::take_object(schema, "properties");
    let mut required: Vec<Value> = match schema.remove("required") {
        Some(Value::Array(required)) => required,
        _ => Vec::new(),
    };
    if let Some(Value::Array(parts)) = schema.remove("allOf") {
        for part in parts {
            let Value::Object(mut part) = part else {
                continue;
            };
            if depth < 8
                && ["anyOf", "oneOf", "allOf"]
                    .iter()
                    .any(|key| part.contains_key(*key))
            {
                flatten_object(&mut part, depth + 1);
            }
            if let Some(Value::Object(fields)) = part.remove("properties") {
                crate::json::merge_missing(&mut properties, fields);
            }
            if let Some(Value::Array(fields)) = part.remove("required") {
                required.extend(fields);
            }
        }
    }
    let mut branches = Vec::new();
    for key in ["anyOf", "oneOf"] {
        if let Some(Value::Array(list)) = schema.remove(key) {
            for branch in list {
                let Value::Object(mut branch) = branch else {
                    continue;
                };
                if depth < 8
                    && ["anyOf", "oneOf", "allOf"]
                        .iter()
                        .any(|key| branch.contains_key(*key))
                {
                    flatten_object(&mut branch, depth + 1);
                }
                let is_object = branch.get("type").and_then(Value::as_str) == Some("object")
                    || branch.contains_key("properties");
                if is_object {
                    branches.push(branch);
                }
            }
        }
    }
    let mut common: Option<Vec<Value>> = None;
    let mut alternatives: Vec<(String, Vec<Value>)> = Vec::new();
    for branch in &branches {
        if let Some(Value::Object(fields)) = branch.get("properties") {
            for (key, value) in fields {
                if properties.contains_key(key) {
                    continue;
                }
                if let Some((_, values)) = alternatives.iter_mut().find(|(name, _)| name == key) {
                    if !values.contains(value) {
                        values.push(value.clone());
                    }
                } else {
                    alternatives.push((key.clone(), vec![value.clone()]));
                }
            }
        }
        let branch_required = branch
            .get("required")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        common = Some(match common {
            None => branch_required,
            Some(previous) => previous
                .into_iter()
                .filter(|field| branch_required.contains(field))
                .collect(),
        });
    }
    for (key, mut values) in alternatives {
        let value = if values.len() == 1 {
            values.remove(0)
        } else {
            json!({"anyOf": values})
        };
        properties.insert(key, value);
    }
    for field in common.unwrap_or_default() {
        if !required.contains(&field) {
            required.push(field);
        }
    }
    let mut seen = Vec::new();
    required.retain(|field| {
        if seen.contains(field) {
            false
        } else {
            seen.push(field.clone());
            true
        }
    });
    schema.insert("type".to_owned(), Value::String("object".to_owned()));
    schema.insert("properties".to_owned(), Value::Object(properties));
    if !required.is_empty() {
        schema.insert("required".to_owned(), Value::Array(required));
    }
}

/// Returns the Anthropic `error.type` for an error category.
pub(super) const fn error_type(kind: ApiErrorKind) -> &'static str {
    match kind {
        ApiErrorKind::InvalidRequest
        | ApiErrorKind::Unsupported
        | ApiErrorKind::ContextLengthExceeded => "invalid_request_error",
        ApiErrorKind::Authentication => "authentication_error",
        ApiErrorKind::Permission => "permission_error",
        ApiErrorKind::NotFound => "not_found_error",
        ApiErrorKind::BodyTooLarge => "request_too_large",
        ApiErrorKind::RateLimit => "rate_limit_error",
        ApiErrorKind::Overloaded => "overloaded_error",
        ApiErrorKind::Timeout
        | ApiErrorKind::BadResponse
        | ApiErrorKind::Interrupted
        | ApiErrorKind::Upstream
        | ApiErrorKind::Internal => "api_error",
    }
}

/// Prefix Claude Code matches to auto-compact a conversation.
const PROMPT_TOO_LONG: &str = "prompt is too long: ";

/// Returns the client-facing message for an error category.
pub(super) fn error_message(kind: ApiErrorKind, message: &str) -> String {
    if kind == ApiErrorKind::ContextLengthExceeded && !message.starts_with(PROMPT_TOO_LONG) {
        format!("{PROMPT_TOO_LONG}{message}")
    } else {
        message.to_owned()
    }
}

/// Returns the Anthropic error envelope for an error category and message.
pub(super) fn error_body(error: &crate::ApiError) -> Value {
    let kind = error.kind;
    let mut body = json!({
        "type": "error",
        "error": {"type": error_type(kind), "message": error_message(kind, &error.message)},
    });
    if let Some(request_id) = &error.request_id {
        body["request_id"] = Value::String(request_id.clone());
    }
    body
}

/// Returns a response identifier in Anthropic's `msg_` form.
pub(super) fn message_id(id: &str) -> String {
    if id.is_empty() {
        let unique = unique_tool_call_id();
        return format!("msg_{}", unique.trim_start_matches("call_"));
    }
    if id.starts_with("msg_") {
        return id.to_owned();
    }
    format!("msg_{}", id.strip_prefix("chatcmpl-").unwrap_or(id))
}
