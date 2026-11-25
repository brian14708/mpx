//! Model-specific Anthropic request policy and wire-shape helpers.

use serde_json::{Map, Value, json};

use crate::{ApiErrorKind, tool::unique_tool_call_id};

/// Model families whose versions select Anthropic request rules.
const FAMILIES: [&str; 5] = ["opus", "sonnet", "haiku", "fable", "mythos"];

/// Maximum number of prompt-cache breakpoints Anthropic accepts.
const MAX_CACHE_BREAKPOINTS: usize = 4;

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

/// Whether a Claude model thinks only adaptively (4.6 and later).
///
/// These models reject `thinking.type: "enabled"` with a budget; how hard they
/// think goes in `output_config.effort`.
pub(super) fn adaptive_only(model: &str) -> bool {
    claude_line(model).is_some_and(|(_, major, minor)| major > 4 || (major == 4 && minor >= 6))
}

/// Whether an adaptive-only Claude lacks the `xhigh` effort (Opus and Sonnet 4.6).
pub(super) fn no_xhigh(model: &str) -> bool {
    claude_line(model).is_some_and(|(_, major, minor)| major == 4 && minor == 6)
}

/// The `max_tokens` sent when a request names no output limit: the model's
/// documented maximum output, conservatively, or 8192 for an unknown model.
///
/// Opus 4 and 4.1 write at most 32000 tokens; Sonnet 4.x, Haiku 4.5, and Opus
/// 4.5 and later 64000 (Opus 4.6 allows more, but 64000 is valid everywhere).
/// Families without a published limit get 32000.
pub(super) fn default_max_tokens(model: &str) -> u32 {
    match claude_line(model) {
        Some(("opus", 4, minor)) if minor < 5 => 32_000,
        Some(("opus" | "sonnet" | "haiku", major, _)) if major >= 4 => 64_000,
        Some(("fable" | "mythos", _, _)) => 32_000,
        _ => 8192,
    }
}

/// Whether a Claude rejects `temperature`, `top_p`, and `top_k`.
pub(super) fn sampling_refused(model: &str) -> bool {
    let Some((family, major, minor)) = claude_line(model) else {
        return false;
    };
    match family {
        "fable" | "mythos" => major == 5,
        "opus" => (major == 4 && minor >= 7) || (major == 5 && (minor == 0 || minor == 5)),
        "sonnet" => major == 5 && (minor == 0 || minor == 5),
        "haiku" => major == 5 && minor == 5,
        _ => false,
    }
}

/// Whether a non-Claude model on a Messages endpoint reads effort from
/// `output_config.effort` beside a thinking budget (Z.ai GLM-5.2/5.3,
/// `MiniMax` M3.1 Flash, and GPT models behind Messages relays).
pub(super) fn effort_in_output_config(model: &str) -> bool {
    let model = model.to_ascii_lowercase();
    let delimited = |needle: &str| {
        model.match_indices(needle).any(|(index, _)| {
            model[index + needle.len()..]
                .chars()
                .next()
                .is_none_or(|ch| matches!(ch, '-' | '.' | ':' | '/' | '['))
        })
    };
    if delimited("glm-5.2") || delimited("glm-5.3") || delimited("minimax-m3.1-flash") {
        return true;
    }
    model.match_indices("gpt-").any(|(index, _)| {
        let bounded = index == 0 || !model.as_bytes()[index - 1].is_ascii_alphanumeric();
        bounded
            && model[index + 4..]
                .chars()
                .next()
                .is_some_and(|ch| ch.is_ascii_digit())
    })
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

fn has_cache_control(value: &Value) -> bool {
    value
        .get("cache_control")
        .is_some_and(|value| !value.is_null())
}

fn count_cache_controls(value: &Value) -> usize {
    match value {
        Value::Object(map) => {
            usize::from(
                map.get("cache_control")
                    .is_some_and(|value| !value.is_null()),
            ) + map.values().map(count_cache_controls).sum::<usize>()
        }
        Value::Array(values) => values.iter().map(count_cache_controls).sum(),
        _ => 0,
    }
}

/// Adds ephemeral cache breakpoints to a translated Messages request body.
///
/// Marks the last block of the final user message, the last system block,
/// and the last tool, keeping client-supplied breakpoints and never exceeding
/// Anthropic's limit of four.
pub(super) fn add_cache_breakpoints(body: &mut Map<String, Value>) {
    let mut total = ["system", "tools", "messages"]
        .iter()
        .filter_map(|key| body.get(*key))
        .map(count_cache_controls)
        .sum::<usize>();
    let mut targets: Vec<&mut Value> = Vec::new();
    let mut system = None;
    let mut tools = None;
    let mut tail = None;
    for (key, value) in body.iter_mut() {
        match key.as_str() {
            "system" => system = value.as_array_mut().and_then(|blocks| blocks.last_mut()),
            "tools" => tools = value.as_array_mut().and_then(|tools| tools.last_mut()),
            "messages" => {
                tail = value
                    .as_array_mut()
                    .and_then(|messages| messages.last_mut())
                    .filter(|message| message.get("role").and_then(Value::as_str) == Some("user"))
                    .and_then(|message| message.get_mut("content"))
                    .and_then(Value::as_array_mut)
                    .and_then(|blocks| {
                        blocks.iter_mut().rev().find(|block| {
                            !matches!(
                                block.get("type").and_then(Value::as_str),
                                Some("thinking" | "redacted_thinking")
                            )
                        })
                    });
            }
            _ => {}
        }
    }
    targets.extend(tail);
    targets.extend(system);
    targets.extend(tools);
    for target in targets {
        if total >= MAX_CACHE_BREAKPOINTS {
            break;
        }
        if has_cache_control(target) {
            continue;
        }
        if let Some(map) = target.as_object_mut() {
            map.insert("cache_control".to_owned(), json!({"type":"ephemeral"}));
            total += 1;
        }
    }
}
