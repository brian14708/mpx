//! Gemini wire-value conversions and compatibility helpers.

use std::borrow::Cow;
use std::fmt::Write as _;

use crate::{
    CodecContext, DiagnosticKind, EnumToken, Protocol, ReasoningEffort, Result, Tool, ToolChoice,
    reasoning::{diagnose_effort_mapping, known_provider_effort, provider_effort_text},
};

use super::wire::ThinkingLevel;

/// A request-wide validated mode can preserve an optional choice with all-strict functions.
pub(crate) fn validates_all_functions(tools: &[Tool], choice: Option<&ToolChoice>) -> bool {
    matches!(choice, None | Some(ToolChoice::Auto))
        && !tools.is_empty()
        && tools.iter().all(|tool| {
            matches!(
                tool,
                Tool::Function {
                    strict: Some(true),
                    ..
                }
            )
        })
}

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
pub(crate) fn wire_function_name(name: &str) -> (Cow<'_, str>, bool) {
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

/// Removes Gemini's `default_api` namespace from a reported name.
pub(crate) fn bare_function_name(name: &str) -> &str {
    ["default_api:", "default_api."]
        .iter()
        .find_map(|prefix| name.strip_prefix(prefix).filter(|rest| !rest.is_empty()))
        .unwrap_or(name)
}

/// Restores a function name rewritten by [`wire_function_name`].
pub(crate) fn restore_function_name(name: &str) -> Cow<'_, str> {
    let name = bare_function_name(name);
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

const fn effort_to_thinking_level(effort: ReasoningEffort) -> ThinkingLevel {
    match effort {
        ReasoningEffort::Off | ReasoningEffort::Minimal => ThinkingLevel::Minimal,
        ReasoningEffort::Low => ThinkingLevel::Low,
        ReasoningEffort::Medium => ThinkingLevel::Medium,
        ReasoningEffort::High => ThinkingLevel::High,
        ReasoningEffort::XHigh | ReasoningEffort::Max => ThinkingLevel::XHigh,
    }
}

/// Maps a reasoning effort to the thinking level sent on Gemini's wire.
pub(crate) fn thinking_level(
    effort: &EnumToken<ReasoningEffort>,
    translated: bool,
    protocol: Protocol,
    cx: &CodecContext,
) -> Result<Option<String>> {
    let supported = cx.model_capabilities(protocol).reasoning_efforts;
    let requested = effort.value().copied();
    let selected = requested.and_then(|want| supported.nearest(want));
    if !translated && selected.is_none() {
        return Ok(provider_effort_text(effort)
            .parse::<ThinkingLevel>()
            .ok()
            .map(|level| level.to_string()));
    }
    let Some(want) = requested else {
        cx.diagnose(
            DiagnosticKind::Dropped,
            protocol,
            "reasoning.effort",
            "an unrecognized reasoning effort was omitted",
        )?;
        return Ok(None);
    };
    let level = selected.map_or(
        match want {
            ReasoningEffort::Off | ReasoningEffort::Minimal | ReasoningEffort::Low => {
                ThinkingLevel::Low
            }
            ReasoningEffort::Medium => ThinkingLevel::Medium,
            ReasoningEffort::High | ReasoningEffort::XHigh | ReasoningEffort::Max => {
                ThinkingLevel::High
            }
        },
        effort_to_thinking_level,
    );
    let text = level.to_string();
    if let Some(target) = known_provider_effort(&text) {
        diagnose_effort_mapping(want, target, protocol, cx)?;
    }
    Ok(Some(text))
}

#[cfg(test)]
mod tests {

    use super::*;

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
}
