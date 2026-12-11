//! Gemini model-family rules and wire-value conversions.

use std::borrow::Cow;
use std::fmt::Write as _;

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

/// Returns the major Gemini generation named by a lowercase model ID, if any.
///
/// Accepts `gemini-2.5-pro`, `models/gemini-3-flash`, and Vertex publisher
/// paths. Aliases such as `gemini-flash-latest` name no generation.
pub(super) fn generation(model: &str) -> Option<u32> {
    let mut rest = model;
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

pub(crate) fn model_reasoning_levels(model: &str) -> crate::capability::ReasoningLevels {
    use crate::capability::ReasoningLevels;

    let model = model.rsplit_once('/').map_or(model, |(_, id)| id);
    let model = model.to_ascii_lowercase();
    let profiles: &[(&[&str], ReasoningLevels)] = &[
        (
            &["gemini-4-neon", "gemini-4-hydrogen"],
            ReasoningLevels::GeminiExtended,
        ),
        (
            &[
                "gemini-4-carbon",
                "gemini-4-argon",
                "gemini-3.8-flash",
                "gemini-3.1-pro-preview",
            ],
            ReasoningLevels::GeminiMedium,
        ),
        (
            &[
                "gemini-3.6-flash",
                "gemini-3.5-flash-lite",
                "gemini-3.1-flash-lite",
                "gemini-3-flash-preview",
            ],
            ReasoningLevels::GeminiFlash,
        ),
    ];
    profiles
        .iter()
        .find(|(names, _)| names.iter().any(|&name| model.contains(name)))
        .map_or(ReasoningLevels::Gemini, |&(_, levels)| levels)
}

#[cfg(test)]
mod tests {

    use super::*;

    #[test]
    fn generation_reads_model_ids() {
        assert_eq!(generation("gemini-3.1-pro-preview"), Some(3));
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
}
