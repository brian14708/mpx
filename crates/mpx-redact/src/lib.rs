//! Literal, regex, and custom redaction for UTF-8 text.
//!
//! Build a [`Rules`] set (or start from [`Rules::builtin`]), mask one or more
//! fields with [`Redactor`], and call [`Redactor::finish`] to obtain an
//! immutable [`ReplacementMap`] for complete or streaming restoration.
//!
//! ```
//! use mpx_redact::{Matcher, Redactor, Replacement, Rules};
//!
//! let rules = Rules::new([(
//!     Matcher::regex(r"\bID-[0-9]+\b")?,
//!     Replacement::marker("SECRET")?,
//! )]);
//! let message = "Project Nightjar has ID-1234";
//!
//! let mut redactor = Redactor::new(&rules);
//! let masked = redactor.mask(message)?.into_owned();
//! let map = redactor.finish();
//!
//! let mut restorer = map.restorer();
//! let mut output = restorer.push(&masked[..10]);
//! output.push_str(&restorer.push(&masked[10..]));
//! output.push_str(&restorer.finish());
//! assert_eq!(output, message);
//! # Ok::<(), mpx_redact::Error>(())
//! ```

mod alias_trie;
mod builtin_rules;
mod exposed_outputs;
mod json_restorer;
mod matcher;
mod prepared_aliases;
mod redactor;
mod replacement;
mod replacement_map;
mod replacement_template;
mod reserved_filter;
mod restorer;
mod rules;
mod slot;

pub use builtin_rules::BuiltinKind;
pub use json_restorer::JsonRestorer;
pub use matcher::Matcher;
pub use redactor::Redactor;
pub use replacement::Replacement;
pub use replacement_map::ReplacementMap;
pub use restorer::Restorer;
pub use rules::Rules;
pub use slot::Slot;

/// An error compiling rules or redacting text.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// A regular expression could not be compiled.
    #[error("redaction regex could not be compiled")]
    InvalidRegex {
        /// The error returned by the regular-expression engine.
        #[source]
        source: regex::Error,
    },
    /// A positional template or slot configuration is invalid.
    #[error("invalid redaction template: {message}")]
    InvalidTemplate {
        /// Validation failure detail.
        message: String,
    },
    /// A rule configured to block masking matched the input.
    #[error("request blocked by a redaction rule")]
    Blocked,
    /// A custom detector could not complete safely.
    #[error("custom redaction detector failed: {message}")]
    DetectorFailed {
        /// Detector failure detail.
        message: String,
    },
    /// A template could not produce a usable replacement.
    #[error("could not use the redaction replacement from template {template:?}")]
    ReplacementUnavailable {
        /// The configured template pattern.
        template: String,
    },
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use super::*;

    fn replacement() -> Replacement {
        Replacement::marker("SECRET").unwrap()
    }

    #[test]
    fn wide_number_slots_cover_the_whole_range() {
        let mask = Replacement::template("{}", [Slot::number(0..=u64::MAX)]).unwrap();
        let (template, _) = mask.as_template().unwrap();
        let wide = (0..64_u8).any(|byte| {
            let mut output = String::new();
            template.generate(&[byte; 32], &mut output, &mut String::new());
            output.parse::<u64>().unwrap() > u64::from(u32::MAX)
        });
        assert!(wide);
    }

    #[test]
    fn rules_match_literals_regexes_and_overlaps() {
        let mask = Replacement::mask("$1");
        let rules = Rules::new([
            (Matcher::literal("éé"), mask.clone()),
            (Matcher::literal("aba"), mask.clone()),
            (Matcher::regex(r"\d+").unwrap(), mask.clone()),
            (Matcher::regex(r"^$").unwrap(), mask),
        ]);
        let text = "ééé ababa 123 ABA";
        assert_eq!(rules.find(text).unwrap(), [0..6, 7..12, 13..16]);
        assert_eq!(Redactor::new(&rules).mask(text).unwrap(), "$1 $1 $1 ABA");
        assert_eq!(
            rules.find("").unwrap(),
            Vec::<std::ops::Range<usize>>::new()
        );
        let error = Matcher::regex("[").unwrap_err();
        assert!(matches!(error, Error::InvalidRegex { .. }));
        let source = std::error::Error::source(&error).unwrap();
        assert!(source.is::<regex::Error>());
    }

    #[test]
    fn regex_rules_select_capture_group_one() {
        let rules = Rules::new([(
            Matcher::regex(r"nstok:([0-9a-f]{12})").unwrap(),
            Replacement::mask("{{NS_TOKEN_...}}"),
        )]);
        assert_eq!(rules.find("nstok:0123456789ab").unwrap(), vec![6..18]);
        assert_eq!(
            Redactor::new(&rules).mask("nstok:0123456789ab").unwrap(),
            "nstok:{{NS_TOKEN_...}}"
        );

        let whole = Rules::new([(
            Matcher::regex(r"nstok:[0-9a-f]{12}").unwrap(),
            Replacement::mask("X"),
        )]);
        assert_eq!(whole.find("nstok:0123456789ab").unwrap(), vec![0..18]);
    }

    #[test]
    fn handles_every_chunk_boundary() {
        let rules = Rules::new([
            (Matcher::literal("secret"), replacement()),
            (Matcher::literal("privé"), replacement()),
        ]);
        let mut redactor = Redactor::new(&rules);
        let masked = redactor.mask("secretprivé").unwrap().into_owned();
        let map = redactor.finish();
        let truncated = "{{SECRET_001122|";
        let input = format!("α<<<{masked}末 {truncated}");
        let expected = format!("α<<<secretprivé末 {truncated}");
        for boundary in input
            .char_indices()
            .map(|(index, _)| index)
            .chain([input.len()])
        {
            let output = map.restore_split(&input, boundary);
            assert_eq!(output, expected, "split at {boundary}");
        }
        let mut restorer = map.restorer();
        assert_eq!(restorer.push("prefix {{SECRET_"), "prefix ");
        assert_eq!(restorer.finish(), "{{SECRET_");
        assert!(matches!(
            map.restore("plain text"),
            Cow::Borrowed("plain text")
        ));
    }

    #[test]
    fn validates_template_slots_and_delimiters() {
        for pattern in [
            "<masked>", "<{{}}>", "<{}", "{>", "<}", "dead{>", "<}END", "{}{}",
        ] {
            assert!(
                matches!(
                    Replacement::template(pattern, [Slot::base32(8)]),
                    Err(Error::InvalidTemplate { .. })
                ),
                "{pattern}"
            );
        }
        assert!(matches!(
            Replacement::template("{}", [Slot::base16(8), Slot::digits(4)]),
            Err(Error::InvalidTemplate { .. })
        ));

        for (pattern, open, close) in [
            ("{{SECRET_{}}}", "{SECRET_", "}"),
            ("{{{{SECRET_{}}}}}", "{{SECRET_", "}}"),
        ] {
            let replacement = Replacement::template(pattern, [Slot::base32(8)]).unwrap();
            let rules = Rules::new([(Matcher::literal("private"), replacement)]);
            let masked = Redactor::new(&rules).mask("private").unwrap().into_owned();
            let slot = masked
                .strip_prefix(open)
                .and_then(|rest| rest.strip_suffix(close))
                .unwrap_or_else(|| panic!("{pattern} rendered {masked}"));
            assert_eq!(slot.len(), 8, "{pattern} rendered {masked}");
        }
    }

    #[test]
    fn restores_custom_templates_across_chunks() {
        for (prefix, suffix) in [
            (r#"<redacted data=""#, r#""/>"#),
            ("[MASK(", ")]"),
            ("｜", "｜"),
        ] {
            let pattern = format!("{prefix}{{}}{suffix}");
            let rules = Rules::new([(
                Matcher::literal("privé"),
                Replacement::template(&pattern, [Slot::base16(12)]).unwrap(),
            )]);
            let mut redactor = Redactor::new(&rules);
            let masked = redactor.mask("privé").unwrap().into_owned();
            let map = redactor.finish();
            let hex = masked
                .strip_prefix(prefix)
                .unwrap()
                .strip_suffix(suffix)
                .unwrap();
            assert_eq!(hex.len(), 12);
            assert!(hex.bytes().all(|byte| byte.is_ascii_hexdigit()));
            assert_eq!(ReplacementMap::default().restore(&masked), masked);

            let broken = format!("{prefix}bad");
            let input = format!("α{broken}{masked}{masked}末");
            let expected = format!("α{broken}privéprivé末");
            for boundary in input
                .char_indices()
                .map(|(offset, _)| offset)
                .chain([input.len()])
            {
                let output = map.restore_split(&input, boundary);
                assert_eq!(output, expected, "{pattern} split at {boundary}");
            }
            let mut restorer = map.restorer();
            let mut output = String::new();
            for character in input.chars() {
                output.push_str(&restorer.push(character.encode_utf8(&mut [0; 4])));
            }
            output.push_str(&restorer.finish());
            assert_eq!(output, expected);
        }
    }
}
