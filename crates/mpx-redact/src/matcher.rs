use std::{fmt, ops::Range, sync::Arc};

use regex::Regex;

use crate::Error;

type Detector = dyn Fn(&str) -> Result<Vec<Range<usize>>, Error> + Send + Sync;

/// Determines which spans a redaction rule matches.
#[derive(Clone)]
pub struct Matcher(MatcherKind);

#[derive(Clone)]
enum MatcherKind {
    Literal(String),
    Regex(Regex),
    Custom(Arc<Detector>),
}

impl fmt::Debug for Matcher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            MatcherKind::Literal(_) => f.debug_tuple("Literal").finish_non_exhaustive(),
            MatcherKind::Regex(_) => f.debug_tuple("Regex").finish_non_exhaustive(),
            MatcherKind::Custom(_) => f.write_str("Custom(..)"),
        }
    }
}

impl Matcher {
    /// Creates an exact, case-sensitive literal matcher. An empty literal matches no spans.
    #[must_use]
    pub fn literal(value: impl Into<String>) -> Self {
        Self(MatcherKind::Literal(value.into()))
    }

    /// Compiles a Rust regular expression.
    ///
    /// If the expression has a capture group, group 1 is selected; otherwise the
    /// full match is selected. Zero-width matches are ignored.
    ///
    /// # Errors
    /// Returns an error if the expression cannot compile.
    pub fn regex(pattern: &str) -> Result<Self, Error> {
        Regex::new(pattern)
            .map(Self::from_regex)
            .map_err(|source| Error::InvalidRegex { source })
    }

    /// Creates a custom detector over one field's UTF-8 text.
    pub fn custom(
        detector: impl Fn(&str) -> Result<Vec<Range<usize>>, Error> + Send + Sync + 'static,
    ) -> Self {
        Self(MatcherKind::Custom(Arc::new(detector)))
    }

    pub(crate) const fn from_regex(regex: Regex) -> Self {
        Self(MatcherKind::Regex(regex))
    }

    pub(crate) const fn as_literal(&self) -> Option<&str> {
        match &self.0 {
            MatcherKind::Literal(literal) => Some(literal.as_str()),
            _ => None,
        }
    }

    pub(crate) const fn as_regex(&self) -> Option<&Regex> {
        match &self.0 {
            MatcherKind::Regex(regex) => Some(regex),
            _ => None,
        }
    }

    pub(crate) fn find(&self, text: &str) -> Result<Vec<Range<usize>>, Error> {
        let mut matches = Vec::new();
        match &self.0 {
            MatcherKind::Literal(literal) => {
                let Some(first) = literal.chars().next() else {
                    return Ok(matches);
                };
                let mut cursor = 0;
                while let Some(offset) = text[cursor..].find(literal) {
                    let start = cursor + offset;
                    matches.push(start..start + literal.len());
                    cursor = start + first.len_utf8();
                }
            }
            MatcherKind::Regex(regex) => {
                if regex.captures_len() == 1 {
                    for matched in regex.find_iter(text).filter(|matched| !matched.is_empty()) {
                        matches.push(matched.range());
                    }
                } else {
                    for captures in regex.captures_iter(text) {
                        if let Some(selected) =
                            captures.get(1).filter(|selected| !selected.is_empty())
                        {
                            matches.push(selected.range());
                        }
                    }
                }
            }
            MatcherKind::Custom(detector) => return detector(text),
        }
        Ok(matches)
    }
}
