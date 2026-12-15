use std::{
    cmp::Reverse,
    fmt,
    ops::Range,
    sync::{Arc, OnceLock},
};

use aho_corasick::AhoCorasick;
use regex::RegexSet;

use crate::{BuiltinKind, Error, Matcher, Replacement};

/// Reusable redaction rules.
///
/// A rule is supplied as a `(Matcher, Replacement)` tuple. Overlapping matches
/// are resolved deterministically: any matching [`Replacement::block`] rule
/// blocks masking; otherwise overlapping spans merge using the leftmost,
/// longest match (with earlier rules breaking ties).
///
/// Literal matchers are compiled into an Aho-Corasick automaton and regular
/// expressions into a `RegexSet` pre-filter on first use.
///
/// ~~~
/// use mpx_redact::{Matcher, Replacement, Rules, Slot};
///
/// let mask = Replacement::template("{}-{}@{}", [
///     Slot::wordlist(["ada", "mira"])?,
///     Slot::wordlist(["chen", "patel"])?,
///     Slot::wordlist(["example.com", "example.net"])?,
/// ])?;
/// let email = Matcher::regex(
///     r"[A-Za-z0-9_%+-]+(?:\.[A-Za-z0-9_%+-]+)*@(?:[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?\.)+[A-Za-z]{2,63}",
/// )?;
/// let rules = Rules::new([(email, mask)]);
/// assert_eq!(rules.find("Email person@example.net")?, [6..24]);
/// # Ok::<(), mpx_redact::Error>(())
/// ~~~
#[derive(Clone, Default)]
pub struct Rules {
    entries: Vec<(Matcher, Replacement)>,
    allow: Vec<Matcher>,
    compiled: Arc<OnceLock<CompiledRules>>,
}

struct CompiledRules {
    literals: Option<(AhoCorasick, Vec<usize>)>,
    fallback_literals: Vec<usize>,
    regexes: Option<(RegexSet, Vec<usize>)>,
    fallback_regexes: Vec<usize>,
    customs: Vec<usize>,
}

pub(crate) struct RuleMatch<'a> {
    pub(crate) span: Range<usize>,
    pub(crate) replacement: &'a Replacement,
}

impl fmt::Debug for Rules {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Rules")
            .field("rule_count", &self.entries.len())
            .field("allow_count", &self.allow.len())
            .finish_non_exhaustive()
    }
}

impl FromIterator<(Matcher, Replacement)> for Rules {
    fn from_iter<T: IntoIterator<Item = (Matcher, Replacement)>>(iter: T) -> Self {
        Self::new(iter)
    }
}

impl Extend<(Matcher, Replacement)> for Rules {
    fn extend<T: IntoIterator<Item = (Matcher, Replacement)>>(&mut self, iter: T) {
        self.entries.extend(iter);
        self.compiled = Arc::new(OnceLock::new());
    }
}

impl Rules {
    /// Collects rules in the order supplied.
    #[must_use]
    pub fn new(rules: impl IntoIterator<Item = (Matcher, Replacement)>) -> Self {
        Self {
            entries: rules.into_iter().collect(),
            allow: Vec::new(),
            compiled: Arc::new(OnceLock::new()),
        }
    }

    /// Creates the full built-in detector set with kind-specific redaction markers.
    ///
    /// # Panics
    /// The built-in marker template is a compile-time constant and cannot fail
    /// to compile unless the template implementation changes.
    #[must_use]
    pub fn builtin() -> Self {
        Self::new(crate::builtin_rules::rules())
    }

    /// Creates a built-in detector set containing only the specified `kinds`.
    #[must_use]
    pub fn builtin_only(kinds: impl IntoIterator<Item = BuiltinKind>) -> Self {
        Self::new(crate::builtin_rules::rules_for(kinds))
    }

    /// Appends one rule and returns the updated rule set.
    #[must_use]
    pub fn with(mut self, matcher: Matcher, replacement: Replacement) -> Self {
        self.entries.push((matcher, replacement));
        self.compiled = Arc::new(OnceLock::new());
        self
    }

    /// Adds an allowlist matcher. Any detected span fully contained within a
    /// span matched by an allowlist matcher is ignored.
    #[must_use]
    pub fn allow(mut self, matcher: Matcher) -> Self {
        self.allow.push(matcher);
        self
    }

    /// Returns the number of configured rules.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns whether no rules are configured.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(crate) fn literal_replacements(&self) -> impl Iterator<Item = &str> {
        self.entries
            .iter()
            .filter_map(|(_, replacement)| replacement.literal_replacement())
    }

    /// Finds merged UTF-8 byte ranges, ordered by start.
    ///
    /// # Errors
    /// Returns an error if a detector fails or returns an invalid span.
    pub fn find(&self, text: &str) -> Result<Vec<Range<usize>>, Error> {
        self.find_matches(text)
            .map(|matches| matches.into_iter().map(|matched| matched.span).collect())
    }

    fn compiled(&self) -> &CompiledRules {
        self.compiled
            .get_or_init(|| CompiledRules::build(&self.entries))
    }

    pub(crate) fn find_matches(&self, text: &str) -> Result<Vec<RuleMatch<'_>>, Error> {
        let compiled = self.compiled();
        let mut matches: Vec<(Range<usize>, usize)> = Vec::new();

        if let Some((automaton, rule_indices)) = &compiled.literals {
            for found in automaton.find_overlapping_iter(text) {
                let rule_idx = rule_indices[found.pattern().as_usize()];
                matches.push((found.start()..found.end(), rule_idx));
            }
        }

        for &rule_idx in &compiled.fallback_literals {
            for span in self.entries[rule_idx].0.find(text)? {
                matches.push((span, rule_idx));
            }
        }

        if let Some((set, rule_indices)) = &compiled.regexes {
            for pattern_idx in set.matches(text) {
                let rule_idx = rule_indices[pattern_idx];
                for span in self.entries[rule_idx].0.find(text)? {
                    matches.push((span, rule_idx));
                }
            }
        }

        for &rule_idx in &compiled.fallback_regexes {
            for span in self.entries[rule_idx].0.find(text)? {
                matches.push((span, rule_idx));
            }
        }

        for &rule_idx in &compiled.customs {
            for span in self.entries[rule_idx].0.find(text)? {
                if !valid_span(text, &span) {
                    return Err(Error::DetectorFailed {
                        message: "detector returned an invalid UTF-8 span".to_owned(),
                    });
                }
                matches.push((span, rule_idx));
            }
        }

        if !self.allow.is_empty() && !matches.is_empty() {
            let mut allowed = Vec::new();
            for matcher in &self.allow {
                for span in matcher.find(text)? {
                    if !valid_span(text, &span) {
                        return Err(Error::DetectorFailed {
                            message: "allowlist detector returned an invalid UTF-8 span".to_owned(),
                        });
                    }
                    allowed.push(span);
                }
            }
            if !allowed.is_empty() {
                matches.retain(|(span, _)| {
                    !allowed
                        .iter()
                        .any(|keep| keep.start <= span.start && span.end <= keep.end)
                });
            }
        }

        // Leftmost, longest wins; rule index breaks identical-span ties.
        matches.sort_unstable_by_key(|(span, rule_idx)| (span.start, Reverse(span.end), *rule_idx));
        matches.dedup_by(|next, current| {
            if next.0.start >= current.0.end {
                return false;
            }
            current.0.end = current.0.end.max(next.0.end);
            // A nested or overlapping block must still stop the whole request.
            if self.entries[next.1].1.is_block() {
                current.1 = next.1;
            }
            true
        });

        Ok(matches
            .into_iter()
            .map(|(span, rule_idx)| RuleMatch {
                span,
                replacement: &self.entries[rule_idx].1,
            })
            .collect())
    }
}

impl CompiledRules {
    fn build(rules: &[(Matcher, Replacement)]) -> Self {
        let mut literal_patterns = Vec::new();
        let mut literal_indices = Vec::new();
        let mut regex_patterns = Vec::new();
        let mut regex_indices = Vec::new();
        let mut customs = Vec::new();

        for (index, (matcher, _)) in rules.iter().enumerate() {
            if let Some(literal) = matcher.as_literal() {
                if !literal.is_empty() {
                    literal_patterns.push(literal);
                    literal_indices.push(index);
                }
            } else if let Some(regex) = matcher.as_regex() {
                regex_patterns.push(regex.as_str());
                regex_indices.push(index);
            } else {
                customs.push(index);
            }
        }

        let (literals, fallback_literals) = if literal_patterns.is_empty() {
            (None, Vec::new())
        } else if let Ok(automaton) = AhoCorasick::new(&literal_patterns) {
            (Some((automaton, literal_indices)), Vec::new())
        } else {
            (None, literal_indices)
        };

        let (regexes, fallback_regexes) = if regex_patterns.is_empty() {
            (None, Vec::new())
        } else if let Ok(set) = RegexSet::new(&regex_patterns) {
            (Some((set, regex_indices)), Vec::new())
        } else {
            (None, regex_indices)
        };

        Self {
            literals,
            fallback_literals,
            regexes,
            fallback_regexes,
            customs,
        }
    }
}

fn valid_span(text: &str, span: &Range<usize>) -> bool {
    !span.is_empty() && text.get(span.clone()).is_some()
}

pub(crate) fn replace_matches<'a>(
    text: &str,
    merged: &[RuleMatch<'a>],
    mut rewrite: impl FnMut(&mut String, &RuleMatch<'a>, Option<usize>) -> Result<(), Error>,
) -> Result<String, Error> {
    let mut spans = merged.iter().peekable();
    let mut output = String::with_capacity(text.len());
    let mut cursor = 0;
    while let Some(matched) = spans.next() {
        output.push_str(&text[cursor..matched.span.start]);
        cursor = matched.span.end;
        rewrite(
            &mut output,
            matched,
            spans.peek().map(|next| next.span.start),
        )?;
    }
    output.push_str(&text[cursor..]);
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn literal_rules_fall_back_without_the_automaton() {
        let mut rules = Rules::new([
            (Matcher::literal("secret"), Replacement::mask("A")),
            (Matcher::literal("éé"), Replacement::mask("B")),
        ]);
        let mut compiled = CompiledRules::build(&rules.entries);
        compiled.fallback_literals = compiled.literals.take().expect("literal automaton").1;
        rules.compiled = Arc::new(OnceLock::new());
        assert!(rules.compiled.set(compiled).is_ok());

        assert_eq!(rules.find("a secret ééé").unwrap(), [2..8, 9..15]);
    }
}
