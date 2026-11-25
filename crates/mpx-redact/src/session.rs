use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    fmt,
    ops::Range,
};

use hmac::{Hmac, KeyInit, Mac};
use sha2::{Digest, Sha256, digest::Update};

use crate::{
    Error, Replacement, ReplacementMap, Restorer, Rules,
    exposed_outputs::ExposedOutputs,
    prepared_aliases::PreparedAliases,
    replacement_map::Undo,
    replacement_template::{ReplacementTemplate, contains_replacement, is_alias, joins_value},
    reserved_filter::ReservedFilter,
    rules::{self, RuleMatch},
};

const DERIVATION_CONTEXT: &[u8] = b"mpx-redact/v1\0";
const RESERVED_FILTER_THRESHOLD: usize = 128;

/// Masks text and keeps the replacements for one exchange. Rejects collisions by default.
#[derive(Default)]
pub struct RedactionSession {
    hmac: Option<Hmac<Sha256>>,
    scope: Vec<u8>,
    fallback: Option<Replacement>,
    reserved: HashSet<String>,
    /// Masked outputs whose originals are in `reserved`.
    exposed: ExposedOutputs,
    reserved_filter: Option<ReservedFilter>,
    replacements: ReplacementMap,
}

impl fmt::Debug for RedactionSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RedactionSession").finish_non_exhaustive()
    }
}

impl RedactionSession {
    /// Creates an exchange for explicitly configured masks.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Seeds generated aliases and markers with HMAC-SHA-256 using the supplied secret key.
    #[must_use]
    #[expect(clippy::missing_panics_doc, reason = "HMAC accepts keys of any length")]
    pub fn with_hmac_key(mut self, key: &[u8]) -> Self {
        self.hmac = Some(Hmac::new_from_slice(key).expect("HMAC accepts any key length"));
        self
    }

    /// Scopes keyed replacements to the supplied context.
    ///
    /// The scope is included in the versioned HMAC input and may be visible to
    /// the upstream provider. Keep the HMAC key secret.
    #[must_use]
    pub fn with_scope(mut self, scope: impl AsRef<[u8]>) -> Self {
        scope.as_ref().clone_into(&mut self.scope);
        self
    }

    /// Returns [`Error::ReplacementUnavailable`] on a collision. This is the default.
    #[must_use]
    pub fn with_strict(mut self) -> Self {
        self.fallback = None;
        self
    }

    /// Tries the supplied fallback when a replacement collides or an alias would
    /// join adjacent text. Fallbacks for permanent rules remain permanent.
    ///
    /// Choose a fallback that you expect to avoid collisions with original text
    /// and issued replacements. An unavailable fallback fails masking.
    #[must_use]
    pub fn with_fallback(mut self, fallback: Replacement) -> Self {
        self.fallback = Some(fallback);
        self
    }

    /// Returns a snapshot of the replacements issued so far.
    #[must_use]
    pub fn replacement_map(&self) -> ReplacementMap {
        self.replacements.clone()
    }

    /// Records an original field and literal replacements for collision checks.
    ///
    /// Call this on all original fields before masking a multi-field exchange.
    pub fn reserve_replacements_in(&mut self, text: &str, rules: &Rules) {
        self.reserve(text, rules.literal_replacements());
    }

    fn reserve<'a>(&mut self, text: &'a str, literals: impl IntoIterator<Item = &'a str>) {
        for value in std::iter::once(text).chain(literals) {
            if !self.reserved.contains(value) {
                self.reserved.insert(value.to_owned());
                if let Some(filter) = &mut self.reserved_filter {
                    filter.insert(value);
                }
            }
        }
    }

    /// Releases the original fields and masked outputs reserved for collision
    /// checks after masking.
    pub fn clear_reserved_replacements(&mut self) {
        self.reserved = HashSet::new();
        self.exposed = ExposedOutputs::default();
        self.reserved_filter = None;
    }

    /// Masks matches from the supplied rules.
    ///
    /// The masked output is checked to restore to the original, with permanent
    /// masks kept, and is reserved so later replacements cannot appear in it.
    /// If a replacement would combine with adjacent text into another issued
    /// replacement, the configured fallback is used for every match in the text.
    ///
    /// # Errors
    /// Returns an error if detection fails or a replacement cannot be applied,
    /// including [`Error::ReplacementUnavailable`] when the masked text would
    /// not restore unambiguously.
    pub fn mask(&mut self, text: &str, rules: &Rules) -> Result<String, Error> {
        self.reserve_replacements_in(text, rules);
        self.mask_reserved(text, rules)
    }

    /// Masks text whose replacements were already reserved.
    ///
    /// Use this after [`Self::reserve_replacements_in`] has seen every field of a
    /// multi-field exchange, to avoid scanning each field twice.
    ///
    /// # Errors
    /// Returns an error if detection fails or a replacement cannot be applied.
    pub fn mask_reserved(&mut self, text: &str, rules: &Rules) -> Result<String, Error> {
        self.mask_reserved_cow(text, rules).map(Cow::into_owned)
    }

    /// Like [`Self::mask_reserved`], but borrows `text` when nothing matched.
    ///
    /// # Errors
    /// Returns an error if detection fails or a replacement cannot be applied.
    pub fn mask_reserved_cow<'t>(
        &mut self,
        text: &'t str,
        rules: &Rules,
    ) -> Result<Cow<'t, str>, Error> {
        self.replace(text, rules.try_find_matches(text, true)?)
    }

    /// Masks externally supplied UTF-8 byte ranges.
    ///
    /// The replacement mask must be supplied explicitly.
    ///
    /// # Errors
    /// Returns an error for invalid ranges or when the replacement blocks masking
    /// or cannot be generated.
    pub fn mask_spans(
        &mut self,
        text: &str,
        spans: &[Range<usize>],
        replacement: &Replacement,
    ) -> Result<String, Error> {
        let spans = rules::masked_spans(text, spans, replacement)?;
        self.reserve(text, replacement.literal_replacement());
        self.replace(text, spans).map(Cow::into_owned)
    }

    /// Restores issued replacements in complete text.
    #[must_use]
    pub fn restore(&self, text: &str) -> String {
        self.restorer().restore(text)
    }

    /// Restores `text` as two chunks split at byte `at`.
    #[cfg(test)]
    pub(crate) fn restore_split(&self, text: &str, at: usize) -> String {
        let mut restorer = self.restorer();
        restorer.push(&text[..at]) + &restorer.push(&text[at..]) + &restorer.finish()
    }

    /// Creates a restorer for one field using the replacements issued so far.
    #[must_use]
    pub fn restorer(&self) -> Restorer {
        Restorer::new(self.replacement_map())
    }

    /// Derives the base seed for `value`, shared by every template.
    ///
    /// The base seed feeds slot 0 directly, so a single-slot template costs one
    /// keyed hash per value.
    fn replacement_seed(&self, value: &str) -> [u8; 32] {
        self.hmac.clone().map_or_else(
            || {
                let mut hash = Sha256::new();
                feed_seed(&mut hash, &self.scope, value);
                hash.finalize().into()
            },
            |mut hmac| {
                feed_seed(&mut hmac, &self.scope, value);
                hmac.finalize().into_bytes().into()
            },
        )
    }

    fn replace<'t>(
        &mut self,
        text: &'t str,
        spans: Vec<RuleMatch<'_>>,
    ) -> Result<Cow<'t, str>, Error> {
        if spans.iter().any(|matched| matched.replacement.is_block()) {
            return Err(Error::Blocked);
        }
        let spans = rules::merge_matches(spans)?;
        // Unmatched text is the caller's reserved original, which masking cannot make ambiguous.
        if spans.is_empty() {
            return Ok(Cow::Borrowed(text));
        }
        if self.reserved_filter.is_none() && self.reserved.len() >= RESERVED_FILTER_THRESHOLD {
            let originals = self.reserved.iter().map(String::as_str);
            self.reserved_filter = Some(ReservedFilter::new(originals.chain(self.exposed.texts())));
        }
        // A replacement that combines with adjacent text into another issued
        // replacement is retried with the fallback for every match in the text.
        match self.replace_with(text, &spans, false) {
            Err(Error::ReplacementUnavailable { .. }) if self.fallback.is_some() => {
                self.replace_with(text, &spans, true)
            }
            result => result,
        }
        .map(Cow::Owned)
    }

    fn replace_with(
        &mut self,
        text: &str,
        spans: &[RuleMatch<'_>],
        force_fallback: bool,
    ) -> Result<String, Error> {
        let mut aliases = PreparedAliases::new(
            text,
            spans,
            &self.reserved,
            &self.exposed,
            self.reserved_filter.as_ref(),
            |value| self.replacement_seed(value),
        )?;
        let mut pending = PendingReplacements::default();
        let mut markers = ReservedMarkerSearch::new(&self.reserved, &self.exposed);
        let mut replacement = String::new();
        let mut slot = String::new();
        // Output ranges of reversible replacements, with the values they restore to.
        let mut restorable: Vec<(Range<usize>, &str)> = Vec::new();
        let mut replaced = Vec::with_capacity(spans.len());
        let output = rules::replace_matches(text, spans, |output, matched, next| {
            let value = &text[matched.span.clone()];
            let after = &text[matched.span.end..];
            let mut fallback = self.fallback.as_ref();
            let forced = if force_fallback {
                fallback.take()
            } else {
                None
            };
            let mut is_primary = forced.is_none();
            let mut current = forced.unwrap_or(matched.replacement);
            let mut seed = None;
            loop {
                let rejected = if let Some(literal) = current.literal_replacement() {
                    if self.permanent_available(literal, &pending) {
                        replaced.push(output.len()..output.len() + literal.len());
                        output.push_str(literal);
                        pending.record_permanent(value, literal);
                        return Ok(());
                    }
                    literal
                } else {
                    let (template, reversible) = current.as_template().ok_or(Error::Blocked)?;
                    let reversible = reversible
                        && (is_primary
                            || matched
                                .replacement
                                .as_template()
                                .is_some_and(|(_, reversible)| reversible));
                    let framed = template.framed();
                    let is_alias = reversible && !framed;
                    let prepared = (is_primary && is_alias).then(|| aliases.next()).flatten();
                    // A reversible alias must stay separate from adjacent value text.
                    let positioned = !is_alias
                        || !(joins_value(output.chars().rev())
                            || joins_value(after.chars())
                            || next.is_some_and(|start| {
                                start <= matched.span.end + usize::from(after.starts_with('.'))
                            }));
                    if positioned {
                        let (candidate, reserved_collision) = if is_primary && is_alias {
                            let alias = prepared.ok_or_else(|| unavailable(template.pattern()))?;
                            (alias.text, Some(alias.collides))
                        } else {
                            let seed = seed.get_or_insert_with(|| self.replacement_seed(value));
                            if !template.generate(seed, &mut replacement, &mut slot) {
                                return Err(unavailable(template.pattern()));
                            }
                            (replacement.as_str(), None)
                        };
                        let available = if reversible {
                            self.available(candidate, value, framed, &pending, || {
                                reserved_collision.unwrap_or_else(|| {
                                    self.reserved_contains(candidate, template, &mut markers)
                                })
                            })
                        } else {
                            self.permanent_available(candidate, &pending)
                        };
                        if available {
                            let range = output.len()..output.len() + candidate.len();
                            if reversible {
                                restorable.push((range.clone(), value));
                            }
                            replaced.push(range);
                            output.push_str(candidate);
                            pending.record(
                                value,
                                candidate,
                                template,
                                reversible,
                                &self.replacements,
                            );
                            return Ok(());
                        }
                    }
                    template.pattern()
                };
                current = fallback.take().ok_or_else(|| unavailable(rejected))?;
                is_primary = false;
            }
        })?;
        self.commit_checked(text, output, pending, &restorable, replaced, spans.last())
    }

    /// Commits `pending` unless `output` would restore unmatched text, then
    /// reserves `output` so later aliases cannot match text it exposed.
    fn commit_checked(
        &mut self,
        text: &str,
        output: String,
        pending: PendingReplacements,
        restorable: &[(Range<usize>, &str)],
        replaced: Vec<Range<usize>>,
        last_match: Option<&RuleMatch<'_>>,
    ) -> Result<String, Error> {
        // Record what the commit adds rather than cloning the table, so a
        // failed check costs only the additions to revert.
        let mut undo = Undo::default();
        self.commit(pending, &mut undo);
        if !self.restores(&output, restorable) {
            self.replacements.rollback(undo);
            return Err(unavailable(
                last_match.map_or("", |matched| rule_pattern(matched.replacement)),
            ));
        }
        self.reserve_output(text, &output, replaced);
        Ok(output)
    }

    fn reserve_output(&mut self, original: &str, output: &str, replaced: Vec<Range<usize>>) {
        if !self.reserved.contains(original) {
            self.reserve(output, None);
            return;
        }
        if self.reserved.contains(output) || !self.exposed.insert(output, replaced) {
            return;
        }
        if let Some(filter) = &mut self.reserved_filter {
            filter.insert(output);
        }
    }

    /// Whether restoring `output` yields only the reversible values it was masked from.
    ///
    /// Masking can expose unmatched text that equals an issued replacement: a
    /// framed marker can bound a neighboring alias, and a marker that starts with
    /// the text before it can overlap an earlier match.
    fn restores(&self, output: &str, restorable: &[(Range<usize>, &str)]) -> bool {
        if self.replacements.is_empty() {
            return true;
        }
        let restored = self.restorer().restore(output);
        // Compare against the output with each restorable range replaced by
        // its value, one piece at a time.
        let mut rest = restored.as_str();
        let mut cursor = 0;
        for (range, value) in restorable {
            let Some(after) = rest
                .strip_prefix(&output[cursor..range.start])
                .and_then(|after| after.strip_prefix(value))
            else {
                return false;
            };
            rest = after;
            cursor = range.end;
        }
        rest == &output[cursor..]
    }

    fn commit(&mut self, pending: PendingReplacements, undo: &mut Undo) {
        let mut aliases = BTreeMap::new();
        let mut markers = BTreeMap::<String, BTreeMap<String, String>>::new();
        for (replacement, pending) in pending.reversible {
            if let Some(prefix) = pending.marker_prefix {
                markers
                    .entry(prefix)
                    .or_default()
                    .insert(replacement, pending.original);
            } else {
                aliases.insert(replacement, pending.original);
            }
        }
        self.replacements.extend_aliases(aliases, undo);
        for (prefix, entries) in markers {
            self.replacements.extend_markers(entries, &prefix, undo);
        }
        self.replacements.extend_permanent(pending.permanent, undo);
    }

    /// Whether a reserved text contains `candidate`, with value boundaries
    /// unless `template` is framed.
    fn reserved_contains<'t>(
        &self,
        candidate: &str,
        template: &'t ReplacementTemplate,
        markers: &mut ReservedMarkerSearch<'_, 't>,
    ) -> bool {
        if self
            .reserved_filter
            .as_ref()
            .is_some_and(|filter| !filter.may_contain(candidate))
        {
            return false;
        }
        if template.framed() {
            markers.contains(candidate, template)
        } else {
            self.reserved
                .iter()
                .any(|text| contains_replacement(text, candidate, false))
                || self.exposed.contains_alias(candidate)
        }
    }

    fn available(
        &self,
        replacement: &str,
        value: &str,
        framed: bool,
        pending: &PendingReplacements,
        reserved_collision: impl FnOnce() -> bool,
    ) -> bool {
        let original = pending
            .reversible
            .get(replacement)
            .map(|entry| entry.original.as_str())
            .or_else(|| self.replacements.get(replacement));
        if let Some(original) = original {
            return original == value;
        }
        !reserved_collision()
            && !self
                .fallback
                .as_ref()
                .and_then(Replacement::literal_replacement)
                .into_iter()
                .chain(pending.permanent.values().flatten().map(String::as_str))
                .chain(self.replacements.permanent_values())
                .any(|permanent| contains_replacement(permanent, replacement, framed))
    }

    fn permanent_available(&self, replacement: &str, pending: &PendingReplacements) -> bool {
        !pending
            .reversible
            .keys()
            .map(String::as_str)
            .chain(self.replacements.entries().map(|(issued, _)| issued))
            .any(|issued| contains_replacement(replacement, issued, !is_alias(issued)))
    }
}

struct ReservedMarkerSearch<'text, 'template> {
    texts: &'text HashSet<String>,
    exposed: &'text ExposedOutputs,
    markers: HashMap<&'template str, ReservedMarkers<'text>>,
    searched_marker: bool,
}

impl<'text, 'template> ReservedMarkerSearch<'text, 'template> {
    fn new(texts: &'text HashSet<String>, exposed: &'text ExposedOutputs) -> Self {
        Self {
            texts,
            exposed,
            markers: HashMap::new(),
            searched_marker: false,
        }
    }

    fn contains(&mut self, replacement: &str, template: &'template ReplacementTemplate) -> bool {
        if !self.searched_marker {
            self.searched_marker = true;
            return self.texts.iter().any(|text| text.contains(replacement))
                || self.exposed.contains(replacement);
        }
        let prefix = template.prefix.as_str();
        let markers = self.markers.entry(prefix).or_insert_with(|| {
            let texts = self.texts.iter().map(String::as_str);
            ReservedMarkers::new(texts.chain(self.exposed.texts()), prefix, replacement.len())
        });
        markers.contains(replacement)
    }
}

struct ReservedMarkers<'a> {
    width: usize,
    starts: Vec<&'a str>,
    windows: HashSet<&'a str>,
}

impl<'a> ReservedMarkers<'a> {
    fn new(texts: impl Iterator<Item = &'a str>, prefix: &str, width: usize) -> Self {
        let first = prefix.chars().next().expect("framed template has a prefix");
        let starts: Vec<_> = texts
            // Check each possible start to include overlapping prefixes.
            .flat_map(|text| text.match_indices(first).map(|(start, _)| &text[start..]))
            .filter(|text| text.starts_with(prefix))
            .collect();
        let windows = starts.iter().filter_map(|text| text.get(..width)).collect();
        Self {
            width,
            starts,
            windows,
        }
    }

    fn contains(&self, replacement: &str) -> bool {
        if replacement.len() == self.width {
            self.windows.contains(replacement)
        } else {
            // Custom slots can render different widths. Reuse the prefix positions.
            self.starts.iter().any(|text| text.starts_with(replacement))
        }
    }
}

fn feed_seed(hash: &mut impl Update, scope: &[u8], value: &str) {
    hash.update(DERIVATION_CONTEXT);
    for field in [scope, value.as_bytes()] {
        hash.update(&(field.len() as u64).to_be_bytes());
        hash.update(field);
    }
}

fn rule_pattern(rule: &Replacement) -> &str {
    rule.literal_replacement()
        .or_else(|| rule.as_template().map(|(template, _)| template.pattern()))
        .unwrap_or_default()
}

fn unavailable(template: &str) -> Error {
    Error::ReplacementUnavailable {
        template: template.to_owned(),
    }
}

struct PendingReplacement {
    original: String,
    marker_prefix: Option<String>,
}

#[derive(Default)]
struct PendingReplacements {
    reversible: BTreeMap<String, PendingReplacement>,
    permanent: BTreeMap<String, BTreeSet<String>>,
}

impl PendingReplacements {
    fn record(
        &mut self,
        value: &str,
        replacement: &str,
        template: &ReplacementTemplate,
        reversible: bool,
        existing: &ReplacementMap,
    ) {
        if !reversible {
            self.record_permanent(value, replacement);
        } else if existing.get(replacement).is_none() && !self.reversible.contains_key(replacement)
        {
            self.reversible.insert(
                replacement.to_owned(),
                PendingReplacement {
                    original: value.to_owned(),
                    marker_prefix: template.framed().then(|| template.prefix.clone()),
                },
            );
        }
    }

    fn record_permanent(&mut self, original: &str, replacement: &str) {
        self.permanent
            .entry(original.to_owned())
            .or_default()
            .insert(replacement.to_owned());
    }
}

#[cfg(test)]
mod tests {
    use crate::{Matcher, Replacement, Slot};

    use super::*;

    fn replacement() -> Replacement {
        Replacement::kind("SECRET").unwrap()
    }

    #[test]
    fn masking_that_exposes_an_issued_alias_fails_without_new_mappings() {
        let alias = Replacement::template("{}", &[Slot::literal("P")]).unwrap();
        let mut session = RedactionSession::new();
        session
            .mask("0", &Rules::new([(Matcher::literal("0"), alias)]))
            .unwrap();
        let before = session.replacement_map().forward_entries().count();
        let hex = Replacement::template("|{}|", &[Slot::base16(8)]).unwrap();
        // The marker for "6" would leave "P" bounded, so it would restore as "0".
        assert!(matches!(
            session.mask("P6", &Rules::new([(Matcher::literal("6"), hex)])),
            Err(Error::ReplacementUnavailable { .. })
        ));
        assert_eq!(session.replacement_map().forward_entries().count(), before);
    }

    #[test]
    fn markers_that_overlap_the_text_before_them_fail() {
        let marker = Replacement::template("#{}#", &[Slot::literal("x")]).unwrap();
        let mut session = RedactionSession::new();
        // "#x" + "#x#" would restore the earlier "#x#" that starts in original text.
        let text = "#xsecret";
        let span = 2..text.len();
        let result = session.mask_spans(text, std::slice::from_ref(&span), &marker);
        assert!(
            matches!(result, Err(Error::ReplacementUnavailable { .. })),
            "{result:?}"
        );
        assert!(session.replacement_map().is_empty());
    }

    #[test]
    fn aliases_avoid_text_exposed_by_earlier_outputs() {
        let rules = Rules::new([
            (Matcher::literal("secret"), replacement()),
            (
                Matcher::literal("h"),
                Replacement::template("{}", &[Slot::literal("0")]).unwrap(),
            ),
        ]);
        let mut session = RedactionSession::new().with_fallback(replacement());
        session.reserve_replacements_in("secret0", &rules);
        session.reserve_replacements_in("h", &rules);
        let first = session.mask_reserved("secret0", &rules).unwrap();
        let second = session.mask_reserved("h", &rules).unwrap();
        assert_ne!(second, "0", "the first output exposes a bounded \"0\"");
        assert_eq!(session.restore(&first), "secret0");
        assert_eq!(session.restore(&second), "h");
    }

    #[test]
    fn batched_reserved_aliases_fall_back_or_fail_strictly() {
        let rules = Rules::new([
            (
                Matcher::literal("first"),
                Replacement::template("{}", &[Slot::literal("cèdre")]).unwrap(),
            ),
            (
                Matcher::literal("second"),
                Replacement::template("{}", &[Slot::literal("maple")]).unwrap(),
            ),
        ]);
        let input = "second first first";
        let mut exchange = RedactionSession::new().with_fallback(replacement());
        exchange.reserve_replacements_in("cèdre and maple.leaf", &rules);
        let masked = exchange.mask(input, &rules).unwrap();
        let words: Vec<_> = masked.split_whitespace().collect();
        assert_eq!(words[0], "maple");
        assert!(words[1].starts_with("{{SECRET_"));
        assert_eq!(words[1], words[2]);
        assert_eq!(exchange.replacement_map().len(), 2);
        for (split, _) in masked.char_indices() {
            assert_eq!(exchange.restore_split(&masked, split), input);
        }

        let mut strict = RedactionSession::default();
        strict.reserve_replacements_in("cèdre and maple.leaf", &rules);
        assert!(matches!(
            strict.mask(input, &rules),
            Err(Error::ReplacementUnavailable { template }) if template == "{}"
        ));
        assert!(strict.replacement_map().is_empty());
    }

    #[test]
    fn batched_aliases_keep_the_first_original_and_reuse_its_mapping() {
        let alias = Replacement::template("{}", &[Slot::literal("cedar")]).unwrap();
        let rules = Rules::new([
            (Matcher::literal("first"), alias.clone()),
            (Matcher::literal("second"), alias),
            (
                Matcher::literal("third"),
                Replacement::template("{}", &[Slot::literal("maple")]).unwrap(),
            ),
        ]);
        let text = "first second first third";
        let mut exchange = RedactionSession::new().with_fallback(replacement());
        let masked = exchange.mask(text, &rules).unwrap();
        let words: Vec<_> = masked.split_whitespace().collect();
        assert_eq!(words[0], "cedar");
        assert!(words[1].starts_with("{{SECRET_"));
        assert_eq!(words[0], words[2]);
        assert_eq!(words[3], "maple");
        assert_eq!(exchange.restore(&masked), text);

        exchange.reserve_replacements_in("cedar", &rules);
        assert_eq!(exchange.mask("first third", &rules).unwrap(), "cedar maple");
        assert_eq!(exchange.replacement_map().len(), 3);

        let mut strict = RedactionSession::new()
            .with_fallback(replacement())
            .with_strict();
        assert!(matches!(
            strict.mask(text, &rules),
            Err(Error::ReplacementUnavailable { template }) if template == "{}"
        ));
        assert!(strict.replacement_map().is_empty());
    }

    #[test]
    fn masking_cannot_expose_literal_text_as_an_issued_alias() {
        let alias = Replacement::template("{}", &[Slot::literal("P")]).unwrap();
        let zero = Rules::new([(Matcher::literal("0"), alias.clone())]);
        let six = Rules::new([(Matcher::literal("6"), replacement())]);
        let both = Rules::new([
            (Matcher::literal("0"), alias),
            (Matcher::literal("6"), replacement()),
        ]);

        // An earlier alias makes the literal "P" in "P6" ambiguous once "6" is masked.
        let mut exchange = RedactionSession::new();
        assert_eq!(exchange.mask("0", &zero).unwrap(), "P");
        let before = exchange.replacement_map().len();
        for text in ["P6", "P.6", "6.P"] {
            assert!(matches!(
                exchange.mask(text, &six),
                Err(Error::ReplacementUnavailable { .. })
            ));
        }
        assert_eq!(exchange.replacement_map().len(), before);

        // A masked output also blocks a later alias.
        let mut exchange = RedactionSession::new().with_fallback(replacement());
        let masked = exchange.mask("P6", &six).unwrap();
        let alias = exchange.mask("0", &zero).unwrap();
        assert_ne!(alias, "P");
        assert_eq!(exchange.restore(&masked), "P6");

        // An alias issued by the same call falls back.
        let masked = RedactionSession::new()
            .with_fallback(replacement())
            .mask("0 P6", &both)
            .unwrap();
        assert!(!masked.starts_with("P "), "{masked}");
    }

    fn forward(map: &ReplacementMap) -> Vec<(String, String)> {
        let mut entries: Vec<_> = map
            .forward_entries()
            .map(|(original, replacement)| (original.to_owned(), replacement.to_owned()))
            .collect();
        entries.sort();
        entries
    }

    #[test]
    fn failed_check_reverts_every_kind_of_new_mapping() {
        let alias = |literal| Replacement::template("{}", &[Slot::literal(literal)]).unwrap();
        let mut session = RedactionSession::new();
        let issued = Rules::new([
            (Matcher::literal("0"), alias("P")),
            (Matcher::literal("9"), Replacement::mask("[m]")),
        ]);
        session.mask("0 9", &issued).unwrap();
        let before = forward(&session.replacement_map());
        let snapshot = session.replacement_map();
        let mut restorer = session.restorer();
        assert_eq!(restorer.push("P "), "0 ");
        // Every match adds a mapping before the check rejects the exposed "P".
        let rules = Rules::new([
            (Matcher::literal("6"), replacement()),
            (Matcher::literal("1"), alias("cedar")),
            (Matcher::literal("2"), Replacement::mask("[n]")),
            (Matcher::literal("9"), Replacement::mask("[o]")),
        ]);
        assert!(matches!(
            session.mask("P6 1 2 9", &rules),
            Err(Error::ReplacementUnavailable { .. })
        ));
        assert_eq!(forward(&session.replacement_map()), before);
        assert_eq!(forward(&snapshot), before);
        assert_eq!(restorer.push("cedar "), "cedar ");
        assert_eq!(
            session.restore("cedar {{SECRET_x}} P"),
            "cedar {{SECRET_x}} 0"
        );
        // Later masks see the reverted map.
        assert_eq!(session.mask("1 9", &rules).unwrap(), "cedar [o]");
        assert_eq!(session.restore("cedar P"), "1 0");
    }

    #[test]
    fn aliases_avoid_text_exposed_far_from_the_start_of_long_outputs() {
        let zero = Rules::new([(
            Matcher::literal("0"),
            Replacement::template("{}", &[Slot::literal("P")]).unwrap(),
        )]);
        let six = Rules::new([(Matcher::literal("6"), replacement())]);
        let padding = "word ".repeat(32);
        for exposing in ["P.6", "6.P", "P6", "末 P6"] {
            let text = format!("{padding}{exposing} {padding}");
            let mut session = RedactionSession::new().with_fallback(replacement());
            let masked = session.mask(&text, &six).unwrap();
            // A later alias "P" would be bounded by the marker that replaced "6".
            let alias = session.mask("0", &zero).unwrap();
            assert_ne!(alias, "P", "{exposing}");
            assert_eq!(session.restore(&masked), text);
            assert_eq!(session.restore(&alias), "0");
        }
    }

    #[test]
    fn markers_avoid_text_that_spans_an_earlier_replacement() {
        let pipe = |slot| Replacement::template("|{}|", &[slot]).unwrap();
        let padding = "word ".repeat(32);
        let text = format!("{padding}|b6 {padding}");
        let six = Rules::new([(Matcher::literal("6"), pipe(Slot::literal("x")))]);
        let zero = (Matcher::literal("0"), pipe(Slot::literal("b")));
        let one = (Matcher::literal("1"), pipe(Slot::literal("y")));
        // Through both the first search and the marker index of later candidates.
        for (field, rules) in [
            ("0", Rules::new([zero.clone()])),
            ("0 0", Rules::new([zero.clone()])),
            ("1 0", Rules::new([one, zero])),
        ] {
            let mut session = RedactionSession::new().with_fallback(replacement());
            let masked = session.mask(&text, &six).unwrap();
            assert!(masked.contains("|b|x|"), "{masked}");
            let output = session.mask(field, &rules).unwrap();
            assert!(!output.contains("|b|"), "{output}");
            assert_eq!(session.restore(&masked), text);
            assert_eq!(session.restore(&output), field);
        }
    }

    #[test]
    fn outputs_of_unreserved_fields_stay_reserved_in_full() {
        let zero = Rules::new([(
            Matcher::literal("0"),
            Replacement::template("{}", &[Slot::literal("P")]).unwrap(),
        )]);
        let six = Rules::new([(Matcher::literal("6"), replacement())]);
        let mut session = RedactionSession::new().with_fallback(replacement());
        // "P" is far from the replacement and only the output holds it.
        let text = format!("P {}6", "word ".repeat(32));
        let masked = session.mask_reserved(&text, &six).unwrap();
        assert_ne!(session.mask("0", &zero).unwrap(), "P");
        assert_eq!(session.restore(&masked), text);
    }

    #[test]
    fn reserved_filter_tracks_existing_and_new_reservations() {
        let alias = |text| Replacement::template("{}", &[Slot::literal(text)]).unwrap();
        let rules = Rules::new([
            (
                Matcher::literal("secret"),
                Replacement::template("|{}|", &[Slot::literal("x")]).unwrap(),
            ),
            (Matcher::literal("alpha"), alias("pine")),
            (Matcher::literal("beta"), alias("maple")),
            (Matcher::literal("gamma"), alias("cedar")),
        ]);
        let mut session = RedactionSession::new().with_fallback(replacement());
        assert_eq!(session.mask("pinesecret", &rules).unwrap(), "pine|x|");
        assert!(session.reserved_filter.is_none());

        for index in 0..RESERVED_FILTER_THRESHOLD {
            session.reserve_replacements_in(&format!("field-{index}"), &rules);
        }
        assert_ne!(session.mask("alpha", &rules).unwrap(), "pine");
        assert!(session.reserved_filter.is_some());

        assert_eq!(session.mask("maplesecret", &rules).unwrap(), "maple|x|");
        assert_ne!(session.mask("beta", &rules).unwrap(), "maple");
        session.reserve_replacements_in("cedar", &rules);
        assert_ne!(session.mask("gamma", &rules).unwrap(), "cedar");

        session.clear_reserved_replacements();
        assert_eq!(
            session.mask("alpha beta gamma", &rules).unwrap(),
            "pine maple cedar"
        );
    }

    #[test]
    fn reserved_marker_index_handles_overlapping_prefixes_and_variable_widths() {
        let texts = HashSet::from(["&&&a! &&末!".to_owned()]);
        let markers = ReservedMarkers::new(texts.iter().map(String::as_str), "&&", "&&a!".len());
        assert!(markers.contains("&&a!"));
        assert!(markers.contains("&&末!"));
        assert!(!markers.contains("&&b!"));
        assert!(!markers.contains("&&x末!"));
    }

    #[test]
    fn restores_only_replacements_issued_in_the_exchange() {
        let mut exchange = RedactionSession::new();
        let other = RedactionSession::new();
        let rules = Rules::new([(Matcher::literal("privé"), replacement())]);
        let token = exchange.mask("privé", &rules).unwrap();
        let repeated = exchange.mask("privé", &rules).unwrap();
        assert_eq!(token, repeated);
        assert_eq!(other.restore(&token), token);

        let unissued = "{}";
        let input = format!("{unissued}{token}{token}");
        for split in 0..=input.len() {
            let output = exchange.restore_split(&input, split);
            assert_eq!(output, format!("{unissued}privéprivé"));
        }
    }

    #[test]
    fn keeps_originals_distinct_when_replacements_collide() {
        let mut exchange = RedactionSession::new().with_fallback(replacement());
        let mask = Replacement::kind("CUSTOM").unwrap();
        let (template, _) = mask.as_template().unwrap();
        let mut old = String::new();
        let seed = exchange.replacement_seed("new");
        assert!(template.generate(&seed, &mut old, &mut String::new()));
        exchange.replacements.extend_markers(
            BTreeMap::from([(old.clone(), "old".to_owned())]),
            &template.prefix,
            &mut Undo::default(),
        );
        let spans = std::slice::from_ref(&(0..3));
        let new = exchange.mask_spans("new", spans, &mask).unwrap();
        assert!(new.starts_with("{{SECRET_"));
        assert_eq!(new, exchange.mask_spans("new", spans, &mask).unwrap());
        assert_eq!(exchange.restore(&format!("{old} {new}")), "old new");
    }

    #[test]
    fn strict_collision_leaves_no_partial_replacement_map() {
        let mask = Replacement::template("<{}>", &[Slot::number(0..=0)]).unwrap();
        let rules = Rules::new([
            (Matcher::literal("first"), mask.clone()),
            (Matcher::literal("second"), mask),
        ]);
        let original = "first second";
        let mut exchange = RedactionSession::new();
        assert!(matches!(
            exchange.mask(original, &rules),
            Err(Error::ReplacementUnavailable { template }) if template == "<{}>"
        ));
        assert_eq!(exchange.restore("<0>"), "<0>");
        assert!(exchange.replacement_map().is_empty());
        assert_eq!(exchange.mask("first", &rules).unwrap(), "<0>");
        assert_eq!(exchange.restore("<0>"), "first");
    }

    #[test]
    fn taken_fallback_markers_report_an_error() {
        let rules = Rules::new([(Matcher::literal("hunter2"), replacement())]);
        let marker = RedactionSession::new()
            .with_scope("s")
            .mask("hunter2", &rules)
            .unwrap();
        // History echoes the marker this value would get, bound to nothing here.
        let original = format!("earlier {marker} now hunter2");
        let mut exchange = RedactionSession::new()
            .with_scope("s")
            .with_fallback(replacement());
        assert!(matches!(
            exchange.mask(&original, &rules),
            Err(Error::ReplacementUnavailable { template }) if template == "{{SECRET_{}}}"
        ));
        assert!(exchange.replacement_map().is_empty());
        assert_eq!(exchange.restore(&original), original);
    }

    #[test]
    fn literal_mask_keeps_overlapping_text_out_of_the_restore_lookup() {
        let rules = Rules::new([
            (Matcher::literal("private"), replacement()),
            (Matcher::literal("vate-ID"), Replacement::mask("[removed]")),
        ]);
        let mut exchange = RedactionSession::new();
        let masked = exchange.mask("private-ID", &rules).unwrap();
        assert_eq!(masked, "[removed]");
        assert_eq!(exchange.restore(&masked), "[removed]");
        assert!(exchange.replacement_map().is_empty());
    }

    #[test]
    fn replacement_map_snapshots_share_the_lookup_and_keep_their_contents() {
        let words = Slot::wordlist(["cedar"]).unwrap();
        let rules = Rules::new([
            (Matcher::literal("private"), replacement()),
            (
                Matcher::literal("Nightjar"),
                Replacement::template("{}", &[words]).unwrap(),
            ),
        ]);
        let mut exchange = RedactionSession::new();
        let tag = exchange.mask("private", &rules).unwrap();
        let first_snapshot = exchange.replacement_map();
        let masked = exchange.mask("private, Nightjar, private", &rules).unwrap();
        assert_eq!(masked, format!("{tag}, cedar, {tag}"));
        let replacements = exchange.replacement_map();
        assert_eq!(replacements.len(), 2);
        assert_eq!(replacements.get(&tag), Some("private"));
        assert_eq!(replacements.get("cedar"), Some("Nightjar"));
        assert_eq!(exchange.restore(&masked), "private, Nightjar, private");
        assert_eq!(first_snapshot.len(), 1);
        assert_eq!(first_snapshot.get(&tag), Some("private"));
    }

    #[test]
    fn restores_exact_aliases_at_every_stream_boundary() {
        let words = Slot::wordlist(["cedar"]).unwrap();
        let rule = (
            Matcher::literal("alice@corp.test".to_owned()),
            Replacement::template("{}-{}@example.com", &[words.clone(), words]).unwrap(),
        );
        let rules = Rules::new([rule]);
        let mut exchange = RedactionSession::new();
        let alias = exchange.mask("alice@corp.test", &rules).unwrap();
        assert_eq!(alias, "cedar-cedar@example.com");
        assert_eq!(exchange.mask("alice@corp.test", &rules).unwrap(), alias);
        let text = format!("{alias}. ({alias}) x{alias} {alias}.other");
        for boundary in 0..=text.len() {
            let output = exchange.restore_split(&text, boundary);
            assert_eq!(
                output,
                format!("alice@corp.test. (alice@corp.test) x{alias} {alias}.other")
            );
        }
    }

    #[test]
    fn seeds_word_selection_with_the_exact_match_across_exchanges() {
        let words = Slot::wordlist(["cedar", "maple", "birch", "willow"]).unwrap();
        let mask = Replacement::template("{}-{}@example.com", &[words.clone(), words]).unwrap();
        let rules = Rules::new([
            (Matcher::literal("alice@corp.test"), mask.clone()),
            (Matcher::literal("charlie@corp.test"), mask),
        ]);
        for _ in 0..3 {
            let mut exchange = RedactionSession::new();
            let original = "alice@corp.test, charlie@corp.test";
            let masked = exchange.mask(original, &rules).unwrap();
            assert_eq!(masked, "willow-birch@example.com, maple-maple@example.com");
            assert_eq!(exchange.restore(&masked), original);
        }
    }

    #[test]
    fn streams_aliases_across_dots_and_overlong_values() {
        let rules = Rules::new([
            (
                Matcher::literal("first"),
                Replacement::template("{}", &[Slot::literal("cedar")]).unwrap(),
            ),
            (
                Matcher::literal("second"),
                Replacement::template("{}", &[Slot::literal("cedar.maple")]).unwrap(),
            ),
        ]);
        let mut session = RedactionSession::new();
        assert_eq!(
            session.mask("first second", &rules).unwrap(),
            "cedar cedar.maple"
        );

        let mut restorer = session.restorer();
        assert_eq!(restorer.push("cedar."), "");
        assert_eq!(restorer.push(""), "");
        assert_eq!(restorer.push("maple."), "");
        assert_eq!(restorer.push("suffix "), "cedar.maple.suffix ");
        assert_eq!(restorer.push("cedar."), "");
        assert_eq!(restorer.push(". cedar.maple!"), "first.. second!");
        assert_eq!(restorer.finish(), "");
    }

    #[test]
    fn streams_aliases_as_soon_as_they_diverge() {
        let rules = Rules::new([
            (
                Matcher::literal("first"),
                Replacement::template("{}", &[Slot::literal("cèdre")]).unwrap(),
            ),
            (
                Matcher::literal("second"),
                Replacement::template("{}", &[Slot::literal("cèdre.maple")]).unwrap(),
            ),
            (
                Matcher::literal("third"),
                Replacement::template("{}", &[Slot::literal("pine")]).unwrap(),
            ),
            (
                Matcher::literal("fourth"),
                Replacement::template(".{}!", &[Slot::literal("maple")]).unwrap(),
            ),
        ]);
        let mut session = RedactionSession::new();
        session.mask("first second fourth", &rules).unwrap();

        let mut restorer = session.restorer();
        assert_eq!(restorer.push("hello cè"), "hello ");
        assert_eq!(restorer.push("X"), "cèX");
        assert_eq!(restorer.push("."), "");
        assert_eq!(restorer.push("cèdre "), ".cèdre ");
        assert_eq!(restorer.push("cèdre"), "");
        assert_eq!(restorer.push(".ma"), "");
        assert_eq!(restorer.push("ple!"), "firstfourth");
        assert_eq!(restorer.push(" cèdre.ma"), " ");
        assert_eq!(restorer.finish(), "cèdre.ma");

        let mut snapshot = session.restorer();
        assert_eq!(snapshot.push("p"), "p");
        session.mask("third", &rules).unwrap();
        assert_eq!(snapshot.push("ine "), "ine ");
        let mut restorer = session.restorer();
        assert_eq!(restorer.push("p"), "");
        assert_eq!(restorer.push("ine "), "third ");
        assert_eq!(restorer.finish(), "");
    }

    #[test]
    fn mixes_named_lists_and_generated_slots_in_one_alias() {
        let rule = (
            Matcher::literal("ID-1234".to_owned()),
            Replacement::template(
                "{}-{}-{}-{}",
                &[
                    Slot::wordlist(["Mira"]).unwrap(),
                    Slot::digits(4),
                    Slot::number(1970..=2025),
                    Slot::base16(40),
                ],
            )
            .unwrap(),
        );
        let rules = Rules::new([rule]);
        let mut exchange = RedactionSession::new();
        let alias = exchange.mask("ID-1234", &rules).unwrap();
        let (digits, hex) = alias
            .strip_prefix("Mira-")
            .unwrap()
            .split_once('-')
            .unwrap();
        assert_eq!(digits.len(), 4);
        assert!(digits.bytes().all(|byte| byte.is_ascii_digit()));
        let (year, hex) = hex.split_once('-').unwrap();
        assert!((1970..=2025).contains(&year.parse::<u64>().unwrap()));
        assert_eq!(hex.len(), 40);
        assert!(hex.bytes().all(|byte| b"0123456789abcdef".contains(&byte)));
        let mut restorer = exchange.restorer();
        assert_eq!(restorer.push(&alias[..7]), "");
        assert_eq!(restorer.push(&alias[7..]), "");
        assert_eq!(restorer.finish(), "ID-1234");
        let mut other = RedactionSession::new();
        assert_eq!(other.mask("ID-1234", &rules).unwrap(), alias);
    }

    #[test]
    fn rejects_aliases_that_cannot_be_issued() {
        let words = Slot::wordlist(["cedar"]).unwrap();
        let rule = (
            Matcher::literal("alice@corp.test".to_owned()),
            Replacement::template("{}-{}@example.com", &[words.clone(), words]).unwrap(),
        );
        let rules = Rules::new([rule]);
        let mut exchange = RedactionSession::new();
        exchange.reserve_replacements_in("Use cedar-cedar@example.com.", &rules);
        assert!(matches!(
            exchange.mask("alice@corp.test", &rules),
            Err(Error::ReplacementUnavailable { .. })
        ));
        assert_eq!(
            exchange.restore("cedar-cedar@example.com"),
            "cedar-cedar@example.com"
        );

        let mut exchange = RedactionSession::new();
        assert!(matches!(
            exchange.mask("xalice@corp.test", &rules),
            Err(Error::ReplacementUnavailable { .. })
        ));
    }

    #[test]
    fn unframed_aliases_next_to_value_text_use_the_fallback_marker() {
        let words = Slot::wordlist(["cedar"]).unwrap();
        let rules = Rules::new([(
            Matcher::literal("alice"),
            Replacement::template("{}", &[words]).unwrap(),
        )]);
        let mut exchange = RedactionSession::new().with_fallback(replacement());
        let masked = exchange.mask("alice_x and alice", &rules).unwrap();
        let (fallback, rest) = masked.split_once("_x and ").unwrap();
        assert!(fallback.starts_with("{{SECRET_"), "{masked:?}");
        assert_eq!(rest, "cedar");
        assert_eq!(exchange.restore(&masked), "alice_x and alice");
    }
}
