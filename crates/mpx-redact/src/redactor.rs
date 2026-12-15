use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    fmt,
    ops::Range,
};

use hmac::{Hmac, KeyInit, Mac};
use sha2::{Digest, Sha256, digest::Update};

use crate::{
    Error, Replacement, ReplacementMap, Rules,
    exposed_outputs::ExposedOutputs,
    prepared_aliases::{PreparedAliases, has_reserved_alias},
    replacement_map::{Table, Undo},
    replacement_template::{ReplacementTemplate, contains_replacement, is_alias, joins_value},
    reserved_filter::ReservedFilter,
    rules::{self, RuleMatch},
};

const DERIVATION_CONTEXT: &[u8] = b"mpx-redact/v1\0";
const RESERVED_FILTER_THRESHOLD: usize = 128;

/// Masks text for one exchange and produces an immutable [`ReplacementMap`].
///
/// Call [`Self::reserve`] on every field of a multi-field exchange before calling
/// [`Self::mask`], then call [`Self::finish`] to drop all reservation buffers and
/// obtain the [`ReplacementMap`] for restoration.
pub struct Redactor<'a> {
    rules: &'a Rules,
    hmac: Option<Hmac<Sha256>>,
    scope: Vec<u8>,
    fallback: Option<Replacement>,
    reserved: HashSet<String>,
    /// Masked outputs whose originals are in `reserved`.
    exposed: ExposedOutputs,
    reserved_filter: Option<ReservedFilter>,
    table: Table,
}

impl fmt::Debug for Redactor<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Redactor").finish_non_exhaustive()
    }
}

impl<'a> Redactor<'a> {
    /// Creates a redactor bound to `rules`. Collisions fail with
    /// [`Error::ReplacementUnavailable`] unless [`Self::with_fallback`] is set.
    #[must_use]
    pub fn new(rules: &'a Rules) -> Self {
        let mut redactor = Self {
            rules,
            hmac: None,
            scope: Vec::new(),
            fallback: None,
            reserved: HashSet::new(),
            exposed: ExposedOutputs::default(),
            reserved_filter: None,
            table: Table::default(),
        };
        for literal in rules.literal_replacements() {
            redactor.reserve(literal);
        }
        redactor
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

    /// Records an original field for collision checks.
    ///
    /// Call this on every original field before masking a multi-field exchange.
    pub fn reserve(&mut self, text: &str) {
        if !self.reserved.contains(text) {
            self.reserved.insert(text.to_owned());
            if let Some(filter) = &mut self.reserved_filter {
                filter.insert(text);
            }
        }
    }

    /// Reserve a field that must pass through unchanged, such as a resource URL.
    ///
    /// # Errors
    /// Returns [`Error::Blocked`] for any unallowlisted match, including one
    /// that would normally be masked. Detector failures propagate unchanged.
    pub fn reserve_unmasked(&mut self, text: &str) -> Result<(), Error> {
        if !self.rules.find_matches(text)?.is_empty() {
            return Err(Error::Blocked);
        }
        self.reserve(text);
        Ok(())
    }

    /// Masks matches from the configured rules, borrowing `text` when nothing matched.
    ///
    /// Reserves `text` if it was not already reserved. The masked output is
    /// verified to restore unambiguously (with permanent masks kept) and is
    /// reserved so later replacements cannot appear in it.
    ///
    /// # Errors
    /// Returns an error if detection fails, a blocking rule matches, or a
    /// replacement cannot be applied without ambiguity.
    pub fn mask<'t>(&mut self, text: &'t str) -> Result<Cow<'t, str>, Error> {
        self.reserve(text);
        let spans = self.rules.find_matches(text)?;
        self.replace(text, &spans)
    }

    /// Finishes masking, drops all reservation buffers, and returns the
    /// immutable [`ReplacementMap`] for restoration and auditing.
    #[must_use]
    pub fn finish(self) -> ReplacementMap {
        ReplacementMap::from_table(self.table)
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
        spans: &[RuleMatch<'_>],
    ) -> Result<Cow<'t, str>, Error> {
        if spans.iter().any(|matched| matched.replacement.is_block()) {
            return Err(Error::Blocked);
        }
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
        match self.replace_with(text, spans, false) {
            Err(Error::ReplacementUnavailable { .. }) if self.fallback.is_some() => {
                self.replace_with(text, spans, true)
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
                            pending.record(value, candidate, template, reversible, &self.table);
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
        let mut undo = Undo::default();
        self.commit(pending, &mut undo);
        if !self.restores(&output, restorable) {
            self.table.rollback(undo);
            return Err(unavailable(
                last_match.map_or("", |matched| rule_pattern(matched.replacement)),
            ));
        }
        self.reserve_output(text, &output, replaced);
        Ok(output)
    }

    fn reserve_output(&mut self, original: &str, output: &str, replaced: Vec<Range<usize>>) {
        if !self.reserved.contains(original) {
            self.reserve(output);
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
    fn restores(&self, output: &str, restorable: &[(Range<usize>, &str)]) -> bool {
        if self.table.is_empty() {
            return true;
        }
        let restored = self.table.restore(output);
        let mut rest = restored.as_ref();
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
        self.table.extend_aliases(aliases, undo);
        for (prefix, entries) in markers {
            self.table.extend_markers(entries, &prefix, undo);
        }
        self.table.extend_permanent(pending.permanent, undo);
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
            has_reserved_alias(&self.reserved, &self.exposed, candidate)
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
            .or_else(|| self.table.get(replacement));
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
                .chain(self.table.permanent_values())
                .any(|permanent| contains_replacement(permanent, replacement, framed))
    }

    fn permanent_available(&self, replacement: &str, pending: &PendingReplacements) -> bool {
        !pending
            .reversible
            .keys()
            .map(String::as_str)
            .chain(self.table.entries.keys().map(String::as_str))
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
        existing: &Table,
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
        Replacement::marker("SECRET").unwrap()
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
        let alias = |literal| Replacement::template("{}", [Slot::literal(literal)]).unwrap();
        let rules = Rules::new([
            (Matcher::literal("0"), alias("P")),
            (Matcher::literal("6"), replacement()),
            (Matcher::literal("1"), alias("cedar")),
            (Matcher::literal("2"), Replacement::mask("[n]")),
            (Matcher::literal("9"), Replacement::mask("[m]")),
        ]);
        let mut redactor = Redactor::new(&rules);
        assert_eq!(redactor.mask("0 9").unwrap(), "P [m]");
        // Every match adds a mapping before the check rejects the exposed "P".
        assert!(matches!(
            redactor.mask("P6 1 2 9"),
            Err(Error::ReplacementUnavailable { .. })
        ));
        // Later masks see the reverted table.
        assert_eq!(redactor.mask("1 9").unwrap(), "cedar [m]");
        let map = redactor.finish();
        assert_eq!(map.restore("cedar {{SECRET_x}} P"), "1 {{SECRET_x}} 0");
        assert_eq!(
            forward(&map),
            vec![
                ("0".to_owned(), "P".to_owned()),
                ("1".to_owned(), "cedar".to_owned()),
                ("9".to_owned(), "[m]".to_owned()),
            ]
        );
    }

    #[test]
    fn aliases_avoid_text_exposed_by_earlier_outputs() {
        let rules = Rules::new([
            (Matcher::literal("secret"), replacement()),
            (
                Matcher::literal("h"),
                Replacement::template("{}", [Slot::literal("0")]).unwrap(),
            ),
        ]);
        let mut redactor = Redactor::new(&rules).with_fallback(replacement());
        redactor.reserve("secret0");
        redactor.reserve("h");
        let first = redactor.mask("secret0").unwrap().into_owned();
        let second = redactor.mask("h").unwrap().into_owned();
        let map = redactor.finish();
        assert_ne!(second, "0", "the first output exposes a bounded \"0\"");
        assert_eq!(map.restore(&first), "secret0");
        assert_eq!(map.restore(&second), "h");
    }

    #[test]
    fn reserved_filter_tracks_existing_and_new_reservations() {
        let alias = |text| Replacement::template("{}", [Slot::literal(text)]).unwrap();
        let rules = Rules::new([
            (
                Matcher::literal("secret"),
                Replacement::template("|{}|", [Slot::literal("x")]).unwrap(),
            ),
            (Matcher::literal("alpha"), alias("pine")),
            (Matcher::literal("beta"), alias("maple")),
            (Matcher::literal("gamma"), alias("cedar")),
        ]);
        let mut redactor = Redactor::new(&rules).with_fallback(replacement());
        assert_eq!(redactor.mask("pinesecret").unwrap(), "pine|x|");
        assert!(redactor.reserved_filter.is_none());

        for index in 0..RESERVED_FILTER_THRESHOLD {
            redactor.reserve(&format!("field-{index}"));
        }
        assert_ne!(redactor.mask("alpha").unwrap(), "pine");
        assert!(redactor.reserved_filter.is_some());

        assert_eq!(redactor.mask("maplesecret").unwrap(), "maple|x|");
        assert_ne!(redactor.mask("beta").unwrap(), "maple");
        redactor.reserve("cedar");
        assert_ne!(redactor.mask("gamma").unwrap(), "cedar");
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
    fn streams_aliases_as_soon_as_they_diverge() {
        let rules = Rules::new([
            (
                Matcher::literal("first"),
                Replacement::template("{}", [Slot::literal("cèdre")]).unwrap(),
            ),
            (
                Matcher::literal("second"),
                Replacement::template("{}", [Slot::literal("cèdre.maple")]).unwrap(),
            ),
            (
                Matcher::literal("fourth"),
                Replacement::template(".{}!", [Slot::literal("maple")]).unwrap(),
            ),
        ]);
        let mut redactor = Redactor::new(&rules);
        redactor.mask("first second fourth").unwrap();
        let map = redactor.finish();

        let mut restorer = map.restorer();
        assert_eq!(restorer.push("hello cè"), "hello ");
        assert_eq!(restorer.push("X"), "cèX");
        assert_eq!(restorer.push("."), "");
        assert_eq!(restorer.push("cèdre "), ".cèdre ");
        assert_eq!(restorer.push("cèdre"), "");
        assert_eq!(restorer.push(".ma"), "");
        assert_eq!(restorer.push("ple!"), "firstfourth");
        assert_eq!(restorer.push(" cèdre.ma"), " ");
        assert_eq!(restorer.finish(), "cèdre.ma");
    }

    #[test]
    fn unframed_aliases_next_to_value_text_use_the_fallback_marker() {
        let words = Slot::wordlist(["cedar"]).unwrap();
        let rules = Rules::new([(
            Matcher::literal("alice"),
            Replacement::template("{}", [words]).unwrap(),
        )]);
        let mut redactor = Redactor::new(&rules).with_fallback(replacement());
        let masked = redactor.mask("alice_x and alice").unwrap().into_owned();
        let (fallback, rest) = masked.split_once("_x and ").unwrap();
        assert!(fallback.starts_with("{{SECRET_"), "{masked:?}");
        assert_eq!(rest, "cedar");
        assert_eq!(redactor.finish().restore(&masked), "alice_x and alice");
    }
}
