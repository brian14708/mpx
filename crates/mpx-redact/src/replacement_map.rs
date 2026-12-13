use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
    fmt,
    ops::Bound::{Excluded, Unbounded},
    sync::{Arc, OnceLock},
};

use crate::{
    JsonRestorer, Restorer, alias_trie::AliasTrie, replacement_template::is_alias, restorer,
};

/// The immutable replacements emitted during an exchange, paired with their originals.
///
/// Use [`Self::restore`] for complete strings or [`Self::restorer`] for
/// streaming text chunks. Forward lookups include permanent masks; reverse
/// lookups include reversible markers and aliases.
#[derive(Clone, Default)]
pub struct ReplacementMap(Arc<FrozenTable>);

#[derive(Default)]
struct FrozenTable {
    table: Table,
    alias_trie: OnceLock<Arc<AliasTrie>>,
}

#[derive(Default)]
pub(crate) struct Table {
    pub(crate) entries: BTreeMap<String, String>,
    pub(crate) permanent: BTreeMap<String, BTreeSet<String>>,
    pub(crate) index: RestorationIndex,
}

#[derive(Clone)]
pub(crate) struct RestorationIndex {
    pub(crate) alias_lengths: Option<(usize, usize)>,
    pub(crate) marker_lengths: BTreeSet<usize>,
    pub(crate) marker_prefix: Option<String>,
    pub(crate) marker_start_bytes: Vec<u8>,
    pub(crate) marker_start_table: [bool; 256],
}

impl Default for RestorationIndex {
    fn default() -> Self {
        Self {
            alias_lengths: None,
            marker_lengths: BTreeSet::new(),
            marker_prefix: None,
            marker_start_bytes: Vec::new(),
            marker_start_table: [false; 256],
        }
    }
}

/// What one commit added to a [`Table`], so a failed commit can be reverted
/// without cloning the whole table.
#[derive(Default)]
pub(crate) struct Undo {
    entries: Vec<String>,
    permanent: Vec<(String, String)>,
    index: Option<RestorationIndex>,
}

impl Undo {
    fn save_index(&mut self, index: &RestorationIndex) {
        if self.index.is_none() {
            self.index = Some(index.clone());
        }
    }
}

impl Table {
    pub(crate) fn get(&self, replacement: &str) -> Option<&str> {
        self.entries.get(replacement).map(String::as_str)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(crate) fn permanent_values(&self) -> impl Iterator<Item = &str> {
        self.permanent.values().flatten().map(String::as_str)
    }

    pub(crate) fn has_longer_with_prefix(&self, prefix: &str) -> bool {
        self.entries
            .range::<str, _>((Excluded(prefix), Unbounded))
            .next()
            .is_some_and(|(replacement, _)| replacement.starts_with(prefix))
    }

    pub(crate) fn restore<'a>(&self, text: &'a str) -> Cow<'a, str> {
        restorer::restore_complete(self, text)
    }

    pub(crate) fn extend_permanent(
        &mut self,
        entries: BTreeMap<String, BTreeSet<String>>,
        undo: &mut Undo,
    ) {
        for (original, values) in entries {
            let issued = self.permanent.entry(original.clone()).or_default();
            for value in values {
                if issued.insert(value.clone()) {
                    undo.permanent.push((original.clone(), value));
                }
            }
        }
    }

    pub(crate) fn extend_markers(
        &mut self,
        entries: BTreeMap<String, String>,
        marker_prefix: &str,
        undo: &mut Undo,
    ) {
        if entries.is_empty() {
            return;
        }
        undo.save_index(&self.index);
        undo.entries.extend(entries.keys().cloned());
        let had_markers = !self.index.marker_lengths.is_empty();
        for replacement in entries.keys() {
            self.index.marker_lengths.insert(replacement.len());
        }
        if !had_markers {
            self.index.marker_prefix = Some(marker_prefix.to_owned());
        } else if self.index.marker_prefix.as_deref() != Some(marker_prefix) {
            self.index.marker_prefix = None;
        }
        if let Some(&first_byte) = marker_prefix.as_bytes().first()
            && !self.index.marker_start_table[usize::from(first_byte)]
        {
            self.index.marker_start_table[usize::from(first_byte)] = true;
            self.index.marker_start_bytes.push(first_byte);
        }
        self.entries.extend(entries);
    }

    pub(crate) fn extend_aliases(&mut self, entries: BTreeMap<String, String>, undo: &mut Undo) {
        if entries.is_empty() {
            return;
        }
        undo.save_index(&self.index);
        undo.entries.extend(entries.keys().cloned());
        for replacement in entries.keys() {
            let length = replacement.len();
            self.index.alias_lengths = Some(
                self.index
                    .alias_lengths
                    .map_or((length, length), |(min, max)| {
                        (min.min(length), max.max(length))
                    }),
            );
        }
        self.entries.extend(entries);
    }

    pub(crate) fn rollback(&mut self, undo: Undo) {
        for replacement in &undo.entries {
            self.entries.remove(replacement);
        }
        for (original, value) in &undo.permanent {
            if let Some(issued) = self.permanent.get_mut(original) {
                issued.remove(value);
                if issued.is_empty() {
                    self.permanent.remove(original);
                }
            }
        }
        if let Some(index) = undo.index {
            self.index = index;
        }
    }
}

impl fmt::Debug for ReplacementMap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReplacementMap")
            .field("entry_count", &self.0.table.entries.len())
            .finish_non_exhaustive()
    }
}

impl ReplacementMap {
    pub(crate) fn from_table(table: Table) -> Self {
        Self(Arc::new(FrozenTable {
            table,
            alias_trie: OnceLock::new(),
        }))
    }

    /// Restores issued replacements in complete text.
    ///
    /// Borrows `text` when no issued replacement is found.
    #[must_use]
    pub fn restore<'a>(&self, text: &'a str) -> Cow<'a, str> {
        self.0.table.restore(text)
    }

    /// Creates a streaming restorer for one logical text field.
    #[must_use]
    pub fn restorer(&self) -> Restorer {
        Restorer::new(self.clone())
    }

    /// Creates a streaming restorer for JSON text that restores string values
    /// while leaving object keys unchanged and preserving valid JSON escaping.
    #[must_use]
    pub fn json_restorer(&self) -> JsonRestorer {
        JsonRestorer::new(self.clone())
    }

    /// Looks up the original text for an exact emitted marker or alias.
    #[must_use]
    pub fn get(&self, replacement: &str) -> Option<&str> {
        self.0.table.get(replacement)
    }

    /// Returns the number of reversible pairs yielded by [`Self::entries`].
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.table.entries.len()
    }

    /// Returns whether no reversible replacements were recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.table.is_empty()
    }

    /// Iterates over the reversible `(replacement, original)` pairs sorted by replacement text.
    pub fn entries(&self) -> impl ExactSizeIterator<Item = (&str, &str)> {
        self.0
            .table
            .entries
            .iter()
            .map(|(replacement, original)| (replacement.as_str(), original.as_str()))
    }

    /// Iterates over distinct `(original, replacement)` pairs, including permanent masks.
    pub fn forward_entries(&self) -> impl Iterator<Item = (&str, &str)> {
        let permanent = self
            .0
            .table
            .permanent
            .iter()
            .flat_map(|(original, values)| {
                values
                    .iter()
                    .map(move |replacement| (original.as_str(), replacement.as_str()))
            });
        self.entries()
            .map(|(replacement, original)| (original, replacement))
            .chain(permanent)
    }

    #[cfg(test)]
    pub(crate) fn restore_split(&self, text: &str, at: usize) -> String {
        let mut restorer = self.restorer();
        restorer.push(&text[..at]) + &restorer.push(&text[at..]) + &restorer.finish()
    }

    pub(crate) fn table(&self) -> &Table {
        &self.0.table
    }

    pub(crate) fn alias_trie(&self) -> Arc<AliasTrie> {
        Arc::clone(self.0.alias_trie.get_or_init(|| {
            let aliases = self
                .0
                .table
                .entries
                .keys()
                .filter(|key| is_alias(key))
                .map(String::as_bytes);
            Arc::new(AliasTrie::new(aliases))
        }))
    }
}
