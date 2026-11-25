use std::{collections::HashMap, ops::Range};

use crate::replacement_template::bounded;

/// Bytes past a replacement's own length that a window covers on each side:
/// the two characters that decide whether an alias joins adjacent value text.
const BOUNDARY_BYTES: usize = 2 * char::MAX.len_utf8();

/// Masked outputs reserved for collision checks, keyed by output text.
///
/// Each output's original is reserved too. Away from its replacements an
/// output repeats that original, along with the characters that decide value
/// boundaries, so a match found there is also found in the original. Alias
/// and marker searches therefore only scan windows around the replacements.
#[derive(Default)]
pub(crate) struct ExposedOutputs(HashMap<String, Vec<Range<usize>>>);

impl ExposedOutputs {
    /// Records `output` with its replacement ranges and reports whether it was new.
    ///
    /// The caller guarantees the original text is reserved for as long as
    /// `output` is. An output already present needs no other windows: the
    /// original it was first recorded with covers the rest of the text.
    pub(crate) fn insert(&mut self, output: &str, replaced: Vec<Range<usize>>) -> bool {
        if self.0.contains_key(output) {
            return false;
        }
        self.0.insert(output.to_owned(), replaced);
        true
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Full output texts, for searches that need every position.
    pub(crate) fn texts(&self) -> impl Iterator<Item = &str> {
        self.0.keys().map(String::as_str)
    }

    /// Byte ranges of each output that contain every occurrence of a pattern
    /// of at most `max_len` bytes whose surroundings differ from the original.
    ///
    /// Ranges are on character boundaries, merged per output, and paired with
    /// the full output so value boundaries can be checked in context.
    pub(crate) fn windows(&self, max_len: usize) -> impl Iterator<Item = (&str, Range<usize>)> {
        let reach = max_len.saturating_add(BOUNDARY_BYTES);
        self.0.iter().flat_map(move |(text, replaced)| {
            let window = move |range: &Range<usize>| {
                text.floor_char_boundary(range.start.saturating_sub(reach))
                    ..text.ceil_char_boundary(range.end.saturating_add(reach))
            };
            let mut ranges = replaced.iter().map(window).peekable();
            std::iter::from_fn(move || {
                let mut merged = ranges.next()?;
                // Replacements are in output order, so windows only grow rightwards.
                while let Some(next) = ranges.next_if(|next| next.start <= merged.end) {
                    merged.end = merged.end.max(next.end);
                }
                Some((text.as_str(), merged))
            })
        })
    }

    /// Whether an output contains `marker` where its original might not.
    pub(crate) fn contains(&self, marker: &str) -> bool {
        self.windows(marker.len())
            .any(|(text, window)| text[window].contains(marker))
    }

    /// Whether an output contains a bounded `alias` where its original might not.
    pub(crate) fn contains_alias(&self, alias: &str) -> bool {
        self.windows(alias.len()).any(|(text, window)| {
            let slice = &text[window.clone()];
            slice.match_indices(alias).any(|(start, _)| {
                let start = window.start + start;
                bounded(text, start..start + alias.len())
            })
        })
    }
}
