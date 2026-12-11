use std::{fmt, sync::Arc};

use crate::{Error, Slot, replacement_template::ReplacementTemplate};

/// Determines whether a rule replaces matched text or blocks masking.
#[derive(Clone)]
pub struct Replacement(ReplacementKind);

#[derive(Clone)]
enum ReplacementKind {
    Block,
    Literal(String),
    Template {
        template: Arc<ReplacementTemplate>,
        reversible: bool,
    },
}

impl fmt::Debug for Replacement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            ReplacementKind::Block => f.write_str("Block"),
            ReplacementKind::Literal(_) => f.debug_tuple("Literal").finish_non_exhaustive(),
            ReplacementKind::Template {
                template,
                reversible,
            } => f
                .debug_struct("Template")
                .field("template", template)
                .field("reversible", reversible)
                .finish(),
        }
    }
}

impl Replacement {
    /// Stops masking with [`Error::Blocked`] whenever the rule matches.
    #[must_use]
    pub const fn block() -> Self {
        Self(ReplacementKind::Block)
    }

    /// Creates a permanent literal replacement for matched text.
    ///
    /// The redactor rejects collisions with issued reversible replacements by default.
    /// A fallback configured with [`crate::Redactor::with_fallback`] remains permanent.
    #[must_use]
    pub fn mask(replacement: impl Into<String>) -> Self {
        Self(ReplacementKind::Literal(replacement.into()))
    }

    /// Creates a reversible replacement with a positional Python-style template.
    ///
    /// Each `{}` consumes one slot in order. Literal braces use doubled braces,
    /// as in Python format strings. Call [`Self::permanent`] to record the
    /// generated replacement as non-restorable.
    ///
    /// # Errors
    /// Returns an error for malformed templates or invalid slots.
    pub fn template(
        pattern: &str,
        slots: impl IntoIterator<Item = Slot>,
    ) -> Result<Self, Error> {
        ReplacementTemplate::compile(pattern, slots)
            .map(|template| Self::from_template(template, true))
    }

    /// Creates a reversible marker replacement for one detector kind.
    ///
    /// The emitted form is `{{KIND_abcdefgh}}` with eight lowercase Base32
    /// characters derived from the matched value. Call [`Self::permanent`] to
    /// make the marker non-restorable.
    ///
    /// # Errors
    /// Returns an error if `kind` is empty or contains characters other than
    /// ASCII uppercase letters and underscores.
    pub fn marker(kind: &str) -> Result<Self, Error> {
        ReplacementTemplate::marker(kind).map(|template| Self::from_template(template, true))
    }

    /// Marks a template or marker replacement as permanent (non-restorable).
    ///
    /// Has no effect on [`Self::mask`] or [`Self::block`].
    #[must_use]
    pub const fn permanent(mut self) -> Self {
        if let ReplacementKind::Template { reversible, .. } = &mut self.0 {
            *reversible = false;
        }
        self
    }

    fn from_template(template: ReplacementTemplate, reversible: bool) -> Self {
        Self(ReplacementKind::Template {
            template: Arc::new(template),
            reversible,
        })
    }

    pub(crate) const fn is_block(&self) -> bool {
        matches!(self.0, ReplacementKind::Block)
    }

    pub(crate) fn as_template(&self) -> Option<(&ReplacementTemplate, bool)> {
        match &self.0 {
            ReplacementKind::Template {
                template,
                reversible,
            } => Some((template, *reversible)),
            _ => None,
        }
    }

    pub(crate) fn literal_replacement(&self) -> Option<&str> {
        match &self.0 {
            ReplacementKind::Literal(replacement) => Some(replacement),
            _ => None,
        }
    }
}
