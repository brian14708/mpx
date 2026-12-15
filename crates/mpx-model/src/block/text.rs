//! Visible text, annotation sources and Unicode spans.

use crate::{Extensions, Protocol};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Half-open Unicode scalar offsets in visible text, independent of UTF-8 byte width.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextSpan {
    /// Inclusive start.
    pub start: usize,
    /// Exclusive end.
    pub end: usize,
}

impl TextSpan {
    const fn fits(self, length: usize) -> bool {
        self.start <= self.end && self.end <= length
    }

    /// Slice by scalar offsets. Invalid or out-of-bounds spans are rejected.
    #[must_use]
    pub fn slice(self, text: &str) -> Option<&str> {
        let offset = |n| {
            text.char_indices()
                .map(|(i, _)| i)
                .chain([text.len()])
                .nth(n)
        };
        text.get(offset(self.start)?..offset(self.end)?)
    }
}

/// Source of a citation or grounding annotation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnnotationSource {
    /// Web resource.
    Url(String),
    /// Provider-hosted file.
    File(String),
    /// Position in the document list.
    Document(u64),
    /// Provider-specific citation without a portable identifier.
    Native,
}

/// An annotation attached to a text block by a provider.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextAnnotation {
    /// Protocol that supplied the annotation.
    pub protocol: Protocol,
    /// Position in the text block's annotation list, when supplied.
    pub index: Option<usize>,
    /// Referenced source.
    pub source: AnnotationSource,
    /// Half-open scalar offsets into the associated visible text.
    pub span: Option<TextSpan>,
    /// Remaining annotation fields from the provider.
    pub fields: Map<String, Value>,
}

impl TextAnnotation {
    /// A citation with a typed source and no positional information.
    #[must_use]
    pub fn new(protocol: Protocol, source: AnnotationSource) -> Self {
        Self {
            protocol,
            source,
            span: None,
            index: None,
            fields: Map::new(),
        }
    }

    /// Defer bounds checking until the associated text is complete.
    #[must_use]
    pub const fn with_span(mut self, span: TextSpan) -> Self {
        self.span = Some(span);
        self
    }

    /// A streamed index identifies a citation even when earlier ones are missing.
    pub fn insert_into(self, annotations: &mut Vec<Self>) {
        if let Some(index) = self.index
            && let Some(old) = annotations.iter_mut().find(|a| a.index == Some(index))
        {
            *old = self;
        } else {
            annotations.push(self);
            annotations.sort_by_key(|a| a.index.unwrap_or(usize::MAX));
        }
    }
}

/// Visible text with independently editable citations.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize)]
pub struct TextBlock {
    /// Visible text.
    pub(crate) text: String,
    /// Citations in source order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) annotations: Vec<TextAnnotation>,
    /// Other fields carried with this text.
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

impl TextBlock {
    /// Constructs plain text.
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            ..Self::default()
        }
    }

    /// Whether this text can be flattened or joined without losing metadata.
    #[must_use]
    pub fn is_plain(&self) -> bool {
        self.annotations.is_empty() && self.extensions.is_empty()
    }
}

/// An annotation range that falls outside its associated text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("annotations[{index}] has invalid scalar range {start}..{end} for {length} characters")]
pub struct InvalidSpan {
    /// Position in the annotation array.
    pub index: usize,
    /// Inclusive start.
    pub start: usize,
    /// Exclusive end.
    pub end: usize,
    /// Unicode scalar count of the associated text.
    pub length: usize,
}

impl TextBlock {
    /// Borrow the exact visible text.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Citations in source order.
    #[must_use]
    pub fn annotations(&self) -> &[TextAnnotation] {
        &self.annotations
    }

    /// Retain additional provider fields.
    #[must_use]
    pub fn with_extensions(mut self, extensions: Extensions) -> Self {
        self.extensions = extensions;
        self
    }

    /// Consume the block without copying its text or annotations.
    #[must_use]
    pub fn into_parts(self) -> (String, Vec<TextAnnotation>, Extensions) {
        (self.text, self.annotations, self.extensions)
    }

    /// Keep citations that satisfy the predicate, preserving validated positions.
    pub fn retain_annotations(&mut self, keep: impl FnMut(&TextAnnotation) -> bool) {
        self.annotations.retain(keep);
    }

    /// Replace all annotations after checking their half-open Unicode ranges.
    ///
    /// # Errors
    /// Returns the first invalid span and leaves the existing annotations unchanged.
    pub fn set_annotations(
        &mut self,
        mut annotations: Vec<TextAnnotation>,
    ) -> Result<(), InvalidSpan> {
        self.take_annotations(&mut annotations)
    }

    /// Move a pending annotation list into the block once its text is complete.
    /// On failure both the block and the pending list remain unchanged.
    ///
    /// # Errors
    /// Returns the first span that falls outside the current text.
    pub fn take_annotations(
        &mut self,
        pending: &mut Vec<TextAnnotation>,
    ) -> Result<(), InvalidSpan> {
        Self::check_spans(&self.text, pending)?;
        self.annotations = std::mem::take(pending);
        Ok(())
    }

    /// Change text and explicitly discard positions if the text changes.
    /// Citation sources and unpositioned metadata are preserved.
    pub fn edit_clearing_spans<T>(&mut self, edit: impl FnOnce(&mut String) -> T) -> T {
        let before = self
            .annotations
            .iter()
            .any(|a| a.span.is_some())
            .then(|| self.text.clone());
        let result = edit(&mut self.text);
        if before.is_some_and(|old| old != self.text) {
            for annotation in &mut self.annotations {
                annotation.span = None;
            }
        }
        result
    }

    /// Transform citation metadata without changing source positions.
    ///
    /// # Errors
    /// Stops at the first error from the callback. Earlier edits remain in place.
    pub fn edit_annotations<E>(
        &mut self,
        mut edit: impl FnMut(&mut AnnotationSource, &mut Map<String, Value>) -> Result<(), E>,
    ) -> Result<(), E> {
        for annotation in &mut self.annotations {
            edit(&mut annotation.source, &mut annotation.fields)?;
        }
        Ok(())
    }

    /// Attach citations to completed text, clearing only out-of-range positions.
    /// All sources and other metadata survive. For strict validation, use
    /// [`Self::set_annotations`] instead.
    #[must_use]
    pub fn with_annotations_clearing_invalid_spans(
        mut self,
        annotations: Vec<TextAnnotation>,
    ) -> Self {
        self.annotations = annotations;
        let _ = self.clear_invalid_spans();
        self
    }

    pub(crate) fn clear_invalid_spans(&mut self) -> Option<InvalidSpan> {
        let invalid = Self::check_spans(&self.text, &self.annotations).err()?;
        for annotation in &mut self.annotations[invalid.index..] {
            annotation.span = annotation.span.filter(|span| span.fits(invalid.length));
        }
        Some(invalid)
    }

    fn check_spans(text: &str, annotations: &[TextAnnotation]) -> Result<(), InvalidSpan> {
        let mut length = None;
        for (index, annotation) in annotations.iter().enumerate() {
            let Some(span) = annotation.span else {
                continue;
            };
            let length = *length.get_or_insert_with(|| text.chars().count());
            if !span.fits(length) {
                return Err(InvalidSpan {
                    index,
                    start: span.start,
                    end: span.end,
                    length,
                });
            }
        }
        Ok(())
    }
}

impl<'de> Deserialize<'de> for TextBlock {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Fields {
            text: String,
            #[serde(default)]
            annotations: Vec<TextAnnotation>,
            #[serde(default)]
            extensions: Extensions,
        }
        let fields = Fields::deserialize(d)?;
        let mut block = Self::new(fields.text).with_extensions(fields.extensions);
        block
            .set_annotations(fields.annotations)
            .map_err(serde::de::Error::custom)?;
        Ok(block)
    }
}
