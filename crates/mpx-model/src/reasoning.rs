//! Reasoning controls, output visibility and opaque replay data.

use bon::Builder;
use serde::{Deserialize, Serialize};

use serde_with::{DeserializeFromStr, SerializeDisplay};
use strum::{AsRefStr, Display, EnumString, IntoStaticStr, VariantArray};

use crate::{EnumToken, Extensions, Protocol};

/// Requested amount of model reasoning, in increasing order.
///
/// The declaration order defines distance when selecting a supported level.
/// Providers interpret their own wire labels.
#[non_exhaustive]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, VariantArray, IntoStaticStr, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
pub enum ReasoningEffort {
    /// Disable reasoning where supported.
    Off,
    /// Use the least reasoning the model supports.
    Minimal,
    /// Use a small amount of reasoning.
    Low,
    /// Use a moderate amount of reasoning.
    Medium,
    /// Use a large amount of reasoning.
    High,
    /// Use extra-high reasoning.
    #[serde(rename = "xhigh")]
    #[strum(to_string = "xhigh")]
    XHigh,
    /// Use the highest reasoning level.
    Max,
}

/// Requested presentation of model reasoning.
#[non_exhaustive]
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    AsRefStr,
    Display,
    EnumString,
    IntoStaticStr,
    SerializeDisplay,
    DeserializeFromStr,
)]
#[strum(serialize_all = "snake_case")]
pub enum ReasoningDisplay {
    /// Let the provider choose the presentation.
    Auto,
    /// Request a concise summary.
    Concise,
    /// Request a detailed summary.
    Detailed,
    /// Request a summary of the reasoning.
    Summarized,
    /// Request progress updates while the model is reasoning.
    Updates,
    /// Disable reasoning summaries.
    None,
}

/// Reasoning controls shared by the model APIs.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Builder, Serialize, Deserialize)]
pub struct ReasoningParams {
    /// How much reasoning to request from the model.
    #[builder(into)]
    pub effort: Option<EnumToken<ReasoningEffort>>,
    /// Whether and how the model should present its reasoning.
    #[builder(into)]
    pub summary: Option<EnumToken<ReasoningDisplay>>,
    /// Namespaced reasoning extensions (including `mpx.wire.<protocol>`).
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

impl ReasoningParams {
    /// Returns the recognized reasoning effort, if any.
    #[must_use]
    pub fn effort(&self) -> Option<ReasoningEffort> {
        self.effort.as_ref().and_then(EnumToken::value).copied()
    }

    /// Returns the recognized reasoning display mode, if any.
    #[must_use]
    pub fn summary(&self) -> Option<ReasoningDisplay> {
        self.summary.as_ref().and_then(EnumToken::value).copied()
    }
}

impl From<ReasoningEffort> for ReasoningParams {
    fn from(effort: ReasoningEffort) -> Self {
        Self::builder().effort(effort).build()
    }
}

/// Reasoning visibility and its optional payload.
///
/// A stored block uses a flat `visibility` discriminator with optional `text` and `summary`.
/// Only the visible variant accepts text or summaries.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ReasoningContent {
    /// Primary text and independently addressable summary parts.
    Visible {
        /// Raw thinking text.
        #[serde(default, skip_serializing_if = "String::is_empty")]
        text: String,
        /// Ordered summary parts.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        summary: Vec<ReasoningSummary>,
    },
    /// No visible payload was supplied.
    #[default]
    Omitted,
    /// The provider intentionally withheld the payload.
    Redacted,
}

impl ReasoningContent {
    /// Construct from the visible fields of a provider response.
    #[must_use]
    pub fn new(text: String, summary: Vec<ReasoningSummary>) -> Self {
        if text.is_empty() && summary.is_empty() {
            Self::Omitted
        } else {
            Self::Visible { text, summary }
        }
    }

    /// Visible fields, empty for omitted or redacted reasoning.
    #[must_use]
    pub fn parts(&self) -> (&str, &[ReasoningSummary]) {
        match self {
            Self::Visible { text, summary } => (text, summary),
            _ => ("", &[]),
        }
    }

    /// Open an omitted stream payload on its first delta, preserving redaction.
    pub fn open(&mut self) -> Option<(&mut String, &mut Vec<ReasoningSummary>)> {
        if matches!(self, Self::Omitted) {
            *self = Self::Visible {
                text: String::new(),
                summary: Vec::new(),
            };
        }
        match self {
            Self::Visible { text, summary } => Some((text, summary)),
            _ => None,
        }
    }

    /// Whether reasoning must stay hidden.
    #[must_use]
    pub const fn is_redacted(&self) -> bool {
        matches!(self, Self::Redacted)
    }
}

/// How an opaque reasoning payload may be replayed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SealKind {
    /// Signature for provider content.
    Signature,
    /// Encrypted reasoning item.
    EncryptedContent,
    /// Opaque payload of a redacted thinking block.
    RedactedContent,
    /// Provider-specific payload.
    Opaque,
}

/// A single summary part, including its own provider metadata.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ReasoningSummary {
    /// Summary text.
    pub text: String,
    /// Additional fields for replay.
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

impl From<String> for ReasoningSummary {
    fn from(text: String) -> Self {
        Self {
            text,
            extensions: Extensions::new(),
        }
    }
}

impl From<&str> for ReasoningSummary {
    fn from(text: &str) -> Self {
        text.to_owned().into()
    }
}

impl std::borrow::Borrow<str> for ReasoningSummary {
    fn borrow(&self) -> &str {
        &self.text
    }
}

/// Reasoning and its associated replay data.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ReasoningBlock {
    /// Visibility and actual reasoning payload.
    pub(crate) content: ReasoningContent,
    /// Opaque credential for replay.
    pub(crate) seal: Option<Box<ReasoningSeal>>,
    /// Additional fields for replay.
    pub extensions: Extensions,
}

/// A reasoning signature or encrypted reasoning payload.
///
/// The value is opaque. Its origin protocol controls whether it can be emitted
/// directly or needs to be carried in another protocol's opaque fields.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct ReasoningSeal {
    /// Protocol that created the opaque value.
    pub protocol: Protocol,
    /// Interpretation of the replay payload.
    pub kind: SealKind,
    /// Signature, `thoughtSignature`, or encrypted reasoning text.
    #[builder(into)]
    pub value: String,
    /// ID of the Responses reasoning item, when available for replay.
    pub item_id: Option<String>,
}

impl ReasoningSeal {
    /// Creates an opaque seal for `protocol`.
    pub fn new(protocol: Protocol, value: impl Into<String>) -> Self {
        Self {
            protocol,
            kind: match protocol {
                Protocol::Responses => SealKind::EncryptedContent,
                Protocol::ChatCompletions => SealKind::Opaque,
                _ => SealKind::Signature,
            },
            value: value.into(),
            item_id: None,
        }
    }
}

/// A forbidden combination of reasoning visibility and replay metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum InvalidReasoning {
    /// Redacted content cannot accompany visible reasoning.
    #[error("a redacted-content seal requires redacted reasoning")]
    RedactedSeal,
    /// Visible reasoning must have text or a summary part.
    #[error("visible reasoning requires text or a summary part")]
    Empty,
}

impl ReasoningBlock {
    /// Empty stream start or omitted reasoning.
    #[must_use]
    pub fn omitted() -> Self {
        Self::default()
    }

    /// Visible text, normalized to omitted if empty.
    pub fn visible(text: impl Into<String>) -> Self {
        Self::new(text, Vec::new())
    }

    /// Summary-only reasoning, normalized to omitted for zero parts.
    #[must_use]
    pub fn summarized(summary: Vec<ReasoningSummary>) -> Self {
        Self::new("", summary)
    }

    /// Combine text with independently editable summary parts.
    pub fn new(text: impl Into<String>, summary: Vec<ReasoningSummary>) -> Self {
        Self {
            content: ReasoningContent::new(text.into(), summary),
            ..Self::default()
        }
    }

    /// Explicitly withheld content with an optional replay seal.
    #[must_use]
    pub fn redacted(seal: Option<ReasoningSeal>) -> Self {
        Self {
            content: ReasoningContent::Redacted,
            seal: seal.map(Box::new),
            extensions: Extensions::new(),
        }
    }

    /// Attach a seal if it is consistent with the current visibility.
    ///
    /// # Errors
    /// Rejects a redacted-content seal unless the reasoning is redacted.
    pub fn with_seal(mut self, seal: ReasoningSeal) -> Result<Self, InvalidReasoning> {
        self.set_seal(Some(Box::new(seal)))?;
        Ok(self)
    }

    /// Replace replay data without changing visibility.
    ///
    /// # Errors
    /// Rejects an incompatible seal and leaves the current seal unchanged.
    pub fn set_seal(&mut self, seal: Option<Box<ReasoningSeal>>) -> Result<(), InvalidReasoning> {
        if !self.content.is_redacted()
            && seal
                .as_ref()
                .is_some_and(|s| s.kind == SealKind::RedactedContent)
        {
            return Err(InvalidReasoning::RedactedSeal);
        }
        self.seal = seal;
        Ok(())
    }

    /// Consume the block, retaining its visibility, replay data and metadata.
    #[must_use]
    pub fn into_parts(self) -> (ReasoningContent, Option<Box<ReasoningSeal>>, Extensions) {
        (self.content, self.seal, self.extensions)
    }

    /// Attach provider metadata without changing visibility or replay data.
    #[must_use]
    pub fn with_extensions(mut self, extensions: Extensions) -> Self {
        self.extensions = extensions;
        self
    }

    /// Append streamed reasoning. Returns false for withheld content.
    /// An empty delta leaves omitted reasoning omitted.
    pub fn append_text(&mut self, delta: &str) -> bool {
        if delta.is_empty() {
            return !self.content.is_redacted();
        }
        let Some((text, _)) = self.content.open() else {
            return false;
        };
        text.push_str(delta);
        true
    }

    /// Discard visible text and summaries, preserving any replay seal.
    pub fn redact(&mut self) {
        self.content = ReasoningContent::Redacted;
    }

    /// Visibility and visible content.
    #[must_use]
    pub const fn content(&self) -> &ReasoningContent {
        &self.content
    }

    /// Replay data, if present.
    #[must_use]
    pub fn seal(&self) -> Option<&ReasoningSeal> {
        self.seal.as_deref()
    }

    /// Transform visible content without exposing the visibility discriminator.
    pub fn edit_visible<T>(
        &mut self,
        edit: impl FnOnce(&mut String, &mut Vec<ReasoningSummary>) -> T,
    ) -> Option<T> {
        let ReasoningContent::Visible { text, summary } = &mut self.content else {
            return None;
        };
        let result = edit(text, summary);
        if text.is_empty() && summary.is_empty() {
            self.content = ReasoningContent::Omitted;
        }
        Some(result)
    }
}

impl ReasoningDisplay {
    /// Recognize a summary label, including aliases for disabled summaries.
    #[must_use]
    pub fn from_label(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "off" | "hidden" | "omitted" => Some(Self::None),
            label => label.parse().ok(),
        }
    }
}

fn decode_summary(text: String) -> EnumToken<ReasoningDisplay> {
    EnumToken::from_parsed(ReasoningDisplay::from_label(&text), text)
}

impl From<String> for EnumToken<ReasoningDisplay> {
    fn from(text: String) -> Self {
        decode_summary(text)
    }
}

impl From<&str> for EnumToken<ReasoningDisplay> {
    fn from(text: &str) -> Self {
        decode_summary(text.to_owned())
    }
}
