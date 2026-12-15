//! Vocabulary shared by catalog profiles and codecs.
use std::sync::Arc;

use crate::{EnumToken, Protocol, ReasoningEffort};

/// Advertised reasoning efforts and model-specific wire labels.
///
/// Canonical tokens name shared levels without changing their protocol spelling.
/// Supplied tokens retain an exact model label. Unknown tokens represent
/// custom-only modes with no portable level.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReasoningEfforts {
    advertised: bool,
    tokens: Option<Arc<[EnumToken<ReasoningEffort>]>>,
}

impl ReasoningEfforts {
    /// No advertised list. Level selection follows the protocol.
    pub const UNSPECIFIED: Self = Self {
        advertised: false,
        tokens: None,
    };

    /// An advertised list containing no recognized level.
    pub const EMPTY: Self = Self {
        advertised: true,
        tokens: None,
    };

    /// Returns whether the model advertised an effort list.
    #[must_use]
    pub const fn is_advertised(&self) -> bool {
        self.advertised
    }

    fn tokens(&self) -> &[EnumToken<ReasoningEffort>] {
        self.tokens.as_deref().unwrap_or_default()
    }

    /// Adds a token, deduplicating case-insensitively by its wire text.
    ///
    /// A supplied spelling replaces an otherwise identical canonical spelling.
    /// Adding a token does not change whether the model advertised a level list.
    pub fn insert(&mut self, token: EnumToken<ReasoningEffort>) {
        let mut tokens = self.tokens().to_vec();
        if let Some(existing) = tokens
            .iter_mut()
            .find(|existing| existing.text().eq_ignore_ascii_case(token.text()))
        {
            if existing.original_text().is_some() || token.original_text().is_none() {
                return;
            }
            *existing = token;
        } else {
            tokens.push(token);
        }
        self.tokens = Some(Arc::from(tokens));
    }

    /// Returns whether an advertised token names `effort`.
    #[must_use]
    pub fn contains(&self, effort: ReasoningEffort) -> bool {
        self.tokens().iter().any(|token| token.is(effort))
    }

    /// Returns an explicit model spelling for a shared effort level.
    #[must_use]
    pub fn label_for(&self, effort: ReasoningEffort) -> Option<&str> {
        self.tokens()
            .iter()
            .find(|token| token.is(effort) && token.original_text().is_some())
            .map(EnumToken::text)
    }

    fn find(&self, label: &str) -> Option<&EnumToken<ReasoningEffort>> {
        let label = label.trim();
        self.tokens()
            .iter()
            .find(|token| token.text().eq_ignore_ascii_case(label))
    }

    /// Resolves a wire label to its shared level, if one exists.
    #[must_use]
    pub fn meaning(&self, label: &str) -> Option<ReasoningEffort> {
        self.find(label).and_then(|token| token.value().copied())
    }

    /// Returns the exact advertised spelling for `label`.
    #[must_use]
    pub fn wire_label(&self, label: &str) -> Option<&str> {
        self.find(label).map(EnumToken::text)
    }
}

impl<const N: usize> From<[ReasoningEffort; N]> for ReasoningEfforts {
    fn from(levels: [ReasoningEffort; N]) -> Self {
        let mut efforts = Self::EMPTY;
        for level in levels {
            efforts.insert(EnumToken::from(level));
        }
        efforts
    }
}

/// Only ordinary levels share a vocabulary. Provider metadata has its own
/// aliases and cannot opt a destination into a protocol-specific mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffortDialect {
    /// `OpenAI` Chat Completions and Responses.
    OpenAi,
    /// Anthropic Messages.
    Messages,
    /// Gemini generation and Interactions.
    Gemini,
    /// Provider metadata, including vendor aliases.
    Catalog,
}

impl EffortDialect {
    /// Levels shared by every protocol.
    pub const COMMON: &'static [ReasoningEffort] = &[
        ReasoningEffort::Low,
        ReasoningEffort::Medium,
        ReasoningEffort::High,
    ];

    const OPENAI: &'static [ReasoningEffort] = &[
        ReasoningEffort::Off,
        ReasoningEffort::Minimal,
        ReasoningEffort::Low,
        ReasoningEffort::Medium,
        ReasoningEffort::High,
        ReasoningEffort::XHigh,
        ReasoningEffort::Max,
    ];
    const MESSAGES: &'static [ReasoningEffort] = &[
        ReasoningEffort::Low,
        ReasoningEffort::Medium,
        ReasoningEffort::High,
        ReasoningEffort::XHigh,
        ReasoningEffort::Max,
    ];
    const GEMINI: &'static [ReasoningEffort] = &[
        ReasoningEffort::Minimal,
        ReasoningEffort::Low,
        ReasoningEffort::Medium,
        ReasoningEffort::High,
        ReasoningEffort::XHigh,
    ];

    /// Selects the effort vocabulary of a protocol.
    #[must_use]
    pub const fn for_protocol(protocol: Protocol) -> Self {
        match protocol {
            Protocol::ChatCompletions | Protocol::Responses => Self::OpenAi,
            Protocol::Messages => Self::Messages,
            Protocol::GenerateContent | Protocol::Interactions => Self::Gemini,
        }
    }

    /// Use the same vocabulary for decoding and selecting an outbound level.
    #[must_use]
    pub const fn levels(self) -> &'static [ReasoningEffort] {
        match self {
            Self::OpenAi | Self::Catalog => Self::OPENAI,
            // Messages represents Off through the thinking mode.
            Self::Messages => Self::MESSAGES,
            Self::Gemini => Self::GEMINI,
        }
    }

    /// Interprets a label within this vocabulary.
    #[must_use]
    pub fn parse(self, text: &str) -> Option<ReasoningEffort> {
        use EffortDialect::{Catalog, OpenAi};
        let level = match (self, text.trim().to_ascii_lowercase().as_str()) {
            (_, "none" | "off") => ReasoningEffort::Off,
            (_, "minimal") => ReasoningEffort::Minimal,
            (_, "low") | (Catalog, "light") => ReasoningEffort::Low,
            (_, "medium") => ReasoningEffort::Medium,
            (_, "high") => ReasoningEffort::High,
            (_, "xhigh") | (OpenAi | Catalog, "extra_high") => ReasoningEffort::XHigh,
            (_, "max") | (OpenAi | Catalog, "ultra") => ReasoningEffort::Max,
            _ => return None,
        };
        self.levels().contains(&level).then_some(level)
    }
}

impl Protocol {
    /// Interpret an effort label in this protocol's vocabulary and keep its
    /// spelling. Provider-only modes have no portable [`ReasoningEffort`] value.
    #[must_use]
    pub fn decode_reasoning_effort(self, label: impl Into<String>) -> EnumToken<ReasoningEffort> {
        let text = label.into();
        EnumToken::from_parsed(EffortDialect::for_protocol(self).parse(&text), text)
    }
}
