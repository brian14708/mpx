use bon::Builder;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Request for token log probabilities and their top alternatives.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum Logprobs {
    /// Explicitly disable log probabilities.
    Disabled,
    /// Enable log probabilities, optionally requesting up to `top` alternatives per token.
    Enabled {
        /// Number of alternatives to report for each token.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        top: Option<u32>,
    },
}

impl Logprobs {
    /// Returns whether log probabilities are enabled.
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        matches!(self, Self::Enabled { .. })
    }

    /// Returns the requested number of top alternatives when enabled.
    #[must_use]
    pub const fn top(self) -> Option<u32> {
        match self {
            Self::Enabled { top } => top,
            Self::Disabled => None,
        }
    }

    pub(crate) const fn from_wire(enabled: Option<bool>, top: Option<u32>) -> Option<Self> {
        match (enabled, top) {
            (Some(false), _) => Some(Self::Disabled),
            (Some(true), top) => Some(Self::Enabled { top }),
            (None, Some(top)) => Some(Self::Enabled { top: Some(top) }),
            (None, None) => None,
        }
    }
}

/// Probability of one generated token.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Builder, Serialize, Deserialize)]
pub struct TokenLogprob {
    /// Token text as reported by the provider.
    #[builder(into)]
    pub token: String,
    /// Exact token bytes, including bytes that do not form a complete character.
    pub bytes: Option<Vec<u8>>,
    /// Natural logarithm of the token probability.
    pub logprob: f64,
    /// Ranked alternatives from the provider.
    #[builder(default)]
    #[serde(default)]
    pub top_logprobs: Vec<TokenAlternative>,
}

/// Probability of one alternative token.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Builder, Serialize, Deserialize)]
pub struct TokenAlternative {
    /// Token text as reported by the provider.
    #[builder(into)]
    pub token: String,
    /// Exact token bytes when provided.
    pub bytes: Option<Vec<u8>>,
    /// Natural logarithm of the token probability.
    pub logprob: f64,
}

pub(crate) fn scores(value: Option<&Value>) -> Vec<TokenLogprob> {
    value
        .and_then(Value::as_array)
        .map_or_else(Vec::new, |entries| {
            entries
                .iter()
                .filter_map(|entry| TokenLogprob::deserialize(entry).ok())
                .collect()
        })
}
