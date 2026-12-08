use std::collections::BTreeMap;

use bon::Builder;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Request for token log probabilities and their top alternatives.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct Logprobs {
    /// Explicitly enable or disable log probabilities.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    /// Number of alternatives to report for each token.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top: Option<u32>,
}

/// Probability of one generated token.
#[non_exhaustive]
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

pub(crate) fn deserialize_by_block<'de, D>(
    deserializer: D,
) -> Result<BTreeMap<usize, Vec<TokenLogprob>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    // Internally tagged enums can buffer JSON object keys as strings.
    #[derive(Deserialize, PartialEq, Eq, PartialOrd, Ord)]
    #[serde(untagged)]
    enum BlockIndex {
        Number(usize),
        Text(String),
    }

    if !deserializer.is_human_readable() {
        return BTreeMap::deserialize(deserializer);
    }

    BTreeMap::<BlockIndex, _>::deserialize(deserializer)?
        .into_iter()
        .map(|(key, scores)| {
            let index = match key {
                BlockIndex::Number(index) => index,
                BlockIndex::Text(text) => text.parse().map_err(serde::de::Error::custom)?,
            };
            Ok((index, scores))
        })
        .collect()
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
