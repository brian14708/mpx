use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use serde_with::skip_serializing_none;

/// Typed provider options and unrecognized extension fields.
#[non_exhaustive]
#[skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Extensions {
    /// `OpenAI` Chat Completions options that shape the client's response.
    pub chat: Option<ChatExtension>,
    /// Fields supplied by other extensions.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl Extensions {
    /// Returns whether any extensions are present.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.chat.is_none() && self.extra.is_empty()
    }
}

/// `OpenAI` Chat Completions options that shape the client's response.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatExtension {
    /// Whether the client requested a final usage chunk in a streamed reply.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub include_usage: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn extensions_round_trip_known_and_unknown_fields() {
        let json = json!({
            "chat": {"include_usage": true},
            "future": {"values": [null, true, 42]}
        });
        let extensions: Extensions = serde_json::from_value(json.clone()).unwrap();
        assert!(extensions.chat.unwrap().include_usage);
        assert_eq!(serde_json::to_value(extensions).unwrap(), json);
    }
}
