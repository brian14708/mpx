//! Provider reasoning settings and opaque reasoning seals.

use bon::Builder;
use serde::{Deserialize, Serialize};

use crate::{Protocol, ReasoningEffort, ReasoningSummary};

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
            value: value.into(),
            item_id: None,
        }
    }
}

pub(crate) fn parse_provider_effort(text: &str) -> crate::EnumToken<ReasoningEffort> {
    let value = match text.trim().to_ascii_lowercase().as_str() {
        "none" | "disabled" => Some(ReasoningEffort::Off),
        "extra_high" => Some(ReasoningEffort::XHigh),
        "ultra" => Some(ReasoningEffort::Max),
        label => label.parse().ok(),
    };
    crate::EnumToken::from_parsed(value, text.to_owned())
}

pub(crate) fn provider_effort_label(effort: &ReasoningEffort) -> &str {
    match effort {
        ReasoningEffort::Off => "none",
        effort => effort.as_ref(),
    }
}

pub(crate) fn provider_effort_text(effort: &crate::EnumToken<ReasoningEffort>) -> &str {
    effort
        .value()
        .map_or_else(|| effort.text(), provider_effort_label)
}

pub(crate) fn parse_provider_summary(text: &str) -> crate::EnumToken<ReasoningSummary> {
    let value = match text.trim().to_ascii_lowercase().as_str() {
        "off" | "hidden" | "omitted" => Some(ReasoningSummary::None),
        label => label.parse().ok(),
    };
    crate::EnumToken::from_parsed(value, text.to_owned())
}

#[cfg(test)]
mod tests {
    use super::{parse_provider_effort, parse_provider_summary};
    use crate::{EnumToken, ReasoningEffort, ReasoningSummary};
    use serde_json::json;

    #[test]
    fn recognized_and_unknown_tokens_round_trip_through_the_model() {
        for (text, value, expected) in [
            ("max", Some(ReasoningEffort::Max), json!("max")),
            ("ultra", Some(ReasoningEffort::Max), json!("max")),
            (" HIGH ", Some(ReasoningEffort::High), json!("high")),
            ("vendor", None, json!(null)),
        ] {
            let token = parse_provider_effort(text);
            assert_eq!(token.value().copied(), value);
            assert_eq!(token.text(), text);
            let model = json!({"value":expected,"text":text});
            assert_eq!(serde_json::to_value(&token).unwrap(), model);
            assert_eq!(
                serde_json::from_value::<EnumToken<ReasoningEffort>>(model).unwrap(),
                token
            );
        }
        assert!(parse_provider_effort("ultra").is(ReasoningEffort::Max));
        let token = parse_provider_summary("hidden");
        assert_eq!(
            token,
            EnumToken::with_text(ReasoningSummary::None, "hidden")
        );
        assert_eq!(EnumToken::from(ReasoningSummary::None).text(), "none");
    }
}
