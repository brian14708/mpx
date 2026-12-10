use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use serde_with::{DeserializeFromStr, SerializeDisplay};
use strum::{AsRefStr, Display, EnumString};

#[derive(
    Debug, Clone, PartialEq, Eq, AsRefStr, Display, EnumString, SerializeDisplay, DeserializeFromStr,
)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum WireRole {
    User,
    Assistant,
    System,
    #[strum(default, transparent)]
    Unknown(String),
}

#[derive(
    Debug, Clone, PartialEq, Eq, AsRefStr, Display, EnumString, SerializeDisplay, DeserializeFromStr,
)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum StopReason {
    MaxTokens,
    ModelContextWindowExceeded,
    ToolUse,
    PauseTurn,
    StopSequence,
    Refusal,
    EndTurn,
    #[strum(default, transparent)]
    Unknown(String),
}

impl From<&crate::EnumToken<crate::StopReason>> for StopReason {
    fn from(reason: &crate::EnumToken<crate::StopReason>) -> Self {
        match reason.value() {
            Some(crate::StopReason::MaxTokens) => Self::MaxTokens,
            Some(crate::StopReason::ToolUse) => Self::ToolUse,
            Some(crate::StopReason::PauseTurn) => Self::PauseTurn,
            Some(crate::StopReason::StopSequence) => Self::StopSequence,
            Some(crate::StopReason::Refusal(_)) => Self::Refusal,
            // Anthropic clients reject stop reasons outside the documented set.
            Some(
                crate::StopReason::EndTurn
                | crate::StopReason::RequiresContinuation
                | crate::StopReason::Incomplete,
            )
            | None => Self::EndTurn,
        }
    }
}

impl From<&StopReason> for crate::EnumToken<crate::StopReason> {
    fn from(reason: &StopReason) -> Self {
        use crate::StopReason as Normalized;
        let value = match reason {
            // The context window ran out before max_tokens: the reply is cut
            // short all the same.
            StopReason::MaxTokens | StopReason::ModelContextWindowExceeded => {
                Some(Normalized::MaxTokens)
            }
            StopReason::ToolUse => Some(Normalized::ToolUse),
            StopReason::PauseTurn => Some(Normalized::PauseTurn),
            StopReason::StopSequence => Some(Normalized::StopSequence),
            StopReason::Refusal => Some(Normalized::Refusal(crate::RefusalCause::Unspecified)),
            StopReason::EndTurn => Some(Normalized::EndTurn),
            StopReason::Unknown(_) => None,
        };
        Self::from_parsed(value, AsRef::<str>::as_ref(reason).to_owned())
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct MessagesRequest {
    pub(crate) model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) max_tokens: Option<u32>,
    pub(crate) messages: Vec<WireMessage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) system: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) stream: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) top_p: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) top_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) stop_sequences: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) tools: Option<Vec<Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) tool_choice: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) metadata: Option<Map<String, Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) thinking: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) output_config: Option<Value>,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct WireMessage {
    pub(crate) role: WireRole,
    pub(crate) content: Value,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct MessagesResponse {
    #[serde(default)]
    pub(crate) id: String,
    #[serde(default)]
    pub(crate) model: String,
    #[serde(default)]
    pub(crate) content: Vec<Value>,
    #[serde(default)]
    pub(crate) stop_reason: Option<StopReason>,
    #[serde(default)]
    pub(crate) usage: Option<WireUsage>,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub(crate) struct WireUsage {
    #[serde(default)]
    pub(crate) input_tokens: Option<u64>,
    #[serde(default)]
    pub(crate) output_tokens: Option<u64>,
    #[serde(default)]
    pub(crate) cache_read_input_tokens: Option<u64>,
    #[serde(default)]
    pub(crate) cache_creation_input_tokens: Option<u64>,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

pub(crate) use crate::json::{take_bool, take_string};

pub(crate) fn extra_fields(map: Map<String, Value>) -> Option<crate::Extra> {
    crate::Extra::from_unknown(crate::Protocol::Messages, map)
}

pub(crate) fn json_error(error: serde_json::Error) -> crate::Error {
    crate::Error::json(crate::Protocol::Messages, error)
}
