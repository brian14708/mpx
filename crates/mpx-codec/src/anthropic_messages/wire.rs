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

impl From<&mpx_model::EnumToken<mpx_model::StopReason>> for StopReason {
    fn from(reason: &mpx_model::EnumToken<mpx_model::StopReason>) -> Self {
        match reason.value() {
            Some(mpx_model::StopReason::MaxTokens) => Self::MaxTokens,
            Some(mpx_model::StopReason::ToolUse) => Self::ToolUse,
            Some(mpx_model::StopReason::PauseTurn) => Self::PauseTurn,
            Some(mpx_model::StopReason::StopSequence) => Self::StopSequence,
            Some(mpx_model::StopReason::Refusal(_)) => Self::Refusal,
            // Anthropic clients reject stop reasons outside the documented set.
            Some(
                mpx_model::StopReason::EndTurn
                | mpx_model::StopReason::RequiresContinuation
                | mpx_model::StopReason::Incomplete,
            )
            | None => Self::EndTurn,
        }
    }
}

impl From<&StopReason> for mpx_model::EnumToken<mpx_model::StopReason> {
    fn from(reason: &StopReason) -> Self {
        use mpx_model::StopReason as Normalized;
        let value = match reason {
            // The context window ran out before max_tokens: the reply is cut
            // short all the same.
            StopReason::MaxTokens | StopReason::ModelContextWindowExceeded => {
                Some(Normalized::MaxTokens)
            }
            StopReason::ToolUse => Some(Normalized::ToolUse),
            StopReason::PauseTurn => Some(Normalized::PauseTurn),
            StopReason::StopSequence => Some(Normalized::StopSequence),
            StopReason::Refusal => Some(Normalized::Refusal(mpx_model::RefusalCause::Unspecified)),
            StopReason::EndTurn => Some(Normalized::EndTurn),
            StopReason::Unknown(_) => None,
        };
        Self::from_parsed(value, AsRef::<str>::as_ref(reason).to_owned())
    }
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct MessagesRequest {
    pub(crate) model: String,
    pub(crate) max_tokens: Option<u32>,
    pub(crate) messages: Vec<WireMessage>,
    pub(crate) system: Option<Value>,
    pub(crate) stream: Option<bool>,
    pub(crate) temperature: Option<f64>,
    pub(crate) top_p: Option<f64>,
    pub(crate) top_k: Option<u32>,
    pub(crate) stop_sequences: Option<Vec<String>>,
    pub(crate) tools: Option<Vec<Value>>,
    pub(crate) tool_choice: Option<Value>,
    pub(crate) metadata: Option<Map<String, Value>>,
    #[serde(default, deserialize_with = "crate::json::present_value")]
    pub(crate) thinking: Option<Value>,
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
    pub(crate) stop_reason: Option<StopReason>,
    pub(crate) usage: Option<WireUsage>,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub(crate) struct WireUsage {
    pub(crate) input_tokens: Option<u64>,
    pub(crate) output_tokens: Option<u64>,
    pub(crate) cache_read_input_tokens: Option<u64>,
    pub(crate) cache_creation_input_tokens: Option<u64>,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

pub(crate) use crate::json::{take_bool, take_string};

pub(crate) fn extra_fields(map: Map<String, Value>) -> mpx_model::Extensions {
    mpx_model::Extensions::from_wire(mpx_model::Protocol::Messages, map)
}

pub(crate) fn json_error(error: &serde_json::Error) -> crate::Error {
    crate::error::json(mpx_model::Protocol::Messages, error)
}
