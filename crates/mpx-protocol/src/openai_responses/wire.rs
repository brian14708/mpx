use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use serde_with::{DeserializeFromStr, SerializeDisplay};
use strum::{AsRefStr, Display, EnumString};

#[derive(
    Debug, Clone, PartialEq, Eq, AsRefStr, Display, EnumString, SerializeDisplay, DeserializeFromStr,
)]
#[strum(serialize_all = "snake_case")]
pub(super) enum ResponseStatus {
    Queued,
    InProgress,
    Completed,
    Failed,
    Cancelled,
    Incomplete,
    #[strum(default, transparent)]
    Other(String),
}

#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    AsRefStr,
    Display,
    EnumString,
    SerializeDisplay,
    DeserializeFromStr,
)]
#[strum(serialize_all = "snake_case")]
pub(super) enum IncompleteReason {
    MaxOutputTokens,
    ContentFilter,
}

#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    AsRefStr,
    Display,
    EnumString,
    SerializeDisplay,
    DeserializeFromStr,
)]
#[strum(serialize_all = "snake_case")]
pub(super) enum MessagePhase {
    Commentary,
    FinalAnswer,
}

/// The plain-text view of an agent message, used as cross-protocol fallback.
///
/// `author` and `recipient` are required on purpose: an item missing either is
/// not an agent message, and the whole fallback is dropped. `content` accepts
/// only `input_text` parts for the same reason: an agent message carrying
/// sealed or unknown parts has no text that is meaningful on its own, so it
/// must not be replayed partially to another protocol.
#[derive(Debug, Deserialize)]
pub(super) struct PlainAgentMessage<'a> {
    #[serde(rename = "author")]
    _author: &'a str,
    #[serde(rename = "recipient")]
    _recipient: &'a str,
    #[serde(borrow)]
    pub(super) content: Vec<AgentMessageText<'a>>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum AgentMessageText<'a> {
    InputText { text: &'a str },
}

#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    AsRefStr,
    Display,
    EnumString,
    SerializeDisplay,
    DeserializeFromStr,
)]
pub(super) enum ToolCallKind {
    #[strum(to_string = "function_call")]
    Function,
    #[strum(to_string = "custom_tool_call")]
    Custom,
    #[strum(to_string = "tool_search_call")]
    Search,
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct ResponsesRequest {
    #[serde(default)]
    pub(crate) model: String,
    #[serde(default)]
    pub(crate) instructions: Option<Value>,
    #[serde(default)]
    pub(crate) input: Value,
    #[serde(default)]
    pub(crate) tools: Option<Vec<Value>>,
    #[serde(default)]
    pub(crate) tool_choice: Option<Value>,
    #[serde(default)]
    pub(crate) max_output_tokens: Option<u32>,
    #[serde(default)]
    pub(crate) temperature: Option<f64>,
    #[serde(default)]
    pub(crate) top_p: Option<f64>,
    #[serde(default)]
    pub(crate) stream: Option<bool>,
    #[serde(default)]
    pub(crate) parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub(crate) metadata: Option<Map<String, Value>>,
    #[serde(default)]
    pub(crate) previous_response_id: Option<String>,
    #[serde(default)]
    pub(crate) store: Option<bool>,
    #[serde(default)]
    pub(crate) reasoning: Option<Value>,
    #[serde(default)]
    pub(crate) text: Option<Value>,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub(crate) struct ResponsesUsage {
    #[serde(default)]
    pub(crate) input_tokens: Option<u64>,
    #[serde(default)]
    pub(crate) output_tokens: Option<u64>,
    #[serde(default)]
    pub(crate) input_tokens_details: Option<TokenDetails>,
    #[serde(default)]
    pub(crate) output_tokens_details: Option<TokenDetails>,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub(crate) struct TokenDetails {
    #[serde(default)]
    pub(crate) cached_tokens: Option<u64>,
    #[serde(default)]
    pub(crate) reasoning_tokens: Option<u64>,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

pub(crate) use crate::json::{take_bool, take_string};

pub(crate) fn extra_fields(map: Map<String, Value>) -> Option<crate::Extra> {
    crate::Extra::from_unknown(crate::Protocol::Responses, map)
}

pub(crate) fn json_error(error: serde_json::Error) -> crate::Error {
    crate::Error::json(crate::Protocol::Responses, error)
}
