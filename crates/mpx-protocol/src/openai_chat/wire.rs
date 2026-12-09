use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use serde_with::{DeserializeFromStr, SerializeDisplay};
use strum::{AsRefStr, Display, EnumString};

use crate::ImageDetail;

#[derive(
    Debug, Clone, PartialEq, Eq, AsRefStr, Display, EnumString, SerializeDisplay, DeserializeFromStr,
)]
pub(super) enum ChatObject {
    #[strum(to_string = "chat.completion")]
    Completion,
    #[strum(to_string = "chat.completion.chunk")]
    Chunk,
    #[strum(default, transparent)]
    Other(String),
}

#[derive(
    Debug, Clone, PartialEq, Eq, AsRefStr, Display, EnumString, SerializeDisplay, DeserializeFromStr,
)]
#[strum(serialize_all = "snake_case")]
pub(super) enum AudioFormat {
    Wav,
    Aac,
    #[strum(to_string = "mp3", serialize = "mpeg")]
    Mp3,
    Flac,
    Opus,
    Pcm16,
    #[strum(default, transparent)]
    Other(String),
}

impl Default for AudioFormat {
    fn default() -> Self {
        Self::Other(String::new())
    }
}

#[derive(
    Debug, Clone, PartialEq, Eq, AsRefStr, Display, EnumString, SerializeDisplay, DeserializeFromStr,
)]
pub(super) enum ErrorType {
    #[strum(to_string = "invalid_request_error")]
    InvalidRequest,
    #[strum(to_string = "authentication_error")]
    Authentication,
    #[strum(to_string = "permission_error")]
    Permission,
    #[strum(to_string = "not_found_error")]
    NotFound,
    #[strum(to_string = "rate_limit_error")]
    RateLimit,
    #[strum(to_string = "server_error")]
    Server,
    #[strum(default, transparent)]
    Other(String),
}

#[derive(
    Debug,
    Clone,
    Default,
    PartialEq,
    Eq,
    AsRefStr,
    Display,
    EnumString,
    SerializeDisplay,
    DeserializeFromStr,
)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum WireRole {
    System,
    Developer,
    #[default]
    User,
    Assistant,
    Tool,
    #[strum(default, transparent)]
    Unknown(String),
}

#[derive(
    Debug,
    Clone,
    PartialEq,
    Eq,
    Default,
    AsRefStr,
    Display,
    EnumString,
    SerializeDisplay,
    DeserializeFromStr,
)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum ContentPartKind {
    #[default]
    Text,
    OutputText,
    ImageUrl,
    InputImage,
    InputAudio,
    File,
    Refusal,
    #[strum(default, transparent)]
    Unknown(String),
}

#[derive(
    Debug, Clone, PartialEq, Eq, AsRefStr, Display, EnumString, SerializeDisplay, DeserializeFromStr,
)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum ToolCallKind {
    Function,
    Custom,
    #[strum(default, transparent)]
    Unknown(String),
}

#[derive(
    Debug, Clone, PartialEq, Eq, AsRefStr, Display, EnumString, SerializeDisplay, DeserializeFromStr,
)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum FinishReason {
    Stop,
    Length,
    ToolCalls,
    ContentFilter,
    Refusal,
    Pause,
    #[strum(default, transparent)]
    Unknown(String),
}

impl From<&crate::StopReason> for FinishReason {
    /// Maps a stop reason to one of the four values the Chat contract defines.
    ///
    /// Strict clients validate `finish_reason` against `stop`, `length`,
    /// `tool_calls`, and `content_filter`, so other reasons are folded in.
    fn from(reason: &crate::StopReason) -> Self {
        match reason {
            crate::StopReason::EndTurn
            | crate::StopReason::StopSequence
            | crate::StopReason::RequiresContinuation
            | crate::StopReason::Incomplete
            | crate::StopReason::PauseTurn => Self::Stop,
            crate::StopReason::MaxTokens => Self::Length,
            crate::StopReason::ToolUse => Self::ToolCalls,
            crate::StopReason::Refusal(_) => Self::ContentFilter,
            crate::StopReason::Other(value) => {
                let value = value.to_ascii_lowercase();
                if value.contains("context") || value.contains("length") || value.contains("token")
                {
                    Self::Length
                } else if value.contains("filter") || value.contains("safety") {
                    Self::ContentFilter
                } else {
                    Self::Stop
                }
            }
        }
    }
}

impl From<&FinishReason> for crate::StopReason {
    fn from(reason: &FinishReason) -> Self {
        match reason {
            FinishReason::Stop => Self::EndTurn,
            FinishReason::Length => Self::MaxTokens,
            FinishReason::ToolCalls => Self::ToolUse,
            FinishReason::ContentFilter => Self::Refusal(crate::RefusalCause::ContentFilter),
            FinishReason::Refusal => Self::Refusal(crate::RefusalCause::Unspecified),
            FinishReason::Pause => Self::PauseTurn,
            FinishReason::Unknown(value) => Self::Other(value.clone()),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct RequestWire {
    #[serde(default)]
    pub(crate) model: String,
    #[serde(default)]
    pub(crate) messages: Vec<MessageWire>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) stream: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) stream_options: Option<StreamOptionsWire>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) max_completion_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) top_p: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) top_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) stop: Option<StopWire>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) seed: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) presence_penalty: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) frequency_penalty: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) tools: Vec<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) tool_choice: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) parallel_tool_calls: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) response_format: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) reasoning_effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) metadata: Option<Map<String, Value>>,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct StreamOptionsWire {
    #[serde(default)]
    pub(crate) include_usage: bool,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub(crate) enum StopWire {
    One(String),
    Many(Vec<String>),
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct MessageWire {
    pub(crate) role: WireRole,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) content: Option<MessageContentWire>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) tool_calls: Vec<ToolCallWire>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) refusal: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) audio: Option<AudioOutputWire>,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub(crate) enum MessageContentWire {
    Text(String),
    Parts(Vec<ContentPartWire>),
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct ContentPartWire {
    #[serde(rename = "type")]
    pub(crate) kind: ContentPartKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) image_url: Option<ImageUrlWire>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) input_audio: Option<InputAudioWire>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) file: Option<FileWire>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) refusal: Option<String>,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub(crate) enum ImageUrlWire {
    Url(String),
    Object(ImageUrlObjectWire),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub(super) enum ImageDetailWire {
    Known(ImageDetail),
    Other(String),
}

impl From<String> for ImageDetailWire {
    fn from(value: String) -> Self {
        ImageDetail::parse(&value).map_or(Self::Other(value), Self::Known)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct ImageUrlObjectWire {
    pub(crate) url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) detail: Option<ImageDetailWire>,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct InputAudioWire {
    pub(crate) data: String,
    #[serde(default)]
    pub(super) format: AudioFormat,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct FileWire {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) file_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) file_data: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) filename: Option<String>,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct AudioOutputWire {
    #[serde(default)]
    pub(crate) data: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) transcript: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) format: Option<AudioFormat>,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct ToolCallWire {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) id: Option<String>,
    #[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
    pub(crate) kind: Option<ToolCallKind>,
    #[serde(default, skip_serializing_if = "FunctionCallWire::is_empty")]
    pub(crate) function: FunctionCallWire,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct FunctionCallWire {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) arguments: Option<String>,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

impl FunctionCallWire {
    fn is_empty(&self) -> bool {
        self.name.is_none() && self.arguments.is_none() && self.extra.is_empty()
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct ResponseWire {
    #[serde(default)]
    pub(crate) id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) object: Option<ChatObject>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) created: Option<u64>,
    #[serde(default)]
    pub(crate) model: String,
    #[serde(default)]
    pub(crate) choices: Vec<ChoiceWire>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) usage: Option<UsageWire>,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct ChoiceWire {
    #[serde(default, deserialize_with = "choice_index")]
    pub(crate) index: Option<u32>,
    #[serde(default)]
    pub(crate) message: MessageWire,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) finish_reason: Option<FinishReason>,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct ChunkWire {
    #[serde(default)]
    pub(crate) id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) object: Option<ChatObject>,
    #[serde(default)]
    pub(crate) created: u64,
    #[serde(default)]
    pub(crate) model: String,
    #[serde(default)]
    pub(crate) choices: Vec<StreamChoiceWire>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) usage: Option<UsageWire>,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct StreamChoiceWire {
    #[serde(default, deserialize_with = "choice_index")]
    pub(crate) index: Option<u32>,
    #[serde(default)]
    pub(crate) delta: DeltaWire,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) finish_reason: Option<FinishReason>,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

fn choice_index<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<u32>, D::Error> {
    let value = Value::deserialize(deserializer)?;
    Ok(match value {
        Value::Number(number) => number
            .as_u64()
            .and_then(|index| u32::try_from(index).ok())
            .or_else(|| {
                let index = number.as_f64()?;
                if index.fract() != 0.0 || !(0.0..=f64::from(u32::MAX)).contains(&index) {
                    return None;
                }
                #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                Some(index as u32)
            }),
        Value::String(index) => index.parse().ok(),
        _ => None,
    })
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct DeltaWire {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) role: Option<WireRole>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) refusal: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) tool_calls: Vec<DeltaToolCallWire>,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct DeltaToolCallWire {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) index: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) id: Option<String>,
    #[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
    pub(crate) kind: Option<ToolCallKind>,
    #[serde(default, skip_serializing_if = "FunctionCallWire::is_empty")]
    pub(crate) function: FunctionCallWire,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct UsageWire {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) prompt_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) completion_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) total_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) prompt_tokens_details: Option<PromptTokensDetailsWire>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) completion_tokens_details: Option<CompletionTokensDetailsWire>,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct PromptTokensDetailsWire {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) cached_tokens: Option<u64>,
    /// Tokens written to the provider-managed prompt cache.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) cache_write_tokens: Option<u64>,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct CompletionTokensDetailsWire {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) reasoning_tokens: Option<u64>,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ErrorEnvelopeWire {
    pub(crate) error: ErrorBodyWire,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct ErrorBodyWire {
    #[serde(default)]
    pub(crate) message: String,
    #[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
    pub(super) kind: Option<ErrorType>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) code: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) param: Option<Value>,
}
