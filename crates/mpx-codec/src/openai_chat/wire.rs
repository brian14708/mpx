use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, value::RawValue};
use serde_with::{DefaultOnNull, DeserializeFromStr, OneOrMany, SerializeDisplay};
use strum::{AsRefStr, Display, EnumString};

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

impl From<&mpx_model::EnumToken<mpx_model::StopReason>> for FinishReason {
    /// Maps a stop reason to one of the four values the Chat contract defines.
    ///
    /// Strict clients validate `finish_reason` against `stop`, `length`,
    /// `tool_calls`, and `content_filter`, so other reasons are folded in.
    fn from(reason: &mpx_model::EnumToken<mpx_model::StopReason>) -> Self {
        match reason.value() {
            Some(
                mpx_model::StopReason::EndTurn
                | mpx_model::StopReason::StopSequence
                | mpx_model::StopReason::RequiresContinuation
                | mpx_model::StopReason::Incomplete
                | mpx_model::StopReason::PauseTurn,
            ) => Self::Stop,
            Some(mpx_model::StopReason::MaxTokens) => Self::Length,
            Some(mpx_model::StopReason::ToolUse) => Self::ToolCalls,
            Some(mpx_model::StopReason::Refusal(_)) => Self::ContentFilter,
            None => {
                let value = reason.text().to_ascii_lowercase();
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

impl From<&FinishReason> for mpx_model::EnumToken<mpx_model::StopReason> {
    fn from(reason: &FinishReason) -> Self {
        use mpx_model::StopReason as Normalized;
        let value = match reason {
            FinishReason::Stop => Some(Normalized::EndTurn),
            FinishReason::Length => Some(Normalized::MaxTokens),
            FinishReason::ToolCalls => Some(Normalized::ToolUse),
            FinishReason::ContentFilter => {
                Some(Normalized::Refusal(mpx_model::RefusalCause::ContentFilter))
            }
            FinishReason::Refusal => {
                Some(Normalized::Refusal(mpx_model::RefusalCause::Unspecified))
            }
            FinishReason::Pause => Some(Normalized::PauseTurn),
            FinishReason::Unknown(_) => None,
        };
        Self::from_parsed(value, AsRef::<str>::as_ref(reason).to_owned())
    }
}

#[serde_with::serde_as]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct RequestWire {
    #[serde(default)]
    pub(crate) model: String,
    #[serde(default)]
    pub(crate) messages: Vec<MessageWire>,
    pub(crate) stream: Option<bool>,
    pub(crate) stream_options: Option<StreamOptionsWire>,
    pub(crate) max_completion_tokens: Option<u32>,
    pub(crate) temperature: Option<f64>,
    pub(crate) top_p: Option<f64>,
    pub(crate) top_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[serde_as(as = "DefaultOnNull<OneOrMany<_>>")]
    pub(crate) stop: Vec<String>,
    pub(crate) seed: Option<i64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) tools: Vec<Value>,
    pub(crate) tool_choice: Option<Value>,
    pub(crate) parallel_tool_calls: Option<bool>,
    pub(crate) response_format: Option<Value>,
    #[serde(default, deserialize_with = "crate::json::present_value")]
    pub(crate) reasoning_effort: Option<Value>,
    pub(crate) metadata: Option<Map<String, Value>>,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

// The untagged struct variant accepts an object only.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub(crate) enum StreamOptionsWire {
    Object {
        #[serde(default)]
        include_usage: bool,
    },
}

pub(crate) fn include_usage(wire: &RawValue) -> bool {
    #[derive(Deserialize)]
    struct StreamOptionsProbe {
        stream_options: Option<StreamOptionsWire>,
    }

    memchr::memmem::find(wire.get().as_bytes(), b"include_usage").is_some()
        && matches!(
            serde_json::from_str::<StreamOptionsProbe>(wire.get())
                .ok()
                .and_then(|wire| wire.stream_options),
            Some(StreamOptionsWire::Object {
                include_usage: true
            })
        )
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct MessageWire {
    pub(crate) role: WireRole,
    pub(crate) content: Option<MessageContentWire>,
    pub(crate) name: Option<String>,
    pub(crate) tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) tool_calls: Vec<ToolCallWire>,
    pub(crate) refusal: Option<String>,
    pub(crate) reasoning_content: Option<String>,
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

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct ContentPartWire {
    #[serde(rename = "type")]
    pub(crate) kind: ContentPartKind,
    pub(crate) text: Option<String>,
    pub(crate) image_url: Option<ImageUrlWire>,
    pub(crate) input_audio: Option<InputAudioWire>,
    pub(crate) file: Option<FileWire>,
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

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct ImageUrlObjectWire {
    pub(crate) url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) detail: Option<String>,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct InputAudioWire {
    pub(crate) data: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) format: Option<String>,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct FileWire {
    pub(crate) file_id: Option<String>,
    pub(crate) file_data: Option<String>,
    pub(crate) filename: Option<String>,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct AudioOutputWire {
    #[serde(default)]
    pub(crate) data: String,
    pub(crate) transcript: Option<String>,
    pub(super) format: Option<String>,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct ToolCallWire {
    pub(crate) id: Option<String>,
    #[serde(rename = "type")]
    pub(crate) kind: Option<ToolCallKind>,
    #[serde(default, skip_serializing_if = "FunctionCallWire::is_empty")]
    pub(crate) function: FunctionCallWire,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct FunctionCallWire {
    pub(crate) name: Option<String>,
    pub(crate) arguments: Option<String>,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

impl FunctionCallWire {
    fn is_empty(&self) -> bool {
        self.name.is_none() && self.arguments.is_none() && self.extra.is_empty()
    }
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct ResponseWire {
    #[serde(default)]
    pub(crate) id: String,
    pub(super) object: Option<ChatObject>,
    pub(crate) created: Option<u64>,
    #[serde(default)]
    pub(crate) model: String,
    #[serde(default)]
    pub(crate) choices: Vec<ChoiceWire>,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) finish_reason: Option<FinishReason>,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct ChunkWire {
    #[serde(default)]
    pub(crate) id: String,
    pub(super) object: Option<ChatObject>,
    #[serde(default)]
    pub(crate) created: u64,
    #[serde(default)]
    pub(crate) model: String,
    #[serde(default)]
    pub(crate) choices: Vec<StreamChoiceWire>,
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
    #[serde(skip_serializing_if = "Option::is_none")]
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
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "the fractional index is checked to be integral and within the `u32` range"
                )]
                Some(index as u32)
            }),
        Value::String(index) => index.parse().ok(),
        _ => None,
    })
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct DeltaWire {
    pub(crate) role: Option<WireRole>,
    pub(crate) content: Option<String>,
    pub(crate) refusal: Option<String>,
    pub(crate) reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) tool_calls: Vec<DeltaToolCallWire>,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct DeltaToolCallWire {
    pub(crate) index: Option<u32>,
    pub(crate) id: Option<String>,
    #[serde(rename = "type")]
    pub(crate) kind: Option<ToolCallKind>,
    #[serde(default, skip_serializing_if = "FunctionCallWire::is_empty")]
    pub(crate) function: FunctionCallWire,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct UsageWire {
    pub(crate) prompt_tokens: Option<u64>,
    pub(crate) completion_tokens: Option<u64>,
    pub(crate) total_tokens: Option<u64>,
    pub(crate) prompt_tokens_details: Option<PromptTokensDetailsWire>,
    pub(crate) completion_tokens_details: Option<CompletionTokensDetailsWire>,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

impl UsageWire {
    /// Combine cumulative reports before subtracting cache reads and writes.
    /// A later frame can supply the details without repeating the prompt total.
    pub(super) fn update(&mut self, newer: Self) {
        self.prompt_tokens = newer.prompt_tokens.or(self.prompt_tokens);
        self.completion_tokens = newer.completion_tokens.or(self.completion_tokens);
        self.total_tokens = newer.total_tokens.or(self.total_tokens);
        if let Some(new) = newer.prompt_tokens_details {
            let details = self.prompt_tokens_details.get_or_insert_default();
            details.cached_tokens = new.cached_tokens.or(details.cached_tokens);
            details.cache_write_tokens = new.cache_write_tokens.or(details.cache_write_tokens);
            details.extra.extend(new.extra);
        }
        if let Some(new) = newer.completion_tokens_details {
            let details = self.completion_tokens_details.get_or_insert_default();
            details.reasoning_tokens = new.reasoning_tokens.or(details.reasoning_tokens);
            details.extra.extend(new.extra);
        }
        self.extra.extend(newer.extra);
    }
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct PromptTokensDetailsWire {
    pub(crate) cached_tokens: Option<u64>,
    /// Tokens written to the provider-managed prompt cache.
    pub(crate) cache_write_tokens: Option<u64>,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct CompletionTokensDetailsWire {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) reasoning_tokens: Option<u64>,
    #[serde(flatten)]
    pub(crate) extra: Map<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ErrorEnvelopeWire {
    pub(crate) error: ErrorBodyWire,
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct ErrorBodyWire {
    pub(crate) message: String,
    #[serde(rename = "type")]
    pub(super) kind: Option<ErrorType>,
    pub(crate) code: Option<Value>,
    pub(crate) param: Option<Value>,
}
