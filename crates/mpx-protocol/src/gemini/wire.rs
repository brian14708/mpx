use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use serde_with::{DeserializeFromStr, SerializeDisplay};
use strum::{AsRefStr, Display, EnumString};

use crate::reasoning::provider_effort_text;

#[derive(
    Debug, Clone, PartialEq, Eq, AsRefStr, Display, EnumString, SerializeDisplay, DeserializeFromStr,
)]
#[strum(serialize_all = "snake_case")]
pub(super) enum WireRole {
    User,
    Model,
    Function,
    #[strum(default, transparent)]
    Unknown(String),
}

#[derive(
    Debug, Clone, PartialEq, Eq, AsRefStr, Display, EnumString, SerializeDisplay, DeserializeFromStr,
)]
#[strum(serialize_all = "SCREAMING_SNAKE_CASE")]
pub(super) enum FunctionCallingMode {
    Auto,
    Any,
    None,
    #[strum(default, transparent)]
    Unknown(String),
}

#[derive(
    Debug, Clone, PartialEq, Eq, AsRefStr, Display, EnumString, SerializeDisplay, DeserializeFromStr,
)]
#[strum(serialize_all = "SCREAMING_SNAKE_CASE")]
pub(super) enum FinishReason {
    #[strum(to_string = "FINISH_REASON_UNSPECIFIED")]
    Unspecified,
    Stop,
    MaxTokens,
    Safety,
    Recitation,
    Language,
    Blocklist,
    ProhibitedContent,
    Spii,
    ImageSafety,
    ImageProhibitedContent,
    ImageRecitation,
    MalformedFunctionCall,
    NoImage,
    UnexpectedToolCall,
    ImageOther,
    TooManyToolCalls,
    MissingThoughtSignature,
    MalformedResponse,
    Escalation,
    PupLimitedDisabled,
    Continuation,
    Other,
    #[strum(default, transparent)]
    Unknown(String),
}

impl From<&crate::EnumToken<crate::StopReason>> for FinishReason {
    fn from(reason: &crate::EnumToken<crate::StopReason>) -> Self {
        match reason.value() {
            Some(
                crate::StopReason::EndTurn
                | crate::StopReason::StopSequence
                | crate::StopReason::ToolUse,
            ) => Self::Stop,
            Some(crate::StopReason::MaxTokens) => Self::MaxTokens,
            Some(crate::StopReason::Refusal(_)) => Self::Safety,
            Some(crate::StopReason::RequiresContinuation) => Self::Continuation,
            Some(crate::StopReason::PauseTurn | crate::StopReason::Incomplete) => Self::Other,
            // Only Gemini's own reasons pass through; a foreign one would be
            // an invalid enum value for Gemini clients.
            None => match reason.text().parse() {
                Ok(Self::Unknown(_)) | Err(_) => Self::Stop,
                Ok(reason) => reason,
            },
        }
    }
}

impl From<&FinishReason> for crate::EnumToken<crate::StopReason> {
    fn from(reason: &FinishReason) -> Self {
        use crate::StopReason as Normalized;
        let value = match reason {
            FinishReason::Stop | FinishReason::Unspecified => Some(Normalized::EndTurn),
            FinishReason::MaxTokens => Some(Normalized::MaxTokens),
            FinishReason::Continuation => Some(Normalized::RequiresContinuation),
            FinishReason::Safety
            | FinishReason::Recitation
            | FinishReason::Language
            | FinishReason::Blocklist
            | FinishReason::ProhibitedContent
            | FinishReason::Spii
            | FinishReason::ImageSafety
            | FinishReason::ImageOther
            | FinishReason::ImageProhibitedContent
            | FinishReason::ImageRecitation
            | FinishReason::Escalation => {
                Some(Normalized::Refusal(crate::RefusalCause::ContentFilter))
            }
            FinishReason::MalformedFunctionCall
            | FinishReason::NoImage
            | FinishReason::UnexpectedToolCall
            | FinishReason::TooManyToolCalls
            | FinishReason::MissingThoughtSignature
            | FinishReason::MalformedResponse => Some(Normalized::Incomplete),
            FinishReason::Other | FinishReason::PupLimitedDisabled | FinishReason::Unknown(_) => {
                None
            }
        };
        Self::from_parsed(value, AsRef::<str>::as_ref(reason).to_owned())
    }
}

#[derive(
    Debug, Clone, PartialEq, Eq, AsRefStr, Display, EnumString, SerializeDisplay, DeserializeFromStr,
)]
#[strum(serialize_all = "snake_case")]
pub(super) enum ResponseMimeType {
    #[strum(to_string = "text/plain")]
    Text,
    #[strum(to_string = "application/json")]
    Json,
    #[strum(default, transparent)]
    Unknown(String),
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct GenerateContentRequest {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) contents: Vec<Content>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "system_instruction")]
    pub(super) system_instruction: Option<Content>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) tools: Vec<Tool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "tool_config")]
    pub(super) tool_config: Option<ToolConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "generation_config")]
    pub(super) generation_config: Option<GenerationConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) model: Option<String>,
    #[serde(default, flatten)]
    pub(super) extra: Map<String, Value>,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Content {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) role: Option<WireRole>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) parts: Vec<Part>,
    #[serde(default, flatten)]
    pub(super) extra: Map<String, Value>,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Part {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "inline_data")]
    pub(super) inline_data: Option<Blob>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "file_data")]
    pub(super) file_data: Option<FileData>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "function_call")]
    pub(super) function_call: Option<FunctionCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "function_response")]
    pub(super) function_response: Option<FunctionResponse>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) thought: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "thought_signature")]
    pub(super) thought_signature: Option<String>,
    #[serde(default, flatten)]
    pub(super) extra: Map<String, Value>,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Blob {
    #[serde(default)]
    #[serde(alias = "mime_type")]
    pub(super) mime_type: String,
    #[serde(default)]
    pub(super) data: String,
    #[serde(default, flatten)]
    pub(super) extra: Map<String, Value>,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct FileData {
    #[serde(default)]
    #[serde(alias = "mime_type")]
    pub(super) mime_type: String,
    #[serde(default)]
    #[serde(alias = "file_uri")]
    pub(super) file_uri: String,
    #[serde(default, flatten)]
    pub(super) extra: Map<String, Value>,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct FunctionCall {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) id: Option<String>,
    pub(super) name: String,
    #[serde(default = "empty_object")]
    pub(super) args: Value,
    #[serde(default, flatten)]
    pub(super) extra: Map<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct FunctionResponse {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) id: Option<String>,
    pub(super) name: Option<String>,
    #[serde(default = "empty_object")]
    pub(super) response: Value,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) parts: Vec<Part>,
    #[serde(default, flatten)]
    pub(super) extra: Map<String, Value>,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Tool {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[serde(alias = "function_declarations")]
    pub(super) function_declarations: Vec<FunctionDeclaration>,
    #[serde(default, flatten)]
    pub(super) extra: Map<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct FunctionDeclaration {
    pub(super) name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "parameters_json_schema")]
    pub(super) parameters_json_schema: Option<Value>,
    #[serde(default, flatten)]
    pub(super) extra: Map<String, Value>,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct ToolConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "function_calling_config")]
    pub(super) function_calling_config: Option<FunctionCallingConfig>,
    #[serde(default, flatten)]
    pub(super) extra: Map<String, Value>,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct FunctionCallingConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) mode: Option<FunctionCallingMode>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[serde(alias = "allowed_function_names")]
    pub(super) allowed_function_names: Vec<String>,
    #[serde(default, flatten)]
    pub(super) extra: Map<String, Value>,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct GenerationConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "max_output_tokens")]
    pub(super) max_output_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "top_p")]
    pub(super) top_p: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "top_k")]
    pub(super) top_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[serde(alias = "stop_sequences")]
    pub(super) stop_sequences: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) seed: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "presence_penalty")]
    pub(super) presence_penalty: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "frequency_penalty")]
    pub(super) frequency_penalty: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "response_mime_type")]
    pub(super) response_mime_type: Option<ResponseMimeType>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "response_json_schema")]
    pub(super) response_json_schema: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "thinking_config")]
    pub(super) thinking_config: Option<ThinkingConfig>,
    #[serde(default, flatten)]
    pub(super) extra: Map<String, Value>,
}

// Serde normally treats both an absent Option field and a present null as None.
fn present_value<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Value>, D::Error> {
    Value::deserialize(deserializer).map(Some)
}

#[derive(
    Debug, Clone, PartialEq, Eq, AsRefStr, Display, EnumString, SerializeDisplay, DeserializeFromStr,
)]
#[strum(serialize_all = "snake_case", ascii_case_insensitive)]
pub(crate) enum ThinkingLevel {
    #[strum(to_string = "THINKING_LEVEL_UNSPECIFIED")]
    Unspecified,
    Minimal,
    Low,
    Medium,
    High,
    #[strum(to_string = "xhigh")]
    XHigh,
    #[strum(default, transparent)]
    Other(String),
}

impl ThinkingLevel {
    pub(crate) fn from_effort(
        effort: &crate::EnumToken<crate::ReasoningEffort>,
        translated: bool,
        levels: crate::ReasoningLevels,
    ) -> Option<String> {
        let level = if translated {
            levels.gemini_level(*effort.value()?)
        } else {
            provider_effort_text(effort).parse().ok()?
        };
        Some(level.to_string())
    }
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct ThinkingConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "thinking_level")]
    pub(super) thinking_level: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "thinking_budget", deserialize_with = "present_value")]
    pub(super) thinking_budget: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "include_thoughts")]
    pub(super) include_thoughts: Option<bool>,
    #[serde(default, flatten)]
    pub(super) extra: Map<String, Value>,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct GenerateContentResponse {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) candidates: Vec<Candidate>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "prompt_feedback")]
    pub(super) prompt_feedback: Option<PromptFeedback>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "usage_metadata")]
    pub(super) usage_metadata: Option<UsageMetadata>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "model_version")]
    pub(super) model_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "response_id")]
    pub(super) response_id: Option<String>,
    #[serde(default, flatten)]
    pub(super) extra: Map<String, Value>,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Candidate {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) content: Option<Content>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "finish_reason")]
    pub(super) finish_reason: Option<FinishReason>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[serde(alias = "safety_ratings")]
    pub(super) safety_ratings: Vec<SafetyRating>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) index: Option<u32>,
    #[serde(default, flatten)]
    pub(super) extra: Map<String, Value>,
}

#[derive(
    Debug, Clone, PartialEq, Eq, AsRefStr, Display, EnumString, SerializeDisplay, DeserializeFromStr,
)]
#[strum(serialize_all = "SCREAMING_SNAKE_CASE")]
pub(super) enum BlockReason {
    #[strum(to_string = "BLOCK_REASON_UNSPECIFIED")]
    Unspecified,
    Safety,
    #[strum(to_string = "OTHER")]
    OtherReason,
    Blocklist,
    ProhibitedContent,
    ImageSafety,
    ModelArmor,
    #[strum(default, transparent)]
    Other(String),
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct PromptFeedback {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "block_reason")]
    pub(super) block_reason: Option<BlockReason>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[serde(alias = "safety_ratings")]
    pub(super) safety_ratings: Vec<SafetyRating>,
    #[serde(default, flatten)]
    pub(super) extra: Map<String, Value>,
}

impl PromptFeedback {
    pub(super) const fn is_blocked(&self) -> bool {
        matches!(&self.block_reason, Some(reason) if !matches!(reason, BlockReason::Unspecified))
    }
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct SafetyRating {
    #[serde(default)]
    pub(super) category: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) probability: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) blocked: Option<bool>,
    #[serde(default, flatten)]
    pub(super) extra: Map<String, Value>,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct UsageMetadata {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "prompt_token_count")]
    pub(super) prompt_token_count: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "candidates_token_count")]
    pub(super) candidates_token_count: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "cached_content_token_count")]
    pub(super) cached_content_token_count: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "thoughts_token_count")]
    pub(super) thoughts_token_count: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "total_token_count")]
    pub(super) total_token_count: Option<u64>,
    #[serde(default, flatten)]
    pub(super) extra: Map<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct ErrorEnvelope {
    pub(super) error: ProviderError,
}

#[derive(
    Debug, Clone, PartialEq, Eq, AsRefStr, Display, EnumString, SerializeDisplay, DeserializeFromStr,
)]
#[strum(serialize_all = "SCREAMING_SNAKE_CASE")]
pub(super) enum RpcStatus {
    Cancelled,
    Unknown,
    InvalidArgument,
    DeadlineExceeded,
    NotFound,
    AlreadyExists,
    PermissionDenied,
    ResourceExhausted,
    FailedPrecondition,
    Aborted,
    OutOfRange,
    Unimplemented,
    Internal,
    Unavailable,
    DataLoss,
    Unauthenticated,
    #[strum(default, transparent)]
    Other(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct ProviderError {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) code: Option<u16>,
    #[serde(default)]
    pub(super) message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) status: Option<RpcStatus>,
    #[serde(default, flatten)]
    pub(super) extra: Map<String, Value>,
}

fn empty_object() -> Value {
    Value::Object(Map::new())
}
