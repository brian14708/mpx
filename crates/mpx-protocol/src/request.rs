use std::fmt;

use bon::Builder;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::{
    ContentBlock, Extensions, Extra, Message, ModelResponse, OutputFormat, ReasoningParams, Role,
    SamplingParams, Tool, ToolChoice, json::nonempty,
};

pub(crate) fn session_id_field(fields: &Map<String, Value>) -> Option<String> {
    nonempty(fields.get("session_id")?.as_str()?.trim())
}

pub(crate) fn take_session_id(fields: &mut Map<String, Value>) -> Option<String> {
    let session_id = session_id_field(fields)?;
    fields.remove("session_id");
    Some(session_id)
}

/// A client's prompt-cache retention preference.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "String", into = "String")]
pub enum PromptCacheRetention {
    /// Use the provider's short-lived in-memory cache.
    InMemory,
    /// Request a specific lifetime in seconds.
    Seconds(u64),
    /// A provider value the translator does not interpret.
    Other(String),
}

impl From<String> for PromptCacheRetention {
    fn from(value: String) -> Self {
        if value == "in_memory" {
            return Self::InMemory;
        }
        let duration = [("h", 3600), ("m", 60), ("s", 1)]
            .into_iter()
            .find_map(|(unit, seconds)| {
                value
                    .strip_suffix(unit)?
                    .parse::<u64>()
                    .ok()?
                    .checked_mul(seconds)
            })
            .map(Self::Seconds);
        // Preserve provider strings that do not round-trip in canonical form.
        match duration {
            Some(duration) if duration.to_string() == value => duration,
            _ => Self::Other(value),
        }
    }
}

impl From<PromptCacheRetention> for String {
    fn from(retention: PromptCacheRetention) -> Self {
        match retention {
            PromptCacheRetention::Other(value) => value,
            retention => retention.to_string(),
        }
    }
}

impl fmt::Display for PromptCacheRetention {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InMemory => f.write_str("in_memory"),
            Self::Seconds(seconds) => {
                if *seconds > 0 && seconds.is_multiple_of(3600) {
                    write!(f, "{}h", seconds / 3600)
                } else if *seconds > 0 && seconds.is_multiple_of(60) {
                    write!(f, "{}m", seconds / 60)
                } else {
                    write!(f, "{seconds}s")
                }
            }
            Self::Other(value) => f.write_str(value),
        }
    }
}

/// A provider response identifier used for server-side continuation.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ResponseId(String);

impl ResponseId {
    /// Creates an identifier from provider text.
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    /// Returns the identifier text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Consumes the newtype and returns the identifier text.
    #[must_use]
    pub fn into_string(self) -> String {
        self.0
    }
}

impl From<String> for ResponseId {
    fn from(value: String) -> Self {
        Self(value)
    }
}

impl From<&str> for ResponseId {
    fn from(value: &str) -> Self {
        Self(value.to_owned())
    }
}

impl AsRef<str> for ResponseId {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Display for ResponseId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Server-side continuation state supplied by a model API client.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct Continuation {
    /// Previous provider response to continue.
    pub previous_response_id: ResponseId,
    /// Provider-side storage preference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub store: Option<bool>,
}

/// Which portion of the final assistant message the model should extend.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AssistantPrefill {
    /// Continue the visible answer.
    Answer,
    /// Continue reasoning before generating the answer.
    Reasoning,
}

impl AssistantPrefill {
    pub(crate) fn infer(messages: &[Message]) -> Option<Self> {
        let message = messages
            .last()
            .filter(|message| message.role == Role::Assistant)?;
        if message.content.iter().any(|block| {
            matches!(
                block,
                ContentBlock::ToolCall { .. } | ContentBlock::ToolResult { .. }
            )
        }) {
            return None;
        }
        if message
            .content
            .iter()
            .any(|block| matches!(block, ContentBlock::Text { text, .. } if !text.is_empty()))
        {
            return Some(Self::Answer);
        }
        message
            .content
            .iter()
            .any(|block| matches!(block, ContentBlock::Reasoning { text, .. } if !text.is_empty()))
            .then_some(Self::Reasoning)
    }
}

/// An editable, protocol-independent model request.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Builder, Serialize, Deserialize)]
#[serde(remote = "Self")]
pub struct ModelRequest {
    /// Provider model identifier.
    #[builder(into)]
    pub model: String,
    /// Client session identifier, extracted from recognized headers or provider fields.
    /// Recognized nonempty values must agree across headers and body fields.
    #[builder(into)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// Leading system/developer content in canonical order.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub instructions: Vec<ContentBlock>,
    /// Conversation history and current input.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub messages: Vec<Message>,
    /// Extend the final assistant message as part of the next generation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assistant_prefill: Option<AssistantPrefill>,
    /// Tools available to the model.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<Tool>,
    /// Tool-selection policy, if explicitly supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
    /// Generation controls.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "crate::json::is_default")]
    pub sampling: SamplingParams,
    /// Reasoning controls.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<ReasoningParams>,
    /// Structured-output requirements.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_format: Option<OutputFormat>,
    /// Requested token log probabilities.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<crate::Logprobs>,
    /// Whether parallel calls are permitted, if explicitly supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,
    /// Whether the client requested a stream.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub stream: bool,
    /// Typed provider-specific semantics carried alongside the normalized model.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
    /// Client metadata retained for the origin protocol.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub metadata: Map<String, Value>,
    /// Automatic placement and checked explicit prompt-cache breakpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache: Option<crate::PromptCache>,
    /// Key grouping requests that share a prompt cache (`prompt_cache_key`).
    #[builder(into)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_key: Option<String>,
    /// How long a provider keeps the prompt cache, such as `in_memory` or
    /// `24h` (`prompt_cache_retention`).
    #[builder(into)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_retention: Option<PromptCacheRetention>,
    /// Stable, hashed end-user identifier for abuse detection (`safety_identifier`).
    #[builder(into)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub safety_identifier: Option<String>,
    /// Requested processing tier, such as `auto`, `default`, `flex`, or `priority`.
    #[builder(into)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
    /// Optional server-side continuation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub continuation: Option<Continuation>,
    /// Unknown request fields retained for same-protocol replay.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra: Option<Extra>,
}

impl Serialize for ModelRequest {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        Self::serialize(self, serializer)
    }
}

impl<'de> Deserialize<'de> for ModelRequest {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut request = Self::deserialize(deserializer)?;
        crate::openai_responses::upgrade_tool_choice(&mut request);
        Ok(request)
    }
}

impl ModelRequest {
    /// Fields shared by Chat Completions and Responses, by wire name.
    const OPENAI_SHARED: [&'static str; 3] =
        ["prompt_cache_key", "safety_identifier", "service_tier"];

    const fn openai_shared_mut(&mut self) -> [&mut Option<String>; 3] {
        [
            &mut self.prompt_cache_key,
            &mut self.safety_identifier,
            &mut self.service_tier,
        ]
    }

    /// Moves the string fields Chat Completions and Responses share out of
    /// a decoded body's unknown fields.
    pub(crate) fn take_openai_shared(&mut self, fields: &mut Map<String, Value>) {
        if let Some(Value::String(value)) = fields.get("prompt_cache_retention") {
            self.prompt_cache_retention = Some(value.clone().into());
            fields.remove("prompt_cache_retention");
        }
        for (name, slot) in Self::OPENAI_SHARED
            .into_iter()
            .zip(self.openai_shared_mut())
        {
            if let Some(Value::String(value)) = fields.get(name) {
                *slot = Some(value.clone());
                fields.remove(name);
            }
        }
    }

    /// Writes the fields Chat Completions and Responses share into a body.
    pub(crate) fn put_openai_shared(&self, fields: &mut Map<String, Value>) {
        let values = [
            &self.prompt_cache_key,
            &self.safety_identifier,
            &self.service_tier,
        ];
        for (name, value) in Self::OPENAI_SHARED.into_iter().zip(values) {
            if let Some(value) = value {
                fields.insert(name.to_owned(), Value::String(value.clone()));
            }
        }
        if let Some(retention) = &self.prompt_cache_retention {
            fields.insert(
                "prompt_cache_retention".to_owned(),
                Value::String(retention.to_string()),
            );
        }
    }

    pub(crate) fn openai_metadata(&self) -> Option<Map<String, Value>> {
        let mut metadata = self.metadata.clone();
        // OpenAI allows at most 16 entries and 512 characters per value.
        if let Some(session_id) = &self.session_id
            && !session_id.is_empty()
            && session_id.chars().take(513).count() <= 512
            && (metadata.len() < 16 || metadata.contains_key("session_id"))
        {
            metadata.insert("session_id".to_owned(), Value::String(session_id.clone()));
        }
        (!metadata.is_empty()).then_some(metadata)
    }

    /// Appends a complete model response as one assistant history message.
    ///
    /// Blocks are cloned without altering seals, extension data, or exact tool
    /// argument text, making same-protocol continuation cache-friendly.
    pub fn append_response(&mut self, response: &ModelResponse) {
        self.messages.push(response.to_message());
    }

    /// Visits every content block, including nested tool-result content.
    pub fn visit_blocks_mut(&mut self, visitor: &mut impl FnMut(&mut ContentBlock)) {
        visit_slice(&mut self.instructions, visitor);
        for message in &mut self.messages {
            visit_slice(&mut message.content, visitor);
        }
    }
}

pub(crate) fn visit_slice(
    blocks: &mut [ContentBlock],
    visitor: &mut impl FnMut(&mut ContentBlock),
) {
    for block in blocks {
        visitor(block);
        if let ContentBlock::ToolResult { content, .. } = block {
            visit_slice(content, visitor);
        }
    }
}
