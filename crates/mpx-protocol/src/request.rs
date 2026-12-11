use std::{borrow::Borrow, fmt};

use bon::Builder;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::{
    ContentBlock, EnumToken, Extensions, Message, ModelResponse, OutputFormat, ReasoningParams,
    SamplingParams, ServiceTier, Tool, ToolChoice, json::nonempty,
};

pub(crate) fn session_id_field(fields: &Map<String, Value>) -> Option<String> {
    nonempty(fields.get("session_id")?.as_str()?.trim())
}

pub(crate) fn take_session_id(fields: &mut Map<String, Value>) -> Option<String> {
    let session_id = session_id_field(fields)?;
    fields.remove("session_id");
    Some(session_id)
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

impl Borrow<str> for ResponseId {
    fn borrow(&self) -> &str {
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
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct Continuation {
    /// Previous provider response to continue.
    pub previous_response_id: ResponseId,
    /// Provider-side storage preference.
    pub store: Option<bool>,
}

/// An editable, protocol-independent model request.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Builder, Serialize, Deserialize)]
pub struct ModelRequest {
    /// Provider model identifier.
    #[builder(into)]
    pub model: String,
    /// Client session identifier, extracted from recognized headers or provider fields.
    /// Recognized nonempty values must agree across headers and body fields.
    #[builder(into)]
    pub session_id: Option<String>,
    /// Ordered conversation history and current input, including system instructions.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub messages: Vec<Message>,
    /// Tools available to the model.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<Tool>,
    /// Tool-selection policy, if explicitly supplied.
    #[builder(into)]
    pub tool_choice: Option<EnumToken<ToolChoice>>,
    /// Generation controls.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "crate::json::is_default")]
    pub sampling: SamplingParams,
    /// Reasoning controls.
    pub reasoning: Option<ReasoningParams>,
    /// Structured-output requirements.
    pub output_format: Option<OutputFormat>,
    /// Requested token log probabilities.
    pub logprobs: Option<crate::Logprobs>,
    /// Whether parallel calls are permitted, if explicitly supplied.
    pub parallel_tool_calls: Option<bool>,
    /// Whether the client requested a stream.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub stream: bool,
    /// Client metadata retained for the origin protocol.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub metadata: Map<String, Value>,
    /// Automatic placement, explicit breakpoints, cache key, and cache retention.
    pub prompt_cache: Option<crate::PromptCache>,
    /// Stable, hashed end-user identifier for abuse detection (`safety_identifier`).
    #[builder(into)]
    pub safety_identifier: Option<String>,
    /// Requested processing tier, such as `auto`, `default`, `flex`, or `priority`.
    #[builder(into)]
    pub service_tier: Option<EnumToken<ServiceTier>>,
    /// Optional server-side continuation.
    pub continuation: Option<Continuation>,
    /// Origin wire protocol, when decoded from wire.
    pub protocol: Option<crate::Protocol>,
    /// Reverse-DNS/URI-namespaced extensions (including `mpx.wire.<protocol>`).
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

impl ModelRequest {
    /// Whether `OpenAI` JSON mode needs the adapter to add a mention of JSON.
    pub(crate) fn needs_json_hint(&self) -> bool {
        self.output_format
            .as_ref()
            .is_some_and(|format| format.kind.is(crate::OutputFormatKind::JsonObject))
            && !self
                .messages
                .iter()
                .flat_map(|message| &message.content)
                .any(|block| {
                    matches!(block, ContentBlock::Text { text, .. } if text.to_ascii_lowercase().contains("json"))
                })
    }

    /// Returns the recognized tool choice, if any.
    #[must_use]
    pub fn tool_choice(&self) -> Option<&ToolChoice> {
        self.tool_choice.as_ref().and_then(EnumToken::value)
    }

    /// Moves the string fields Chat Completions and Responses share out of
    /// a decoded body's unknown fields.
    pub(crate) fn take_openai_shared(&mut self, fields: &mut Map<String, Value>) {
        if let Some(Value::String(value)) = fields.get("prompt_cache_retention") {
            self.prompt_cache
                .get_or_insert_with(crate::PromptCache::default)
                .retention = Some(EnumToken::parse_text(value.clone()));
            fields.remove("prompt_cache_retention");
        }
        if let Some(Value::String(value)) = fields.get("service_tier") {
            self.service_tier = Some(value.as_str().into());
            fields.remove("service_tier");
        }
        if let Some(Value::String(value)) = fields.get("prompt_cache_key") {
            self.prompt_cache
                .get_or_insert_with(crate::PromptCache::default)
                .key = Some(value.clone());
            fields.remove("prompt_cache_key");
        }
        if let Some(Value::String(value)) = fields.get("safety_identifier") {
            self.safety_identifier = Some(value.clone());
            fields.remove("safety_identifier");
        }
    }

    /// Writes the fields Chat Completions and Responses share into a body.
    pub(crate) fn put_openai_shared(&self, fields: &mut Map<String, Value>) {
        if let Some(value) = self
            .prompt_cache
            .as_ref()
            .and_then(|cache| cache.key.as_ref())
        {
            fields.insert("prompt_cache_key".to_owned(), Value::String(value.clone()));
        }
        if let Some(value) = &self.safety_identifier {
            fields.insert("safety_identifier".to_owned(), Value::String(value.clone()));
        }
        if let Some(tier) = &self.service_tier {
            fields.insert(
                "service_tier".to_owned(),
                serde_json::json!(tier.wire_text()),
            );
        }
        if let Some(retention) = self
            .prompt_cache
            .as_ref()
            .and_then(|cache| cache.retention.as_ref())
        {
            fields.insert(
                "prompt_cache_retention".to_owned(),
                Value::String(retention.text().to_owned()),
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
    pub fn visit_blocks_mut(&mut self, mut visitor: impl FnMut(&mut ContentBlock)) {
        for message in &mut self.messages {
            visit_slice(&mut message.content, &mut visitor);
        }
    }
}

pub(crate) const JSON_MODE_HINT: &str = "Respond with a single JSON value.";

pub(crate) fn visit_slice(
    blocks: &mut [ContentBlock],
    visitor: &mut impl FnMut(&mut ContentBlock),
) {
    for block in blocks {
        visitor(block);
        match block {
            ContentBlock::ToolResult { content, .. } => visit_slice(content, visitor),
            ContentBlock::Native { fallback, .. } => visit_slice(fallback, visitor),
            _ => {}
        }
    }
}
