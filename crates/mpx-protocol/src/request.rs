use std::{borrow::Borrow, fmt};

use bon::Builder;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::{
    ContentBlock, EnumToken, Extensions, Message, OutputFormat, ReasoningParams, SamplingParams,
    ServiceTier, Tool, ToolChoice, json::nonempty,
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
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ResponseId(String);

impl ResponseId {
    /// Creates an identifier from provider text.
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    /// Returns whether the identifier is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Returns the identifier text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl PartialEq<str> for ResponseId {
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}

impl PartialEq<&str> for ResponseId {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

impl PartialEq<String> for ResponseId {
    fn eq(&self, other: &String) -> bool {
        self.as_str() == other.as_str()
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
    /// Ordered conversation history and current input, including instructions at
    /// their effective position. Request-scoped Responses instructions retain
    /// their wire origin for re-encoding.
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
    pub prompt_cache: Option<crate::PromptCachePolicy>,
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
    /// Returns the recognized tool choice, if any.
    #[must_use]
    pub fn tool_choice(&self) -> Option<&ToolChoice> {
        self.tool_choice.as_ref().and_then(EnumToken::value)
    }

    /// Visits every content block, including nested tool-result content.
    pub fn visit_blocks_mut(&mut self, mut visitor: impl FnMut(&mut ContentBlock)) {
        for message in &mut self.messages {
            visit_slice(&mut message.content, &mut visitor);
        }
    }
}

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
