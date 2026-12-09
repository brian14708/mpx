use core::fmt;

use bon::Builder;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::{AdapterContext, DiagnosticKind, Extra, Protocol, ReasoningSeal};

/// A stable identifier joining a tool call to its result.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ToolCallId(String);

impl ToolCallId {
    /// Creates an identifier from provider or synthesized text.
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    /// Returns the identifier text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Consumes the newtype and returns its text.
    #[must_use]
    pub fn into_string(self) -> String {
        self.0
    }
}

impl fmt::Display for ToolCallId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<String> for ToolCallId {
    fn from(value: String) -> Self {
        Self(value)
    }
}

impl From<&str> for ToolCallId {
    fn from(value: &str) -> Self {
        Self(value.to_owned())
    }
}

impl AsRef<str> for ToolCallId {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

/// Exact payload of a function or free-form tool call.
///
/// Keeping the original text avoids re-escaping arguments during replay and
/// continuation. Use [`ToolArguments::value`] when structured access is needed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolArguments {
    /// The exact input of a free-form tool.
    Text(String),
    /// Function arguments as a JSON string, including incomplete input.
    #[serde(untagged)]
    Json(String),
}

impl ToolArguments {
    /// Creates arguments from their JSON representation.
    pub fn new(text: impl Into<String>) -> Self {
        Self::Json(text.into())
    }

    /// Creates a free-form payload.
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text(text.into())
    }

    /// Whether the call carries a free-form payload.
    #[must_use]
    pub const fn is_text(&self) -> bool {
        matches!(self, Self::Text(_))
    }

    /// Returns the original payload text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        match self {
            Self::Json(text) | Self::Text(text) => text,
        }
    }

    /// Parses the arguments as JSON.
    pub fn value(&self) -> serde_json::Result<serde_json::Value> {
        serde_json::from_str(self.as_str())
    }

    /// Parses the arguments, treating empty text as an empty object.
    pub(crate) fn value_or_empty_object(&self) -> serde_json::Result<serde_json::Value> {
        if self.as_str().is_empty() {
            Ok(serde_json::Value::Object(serde_json::Map::new()))
        } else {
            self.value()
        }
    }

    /// Whether the arguments are empty or contain only the JSON placeholder `{}`.
    #[must_use]
    pub fn is_trivial(&self) -> bool {
        self.as_str().is_empty() || (!self.is_text() && self.as_str() == "{}")
    }

    /// Replaces the arguments with a JSON value's compact representation.
    pub fn set(&mut self, value: &serde_json::Value) {
        *self = Self::Json(value.to_string());
    }

    pub(crate) const fn as_mut_string(&mut self) -> &mut String {
        match self {
            Self::Json(text) | Self::Text(text) => text,
        }
    }

    /// Consumes the newtype and returns the exact argument text.
    #[must_use]
    pub fn into_string(self) -> String {
        match self {
            Self::Json(text) | Self::Text(text) => text,
        }
    }
}

impl Default for ToolArguments {
    fn default() -> Self {
        Self::Json("{}".to_owned())
    }
}

impl From<String> for ToolArguments {
    fn from(value: String) -> Self {
        Self::Json(value)
    }
}

impl From<&str> for ToolArguments {
    fn from(value: &str) -> Self {
        Self::Json(value.to_owned())
    }
}

impl AsRef<str> for ToolArguments {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Display for ToolArguments {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Conversation role in the model request history.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Role {
    /// A system instruction that remains at its conversation position.
    System,
    /// `OpenAI` developer instructions.
    Developer,
    /// User-provided input.
    User,
    /// Model-generated output.
    Assistant,
    /// Output from a previously requested tool.
    Tool,
    /// A provider-defined role preserved as its wire spelling.
    Other(String),
}

impl Role {
    /// Returns the role's wire spelling.
    #[must_use]
    pub fn as_str(&self) -> &str {
        match self {
            Self::System => "system",
            Self::Developer => "developer",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
            Self::Other(role) => role,
        }
    }

    pub(crate) const fn is_instruction(&self) -> bool {
        matches!(self, Self::System | Self::Developer)
    }
}

impl From<String> for Role {
    fn from(role: String) -> Self {
        match role.as_str() {
            "system" => Self::System,
            "developer" => Self::Developer,
            "user" => Self::User,
            "assistant" => Self::Assistant,
            "tool" => Self::Tool,
            _ => Self::Other(role),
        }
    }
}

impl From<&str> for Role {
    fn from(role: &str) -> Self {
        match role {
            "system" => Self::System,
            "developer" => Self::Developer,
            "user" => Self::User,
            "assistant" => Self::Assistant,
            "tool" => Self::Tool,
            _ => Self::Other(role.to_owned()),
        }
    }
}

impl fmt::Display for Role {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl Serialize for Role {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for Role {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        String::deserialize(deserializer).map(Self::from)
    }
}

/// Location and encoding of media content.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MediaSource {
    /// A remote URL.
    Url {
        /// Media location.
        url: String,
        /// MIME type when supplied by the client.
        media_type: Option<String>,
    },
    /// Base64-encoded inline bytes.
    Base64 {
        /// MIME type of the decoded bytes.
        media_type: String,
        /// Base64 payload without a data-URL prefix.
        ///
        /// Shared so copies of a request carrying inline media stay cheap.
        data: std::sync::Arc<str>,
    },
    /// A provider-hosted file reference.
    File {
        /// Provider file identifier.
        file_id: String,
        /// MIME type when known.
        media_type: Option<String>,
        /// Protocol whose provider stores the file, when known.
        ///
        /// Another provider cannot open the reference.
        owner: Option<Protocol>,
    },
}

/// Requested fidelity for an image input.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageDetail {
    /// Low-resolution processing.
    Low,
    /// High-resolution processing.
    High,
    /// Provider-selected resolution.
    Auto,
    /// The image at its original resolution, as `OpenAI` Responses offers.
    Original,
}

impl ImageDetail {
    /// Returns the `OpenAI` wire spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::High => "high",
            Self::Auto => "auto",
            Self::Original => "original",
        }
    }

    /// Parses an `OpenAI` wire spelling.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "low" => Some(Self::Low),
            "high" => Some(Self::High),
            "auto" => Some(Self::Auto),
            "original" => Some(Self::Original),
            _ => None,
        }
    }
}

impl MediaSource {
    /// Returns the supplied media type or infers it from the source when possible.
    #[must_use]
    pub fn effective_media_type(&self) -> Option<String> {
        crate::media::effective_media_type(self)
    }

    /// Rewrites inline URL-safe or unpadded base64 as standard, padded base64.
    ///
    /// Google's SDKs write inline bytes with the URL-safe alphabet, which
    /// other providers reject. Applies to [`Self::Base64`] data and to
    /// base64 `data:` URLs. Returns whether the source changed.
    pub(crate) fn needs_base64_normalization(&self) -> bool {
        match self {
            Self::Base64 { data, .. } => base64_needs_fix(data),
            Self::Url { url, .. } => crate::media::split_base64_data_url(url)
                .is_some_and(|(_, payload)| base64_needs_fix(payload)),
            Self::File { .. } => false,
        }
    }

    pub(crate) fn normalize_base64(&mut self) -> bool {
        match self {
            Self::Base64 { data, .. } => standard_base64(data)
                .map(|fixed| *data = fixed.into())
                .is_some(),
            Self::Url { url, .. } => {
                let Some((head, payload)) = crate::media::split_base64_data_url(url) else {
                    return false;
                };
                let Some(fixed) = standard_base64(payload) else {
                    return false;
                };
                *url = format!("data:{head},{fixed}");
                true
            }
            Self::File { .. } => false,
        }
    }
}

/// Whether `data` uses the URL-safe alphabet or omits padding and can be
/// rewritten as standard base64.
fn base64_needs_fix(data: &str) -> bool {
    // Inline media runs to megabytes: scan bytes with memchr, not chars.
    let bytes = data.as_bytes();
    let url_safe = memchr::memchr2(b'-', b'_', bytes).is_some();
    if !url_safe && data.len() % 4 == 0 {
        return false;
    }
    if url_safe && memchr::memchr2(b'+', b'/', bytes).is_some() {
        return false;
    }
    let trimmed = data.trim_end_matches('=');
    trimmed.len() % 4 != 1
        && trimmed
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'+' | b'/'))
}

/// Returns `data` as standard, padded base64 when it uses the URL-safe
/// alphabet or omits padding; `None` when it is already standard or is
/// neither alphabet.
pub(crate) fn standard_base64(data: &str) -> Option<String> {
    if !base64_needs_fix(data) {
        return None;
    }
    let trimmed = data.trim_end_matches('=');
    let mut fixed = String::with_capacity(trimmed.len() + 3);
    fixed.extend(trimmed.chars().map(|character| match character {
        '-' => '+',
        '_' => '/',
        other => other,
    }));
    while fixed.len() % 4 != 0 {
        fixed.push('=');
    }
    Some(fixed)
}

/// One item in normalized web-search output.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Builder, Serialize, Deserialize)]
pub struct SearchResult {
    /// Result title.
    #[builder(into)]
    pub title: Option<String>,
    /// Result URL.
    #[builder(into)]
    pub url: Option<String>,
    /// Snippet or page text.
    #[builder(into)]
    pub text: Option<String>,
    /// Unmodeled origin-protocol fields.
    pub extra: Option<Extra>,
}

/// Who executes a tool call and supplies its result.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolExecutor {
    /// The client executes the tool and returns its result.
    #[default]
    Client,
    /// The provider executes the tool.
    Provider,
}

impl ToolExecutor {
    #[allow(clippy::trivially_copy_pass_by_ref)] // Serde passes the field by reference.
    const fn is_client(&self) -> bool {
        matches!(self, Self::Client)
    }
}

/// A content block shared by model requests, model responses, and streams.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentBlock {
    /// Visible text.
    Text {
        /// Text contents.
        #[serde(default, skip_serializing_if = "String::is_empty")]
        text: String,
        /// Unmodeled fields on the original block.
        extra: Option<Extra>,
    },
    /// Structured JSON content supplied by a tool or provider.
    Json {
        /// JSON content.
        value: serde_json::Value,
        /// Unmodeled fields on the original block.
        extra: Option<Extra>,
    },
    /// An image input or output.
    Image {
        /// Image location or bytes.
        source: MediaSource,
        /// Requested processing fidelity, when supplied.
        detail: Option<ImageDetail>,
        /// Unmodeled fields on the original block.
        extra: Option<Extra>,
    },
    /// A file or document.
    File {
        /// File location or bytes.
        source: MediaSource,
        /// Original filename, when supplied.
        filename: Option<String>,
        /// Unmodeled fields on the original block.
        extra: Option<Extra>,
    },
    /// Audio content.
    Audio {
        /// Audio location or bytes.
        source: MediaSource,
        /// Unmodeled fields on the original block.
        extra: Option<Extra>,
    },
    /// Visible reasoning, a summary, or redacted reasoning.
    Reasoning {
        /// Reasoning text, empty for summary-only or redacted blocks.
        #[serde(default, skip_serializing_if = "String::is_empty")]
        text: String,
        /// Provider-generated reasoning summaries.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        summary: Vec<String>,
        /// Opaque provider signature or encrypted content.
        seal: Option<ReasoningSeal>,
        /// Whether the provider intentionally redacted this reasoning.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        redacted: bool,
        /// Unmodeled fields on the original block.
        extra: Option<Extra>,
    },
    /// A model request to invoke a tool.
    ToolCall {
        /// Identifier used by the subsequent result.
        id: ToolCallId,
        /// Tool name within its namespace, when present.
        name: String,
        /// Exact function arguments or free-form input.
        arguments: ToolArguments,
        /// Who is responsible for executing the call.
        #[serde(default, skip_serializing_if = "ToolExecutor::is_client")]
        executor: ToolExecutor,
        /// Reasoning seal attached to this call by Gemini.
        seal: Option<ReasoningSeal>,
        /// Unmodeled fields on the original block.
        extra: Option<Extra>,
    },
    /// A client tool's result.
    ToolResult {
        /// Identifier of the matching call.
        call_id: ToolCallId,
        /// Function name, required by Gemini and recovered from history elsewhere.
        name: Option<String>,
        /// Result content.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        content: Vec<Self>,
        /// Tool definitions introduced by this result, in discovery order.
        discovered_tools: Option<Vec<crate::Tool>>,
        /// Whether execution failed.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        is_error: bool,
        /// Unmodeled fields on the original block.
        extra: Option<Extra>,
    },
    /// Results of a provider-hosted web search.
    WebSearchResult {
        /// Search query when exposed by the provider.
        query: Option<String>,
        /// Normalized search results.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        results: Vec<SearchResult>,
        /// Unmodeled fields on the original block.
        extra: Option<Extra>,
    },
    /// Model refusal text.
    Refusal {
        /// Refusal explanation.
        #[serde(default, skip_serializing_if = "String::is_empty")]
        text: String,
        /// Unmodeled fields on the original block.
        extra: Option<Extra>,
    },
    /// A block meaningful only to its origin protocol.
    Native {
        /// Origin protocol.
        protocol: Protocol,
        /// Complete original wire block.
        json: serde_json::Value,
        /// Explicit origin when the provider JSON cannot establish it.
        #[serde(skip_serializing_if = "Option::is_none")]
        message_origin: Option<MessageOrigin>,
    },
}

/// Semantic origin of conversation content.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MessageOrigin {
    /// Input delivered by another agent.
    AgentInput,
    /// System or developer instructions.
    System,
    /// User-provided input.
    User,
    /// Model-generated output.
    Assistant,
    /// Output from a requested tool.
    Tool,
}

impl MessageOrigin {
    /// Returns the compact origin represented by a conversation role.
    #[must_use]
    pub const fn from_role(role: &Role) -> Self {
        match role {
            Role::System | Role::Developer => Self::System,
            Role::User => Self::User,
            Role::Assistant => Self::Assistant,
            Role::Tool => Self::Tool,
            Role::Other(_) => Self::User,
        }
    }
}

impl ContentBlock {
    /// Remove stream bookkeeping that is not part of a replayed conversation item.
    pub fn strip_replay_bookkeeping(&mut self) {
        crate::openai_responses::strip_block_bookkeeping(self);
        if matches!(self, Self::Reasoning { .. })
            && let Some(fields) = self
                .extra_mut()
                .filter(|extra| extra.protocol == Protocol::Responses)
                .map(|extra| &mut extra.fields)
        {
            fields.retain(|key, value| key != "id" || !value.is_string());
        }
        if self.extra().is_some_and(Extra::is_empty)
            && let Some(extra) = self.extra_slot_mut()
        {
            extra.take();
        }
    }

    /// A provider-native context-compaction item, with its content when exposed.
    #[must_use]
    pub fn native_compaction(&self) -> Option<NativeCompaction<'_>> {
        let Self::Native { protocol, json, .. } = self else {
            return None;
        };
        if !matches!(protocol, Protocol::Responses | Protocol::Messages)
            || json.get("type").and_then(serde_json::Value::as_str) != Some("compaction")
        {
            return None;
        }
        let id = json
            .get("id")
            .and_then(serde_json::Value::as_str)
            .filter(|id| !id.is_empty());
        let summary = (*protocol == Protocol::Messages)
            .then(|| json.get("content").and_then(serde_json::Value::as_str))
            .flatten()
            .filter(|text| !text.trim().is_empty());
        Some(NativeCompaction {
            protocol: *protocol,
            id,
            summary,
        })
    }

    /// Returns the original provider fields attached to this block, if present.
    #[must_use]
    pub const fn extra(&self) -> Option<&Extra> {
        match self {
            Self::Text { extra, .. }
            | Self::Json { extra, .. }
            | Self::Image { extra, .. }
            | Self::File { extra, .. }
            | Self::Audio { extra, .. }
            | Self::Reasoning { extra, .. }
            | Self::ToolCall { extra, .. }
            | Self::ToolResult { extra, .. }
            | Self::WebSearchResult { extra, .. }
            | Self::Refusal { extra, .. } => extra.as_ref(),
            Self::Native { .. } => None,
        }
    }

    /// Returns mutable access to the original provider fields attached to this block.
    pub const fn extra_mut(&mut self) -> Option<&mut Extra> {
        match self.extra_slot_mut() {
            Some(slot) => slot.as_mut(),
            None => None,
        }
    }

    pub(crate) const fn extra_slot_mut(&mut self) -> Option<&mut Option<Extra>> {
        match self {
            Self::Text { extra, .. }
            | Self::Json { extra, .. }
            | Self::Image { extra, .. }
            | Self::File { extra, .. }
            | Self::Audio { extra, .. }
            | Self::Reasoning { extra, .. }
            | Self::ToolCall { extra, .. }
            | Self::ToolResult { extra, .. }
            | Self::WebSearchResult { extra, .. }
            | Self::Refusal { extra, .. } => Some(extra),
            Self::Native { .. } => None,
        }
    }

    /// Returns the media source of an image, file, or audio block.
    pub(crate) const fn media_source_mut(&mut self) -> Option<&mut MediaSource> {
        match self {
            Self::Image { source, .. } | Self::File { source, .. } | Self::Audio { source, .. } => {
                Some(source)
            }
            _ => None,
        }
    }

    /// Visits this block and every nested tool-result block.
    pub fn visit_mut(&mut self, visitor: &mut impl FnMut(&mut Self)) {
        crate::request::visit_slice(std::slice::from_mut(self), visitor);
    }

    /// Creates a text block with no extra fields.
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text {
            text: text.into(),
            extra: None,
        }
    }

    /// Creates a protocol-native block with an optional message origin.
    #[must_use]
    pub const fn native(
        protocol: Protocol,
        json: serde_json::Value,
        message_origin: Option<MessageOrigin>,
    ) -> Self {
        Self::Native {
            protocol,
            json,
            message_origin,
        }
    }

    /// Returns the origin established by this block without its message role.
    ///
    /// `None` means the block is generic content whose origin comes from the
    /// surrounding [`Message`] role.
    #[must_use]
    pub const fn message_origin(&self) -> Option<MessageOrigin> {
        match self {
            Self::Native {
                message_origin: Some(origin),
                ..
            } => Some(*origin),
            Self::Reasoning { .. }
            | Self::ToolCall { .. }
            | Self::WebSearchResult { .. }
            | Self::Refusal { .. } => Some(MessageOrigin::Assistant),
            Self::ToolResult { .. } => Some(MessageOrigin::Tool),
            Self::Native {
                message_origin: None,
                ..
            }
            | Self::Text { .. }
            | Self::Json { .. }
            | Self::Image { .. }
            | Self::File { .. }
            | Self::Audio { .. } => None,
        }
    }

    /// Returns the block's origin, using the message role for generic content.
    #[must_use]
    pub const fn message_origin_for(&self, role: &Role) -> MessageOrigin {
        match self.message_origin() {
            Some(origin) => origin,
            None => MessageOrigin::from_role(role),
        }
    }

    /// Creates an empty reasoning block.
    #[must_use]
    pub const fn reasoning() -> Self {
        Self::Reasoning {
            text: String::new(),
            summary: Vec::new(),
            seal: None,
            redacted: false,
            extra: None,
        }
    }

    /// Creates a tool call with no seal or extra fields.
    pub fn tool_call(
        id: impl Into<ToolCallId>,
        name: impl Into<String>,
        arguments: impl Into<ToolArguments>,
    ) -> Self {
        Self::ToolCall {
            id: id.into(),
            name: name.into(),
            arguments: arguments.into(),
            executor: ToolExecutor::Client,
            seal: None,
            extra: None,
        }
    }

    /// Returns the namespace and local name when the original call carried both.
    #[must_use]
    pub fn native_tool_call_name(&self) -> Option<(&str, &str)> {
        let Self::ToolCall { name, extra, .. } = self else {
            return None;
        };
        Some((
            crate::openai_responses::call_namespace(extra.as_ref())?,
            name,
        ))
    }

    /// Returns the executor of a tool call.
    #[must_use]
    pub fn tool_executor(&self) -> Option<ToolExecutor> {
        let Self::ToolCall {
            executor, extra, ..
        } = self
        else {
            return None;
        };
        // Older serialized blocks stored Anthropic's execution mode in Extra.
        if *executor == ToolExecutor::Client
            && extra.as_ref().is_some_and(|extra| {
                extra.protocol == Protocol::Messages
                    && extra.fields.get("type").and_then(serde_json::Value::as_str)
                        == Some("server_tool_use")
            })
        {
            return Some(ToolExecutor::Provider);
        }
        Some(*executor)
    }

    /// Returns a short content-kind name useful in diagnostics.
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::Text { .. } => "text",
            Self::Json { .. } => "json",
            Self::Image { .. } => "image",
            Self::File { .. } => "file",
            Self::Audio { .. } => "audio",
            Self::Reasoning { .. } => "reasoning",
            Self::ToolCall { .. } => "tool_call",
            Self::ToolResult { .. } => "tool_result",
            Self::WebSearchResult { .. } => "web_search_result",
            Self::Refusal { .. } => "refusal",
            Self::Native { .. } => "native",
        }
    }
}

/// The observable fields of a native context-compaction item.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeCompaction<'a> {
    /// The provider protocol that owns the item.
    pub protocol: Protocol,
    /// Provider-assigned item identity, when supplied.
    pub id: Option<&'a str>,
    /// Readable context summary, when the provider exposes it.
    pub summary: Option<&'a str>,
}

/// One conversation message.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Builder, Serialize, Deserialize)]
pub struct Message {
    /// Message role.
    pub role: Role,
    /// Ordered content blocks.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub content: Vec<ContentBlock>,
    /// Unmodeled message-level fields.
    pub extra: Option<Extra>,
}

impl Message {
    /// Separates the instruction prefix from the ordered conversation.
    pub(crate) fn split_instruction_prefix(messages: &[Self]) -> (&[Self], &[Self]) {
        let end = messages
            .iter()
            .position(|message| !message.role.is_instruction())
            .unwrap_or(messages.len());
        messages.split_at(end)
    }

    /// Carries an instruction in place on a wire without an instruction role.
    pub(crate) fn instruction_reminder(
        &self,
        protocol: Protocol,
        path: impl Into<String>,
        cx: &AdapterContext,
    ) -> crate::Result<Self> {
        cx.diagnose(
            DiagnosticKind::Approximated,
            protocol,
            path,
            "an in-conversation instruction was sent as a user reminder",
        )?;
        let plain_text: Option<Vec<_>> = self
            .content
            .iter()
            .map(|block| match block {
                ContentBlock::Text { text, extra }
                    if extra.as_ref().is_none_or(Extra::is_empty) =>
                {
                    Some(text.as_str())
                }
                _ => None,
            })
            .collect();
        let content = if let Some(text) = plain_text {
            vec![ContentBlock::text(format!(
                "<system-reminder>\n{}\n</system-reminder>",
                text.join("\n")
            ))]
        } else {
            let mut blocks = Vec::with_capacity(self.content.len() + 2);
            blocks.push(ContentBlock::text("<system-reminder>\n"));
            blocks.extend(self.content.iter().cloned());
            blocks.push(ContentBlock::text("\n</system-reminder>"));
            blocks
        };
        Ok(Self {
            role: Role::User,
            content,
            extra: None,
        })
    }

    /// Creates a plain-text message with no extra fields.
    pub fn text(role: Role, text: impl Into<String>) -> Self {
        Self {
            role,
            content: vec![ContentBlock::text(text)],
            extra: None,
        }
    }

    pub(crate) fn split_tool_results(self, source: Role, output: &mut Vec<Self>) {
        if self.role != source {
            output.push(self);
            return;
        }
        let mut role = source.clone();
        let mut content = Vec::new();
        for block in self.content {
            let next_role = if matches!(block, ContentBlock::ToolResult { .. }) {
                Role::Tool
            } else {
                source.clone()
            };
            if next_role != role && !content.is_empty() {
                output.push(Self {
                    role,
                    content: std::mem::take(&mut content),
                    extra: None,
                });
            }
            role = next_role;
            content.push(block);
        }
        if !content.is_empty() {
            output.push(Self {
                role,
                content,
                extra: self.extra,
            });
        }
    }
}

#[cfg(test)]
mod base64_tests {
    use super::{MediaSource, standard_base64};

    #[test]
    fn url_safe_and_unpadded_base64_become_standard() {
        assert_eq!(standard_base64("ab-_cd").as_deref(), Some("ab+/cd=="));
        assert_eq!(standard_base64("abc").as_deref(), Some("abc="));
        assert_eq!(standard_base64("ab+/"), None);
        assert_eq!(standard_base64("ab-/"), None);
        assert_eq!(standard_base64("a"), None);
        let mut source = MediaSource::Url {
            url: "data:image/png;base64,_-8".to_owned(),
            media_type: None,
        };
        assert!(source.normalize_base64());
        assert_eq!(
            source,
            MediaSource::Url {
                url: "data:image/png;base64,/+8=".to_owned(),
                media_type: None,
            }
        );
    }
}

#[cfg(test)]
mod origin_tests {
    use serde_json::json;

    use super::{ContentBlock, MessageOrigin, Protocol, Role, ToolCallId};

    #[test]
    fn message_origin_uses_block_type_then_message_role() {
        let text = ContentBlock::text("content");
        assert_eq!(text.message_origin(), None);
        assert_eq!(
            text.message_origin_for(&Role::Developer),
            MessageOrigin::System
        );
        assert_eq!(text.message_origin_for(&Role::User), MessageOrigin::User);

        assert_eq!(
            ContentBlock::reasoning().message_origin(),
            Some(MessageOrigin::Assistant)
        );
        assert_eq!(
            ContentBlock::tool_call("call", "tool", "{}").message_origin(),
            Some(MessageOrigin::Assistant)
        );

        let tool_result = ContentBlock::ToolResult {
            call_id: ToolCallId::new("call"),
            name: None,
            content: Vec::new(),
            discovered_tools: None,
            is_error: false,
            extra: None,
        };
        assert_eq!(
            tool_result.message_origin_for(&Role::User),
            MessageOrigin::Tool
        );

        let agent_input = ContentBlock::native(
            Protocol::Responses,
            json!({"type": "agent_message"}),
            Some(MessageOrigin::AgentInput),
        );
        assert_eq!(
            agent_input.message_origin(),
            Some(MessageOrigin::AgentInput)
        );
    }

    #[test]
    fn native_message_origin_round_trips() {
        let block = ContentBlock::native(
            Protocol::Responses,
            json!({"type": "agent_message"}),
            Some(MessageOrigin::AgentInput),
        );
        let encoded = serde_json::to_value(&block).unwrap();
        assert_eq!(encoded["message_origin"], "agent_input");
        assert_eq!(
            serde_json::from_value::<ContentBlock>(encoded).unwrap(),
            block
        );
    }

    #[test]
    fn ordinary_native_block_omits_message_origin() {
        let block = ContentBlock::native(Protocol::Responses, json!({"type": "future_item"}), None);
        let encoded = serde_json::to_value(&block).unwrap();
        assert!(encoded.get("message_origin").is_none());
        assert_eq!(
            serde_json::from_value::<ContentBlock>(encoded).unwrap(),
            block
        );
    }

    #[test]
    fn arbitrary_roles_round_trip_as_strings() {
        let role = Role::Other("critic".to_owned());
        assert_eq!(serde_json::to_value(&role).unwrap(), json!("critic"));
        assert_eq!(
            serde_json::from_value::<Role>(json!("critic")).unwrap(),
            role
        );
        assert_eq!(
            serde_json::from_value::<Role>(json!("assistant")).unwrap(),
            Role::Assistant
        );
    }
}
