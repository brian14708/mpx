use core::fmt;

use bon::Builder;
use serde::{Deserialize, Serialize};

use crate::{
    AdapterContext, BlobReference, DiagnosticKind, EnumToken, Extensions, Protocol, ReasoningSeal,
};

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

impl std::borrow::Borrow<str> for ToolCallId {
    fn borrow(&self) -> &str {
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
    pub fn json(text: impl Into<String>) -> Self {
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

/// Recognized conversation roles in the model request history.
#[non_exhaustive]
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Serialize,
    Deserialize,
    strum::EnumString,
    strum::IntoStaticStr,
)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
pub enum Role {
    /// A system instruction that remains at its conversation position.
    System,
    /// User-provided input.
    User,
    /// Model-generated output.
    Assistant,
    /// Output from a previously requested tool.
    Tool,
}

impl Role {
    /// Returns the canonical role name.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }
}

impl From<String> for EnumToken<Role> {
    fn from(text: String) -> Self {
        Self::parse_text(text)
    }
}

impl From<&str> for EnumToken<Role> {
    fn from(text: &str) -> Self {
        Self::parse_text(text.to_owned())
    }
}

impl EnumToken<Role> {
    pub(crate) const fn is_instruction(&self) -> bool {
        matches!(self.value(), Some(Role::System))
    }
}

impl fmt::Display for Role {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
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
    /// A content-addressed or external blob reference.
    Blob(Box<BlobReference>),
}

/// Requested fidelity for an image input.
#[non_exhaustive]
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Hash,
    Serialize,
    Deserialize,
    strum::EnumString,
    strum::IntoStaticStr,
)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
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
}

/// Recognized encodings for inline audio.
#[non_exhaustive]
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Serialize,
    Deserialize,
    strum::EnumString,
    strum::IntoStaticStr,
)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
pub enum AudioFormat {
    /// Waveform audio.
    Wav,
    /// Advanced Audio Coding.
    Aac,
    /// MPEG Layer III audio.
    #[strum(to_string = "mp3", serialize = "mpeg")]
    Mp3,
    /// Free Lossless Audio Codec.
    Flac,
    /// Opus audio.
    Opus,
    /// 16-bit pulse-code modulation.
    Pcm16,
}

impl From<String> for EnumToken<ImageDetail> {
    fn from(text: String) -> Self {
        Self::parse_text(text)
    }
}

impl From<&str> for EnumToken<ImageDetail> {
    fn from(text: &str) -> Self {
        Self::parse_text(text.to_owned())
    }
}

impl From<String> for EnumToken<AudioFormat> {
    fn from(text: String) -> Self {
        Self::parse_text(text)
    }
}

impl From<&str> for EnumToken<AudioFormat> {
    fn from(text: &str) -> Self {
        Self::parse_text(text.to_owned())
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
            Self::File { .. } | Self::Blob(_) => false,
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
            Self::File { .. } | Self::Blob(_) => false,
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
    /// Namespaced extensions (including `mpx.wire.<protocol>` origin fields).
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Execution plane responsible for running a tool call and supplying its result.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolExecutor {
    /// The agent client or orchestrator executes the tool and returns its result.
    #[default]
    Client,
    /// The runtime workspace or sandbox environment executes the tool.
    Environment,
    /// The model provider or inference router executes the tool server-side.
    Provider,
    /// An external service such as an MCP server or remote API executes the tool.
    External,
}

impl ToolExecutor {
    #[allow(clippy::trivially_copy_pass_by_ref)] // Serde passes the field by reference.
    const fn is_client(&self) -> bool {
        matches!(self, Self::Client)
    }

    /// Whether the tool result is supplied by the caller/harness in a subsequent turn
    /// rather than executed server-side by the model provider.
    #[must_use]
    pub const fn is_caller_supplied(self) -> bool {
        !matches!(self, Self::Provider)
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
        /// Namespaced extensions (including `mpx.wire.<protocol>` origin fields).
        #[serde(default, skip_serializing_if = "Extensions::is_empty")]
        extensions: Extensions,
    },
    /// Structured JSON content supplied by a tool or provider.
    Json {
        /// JSON content.
        value: serde_json::Value,
        /// Namespaced extensions (including `mpx.wire.<protocol>` origin fields).
        #[serde(default, skip_serializing_if = "Extensions::is_empty")]
        extensions: Extensions,
    },
    /// An image input or output.
    Image {
        /// Image location or bytes.
        source: MediaSource,
        /// Requested processing fidelity, when supplied.
        detail: Option<EnumToken<ImageDetail>>,
        /// Namespaced extensions (including `mpx.wire.<protocol>` origin fields).
        #[serde(default, skip_serializing_if = "Extensions::is_empty")]
        extensions: Extensions,
    },
    /// A file or document.
    File {
        /// File location or bytes.
        source: MediaSource,
        /// Original filename, when supplied.
        filename: Option<String>,
        /// Namespaced extensions (including `mpx.wire.<protocol>` origin fields).
        #[serde(default, skip_serializing_if = "Extensions::is_empty")]
        extensions: Extensions,
    },
    /// Audio content.
    Audio {
        /// Audio location or bytes.
        source: MediaSource,
        /// Explicit format token supplied by the provider, when present.
        format: Option<EnumToken<AudioFormat>>,
        /// Namespaced extensions (including `mpx.wire.<protocol>` origin fields).
        #[serde(default, skip_serializing_if = "Extensions::is_empty")]
        extensions: Extensions,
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
        seal: Option<Box<ReasoningSeal>>,
        /// Whether the provider intentionally redacted this reasoning.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        redacted: bool,
        /// Namespaced extensions (including `mpx.wire.<protocol>` origin fields).
        #[serde(default, skip_serializing_if = "Extensions::is_empty")]
        extensions: Extensions,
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
        seal: Option<Box<ReasoningSeal>>,
        /// Namespaced extensions (including `mpx.wire.<protocol>` origin fields).
        #[serde(default, skip_serializing_if = "Extensions::is_empty")]
        extensions: Extensions,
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
        /// Namespaced extensions (including `mpx.wire.<protocol>` origin fields).
        #[serde(default, skip_serializing_if = "Extensions::is_empty")]
        extensions: Extensions,
    },
    /// Results of a provider-hosted web search.
    WebSearchResult {
        /// Search query when exposed by the provider.
        query: Option<String>,
        /// Normalized search results.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        results: Vec<SearchResult>,
        /// Namespaced extensions (including `mpx.wire.<protocol>` origin fields).
        #[serde(default, skip_serializing_if = "Extensions::is_empty")]
        extensions: Extensions,
    },
    /// Model refusal text.
    Refusal {
        /// Refusal explanation.
        #[serde(default, skip_serializing_if = "String::is_empty")]
        text: String,
        /// Namespaced extensions (including `mpx.wire.<protocol>` origin fields).
        #[serde(default, skip_serializing_if = "Extensions::is_empty")]
        extensions: Extensions,
    },
    /// A block meaningful only to its origin protocol.
    Native {
        /// Origin protocol.
        protocol: Protocol,
        /// Complete original wire block.
        json: serde_json::Value,
        /// Ordered normalized content for consumers that cannot use the native payload.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        fallback: Vec<Self>,
    },
}

impl ContentBlock {
    /// Remove stream bookkeeping that is not part of a replayed conversation item.
    pub fn strip_replay_bookkeeping(&mut self, protocol: Option<Protocol>) {
        crate::openai_responses::strip_block_bookkeeping(self);
        if protocol == Some(Protocol::Responses)
            && matches!(self, Self::Reasoning { .. })
            && let Some(ext) = self.extensions_mut()
        {
            ext.retain_wire_fields(Protocol::Responses, |key, value| {
                key != "id" || !value.is_string()
            });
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

    /// Returns the namespaced extensions attached to this block, if supported.
    #[must_use]
    pub const fn extensions(&self) -> Option<&Extensions> {
        match self {
            Self::Text { extensions, .. }
            | Self::Json { extensions, .. }
            | Self::Image { extensions, .. }
            | Self::File { extensions, .. }
            | Self::Audio { extensions, .. }
            | Self::Reasoning { extensions, .. }
            | Self::ToolCall { extensions, .. }
            | Self::ToolResult { extensions, .. }
            | Self::WebSearchResult { extensions, .. }
            | Self::Refusal { extensions, .. } => Some(extensions),
            Self::Native { .. } => None,
        }
    }

    /// Returns mutable access to the namespaced extensions attached to this block.
    pub const fn extensions_mut(&mut self) -> Option<&mut Extensions> {
        match self {
            Self::Text { extensions, .. }
            | Self::Json { extensions, .. }
            | Self::Image { extensions, .. }
            | Self::File { extensions, .. }
            | Self::Audio { extensions, .. }
            | Self::Reasoning { extensions, .. }
            | Self::ToolCall { extensions, .. }
            | Self::ToolResult { extensions, .. }
            | Self::WebSearchResult { extensions, .. }
            | Self::Refusal { extensions, .. } => Some(extensions),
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
    pub fn visit_mut(&mut self, mut visitor: impl FnMut(&mut Self)) {
        crate::request::visit_slice(std::slice::from_mut(self), &mut visitor);
    }

    /// Whether this block is model output rather than submitted input.
    #[must_use]
    pub const fn is_assistant_output(&self, role: Role) -> bool {
        match self {
            Self::Reasoning { .. }
            | Self::ToolCall { .. }
            | Self::WebSearchResult { .. }
            | Self::Refusal { .. } => true,
            Self::ToolResult { .. } => false,
            _ => matches!(role, Role::Assistant),
        }
    }

    /// Creates a text block with no extensions.
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text {
            text: text.into(),
            extensions: Extensions::new(),
        }
    }

    /// Creates a protocol-native block with ordered fallback content.
    #[must_use]
    pub const fn native(protocol: Protocol, json: serde_json::Value, fallback: Vec<Self>) -> Self {
        Self::Native {
            protocol,
            json,
            fallback,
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
            extensions: Extensions::new(),
        }
    }

    /// Creates a tool call with no seal or extensions.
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
            extensions: Extensions::new(),
        }
    }

    /// Creates a client tool result with no name, error flag, or extensions.
    pub fn tool_result(call_id: impl Into<ToolCallId>, content: Vec<Self>) -> Self {
        Self::ToolResult {
            call_id: call_id.into(),
            name: None,
            content,
            discovered_tools: None,
            is_error: false,
            extensions: Extensions::new(),
        }
    }

    /// Returns the namespace and local name when the original call carried both.
    #[must_use]
    pub fn native_tool_call_name(&self) -> Option<(&str, &str)> {
        let Self::ToolCall {
            name, extensions, ..
        } = self
        else {
            return None;
        };
        Some((
            crate::openai_responses::call_namespace(extensions)?,
            name,
        ))
    }

    /// Returns the executor of a tool call.
    #[must_use]
    pub const fn tool_executor(&self) -> Option<ToolExecutor> {
        match self {
            Self::ToolCall { executor, .. } => Some(*executor),
            _ => None,
        }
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
    #[builder(into)]
    pub role: EnumToken<Role>,
    /// Ordered content blocks.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub content: Vec<ContentBlock>,
    /// Origin wire protocol for this message, when decoded from wire.
    pub protocol: Option<Protocol>,
    /// Namespaced message-level extensions (including `mpx.wire.<protocol>`).
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

impl Message {
    /// Remove stream bookkeeping that is not part of a replayed conversation item.
    pub fn strip_replay_bookkeeping(&mut self) {
        for block in &mut self.content {
            block.strip_replay_bookkeeping(self.protocol);
        }
    }

    pub(crate) fn has_extensions(&self) -> bool {
        fn block_has_extensions(block: &ContentBlock) -> bool {
            if block.extensions().is_some_and(|ext| !ext.is_empty()) {
                return true;
            }
            match block {
                ContentBlock::ToolResult { content, .. } => {
                    content.iter().any(block_has_extensions)
                }
                ContentBlock::WebSearchResult { results, .. } => {
                    results.iter().any(|result| !result.extensions.is_empty())
                }
                ContentBlock::Native { fallback, .. } => {
                    fallback.iter().any(block_has_extensions)
                }
                _ => false,
            }
        }
        !self.extensions.is_empty() || self.content.iter().any(block_has_extensions)
    }

    pub(crate) fn stamp_protocol(&mut self, protocol: Protocol) {
        if self.has_extensions() {
            self.protocol.get_or_insert(protocol);
        } else {
            self.protocol = None;
        }
    }
    /// Splits off consecutive leading system and developer messages.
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
                ContentBlock::Text { text, extensions } if extensions.is_empty() => {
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
            role: Role::User.into(),
            content,
            protocol: None,
            extensions: Extensions::new(),
        })
    }

    /// Creates a plain-text message with no extensions.
    pub fn text(role: impl Into<EnumToken<Role>>, text: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: vec![ContentBlock::text(text)],
            protocol: None,
            extensions: Extensions::new(),
        }
    }

    /// Creates a plain-text system message.
    pub fn system(text: impl Into<String>) -> Self {
        Self::text(Role::System, text)
    }

    /// Creates a plain-text user message.
    pub fn user(text: impl Into<String>) -> Self {
        Self::text(Role::User, text)
    }

    /// Creates a plain-text assistant message.
    pub fn assistant(text: impl Into<String>) -> Self {
        Self::text(Role::Assistant, text)
    }

    pub(crate) fn split_tool_results(self, source: Role, output: &mut Vec<Self>) {
        if self.role.value() != Some(&source) {
            output.push(self);
            return;
        }
        let mut role = self.role.clone();
        let source_role = self.role.clone();
        let tool_role = self.role.clone().with_value(Role::Tool);
        let mut content = Vec::new();
        for block in self.content {
            let next_role = if matches!(block, ContentBlock::ToolResult { .. }) {
                tool_role.clone()
            } else {
                source_role.clone()
            };
            if next_role != role && !content.is_empty() {
                output.push(Self {
                    role,
                    content: std::mem::take(&mut content),
                    protocol: self.protocol,
                    extensions: Extensions::new(),
                });
            }
            role = next_role;
            content.push(block);
        }
        if !content.is_empty() {
            output.push(Self {
                role,
                content,
                protocol: self.protocol,
                extensions: self.extensions,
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
mod native_tests {
    use serde_json::json;

    use super::{ContentBlock, Protocol};

    #[test]
    fn native_block_fallback_round_trips() {
        let block = ContentBlock::native(
            Protocol::Responses,
            json!({"type": "provider_item"}),
            vec![ContentBlock::text("instruction")],
        );
        let encoded = serde_json::to_value(&block).unwrap();
        assert_eq!(
            encoded["fallback"],
            json!([{"type":"text","text":"instruction"}])
        );
        assert_eq!(
            serde_json::from_value::<ContentBlock>(encoded).unwrap(),
            block
        );
    }

    #[test]
    fn ordinary_native_block_omits_fallback() {
        let block =
            ContentBlock::native(Protocol::Responses, json!({"type": "future_item"}), vec![]);
        let encoded = serde_json::to_value(&block).unwrap();
        assert!(encoded.get("fallback").is_none());
        assert_eq!(
            serde_json::from_value::<ContentBlock>(encoded).unwrap(),
            block
        );
    }
}
