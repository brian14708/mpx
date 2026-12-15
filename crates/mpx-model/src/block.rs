//! Semantic content payloads, traversal and replay policies.

mod media;
mod storage;
mod text;
mod tool;

use crate::{
    AudioFormat, EnumToken, Extensions, ImageDetail, MediaSource, Protocol, ReasoningBlock, Role,
    SearchResult,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub use text::{AnnotationSource, InvalidSpan, TextAnnotation, TextBlock, TextSpan};
pub use tool::{
    InvalidToolResult, ResultEditError, ToolArguments, ToolCallBlock, ToolCallId, ToolExecutor,
    ToolName, ToolOutput, ToolResultBlock, ToolResultContent, ToolResultStatus,
};

/// Semantic block discriminator, independent of provider wire spelling.
#[non_exhaustive]
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Hash,
    strum::IntoStaticStr,
    strum::Display,
    Serialize,
    Deserialize,
)]
#[strum(serialize_all = "snake_case")]
#[serde(rename_all = "snake_case")]
#[expect(missing_docs, reason = "variants mirror the documented Block type")]
pub enum BlockKind {
    Text,
    Json,
    Image,
    File,
    Audio,
    Reasoning,
    ToolCall,
    ToolResult,
    WebSearchResult,
    Refusal,
    Native,
}

/// Which branches of a block tree to visit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Traversal {
    /// Tool output content, treating native payloads as leaves.
    Active,
    /// Also inspect portable replacements for native blocks.
    IncludeFallbacks,
}

/// How native content is represented at a destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Replay {
    /// Encode modeled fields.
    Portable,
    /// Emit the original native value.
    Native,
    /// Replace with ordered fallback content.
    Fallback,
    /// No representation exists at this destination.
    Drop,
}

impl Block {
    /// Describes native projection without changing the block.
    #[must_use]
    pub fn replay(&self, target: Protocol) -> Replay {
        match self {
            Self::Native(NativeBlock { protocol, .. }) if *protocol == target => Replay::Native,
            Self::Native(NativeBlock { fallback, .. }) if fallback.is_empty() => Replay::Drop,
            Self::Native(_) => Replay::Fallback,
            _ => Replay::Portable,
        }
    }
}

/// Ownership of a provider-hosted file, shared across provider APIs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, strum::Display)]
#[serde(rename_all = "snake_case")]
pub enum FileStore {
    /// `OpenAI` file identifiers.
    #[serde(rename = "openai")]
    OpenAi,
    /// Gemini Files API.
    Gemini,
    /// Anthropic Files API.
    Anthropic,
}

impl Protocol {
    /// File identifier domain of this API family. Account access is checked separately.
    #[must_use]
    pub const fn file_store(self) -> FileStore {
        match self {
            Self::ChatCompletions | Self::Responses => FileStore::OpenAi,
            Self::GenerateContent | Self::Interactions => FileStore::Gemini,
            Self::Messages => FileStore::Anthropic,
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

/// Structured JSON content supplied by a tool or provider.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JsonBlock {
    /// JSON content.
    pub value: Value,
    /// Namespaced extensions (including `mpx.wire.<protocol>` origin fields).
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// An image input or output.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageBlock {
    /// Image location or bytes.
    pub source: MediaSource,
    /// Requested processing fidelity, when supplied.
    pub detail: Option<EnumToken<ImageDetail>>,
    /// Namespaced extensions (including `mpx.wire.<protocol>` origin fields).
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// A file or document.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileBlock {
    /// File location or bytes.
    pub source: MediaSource,
    /// Original filename, when supplied.
    pub filename: Option<String>,
    /// Namespaced extensions (including `mpx.wire.<protocol>` origin fields).
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Audio content.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AudioBlock {
    /// Audio location or bytes.
    pub source: MediaSource,
    /// Explicit format token supplied by the provider, when present.
    pub format: Option<EnumToken<AudioFormat>>,
    /// Namespaced extensions (including `mpx.wire.<protocol>` origin fields).
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Results of a provider-hosted web search.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WebSearchResultBlock {
    /// Identifier of the hosted invocation when the provider supplies one.
    pub call_id: Option<ToolCallId>,
    /// Search query when exposed by the provider.
    pub query: Option<String>,
    /// Normalized search results.
    pub results: Vec<SearchResult>,
    /// Namespaced extensions (including `mpx.wire.<protocol>` origin fields).
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Model refusal text.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RefusalBlock {
    /// Refusal explanation.
    pub text: String,
    /// Namespaced extensions (including `mpx.wire.<protocol>` origin fields).
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// A block meaningful only to its origin protocol.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeBlock {
    /// Origin protocol.
    pub protocol: Protocol,
    /// Complete original wire block.
    pub json: Value,
    /// Ordered normalized content for consumers that cannot use the native payload.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fallback: Vec<Block>,
}

/// A content block shared by model requests, model responses, and streams.
///
/// The snake-case `type` selects the payload. Reasoning uses `visibility` with
/// `text` and `summary` on visible blocks. Tool results contain either `content`
/// or `discovery` directly. An absent status means unknown. Argument strings
/// retain their exact spelling under `arguments.json` or `arguments.text`.
///
/// ```
/// use mpx_model::{Block, ImageBlock, Message, ToolCallBlock, ToolName, ToolOutput, ToolResultStatus};
/// use serde_json::json;
///
/// let mut message = Message::user("Read the invoice");
/// message.push(ImageBlock::url("https://example.org/invoice.png"));
///
/// let call = ToolCallBlock::new("c1", ToolName::namespaced("files", "read"), json!({"id": 42}));
/// let result = call.result(ToolOutput::text("Paid")).with_status(ToolResultStatus::Success);
/// let assistant: Vec<Block> = vec!["Checking".into(), call.into()];
/// let tool: Vec<Block> = vec![result.into()];
///
/// assert_eq!(assistant[1].as_tool_call().unwrap().id, tool[0].as_tool_result().unwrap().call_id);
/// ```
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Block {
    /// Visible text.
    Text(TextBlock),
    /// Structured JSON content supplied by a tool or provider.
    Json(JsonBlock),
    /// An image input or output.
    Image(ImageBlock),
    /// A file or document.
    File(FileBlock),
    /// Audio content.
    Audio(AudioBlock),
    /// Visible reasoning, a summary, or redacted reasoning.
    Reasoning(ReasoningBlock),
    /// A model request to invoke a tool.
    ToolCall(ToolCallBlock),
    /// A client tool's result.
    ToolResult(ToolResultBlock),
    /// Results of a provider-hosted web search.
    WebSearchResult(WebSearchResultBlock),
    /// Model refusal text.
    Refusal(RefusalBlock),
    /// A block meaningful only to its origin protocol.
    Native(NativeBlock),
}

impl Block {
    /// Creates a text block with no extensions.
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text(TextBlock::new(text))
    }

    /// Creates a refusal block with no extensions.
    pub fn refusal(text: impl Into<String>) -> Self {
        RefusalBlock::new(text).into()
    }

    /// Creates a protocol-native block with ordered fallback content.
    #[must_use]
    pub const fn native(protocol: Protocol, json: Value, fallback: Vec<Self>) -> Self {
        Self::Native(NativeBlock {
            protocol,
            json,
            fallback,
        })
    }

    /// Structured JSON, including JSON null.
    #[must_use]
    pub fn json(value: Value) -> Self {
        JsonBlock::new(value).into()
    }

    /// Visible reasoning, or omitted reasoning for an empty string.
    pub fn reasoning(text: impl Into<String>) -> Self {
        ReasoningBlock::visible(text).into()
    }

    /// Creates a tool call with no seal or extensions.
    pub fn tool_call(
        id: impl Into<ToolCallId>,
        name: impl Into<ToolName>,
        arguments: impl Into<ToolArguments>,
    ) -> Self {
        Self::ToolCall(ToolCallBlock::new(id, name, arguments))
    }

    /// Create a result from validated content or discovered tool declarations.
    pub fn tool_result(call_id: impl Into<ToolCallId>, output: ToolOutput) -> Self {
        Self::ToolResult(ToolResultBlock::new(call_id, output))
    }

    /// Semantic discriminator. Its display form matches the serialized `type`.
    #[must_use]
    pub const fn kind(&self) -> BlockKind {
        match self {
            Self::Text(_) => BlockKind::Text,
            Self::Json(_) => BlockKind::Json,
            Self::Image(_) => BlockKind::Image,
            Self::File(_) => BlockKind::File,
            Self::Audio(_) => BlockKind::Audio,
            Self::Reasoning(_) => BlockKind::Reasoning,
            Self::ToolCall(_) => BlockKind::ToolCall,
            Self::ToolResult(_) => BlockKind::ToolResult,
            Self::WebSearchResult(_) => BlockKind::WebSearchResult,
            Self::Refusal(_) => BlockKind::Refusal,
            Self::Native(_) => BlockKind::Native,
        }
    }

    /// Identity joining a tool result or hosted search to its invocation.
    #[must_use]
    pub fn result_call_id(&self) -> Option<&str> {
        match self {
            Self::ToolResult(ToolResultBlock { call_id, .. }) => Some(call_id.as_str()),
            Self::WebSearchResult(WebSearchResultBlock { call_id, .. }) => {
                call_id.as_ref().map(ToolCallId::as_str)
            }
            _ => None,
        }
    }

    /// Source of an image, document, video, or audio block.
    #[must_use]
    pub const fn media_source(&self) -> Option<&MediaSource> {
        match self {
            Self::Image(ImageBlock { source, .. })
            | Self::File(FileBlock { source, .. })
            | Self::Audio(AudioBlock { source, .. }) => Some(source),
            _ => None,
        }
    }

    /// Mutable media source for media-bearing blocks.
    pub const fn media_source_mut(&mut self) -> Option<&mut MediaSource> {
        match self {
            Self::Image(ImageBlock { source, .. })
            | Self::File(FileBlock { source, .. })
            | Self::Audio(AudioBlock { source, .. }) => Some(source),
            _ => None,
        }
    }

    /// Whether a file carries video according to its provider tag or MIME type.
    #[must_use]
    pub fn is_video(&self) -> bool {
        let Self::File(FileBlock {
            source, extensions, ..
        }) = self
        else {
            return false;
        };
        crate::media::is_video(source.effective_media_type().as_deref())
            || extensions
                .wire_field(Protocol::Interactions, "type")
                .and_then(Value::as_str)
                == Some("video")
    }

    /// Returns the namespaced extensions attached to this block, if supported.
    #[must_use]
    pub const fn extensions(&self) -> Option<&Extensions> {
        match self {
            Self::Text(TextBlock { extensions, .. })
            | Self::Json(JsonBlock { extensions, .. })
            | Self::Image(ImageBlock { extensions, .. })
            | Self::File(FileBlock { extensions, .. })
            | Self::Audio(AudioBlock { extensions, .. })
            | Self::Reasoning(ReasoningBlock { extensions, .. })
            | Self::ToolCall(ToolCallBlock { extensions, .. })
            | Self::ToolResult(ToolResultBlock { extensions, .. })
            | Self::WebSearchResult(WebSearchResultBlock { extensions, .. })
            | Self::Refusal(RefusalBlock { extensions, .. }) => Some(extensions),
            Self::Native(_) => None,
        }
    }

    /// Returns mutable access to the namespaced extensions attached to this block.
    pub const fn extensions_mut(&mut self) -> Option<&mut Extensions> {
        match self {
            Self::Text(TextBlock { extensions, .. })
            | Self::Json(JsonBlock { extensions, .. })
            | Self::Image(ImageBlock { extensions, .. })
            | Self::File(FileBlock { extensions, .. })
            | Self::Audio(AudioBlock { extensions, .. })
            | Self::Reasoning(ReasoningBlock { extensions, .. })
            | Self::ToolCall(ToolCallBlock { extensions, .. })
            | Self::ToolResult(ToolResultBlock { extensions, .. })
            | Self::WebSearchResult(WebSearchResultBlock { extensions, .. })
            | Self::Refusal(RefusalBlock { extensions, .. }) => Some(extensions),
            Self::Native(_) => None,
        }
    }

    /// A provider-native context-compaction item, with its content when exposed.
    #[must_use]
    pub fn native_compaction(&self) -> Option<NativeCompaction<'_>> {
        let Self::Native(NativeBlock { protocol, json, .. }) = self else {
            return None;
        };
        if !matches!(protocol, Protocol::Responses | Protocol::Messages)
            || json.get("type").and_then(Value::as_str) != Some("compaction")
        {
            return None;
        }
        let id = json
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty());
        let summary = (*protocol == Protocol::Messages)
            .then(|| json.get("content").and_then(Value::as_str))
            .flatten()
            .filter(|text| !text.trim().is_empty());
        Some(NativeCompaction {
            protocol: *protocol,
            id,
            summary,
        })
    }

    /// Whether this is the empty standalone `reasoning_text` output item that
    /// some Responses relays emit between reasoning deltas and the completed
    /// reasoning item. It has no semantic content and clients never replay it.
    #[must_use]
    pub fn is_empty_responses_reasoning_text(&self) -> bool {
        let Self::Native(NativeBlock {
            protocol: Protocol::Responses,
            json,
            ..
        }) = self
        else {
            return false;
        };
        json.get("type").and_then(Value::as_str) == Some("reasoning_text")
            && json
                .get("text")
                .and_then(Value::as_str)
                .is_none_or(str::is_empty)
    }

    /// Whether this block is model output rather than submitted input.
    #[must_use]
    pub const fn is_assistant_output(&self, role: Role) -> bool {
        match self {
            Self::Reasoning(_)
            | Self::ToolCall(_)
            | Self::WebSearchResult(_)
            | Self::Refusal(_) => true,
            Self::ToolResult(_) => false,
            _ => matches!(role, Role::Assistant),
        }
    }

    /// Origin of a native payload, reasoning seal, or uniquely identified wire metadata.
    #[must_use]
    pub fn origin(&self) -> Option<Protocol> {
        match self {
            Self::Native(NativeBlock { protocol, .. }) => Some(*protocol),
            Self::Text(text) if !text.annotations.is_empty() => Some(text.annotations[0].protocol),
            Self::Reasoning(ReasoningBlock {
                seal: Some(seal), ..
            })
            | Self::ToolCall(ToolCallBlock {
                seal: Some(seal), ..
            }) => Some(seal.protocol),
            _ => {
                let mut protocols = self.extensions()?.iter().filter_map(|(ns, _)| {
                    ns.strip_prefix(crate::WIRE_NAMESPACE_PREFIX)?.parse().ok()
                });
                let first = protocols.next()?;
                protocols.next().is_none().then_some(first)
            }
        }
    }

    /// Visit this block followed by its selected descendants in order.
    pub fn visit(&self, mode: Traversal, f: &mut impl FnMut(&Self)) {
        f(self);
        let parts = match self {
            Self::ToolResult(result) => result.output.blocks(),
            Self::Native(NativeBlock { fallback, .. }) if mode == Traversal::IncludeFallbacks => {
                fallback
            }
            _ => return,
        };
        for part in parts {
            part.visit(mode, f);
        }
    }

    /// Like [`Self::visit`], visiting children of the updated block.
    pub fn visit_mut(&mut self, mode: Traversal, f: &mut impl FnMut(BlockMut<'_>)) {
        f((&mut *self).into());
        let parts = match self {
            Self::ToolResult(result) => result.output.blocks_mut(),
            Self::Native(NativeBlock { fallback, .. }) if mode == Traversal::IncludeFallbacks => {
                fallback
            }
            _ => return,
        };
        for part in parts {
            part.visit_mut(mode, f);
        }
    }

    /// Append plain continuation text, consuming the right text only on success.
    pub fn try_append(&mut self, next: &mut Self) -> bool {
        let (Self::Text(left), Self::Text(right)) = (self, next) else {
            return false;
        };
        if !left.is_plain() || !right.is_plain() {
            return false;
        }
        left.text.push_str(&right.text);
        right.text.clear();
        true
    }
}

macro_rules! block_payloads {
    ($($variant:ident($payload:ident) => $get:ident, $edit:ident, $take:ident;)*) => {
        /// A mutable payload borrow. The enclosing block's variant cannot be replaced.
        #[non_exhaustive]
        #[derive(Debug)]
        pub enum BlockMut<'a> {
            $(#[doc = concat!("Borrowed ", stringify!($variant), " payload.")]
            $variant(&'a mut $payload),)*
        }

        impl<'a> From<&'a mut Block> for BlockMut<'a> {
            fn from(block: &'a mut Block) -> Self {
                match block { $(Block::$variant(payload) => Self::$variant(payload),)* }
            }
        }

        $(
        impl From<$payload> for Block {
            fn from(value: $payload) -> Self { Self::$variant(value) }
        }

        impl TryFrom<Block> for $payload {
            type Error = Block;
            fn try_from(block: Block) -> Result<Self, Block> { block.$take() }
        }

        impl Block {
            #[doc = concat!("Borrow the `", stringify!($variant), "` payload.")]
            #[must_use]
            pub const fn $get(&self) -> Option<&$payload> {
                if let Self::$variant(value) = self { Some(value) } else { None }
            }

            #[doc = concat!("Mutably borrow the `", stringify!($variant), "` payload.")]
            pub const fn $edit(&mut self) -> Option<&mut $payload> {
                if let Self::$variant(value) = self { Some(value) } else { None }
            }

            #[doc = concat!("Extract the `", stringify!($variant), "` payload or return the original block.")]
            #[expect(
                clippy::result_large_err,
                reason = "returning the original `Block` preserves ownership on mismatch without allocating"
            )]
            pub fn $take(self) -> Result<$payload, Self> {
                if let Self::$variant(value) = self { Ok(value) } else { Err(self) }
            }
        }
    )*};
}

block_payloads! {
    Text(TextBlock) => as_text, as_text_mut, into_text;
    Json(JsonBlock) => as_json, as_json_mut, into_json;
    Image(ImageBlock) => as_image, as_image_mut, into_image;
    File(FileBlock) => as_file, as_file_mut, into_file;
    Audio(AudioBlock) => as_audio, as_audio_mut, into_audio;
    Reasoning(ReasoningBlock) => as_reasoning, as_reasoning_mut, into_reasoning;
    ToolCall(ToolCallBlock) => as_tool_call, as_tool_call_mut, into_tool_call;
    ToolResult(ToolResultBlock) => as_tool_result, as_tool_result_mut, into_tool_result;
    WebSearchResult(WebSearchResultBlock) => as_web_search_result, as_web_search_result_mut, into_web_search_result;
    Refusal(RefusalBlock) => as_refusal, as_refusal_mut, into_refusal;
    Native(NativeBlock) => as_native, as_native_mut, into_native;
}

impl From<String> for Block {
    fn from(value: String) -> Self {
        Self::text(value)
    }
}

impl From<&str> for Block {
    fn from(value: &str) -> Self {
        Self::text(value)
    }
}

impl BlockMut<'_> {
    /// Borrow the media source without allowing replacement of the enclosing block.
    pub const fn media_source_mut(&mut self) -> Option<&mut MediaSource> {
        match self {
            Self::Image(image) => Some(&mut image.source),
            Self::File(file) => Some(&mut file.source),
            Self::Audio(audio) => Some(&mut audio.source),
            _ => None,
        }
    }

    /// Returns mutable access to the namespaced extensions attached to this block.
    pub const fn extensions_mut(&mut self) -> Option<&mut Extensions> {
        match self {
            Self::Text(TextBlock { extensions, .. })
            | Self::Json(JsonBlock { extensions, .. })
            | Self::Image(ImageBlock { extensions, .. })
            | Self::File(FileBlock { extensions, .. })
            | Self::Audio(AudioBlock { extensions, .. })
            | Self::Reasoning(ReasoningBlock { extensions, .. })
            | Self::ToolCall(ToolCallBlock { extensions, .. })
            | Self::ToolResult(ToolResultBlock { extensions, .. })
            | Self::WebSearchResult(WebSearchResultBlock { extensions, .. })
            | Self::Refusal(RefusalBlock { extensions, .. }) => Some(extensions),
            Self::Native(_) => None,
        }
    }
}

impl JsonBlock {
    /// Wrap a structured value without converting it to text.
    #[must_use]
    pub const fn new(value: Value) -> Self {
        Self {
            value,
            extensions: Extensions::new(),
        }
    }
}

impl RefusalBlock {
    /// A refusal with its exact explanation.
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            extensions: Extensions::new(),
        }
    }
}

impl WebSearchResultBlock {
    /// Results in provider order.
    #[must_use]
    pub const fn new(results: Vec<SearchResult>) -> Self {
        Self {
            call_id: None,
            query: None,
            results,
            extensions: Extensions::new(),
        }
    }
}

impl NativeBlock {
    /// Original provider content with no portable replacement.
    #[must_use]
    pub const fn new(protocol: Protocol, json: Value) -> Self {
        Self {
            protocol,
            json,
            fallback: Vec::new(),
        }
    }

    /// Supply ordered replacements for other destinations.
    #[must_use]
    pub fn with_fallback(mut self, fallback: Vec<Block>) -> Self {
        self.fallback = fallback;
        self
    }
}
