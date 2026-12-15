use core::fmt;

use bon::Builder;
use serde::{Deserialize, Serialize};

use crate::{BlobReference, Block, EnumToken, Extensions, Protocol};

/// Recognized conversation roles in the model request history.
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

impl EnumToken<Role> {
    /// Whether this role supplies a system instruction.
    #[must_use]
    pub const fn is_instruction(&self) -> bool {
        matches!(self.value(), Some(Role::System))
    }
}

impl fmt::Display for Role {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Location and encoding of media content.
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
        /// File store holding the reference, when known.
        ///
        /// Another provider cannot open the reference.
        owner: Option<crate::FileStore>,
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

impl MediaSource {
    /// Returns the supplied media type or infers it from the source when possible.
    #[must_use]
    pub fn effective_media_type(&self) -> Option<String> {
        crate::media::effective_media_type(self)
    }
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

/// One conversation message.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Builder, Serialize, Deserialize)]
pub struct Message {
    /// Message role.
    #[builder(into)]
    pub role: EnumToken<Role>,
    /// Ordered content blocks.
    #[builder(default, into)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub content: Vec<Block>,
    /// Origin wire protocol for this message, when decoded from wire.
    pub protocol: Option<Protocol>,
    /// Namespaced message-level extensions (including `mpx.wire.<protocol>`).
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

impl Message {
    /// Create a message from ordered content blocks.
    pub fn new(role: impl Into<EnumToken<Role>>, content: impl Into<Vec<Block>>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            protocol: None,
            extensions: Extensions::new(),
        }
    }

    /// Append an owned payload or plain text to this message.
    pub fn push(&mut self, block: impl Into<Block>) {
        self.content.push(block.into());
    }

    /// A Responses `instructions` message, scoped to a single request.
    ///
    /// Keep its placement separate from provider fields so it can never
    /// become an extra property of a history item.
    pub fn request_instruction(content: impl Into<Vec<Block>>) -> Self {
        Self::builder()
            .role(Role::System)
            .protocol(Protocol::Responses)
            .content(content.into())
            .extensions(Extensions::new().with_namespace(
                "mpx.responses",
                serde_json::Map::from_iter([("instructions".to_owned(), true.into())]),
            ))
            .build()
    }

    /// Whether this instruction applies to the current request only.
    #[must_use]
    pub fn is_request_instruction(&self) -> bool {
        self.role.is(Role::System)
            && self.protocol == Some(Protocol::Responses)
            && self
                .extensions
                .namespace("mpx.responses")
                .and_then(|fields| fields.get("instructions"))
                .is_some_and(|v| v == true)
    }

    /// Whether the message or any of its content carries extension fields.
    #[must_use]
    pub fn has_extensions(&self) -> bool {
        fn block_has_extensions(block: &Block) -> bool {
            if block.extensions().is_some_and(|ext| !ext.is_empty()) {
                return true;
            }
            match block {
                Block::ToolResult(crate::ToolResultBlock {
                    output: crate::ToolOutput::Content(content),
                    ..
                }) => content.iter().any(block_has_extensions),
                Block::WebSearchResult(crate::WebSearchResultBlock { results, .. }) => {
                    results.iter().any(|result| !result.extensions.is_empty())
                }
                Block::Native(crate::NativeBlock { fallback, .. }) => {
                    fallback.iter().any(block_has_extensions)
                }
                _ => false,
            }
        }
        !self.extensions.is_empty() || self.content.iter().any(block_has_extensions)
    }

    /// Creates a plain-text message with no extensions.
    pub fn text(role: impl Into<EnumToken<Role>>, text: impl Into<String>) -> Self {
        Self::new(role, [Block::text(text)])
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
}
