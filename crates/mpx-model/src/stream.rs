use crate::{
    ApiError, Block, Extensions, ReasoningSeal, ServiceTier, StopReason, TextAnnotation, Usage,
};
use serde::{Deserialize, Serialize};

/// An incremental change to an open content block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum BlockDelta {
    /// Append visible text.
    Text(String),
    /// Append reasoning text.
    Reasoning(String),
    /// Append to a particular summary part.
    SummaryPart {
        /// Zero-based position within the reasoning item.
        index: u32,
        /// Exact text fragment.
        text: String,
        /// Provider fields associated with this summary part.
        #[serde(default, skip_serializing_if = "Extensions::is_empty")]
        extensions: Extensions,
    },
    /// Append exact function arguments or free-form tool input.
    ToolArguments(String),
    /// Replace or attach a reasoning seal.
    Seal(Box<ReasoningSeal>),
    /// Mark reasoning as redacted.
    Redacted,
    /// Append refusal text.
    Refusal(String),
    /// Add or replace an annotation on visible text.
    Annotation(TextAnnotation),
    /// An origin-specific delta not modeled above.
    Native {
        /// Origin protocol.
        protocol: crate::Protocol,
        /// Original delta object.
        json: serde_json::Value,
    },
}

impl BlockDelta {
    /// Whether this delta can update the given semantic block kind.
    #[must_use]
    pub const fn applies_to(&self, kind: crate::BlockKind) -> bool {
        use crate::BlockKind as Kind;
        match self {
            Self::Text(_) | Self::Annotation(_) => matches!(kind, Kind::Text),
            Self::Reasoning(_) | Self::SummaryPart { .. } | Self::Redacted => {
                matches!(kind, Kind::Reasoning)
            }
            Self::Refusal(_) => matches!(kind, Kind::Refusal),
            Self::ToolArguments(_) => matches!(kind, Kind::ToolCall),
            Self::Seal(_) => matches!(kind, Kind::Reasoning | Kind::ToolCall),
            Self::Native { .. } => true,
        }
    }
}

/// One protocol-independent streaming event.
///
/// Indices identify blocks within one upstream segment. Client-facing encoders
/// assign their own indices and identifiers rather than copying these values.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum StreamEvent {
    /// Start of a model response.
    MessageStart {
        /// Upstream response identifier.
        id: crate::ResponseId,
        /// Upstream model identifier.
        model: String,
        /// Origin wire protocol, when decoded from wire.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        protocol: Option<crate::Protocol>,
        /// Namespaced initial response extensions (including `mpx.wire.<protocol>`).
        #[serde(default, skip_serializing_if = "Extensions::is_empty")]
        extensions: Extensions,
    },
    /// Opens a content block at a segment-local index.
    BlockStart {
        /// Segment-local block index.
        index: u32,
        /// Initial block state.
        block: Block,
    },
    /// Changes an open content block.
    BlockDelta {
        /// Segment-local block index.
        index: u32,
        /// Incremental content.
        delta: BlockDelta,
    },
    /// Supplements a block's metadata, including fields reported by the
    /// enclosing item after the block's content has closed.
    BlockMetadata {
        /// Segment-local index of the block that owns these fields.
        index: u32,
        /// Provider metadata to merge into the block's extensions.
        extensions: Extensions,
    },
    /// Closes a content block.
    BlockStop {
        /// Segment-local block index.
        index: u32,
    },
    /// Reports usage at stream end.
    Usage {
        /// Latest usage report.
        usage: Usage,
    },
    /// Updates the counters explicitly present in a partial usage report.
    UsageUpdate {
        /// Counts supplied by this report.
        usage: Usage,
    },
    /// Updates the provider's response identifier after the stream begins.
    ResponseId {
        /// Identifier of the response resource.
        id: crate::ResponseId,
    },
    /// Reports or clears the served tier for the current upstream segment.
    ServiceTier {
        /// Served tier for the current segment, if reported.
        service_tier: Option<crate::EnumToken<ServiceTier>>,
    },
    /// Supplements response metadata learned after the stream began.
    ResponseMetadata {
        /// Namespaced response extensions (including `mpx.wire.<protocol>`).
        extensions: Extensions,
    },
    /// Cited sources or grounding references returned with the response.
    Citations {
        /// Grounding references.
        citations: Vec<crate::Citation>,
    },
    /// Ends the response after all blocks and usage.
    MessageStop {
        /// Terminal generation reason.
        stop_reason: crate::EnumToken<StopReason>,
    },
    /// A provider or transport error represented in the stream.
    Error {
        /// Normalized error data.
        error: Box<ApiError>,
    },
    /// A provider keep-alive with no model semantics.
    Ping,
}

impl StreamEvent {
    /// True for a final stop or provider error.
    #[must_use]
    pub const fn is_terminal(&self) -> bool {
        matches!(self, Self::MessageStop { .. } | Self::Error { .. })
    }

    /// Returns whether this event carries model output a client would see.
    ///
    /// Block starts and non-empty text, reasoning, refusal, and tool-argument
    /// deltas count; response metadata, usage, keep-alives, stops, and errors
    /// do not. Middleware can retry a failed attempt transparently until the
    /// first content event has reached the client.
    #[must_use]
    pub const fn is_content(&self) -> bool {
        match self {
            Self::BlockStart { .. } => true,
            Self::BlockDelta { delta, .. } => match delta {
                BlockDelta::Text(text)
                | BlockDelta::Reasoning(text)
                | BlockDelta::SummaryPart { text, .. }
                | BlockDelta::ToolArguments(text)
                | BlockDelta::Refusal(text) => !text.is_empty(),
                BlockDelta::Seal(_)
                | BlockDelta::Redacted
                | BlockDelta::Annotation(_)
                | BlockDelta::Native { .. } => true,
            },
            Self::MessageStart { .. }
            | Self::BlockMetadata { .. }
            | Self::BlockStop { .. }
            | Self::Usage { .. }
            | Self::UsageUpdate { .. }
            | Self::ServiceTier { .. }
            | Self::ResponseId { .. }
            | Self::ResponseMetadata { .. }
            | Self::Citations { .. }
            | Self::MessageStop { .. }
            | Self::Error { .. }
            | Self::Ping => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enum_sizes_stay_compact() {
        assert!(
            size_of::<Block>() <= 128,
            "Block grew to {} bytes",
            size_of::<Block>()
        );
        assert!(
            size_of::<StreamEvent>() <= 136,
            "StreamEvent grew to {} bytes",
            size_of::<StreamEvent>()
        );
    }
}
