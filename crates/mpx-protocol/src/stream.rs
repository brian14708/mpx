use core::{
    pin::Pin,
    task::{Context, Poll},
};

use futures_util::{Stream, TryStreamExt, stream};
use serde::{Deserialize, Serialize};
use std::{collections::VecDeque, iter::FromIterator};

use crate::{ApiError, ContentBlock, Extensions, ReasoningSeal, ServiceTier, StopReason, Usage};

use crate::Result;

/// An annotation attached to a text block by a provider.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextAnnotation {
    /// Protocol that supplied the annotation.
    pub protocol: crate::Protocol,
    /// Position in the text block's annotation list, when supplied.
    pub index: Option<usize>,
    /// Annotation fields from the provider.
    pub fields: serde_json::Map<String, serde_json::Value>,
}

impl TextAnnotation {
    /// Creates an annotation for the given protocol and position.
    #[must_use]
    pub const fn new(
        protocol: crate::Protocol,
        index: Option<usize>,
        fields: serde_json::Map<String, serde_json::Value>,
    ) -> Self {
        Self {
            protocol,
            index,
            fields,
        }
    }

    pub(crate) fn insert_into(&self, fields: &mut serde_json::Map<String, serde_json::Value>) {
        use serde_json::Value;
        let annotations = fields
            .entry("annotations")
            .or_insert_with(|| Value::Array(Vec::new()));
        let Some(annotations) = annotations.as_array_mut() else {
            return;
        };
        let annotation = Value::Object(self.fields.clone());
        if let Some(existing) = self.index.and_then(|index| annotations.get_mut(index)) {
            *existing = annotation;
        } else {
            annotations.push(annotation);
        }
    }
}

/// An incremental change to an open content block.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum BlockDelta {
    /// Append visible text.
    Text(String),
    /// Append visible text or refusal text with the associated token scores.
    /// A score-only update can follow a block's stop when the provider reports
    /// its remaining scores in the final response.
    ScoredText {
        /// Visible text carried by this delta.
        text: String,
        /// Whether the text is a refusal.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        refusal: bool,
        /// Token scores in generation order.
        logprobs: Vec<crate::TokenLogprob>,
    },
    /// Append reasoning text.
    Reasoning(String),
    /// Append a reasoning summary.
    ReasoningSummary(String),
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
    pub(crate) fn with_scores(self, logprobs: Vec<crate::TokenLogprob>) -> Self {
        if logprobs.is_empty() {
            return self;
        }
        let refusal = matches!(&self, Self::Refusal(_));
        match self {
            Self::Text(text) | Self::Refusal(text) => Self::ScoredText {
                text,
                refusal,
                logprobs,
            },
            other => other,
        }
    }

    pub(crate) const fn text_annotation(&self) -> Option<&TextAnnotation> {
        match self {
            Self::Annotation(annotation) => Some(annotation),
            _ => None,
        }
    }
}

/// One protocol-independent streaming event.
///
/// Indices identify blocks within one upstream segment. Client-facing encoders
/// assign their own indices and identifiers rather than copying these values.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum StreamEvent {
    /// Start of a model response.
    MessageStart {
        /// Upstream response identifier.
        id: String,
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
        block: ContentBlock,
    },
    /// Changes an open content block.
    BlockDelta {
        /// Segment-local block index.
        index: u32,
        /// Incremental content.
        delta: BlockDelta,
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
        id: String,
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
    pub(crate) const fn is_terminal(&self) -> bool {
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
                | BlockDelta::ReasoningSummary(text)
                | BlockDelta::ToolArguments(text)
                | BlockDelta::Refusal(text)
                | BlockDelta::ScoredText { text, .. } => !text.is_empty(),
                BlockDelta::Seal(_)
                | BlockDelta::Redacted
                | BlockDelta::Annotation(_)
                | BlockDelta::Native { .. } => true,
            },
            Self::MessageStart { .. }
            | Self::BlockStop { .. }
            | Self::Usage { .. }
            | Self::UsageUpdate { .. }
            | Self::ServiceTier { .. }
            | Self::ResponseId { .. }
            | Self::ResponseMetadata { .. }
            | Self::MessageStop { .. }
            | Self::Error { .. }
            | Self::Ping => false,
        }
    }

    /// Cheap upper-bound byte estimate for stream buffering budgets, avoiding
    /// per-token JSON serialization.
    pub(crate) fn estimated_bytes(&self) -> usize {
        match self {
            Self::BlockDelta { delta, .. } => match delta {
                BlockDelta::Text(text)
                | BlockDelta::Reasoning(text)
                | BlockDelta::ReasoningSummary(text)
                | BlockDelta::ToolArguments(text)
                | BlockDelta::Refusal(text) => text.len().saturating_add(32),
                BlockDelta::ScoredText { text, logprobs, .. } => text
                    .len()
                    .saturating_add(logprobs.len().saturating_mul(64))
                    .saturating_add(48),
                BlockDelta::Seal(seal) => seal.value.len().saturating_add(48),
                BlockDelta::Redacted => 32,
                BlockDelta::Annotation(_) | BlockDelta::Native { .. } => {
                    crate::json::wire_size(self).unwrap_or(64)
                }
            },
            Self::Ping => 16,
            Self::BlockStop { .. } | Self::MessageStop { .. } => 32,
            Self::Usage { .. } | Self::UsageUpdate { .. } => 96,
            Self::ServiceTier { .. } | Self::ResponseId { .. } => 48,
            Self::MessageStart { .. }
            | Self::BlockStart { .. }
            | Self::ResponseMetadata { .. }
            | Self::Error { .. } => crate::json::wire_size(self).unwrap_or(64),
        }
    }
}

/// A named, boxed `Send` stream of normalized events.
///
/// Middleware can map or collect this stream without depending on an async
/// runtime. Use [`EventStream::from_stream`] to wrap any compatible stream.
pub struct EventStream {
    inner: Pin<Box<dyn Stream<Item = Result<StreamEvent>> + Send + 'static>>,
    /// Items read ahead by an inspection, yielded before `inner`.
    held: VecDeque<Result<StreamEvent>>,
    /// `inner` has ended.
    ended: bool,
}

impl EventStream {
    /// Wraps any `Send` stream of normalized events.
    pub fn from_stream<S>(stream: S) -> Self
    where
        S: Stream<Item = Result<StreamEvent>> + Send + 'static,
    {
        Self {
            inner: Box::pin(stream),
            held: VecDeque::new(),
            ended: false,
        }
    }

    /// Creates a stream from an owned event sequence.
    #[must_use]
    pub fn from_events(events: Vec<StreamEvent>) -> Self {
        Self::from_stream(stream::iter(events.into_iter().map(Ok)))
    }

    /// Creates an empty event stream.
    #[must_use]
    pub fn empty() -> Self {
        Self::from_stream(stream::empty())
    }

    /// Maps events while preserving asynchronous backpressure and errors.
    ///
    /// Buffered replies are encoded from the mapped events.
    #[must_use]
    pub fn map<F>(self, map: F) -> Self
    where
        F: FnMut(StreamEvent) -> StreamEvent + Send + 'static,
    {
        if self.held.is_empty() && !self.ended {
            return Self::from_stream(self.inner.map_ok(map));
        }
        Self::from_stream(self.map_ok(map))
    }

    /// Observes events as the stream is polled, including during read-ahead.
    #[must_use]
    pub fn observe<F>(self, observer: F) -> Self
    where
        F: FnMut(&Result<StreamEvent>) + Send + 'static,
    {
        use futures_util::StreamExt as _;

        Self::from_stream(self.inspect(observer))
    }

    /// Collects all events into a vector.
    pub async fn into_events(self) -> Result<Vec<StreamEvent>> {
        self.try_collect().await
    }

    /// Inspects the next item without consuming it.
    pub async fn inspect_first<T>(
        &mut self,
        inspect: impl FnOnce(Option<&Result<StreamEvent>>) -> T,
    ) -> T {
        if self.held.is_empty() {
            self.read_ahead().await;
        }
        inspect(self.held.front())
    }

    /// Reads ahead through the first content event (see
    /// [`StreamEvent::is_content`]), stop, error, or the end of the stream,
    /// and inspects the items read without consuming them or disabling wire
    /// replay.
    ///
    /// Retry middleware uses this to see whether an attempt failed before any
    /// output a client would see. Dropping the future keeps the items read so
    /// far, so it can race a timeout.
    pub async fn inspect_until_content<T>(
        &mut self,
        inspect: impl FnOnce(&[Result<StreamEvent>]) -> T,
    ) -> T {
        const MAX_INSPECT_HELD: usize = 1024;
        while !self.ended
            && self.held.len() < MAX_INSPECT_HELD
            && !self.held.back().is_some_and(|item| {
                item.as_ref()
                    .map_or(true, |event| event.is_content() || event.is_terminal())
            })
        {
            self.read_ahead().await;
        }
        inspect(self.held.make_contiguous())
    }

    /// Moves the next item of the underlying stream into `held`.
    async fn read_ahead(&mut self) {
        use futures_util::StreamExt as _;
        if self.ended {
            return;
        }
        match self.inner.next().await {
            Some(item) => {
                // Coalesce consecutive keepalive pings so an idle upstream
                // cannot grow the read-ahead buffer without bound.
                if matches!(item, Ok(StreamEvent::Ping))
                    && matches!(self.held.back(), Some(Ok(StreamEvent::Ping)))
                {
                    return;
                }
                self.held.push_back(item);
            }
            None => self.ended = true,
        }
    }
}

impl Default for EventStream {
    fn default() -> Self {
        Self::empty()
    }
}

impl FromIterator<StreamEvent> for EventStream {
    fn from_iter<T: IntoIterator<Item = StreamEvent>>(iter: T) -> Self {
        Self::from_events(iter.into_iter().collect())
    }
}

impl Stream for EventStream {
    type Item = Result<StreamEvent>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if let Some(item) = self.held.pop_front() {
            return Poll::Ready(Some(item));
        }
        if self.ended {
            return Poll::Ready(None);
        }
        self.inner.as_mut().poll_next(cx)
    }
}

impl core::fmt::Debug for EventStream {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("EventStream").finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enum_sizes_stay_compact() {
        assert!(
            size_of::<ContentBlock>() <= 128,
            "ContentBlock grew to {} bytes",
            size_of::<ContentBlock>()
        );
        assert!(
            size_of::<StreamEvent>() <= 136,
            "StreamEvent grew to {} bytes",
            size_of::<StreamEvent>()
        );
    }
}
