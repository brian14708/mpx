use core::{
    pin::Pin,
    task::{Context, Poll},
};

use futures_util::{Stream, TryStreamExt, stream};
use serde::{Deserialize, Serialize};
use std::{collections::VecDeque, iter::FromIterator};

use crate::{
    ApiError, ContentBlock, Extra, ReasoningSeal, Result, StopReason, Usage, sse::StreamSnapshot,
};

/// An annotation attached to a text block by a provider.
#[non_exhaustive]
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
    Seal(ReasoningSeal),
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

    pub(crate) fn text_annotation(&self) -> Option<std::borrow::Cow<'_, TextAnnotation>> {
        match self {
            Self::Annotation(annotation) => Some(std::borrow::Cow::Borrowed(annotation)),
            // Compatibility with serialized Responses streams from before the typed delta.
            Self::Native {
                protocol: crate::Protocol::Responses,
                json,
            } if json["type"] == crate::openai_responses::ANNOTATION_ADDED => {
                crate::openai_responses::decode_text_annotation(json).map(std::borrow::Cow::Owned)
            }
            _ => None,
        }
    }
}

/// One protocol-independent streaming event.
///
/// Indices identify blocks within one upstream segment. Client-facing encoders
/// assign their own indices and identifiers rather than copying these values.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum StreamEvent {
    /// Start of a model response.
    MessageStart {
        /// Upstream response identifier.
        id: String,
        /// Upstream model identifier.
        model: String,
        /// Unmodeled initial response fields.
        extra: Option<Extra>,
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
        usage: crate::UsageUpdate,
    },
    /// Updates the provider's response identifier after the stream begins.
    ResponseId {
        /// Identifier of the response resource.
        id: String,
    },
    /// Reports or clears the served tier for the current upstream segment.
    ServiceTier {
        /// Served tier for the current segment, if reported.
        service_tier: Option<String>,
    },
    /// Supplements response metadata learned after the stream began.
    ResponseMetadata {
        /// Provider-specific response fields.
        extra: Extra,
    },
    /// Provider safety ratings associated with the response.
    Safety {
        /// Ratings as reported by the provider.
        ratings: Vec<crate::SafetyRating>,
    },
    /// Ends the response after all blocks and usage.
    MessageStop {
        /// Terminal generation reason.
        stop_reason: StopReason,
    },
    /// A provider or transport error represented in the stream.
    Error {
        /// Normalized error data.
        error: ApiError,
    },
    /// A provider keep-alive with no model semantics.
    Ping,
}

impl StreamEvent {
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
            | Self::Safety { .. }
            | Self::MessageStop { .. }
            | Self::Error { .. }
            | Self::Ping => false,
        }
    }
}

/// A named, boxed `Send` stream of normalized events.
///
/// Middleware can map or collect this stream without depending on an async
/// runtime. Use [`EventStream::from_stream`] to wrap any compatible stream.
pub struct EventStream {
    inner: Pin<Box<dyn Stream<Item = Result<StreamEvent>> + Send + 'static>>,
    snapshot: Option<StreamSnapshot>,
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
            snapshot: None,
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

    /// Observes events without removing the wire replay snapshot.
    /// The observer runs as the stream is polled, including during read-ahead.
    #[must_use]
    pub fn observe<F>(mut self, observer: F) -> Self
    where
        F: FnMut(&Result<StreamEvent>) + Send + 'static,
    {
        use futures_util::StreamExt as _;

        let snapshot = self.snapshot.take();
        let mut stream = Self::from_stream(self.inspect(observer));
        stream.snapshot = snapshot;
        stream
    }

    /// Collects all events into a vector.
    pub async fn into_events(self) -> Result<Vec<StreamEvent>> {
        self.try_collect().await
    }

    pub(crate) fn with_snapshot(mut self, snapshot: StreamSnapshot) -> Self {
        self.snapshot = Some(snapshot);
        self
    }

    pub(crate) const fn snapshot(&self) -> Option<&StreamSnapshot> {
        self.snapshot.as_ref()
    }

    pub(crate) fn disable_replay(&mut self) {
        self.snapshot = None;
    }

    /// Inspects the next item without consuming it or disabling wire replay.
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
        while !self.ended
            && !self.held.back().is_some_and(|item| {
                item.as_ref().map_or(true, |event| {
                    event.is_content()
                        || matches!(
                            event,
                            StreamEvent::MessageStop { .. } | StreamEvent::Error { .. }
                        )
                })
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
            Some(item) => self.held.push_back(item),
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
            self.snapshot = None;
            return Poll::Ready(Some(item));
        }
        if self.ended {
            return Poll::Ready(None);
        }
        let item = self.inner.as_mut().poll_next(cx);
        if matches!(item, Poll::Ready(Some(_))) {
            self.snapshot = None;
        }
        item
    }
}

impl core::fmt::Debug for EventStream {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("EventStream").finish_non_exhaustive()
    }
}
