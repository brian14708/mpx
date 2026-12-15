use std::{fmt, time::Duration};

use crate::{
    CodecContext, Error, EventStream, Result, error::classify_context_overflow,
    native_content::StreamProjection, openai_responses::ToolCallRestorer,
};
use async_stream::{stream as async_stream, try_stream};
use futures_util::{Stream, StreamExt, TryStreamExt, stream::BoxStream};
use mpx_model::{ApiError, Protocol, StreamEvent};

/// One server-sent event.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SseEvent {
    /// The event type. An empty name denotes a default event, and `:` denotes a comment.
    pub event: String,
    /// Event payload with one line per `data` field, or the text of a comment.
    pub data: String,
    /// The last event ID the stream set at or before this event.
    pub id: String,
    /// The reconnection time this event's `retry` field set.
    pub retry: Option<Duration>,
}

impl SseEvent {
    /// Builds an SSE comment frame (`: text`), used for keepalives.
    #[must_use]
    pub fn comment(text: impl Into<String>) -> Self {
        Self {
            event: COMMENT_EVENT.to_owned(),
            data: text.into(),
            ..Self::default()
        }
    }

    /// Returns whether this frame is an SSE comment rather than a data event.
    #[must_use]
    pub(crate) fn is_comment(&self) -> bool {
        self.event == COMMENT_EVENT
    }
}

/// Whether a decoded SSE frame ended the generation stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamStatus {
    /// The stream is still open for more frames.
    Open,
    /// A terminal event (`MessageStop` or `Error`) was reached.
    Terminal,
}

impl StreamStatus {
    /// Returns whether the stream reached a terminal event.
    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Terminal)
    }
}

/// Incremental decoder for one protocol's SSE events.
pub(crate) trait StreamDecoder: fmt::Debug + Send {
    /// Decodes one wire event, appending zero or more normalized events to `out`.
    fn decode(
        &mut self,
        event: SseEvent,
        cx: &CodecContext,
        out: &mut Vec<StreamEvent>,
    ) -> Result<()>;

    /// Finishes the stream at EOF, appending a terminal event to `out` if one
    /// was not already emitted and the protocol treats EOF as completion.
    fn finish(&mut self, _cx: &CodecContext, _out: &mut Vec<StreamEvent>) -> Result<()> {
        Ok(())
    }
}

/// Incremental encoder for one client protocol's SSE events.
pub(crate) trait StreamEncoder: fmt::Debug + Send {
    /// Encodes one normalized event, appending zero or more SSE events to `out`.
    fn encode(
        &mut self,
        event: StreamEvent,
        cx: &CodecContext,
        out: &mut Vec<SseEvent>,
    ) -> Result<()>;

    /// Finishes the client stream, appending any protocol terminal marker to `out`.
    fn finish(&mut self, _cx: &CodecContext, _out: &mut Vec<SseEvent>) -> Result<()> {
        Ok(())
    }
}

pub(crate) fn named(event: &str, data: impl Into<String>) -> SseEvent {
    SseEvent {
        event: event.to_owned(),
        data: data.into(),
        ..SseEvent::default()
    }
}

/// Event name that marks an encoded SSE comment rather than a data event.
///
/// Encoders return [`SseEvent::comment`] frames for keepalives: SSE readers ignore
/// comment lines, whereas an empty `data:` field is dispatched to clients
/// that JSON-parse every event.
pub(crate) const COMMENT_EVENT: &str = ":";

/// Builds an SSE comment frame (`: text`), used for keepalives.
pub(crate) fn comment(text: impl Into<String>) -> SseEvent {
    SseEvent::comment(text)
}

/// Data of the terminal sentinel some providers send after the last event.
pub(crate) const DONE: &str = "[DONE]";

/// Builds the unnamed `[DONE]` sentinel frame.
pub(crate) fn done() -> SseEvent {
    SseEvent {
        data: DONE.to_owned(),
        ..SseEvent::default()
    }
}

/// Builds an unnamed data frame holding `value` serialized as JSON.
pub(crate) fn json_data(protocol: Protocol, value: &impl serde::Serialize) -> Result<SseEvent> {
    Ok(SseEvent {
        data: serde_json::to_string(value).map_err(|error| crate::error::json(protocol, &error))?,
        ..SseEvent::default()
    })
}

/// Whether a frame is the `[DONE]` sentinel.
pub(crate) fn is_done(event: &SseEvent) -> bool {
    event.data.trim() == DONE
}

pub(crate) fn event_name(event: &SseEvent) -> Option<&str> {
    let name = event.event.as_str();
    (!matches!(name, "" | "message")).then_some(name)
}

/// A backpressured stream of parsed, provider-native SSE events.
pub type SseEvents = BoxStream<'static, Result<SseEvent>>;

pub(crate) fn decode_event_stream(
    frames: impl Stream<Item = Result<SseEvent>> + Send + 'static,
    mut decoder: ResponseStreamDecoder,
    protocol: Protocol,
) -> EventStream {
    EventStream::from_stream(async_stream! {
        let mut frames = std::pin::pin!(frames);
        let mut events = Vec::new();
        while let Some(frame) = frames.next().await {
            events.clear();
            let result = frame.and_then(|frame| decoder.push(frame, |event| events.push(event)));
            #[expect(
                clippy::iter_with_drain,
                reason = "draining reuses the per-frame event buffer across stream iterations"
            )]
            for event in events.drain(..) {
                yield Ok(event);
            }
            match result {
                Ok(StreamStatus::Terminal) => return,
                Ok(StreamStatus::Open) => {}
                Err(error) => {
                    yield Ok(stream_error(protocol, &error));
                    return;
                }
            }
        }
        events.clear();
        let result = decoder.finish(|event| events.push(event));
        for event in events {
            yield Ok(event);
        }
        if let Err(error) = result {
            yield Ok(stream_error(protocol, &error));
        }
    })
}

pub(crate) fn stream_error(protocol: Protocol, error: &Error) -> StreamEvent {
    let kind = if error.is_interrupted() {
        mpx_model::ApiErrorKind::Interrupted
    } else {
        mpx_model::ApiErrorKind::BadResponse
    };
    StreamEvent::Error {
        error: Box::new(ApiError::new(kind, format!("{protocol}: {error}"))),
    }
}

/// Incremental generation decoder for already-framed SSE payloads.
#[derive(Debug)]
pub struct ResponseStreamDecoder {
    cx: CodecContext,
    decoder: Box<dyn StreamDecoder>,
    restore: Option<ToolCallRestorer>,
    buffer: Vec<StreamEvent>,
    remaining: usize,
    terminal: bool,
}

impl ResponseStreamDecoder {
    pub(crate) fn new(decoder: Box<dyn StreamDecoder>, cx: CodecContext) -> Self {
        let remaining = cx.options.max_response_bytes;
        let restore = cx.tool_aliases.clone().map(ToolCallRestorer::new);
        Self {
            cx,
            decoder,
            restore,
            buffer: Vec::new(),
            remaining,
            terminal: false,
        }
    }

    /// Translates one frame and reports whether it ended the generation.
    ///
    /// # Errors
    /// Returns an error when the frame or cumulative response exceeds configured limits,
    /// or when the provider decoder rejects the frame.
    pub fn push(
        &mut self,
        frame: SseEvent,
        observe: impl FnMut(StreamEvent),
    ) -> Result<StreamStatus> {
        if self.terminal {
            return Ok(StreamStatus::Terminal);
        }
        let size = frame
            .data
            .len()
            .saturating_add(frame.event.len())
            .saturating_add(frame.id.len());
        if size > self.cx.options.max_sse_event_bytes {
            return Err(Error::BodyTooLarge {
                limit: self.cx.options.max_sse_event_bytes,
            });
        }
        // Charge at least 1 byte per frame so empty keepalive frames cannot
        // bypass `max_response_bytes`.
        let budget_cost = size.max(1);
        self.remaining = self
            .remaining
            .checked_sub(budget_cost)
            .ok_or_else(|| Error::Body {
                message: format!(
                    "upstream SSE response exceeds the {}-byte limit",
                    self.cx.options.max_response_bytes
                ),
            })?;
        if frame.is_comment() {
            return Ok(StreamStatus::Open);
        }
        self.buffer.clear();
        self.decoder.decode(frame, &self.cx, &mut self.buffer)?;
        self.terminal = emit_events(&mut self.buffer, self.restore.as_mut(), observe);
        Ok(if self.terminal {
            StreamStatus::Terminal
        } else {
            StreamStatus::Open
        })
    }

    /// Finishes after upstream EOF and translates any remaining terminal events.
    ///
    /// # Errors
    /// Returns an error when the decoder fails or the stream ends without a terminal event.
    pub fn finish(mut self, observe: impl FnMut(StreamEvent)) -> Result<()> {
        if !self.terminal {
            self.buffer.clear();
            self.decoder.finish(&self.cx, &mut self.buffer)?;
            if !emit_events(&mut self.buffer, self.restore.as_mut(), observe) {
                return Err(Error::interrupted(
                    "generation stream ended without a terminal event",
                ));
            }
        }
        Ok(())
    }
}

fn emit_events(
    events: &mut Vec<StreamEvent>,
    mut restore: Option<&mut ToolCallRestorer>,
    mut observe: impl FnMut(StreamEvent),
) -> bool {
    let mut terminal = false;
    for mut event in events.drain(..) {
        terminal |= event.is_terminal();
        if let StreamEvent::Error { error } = &mut event {
            classify_context_overflow(error, None);
        }
        if let Some(restore) = restore.as_deref_mut() {
            restore.push(event, &mut observe);
        } else {
            observe(event);
        }
    }
    terminal
}

pub(crate) fn encode_event_stream(
    mut events: EventStream,
    mut encoder: Box<dyn StreamEncoder>,
    target: Protocol,
    cx: CodecContext,
) -> SseEvents {
    Box::pin(try_stream! {
        let mut projection = StreamProjection::new(target);
        let mut frames = Vec::new();
        while let Some(event) = events.try_next().await? {
            for event in projection.push(event, &cx)? {
                frames.clear();
                encoder.encode(event, &cx, &mut frames)?;
                #[expect(
                    clippy::iter_with_drain,
                    reason = "draining reuses the per-frame encoder buffer across stream iterations"
                )]
                for frame in frames.drain(..) {
                    yield frame;
                }
            }
        }
        frames.clear();
        encoder.finish(&cx, &mut frames)?;
        for frame in frames {
            yield frame;
        }
    })
}

/// Encodes known events up front so encoding failures surface before a response starts.
pub(crate) fn encode_events(
    events: Vec<StreamEvent>,
    mut encoder: Box<dyn StreamEncoder>,
    cx: &CodecContext,
) -> Result<Vec<SseEvent>> {
    let mut frames = Vec::new();
    for event in events {
        encoder.encode(event, cx, &mut frames)?;
    }
    encoder.finish(cx, &mut frames)?;
    Ok(frames)
}
