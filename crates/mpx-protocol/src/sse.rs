use std::{fmt, time::Duration};

use crate::{
    AdapterContext, ApiError, Error, EventStream, Protocol, Result, StreamEvent,
    native_content::StreamProjection, openai_responses::ToolCallRestorer,
    translator::classify_context_overflow,
};
use async_stream::{stream as async_stream, try_stream};
use futures_util::{Stream, StreamExt, TryStreamExt, stream::BoxStream};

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

/// Incremental decoder for one protocol's SSE events.
pub trait StreamDecoder: fmt::Debug + Send {
    /// Decodes one wire event into zero or more normalized events.
    fn decode(&mut self, event: SseEvent, cx: &AdapterContext) -> Result<Vec<StreamEvent>>;

    /// Finishes the stream at EOF. Emit a terminal event if one was not already
    /// emitted and the protocol treats EOF as completion.
    fn finish(&mut self, _cx: &AdapterContext) -> Result<Vec<StreamEvent>> {
        Ok(Vec::new())
    }
}

/// Incremental encoder for one client protocol's SSE events.
pub trait StreamEncoder: fmt::Debug + Send {
    /// Encodes one normalized event into zero or more SSE events.
    fn encode(&mut self, event: StreamEvent, cx: &AdapterContext) -> Result<Vec<SseEvent>>;

    /// Finishes the client stream, including any protocol terminal marker.
    fn finish(&mut self, _cx: &AdapterContext) -> Result<Vec<SseEvent>> {
        Ok(Vec::new())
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
/// Encoders return [`comment`] frames for keepalives: SSE readers ignore
/// comment lines, whereas an empty `data:` field is dispatched to clients
/// that JSON-parse every event.
pub(crate) const COMMENT_EVENT: &str = ":";

/// Builds an SSE comment frame (`: text`), used for keepalives.
pub(crate) fn comment(text: impl Into<String>) -> SseEvent {
    SseEvent {
        event: COMMENT_EVENT.to_owned(),
        data: text.into(),
        ..SseEvent::default()
    }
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
        data: serde_json::to_string(value).map_err(|error| Error::json(protocol, error))?,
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
        while let Some(frame) = frames.next().await {
            let mut events = Vec::new();
            let result = frame.and_then(|frame| decoder.push(frame, |event| events.push(event)));
            for event in events {
                yield Ok(event);
            }
            match result {
                Ok(true) => return,
                Ok(false) => {}
                Err(error) => {
                    yield Ok(stream_error(protocol, &error));
                    return;
                }
            }
        }
        let mut events = Vec::new();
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
    let kind = if matches!(error, Error::Interrupted { .. }) {
        crate::ApiErrorKind::Interrupted
    } else {
        crate::ApiErrorKind::BadResponse
    };
    StreamEvent::Error {
        error: ApiError::new(kind, format!("{protocol}: {error}")),
    }
}

/// Incremental generation decoder for already-framed SSE payloads.
#[derive(Debug)]
pub struct ResponseStreamDecoder {
    cx: AdapterContext,
    decoder: Box<dyn StreamDecoder>,
    restore: Option<ToolCallRestorer>,
    remaining: usize,
    terminal: bool,
}

impl ResponseStreamDecoder {
    pub(crate) fn new(decoder: Box<dyn StreamDecoder>, cx: AdapterContext) -> Self {
        let remaining = cx.options.max_response_bytes;
        let restore = cx.tool_aliases.clone().map(ToolCallRestorer::new);
        Self {
            cx,
            decoder,
            restore,
            remaining,
            terminal: false,
        }
    }

    /// Translates one frame and reports whether it ended the generation.
    pub fn push(&mut self, frame: SseEvent, observe: impl FnMut(StreamEvent)) -> Result<bool> {
        if self.terminal {
            return Ok(true);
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
        self.remaining = self
            .remaining
            .checked_sub(size)
            .ok_or_else(|| Error::Body {
                message: format!(
                    "upstream SSE response exceeds the {}-byte limit",
                    self.cx.options.max_response_bytes
                ),
            })?;
        if frame.event == COMMENT_EVENT {
            return Ok(false);
        }
        let events = self.decoder.decode(frame, &self.cx)?;
        self.terminal = emit_events(events, self.observe(observe));
        Ok(self.terminal)
    }

    /// Finishes after upstream EOF and translates any remaining terminal events.
    pub fn finish(mut self, observe: impl FnMut(StreamEvent)) -> Result<()> {
        if !self.terminal {
            let events = self.decoder.finish(&self.cx)?;
            if !emit_events(events, self.observe(observe)) {
                return Err(Error::Interrupted {
                    message: "generation stream ended without a terminal event".to_owned(),
                });
            }
        }
        Ok(())
    }

    fn observe(&mut self, mut observe: impl FnMut(StreamEvent)) -> impl FnMut(StreamEvent) {
        move |event| {
            if let Some(restore) = &mut self.restore {
                restore.push(event, &mut observe);
            } else {
                observe(event);
            }
        }
    }
}

fn emit_events(events: Vec<StreamEvent>, mut observe: impl FnMut(StreamEvent)) -> bool {
    let mut terminal = false;
    for mut event in events {
        terminal |= event.is_terminal();
        if let StreamEvent::Error { error } = &mut event {
            classify_context_overflow(error, None);
        }
        observe(event);
    }
    terminal
}

pub(crate) fn encode_event_stream(
    mut events: EventStream,
    mut encoder: Box<dyn StreamEncoder>,
    target: Protocol,
    cx: AdapterContext,
) -> SseEvents {
    Box::pin(try_stream! {
        let mut projection = StreamProjection::new(target);
        while let Some(event) = events.try_next().await? {
            for event in projection.push(event, &cx)? {
                for frame in encoder.encode(event, &cx)? {
                    yield frame;
                }
            }
        }
        for frame in encoder.finish(&cx)? {
            yield frame;
        }
    })
}

/// Encodes known events up front so encoding failures surface before a response starts.
pub(crate) fn encode_events(
    events: Vec<StreamEvent>,
    mut encoder: Box<dyn StreamEncoder>,
    cx: &AdapterContext,
) -> Result<Vec<SseEvent>> {
    let mut frames = Vec::new();
    for event in events {
        frames.extend(encoder.encode(event, cx)?);
    }
    frames.extend(encoder.finish(cx)?);
    Ok(frames)
}
