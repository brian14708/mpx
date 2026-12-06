use std::{
    borrow::Cow,
    fmt,
    sync::{Arc, OnceLock},
    time::Duration,
};

#[cfg(feature = "http-body")]
use async_stream::{stream as async_stream, try_stream};
use base64::{Engine as _, engine::general_purpose::STANDARD_NO_PAD};
use bytes::{Buf, Bytes, BytesMut};
#[cfg(feature = "http-body")]
use futures_util::{Stream, StreamExt, TryStreamExt, stream};
use http::{HeaderMap, header};
#[cfg(feature = "http-body")]
use http_body::{Body as HttpBody, Frame};
#[cfg(feature = "http-body")]
use http_body_util::{BodyDataStream, BodyExt, BodyStream, StreamBody};
#[cfg(feature = "http-body")]
use sync_wrapper::SyncStream;

use crate::{
    AdapterContext, Error, Protocol, Result, StreamEvent, translator::classify_context_overflow,
};

#[cfg(feature = "http-body")]
use crate::{ApiError, Body, BoxError, EventStream, translator::box_body_error};

pub(crate) fn is_event_stream(headers: &HeaderMap) -> bool {
    headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.trim_start().starts_with("text/event-stream"))
}

/// Classifies a buffered response by inspecting complete lines as bytes arrive.
#[derive(Debug, Default)]
pub(crate) struct StreamProbe {
    scanned: usize,
    line_start: usize,
}

pub(crate) enum ProbeResult {
    Pending,
    Stream,
    Buffered,
}

impl StreamProbe {
    pub(crate) fn scan(&mut self, bytes: &[u8]) -> ProbeResult {
        while let Some(newline) = memchr::memchr2(b'\r', b'\n', &bytes[self.scanned..]) {
            let end = self.scanned + newline;
            let mut line = &bytes[self.line_start..end];
            if self.line_start == 0 {
                line = line.strip_prefix(b"\xef\xbb\xbf").unwrap_or(line);
            }
            self.scanned = end + 1;
            self.line_start = self.scanned;
            let line = line.trim_ascii_start();
            if line.is_empty() || line.starts_with(b":") {
                continue;
            }
            if line.starts_with(b"data:") {
                return ProbeResult::Stream;
            }
            if ![b"event:".as_slice(), b"id:", b"retry:"]
                .iter()
                .any(|field| line.starts_with(field))
            {
                return ProbeResult::Buffered;
            }
        }
        self.scanned = bytes.len();
        ProbeResult::Pending
    }
}

#[cfg(test)]
pub(crate) fn looks_like_event_stream(bytes: &[u8]) -> bool {
    matches!(StreamProbe::default().scan(bytes), ProbeResult::Stream)
}

/// One server-sent event.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SseEvent {
    /// The event type; decoded events without one are `message`.
    pub event: String,
    /// The event data, one line per `data` field.
    pub data: String,
    /// The last event ID the stream set at or before this event.
    pub id: String,
    /// The reconnection time this event's `retry` field set.
    pub retry: Option<Duration>,
}

impl SseEvent {
    /// Encode this event as a complete SSE frame.
    #[must_use]
    pub fn encode(&self) -> Bytes {
        let mut output = String::with_capacity(self.data.len() + 32);
        encode_sse_into(&mut output, self);
        Bytes::from(output)
    }
}

/// Incremental decoder for one protocol's SSE events.
pub trait StreamDecoder: fmt::Debug + Send {
    /// Decodes one wire event into zero or more normalized events.
    fn decode(&mut self, event: SseEvent, cx: &AdapterContext) -> Result<Vec<StreamEvent>>;

    /// Finishes the stream and emits any required terminal events.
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

#[derive(Debug, Clone)]
pub(crate) struct StreamSnapshot {
    pub(crate) protocol: Protocol,
    body: Arc<OnceLock<Bytes>>,
}

impl StreamSnapshot {
    #[cfg(feature = "http-body")]
    pub(crate) fn new(protocol: Protocol) -> Self {
        Self {
            protocol,
            body: Arc::default(),
        }
    }

    #[cfg(feature = "http-body")]
    pub(crate) fn replay_body(&self) -> Option<&Bytes> {
        self.body.get()
    }
}

const BUFFERED_RESPONSE_COMMENT: &str = ": mpx-buffered-response-v1 ";

#[cfg(feature = "http-body")]
pub(crate) fn serialized_size(value: &impl serde::Serialize) -> Result<usize> {
    #[derive(Default)]
    struct Count(usize);
    impl std::io::Write for Count {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0 = self.0.saturating_add(bytes.len());
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut count = Count::default();
    serde_json::to_writer(&mut count, value).map_err(|error| Error::Internal {
        message: error.to_string(),
    })?;
    Ok(count.0)
}

#[cfg(feature = "http-body")]
pub(crate) fn decode_event_stream(
    body: impl Stream<Item = Result<Bytes>> + Send + 'static,
    decoder: Box<dyn StreamDecoder>,
    cx: AdapterContext,
    protocol: Protocol,
    snapshot: Option<StreamSnapshot>,
) -> EventStream {
    EventStream::from_stream(async_stream! {
        let mut body = std::pin::pin!(body);
        let mut decoder = ResponseEventDecoder::new(decoder, cx, snapshot);
        while let Some(frame) = body.next().await {
            let mut events = Vec::new();
            let result = frame
                .and_then(|bytes| decoder.push(bytes, |event| events.push(event)));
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

#[cfg(feature = "http-body")]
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

#[derive(Debug)]
pub(crate) struct ResponseEventDecoder {
    cx: AdapterContext,
    framing: SseFramer,
    decoder: Box<dyn StreamDecoder>,
    remaining: usize,
}

impl ResponseEventDecoder {
    pub(crate) fn new(
        decoder: Box<dyn StreamDecoder>,
        cx: AdapterContext,
        snapshot: Option<StreamSnapshot>,
    ) -> Self {
        let framing = SseFramer::new(
            snapshot.map(|snapshot| (snapshot, cx.options.max_response_bytes)),
            cx.options.max_sse_event_bytes,
        );
        let remaining = cx.options.max_response_bytes;
        Self {
            cx,
            framing,
            decoder,
            remaining,
        }
    }

    pub(crate) fn push(&mut self, data: Bytes, observe: impl FnMut(StreamEvent)) -> Result<bool> {
        let Self {
            cx,
            framing,
            decoder,
            remaining,
        } = self;
        Ok(framing.push(data, decode_frame(cx, decoder.as_mut(), remaining, observe))?)
    }

    pub(crate) fn finish(self, mut observe: impl FnMut(StreamEvent)) -> Result<()> {
        let Self {
            cx,
            framing,
            mut decoder,
            mut remaining,
        } = self;
        if !framing.finish(decode_frame(
            &cx,
            decoder.as_mut(),
            &mut remaining,
            &mut observe,
        ))? {
            emit_events(decoder.finish(&cx)?, observe);
        }
        Ok(())
    }
}

fn decode_frame<'a>(
    cx: &'a AdapterContext,
    decoder: &'a mut dyn StreamDecoder,
    remaining: &'a mut usize,
    mut observe: impl FnMut(StreamEvent) + 'a,
) -> impl FnMut(SseEvent) -> Result<bool> + 'a {
    move |event| {
        let size = event
            .data
            .len()
            .saturating_add(event.event.len())
            .saturating_add(event.id.len());
        *remaining = remaining.checked_sub(size).ok_or_else(|| Error::Body {
            message: format!(
                "upstream SSE response exceeds the {}-byte limit",
                cx.options.max_response_bytes
            ),
        })?;
        Ok(emit_events(decoder.decode(event, cx)?, &mut observe))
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

#[cfg(feature = "http-body")]
pub(crate) fn encode_event_body(
    mut events: EventStream,
    mut encoder: Box<dyn StreamEncoder>,
    cx: AdapterContext,
) -> Body {
    let frames = try_stream! {
        while let Some(event) = events.try_next().await? {
            for frame in encoder.encode(event, &cx)? {
                yield Frame::data(frame.encode());
            }
        }
        for frame in encoder.finish(&cx)? {
            yield Frame::data(frame.encode());
        }
    };

    BodyExt::boxed(StreamBody::new(SyncStream::new(frames)))
}

#[cfg(feature = "http-body")]
/// Encodes known events up front so encoding failures surface before a response starts.
pub(crate) fn encode_events(
    events: Vec<StreamEvent>,
    mut encoder: Box<dyn StreamEncoder>,
    cx: &AdapterContext,
) -> Result<Bytes> {
    let mut output = String::new();
    for event in events {
        for frame in encoder.encode(event, cx)? {
            encode_sse_into(&mut output, &frame);
        }
    }
    for frame in encoder.finish(cx)? {
        encode_sse_into(&mut output, &frame);
    }
    Ok(Bytes::from(output))
}

#[cfg(feature = "http-body")]
/// Prepends the complete response as an internal SSE comment.
///
/// The comment lets a downstream mpx hop replay the original JSON to a
/// buffered client. It can be as large as the response, so it is only
/// emitted when [`crate::TranslatorBuilder::internal_stream_snapshots`] is enabled
/// for a gateway whose clients are other mpx instances, never by default.
pub(crate) fn prepend_buffered_response(body: Body, protocol: Protocol, bytes: &[u8]) -> Body {
    let comment = format!(
        "{BUFFERED_RESPONSE_COMMENT}{protocol} {}\n",
        STANDARD_NO_PAD.encode(bytes)
    );
    let leading = stream::iter([Ok(Frame::data(Bytes::from(comment)))]);
    BodyExt::boxed(StreamBody::new(leading.chain(BodyStream::new(body))))
}

#[cfg(feature = "http-body")]
pub(crate) fn decode_sse<B>(
    body: B,
    event_limit: usize,
) -> impl Stream<Item = std::result::Result<SseEvent, SseError>> + use<B>
where
    B: HttpBody<Data = Bytes>,
    B::Error: Into<BoxError>,
{
    let mut framing = SseFramer::new(None, event_limit);
    try_stream! {
        let mut body = std::pin::pin!(BodyDataStream::new(body).map_err(box_body_error));
        while let Some(data) = body.next().await {
            let mut events = Vec::new();
            let result = framing.push(data.map_err(SseError::Transport)?, |event| {
                events.push(event);
                Ok(false)
            });
            for event in events {
                yield event;
            }
            result?;
        }
        let mut events = Vec::new();
        let result = framing.finish(|event| {
            events.push(event);
            Ok(false)
        });
        for event in events {
            yield event;
        }
        result?;
    }
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum SseError {
    #[error("Transport error: {0}")]
    Transport(Error),
    #[error("UTF8 error: {0}")]
    Utf8(std::string::FromUtf8Error),
    #[error(transparent)]
    Decode(Error),
}

impl From<SseError> for Error {
    fn from(error: SseError) -> Self {
        match error {
            SseError::Transport(error @ Self::Interrupted { .. }) | SseError::Decode(error) => {
                error
            }
            other => Self::Body {
                message: other.to_string(),
            },
        }
    }
}

#[derive(Debug)]
struct SseFramer {
    /// Trusted buffered-response snapshot and the decoded body limit it must obey.
    snapshot: Option<(StreamSnapshot, usize)>,
    parser: SseParser,
    prefix: Option<BytesMut>,
    bom_checked: bool,
    comment_scanned: usize,
    event_size: EventSizeGuard,
    bare: BareJsonLines,
}

impl SseFramer {
    fn new(snapshot: Option<(StreamSnapshot, usize)>, event_limit: usize) -> Self {
        Self {
            snapshot,
            parser: SseParser::default(),
            prefix: Some(BytesMut::new()),
            bom_checked: false,
            comment_scanned: 0,
            event_size: EventSizeGuard::new(event_limit),
            bare: BareJsonLines::new(event_limit),
        }
    }

    fn push(
        &mut self,
        data: Bytes,
        emit: impl FnMut(SseEvent) -> Result<bool>,
    ) -> std::result::Result<bool, SseError> {
        const BOM: &[u8] = b"\xef\xbb\xbf";
        if data.is_empty() {
            return Ok(false);
        }
        // An ordinary first chunk rules out both prefixes without a copy.
        let data = if let Some(mut first) = self.prefix.take()
            && (!first.is_empty()
                || data[0] == b'\xef'
                || (data[0] == b':' && self.snapshot.is_some()))
        {
            first.extend_from_slice(&data);
            if !self.bom_checked {
                if first.len() < BOM.len() && BOM.starts_with(&first) {
                    self.prefix = Some(first);
                    return Ok(false);
                }
                self.bom_checked = true;
                if first.starts_with(BOM) {
                    first.advance(BOM.len());
                }
            }
            if let Some((snapshot, body_limit)) = &self.snapshot
                && !take_buffered_comment(
                    &mut first,
                    &mut self.comment_scanned,
                    snapshot,
                    *body_limit,
                )
                .map_err(SseError::Transport)?
            {
                self.prefix = Some(first);
                return Ok(false);
            }
            first.freeze()
        } else {
            data
        };
        let data = self.bare.rewrite(data);
        self.feed(&data, emit)
    }

    fn feed(
        &mut self,
        data: &[u8],
        mut emit: impl FnMut(SseEvent) -> Result<bool>,
    ) -> std::result::Result<bool, SseError> {
        let (events, overflow) = self.event_size.feed(&mut self.parser, data);
        for event in events {
            if emit(event).map_err(SseError::Decode)? {
                return Ok(true);
            }
        }
        if overflow {
            return Err(SseError::Transport(Error::Body {
                message: format!(
                    "upstream SSE event exceeds the {}-byte limit",
                    self.event_size.limit
                ),
            }));
        }
        Ok(false)
    }

    fn finish(
        mut self,
        mut emit: impl FnMut(SseEvent) -> Result<bool>,
    ) -> std::result::Result<bool, SseError> {
        // A first line still held as a possible buffered-response comment is parsed now.
        // A CR ending that held line stays open.
        let held = self.prefix.take().filter(|prefix| !prefix.is_empty());
        let end_line = held.is_none();
        let tail = held.map_or_else(Bytes::new, |held| self.bare.rewrite(held.freeze()));
        for data in [tail, self.bare.finish()] {
            if self.feed(&data, &mut emit)? {
                return Ok(true);
            }
        }
        if end_line
            && let Some(event) = self.parser.end_final_line()
            && emit(event).map_err(SseError::Decode)?
        {
            return Ok(true);
        }
        if let Some(error) = self.parser.utf8_error() {
            return Err(SseError::Utf8(error));
        }
        Ok(false)
    }
}

/// Incremental `text/event-stream` parser (WHATWG HTML, "Event stream
/// interpretation") over the pre-processed body.
///
/// Departures kept for compatibility: decoding stops for good at the first
/// invalid UTF-8 sequence, reported once the body ends; `retry` takes any
/// value `u64` parses (so a leading `+`) and is reported only on the event it
/// precedes; an event still open when the body ends is dropped.
#[derive(Debug, Default)]
struct SseParser {
    /// An incomplete UTF-8 sequence, or the first bytes of an invalid one.
    utf8_carry: Vec<u8>,
    line: String,
    /// The line so far ended in CR; a following LF belongs to it.
    pending_cr: bool,
    event: String,
    /// Each `data` value followed by LF.
    data: String,
    /// The last event ID buffer, kept across events.
    id: String,
    retry: Option<Duration>,
}

impl SseParser {
    const MAX_UTF8_BYTES: usize = char::MAX.len_utf8();

    /// Parses at most one event at a time so callers can enforce response limits.
    pub(crate) fn feed<'a>(&'a mut self, bytes: &'a [u8]) -> impl Iterator<Item = SseEvent> + 'a {
        let (character, mut text) = self.decode_text(bytes);
        let mut event = character.and_then(|character| {
            let event = self.end_pending_cr();
            self.line.push(character);
            event
        });
        std::iter::from_fn(move || event.take().or_else(|| self.next_event(&mut text)))
    }

    fn decode_text<'a>(&mut self, bytes: &'a [u8]) -> (Option<char>, &'a str) {
        let carried = self.utf8_carry.len();
        if carried == 0 {
            return (None, self.valid_prefix(bytes));
        }

        // A carried prefix can only become valid by completing its first character.
        let available = bytes.len().min(Self::MAX_UTF8_BYTES - carried);
        self.utf8_carry.extend_from_slice(&bytes[..available]);
        let Some(character) = self
            .utf8_carry
            .utf8_chunks()
            .next()
            .and_then(|chunk| chunk.valid().chars().next())
        else {
            return (None, "");
        };
        self.utf8_carry.clear();
        let rest = &bytes[character.len_utf8() - carried..];
        (Some(character), self.valid_prefix(rest))
    }

    fn valid_prefix<'a>(&mut self, bytes: &'a [u8]) -> &'a str {
        let error = match std::str::from_utf8(bytes) {
            Ok(text) => return text,
            Err(error) => error,
        };
        let (valid, tail) = bytes.split_at(error.valid_up_to());
        // Keep enough bytes to distinguish a malformed sequence from an incomplete one.
        self.utf8_carry
            .extend_from_slice(&tail[..tail.len().min(Self::MAX_UTF8_BYTES)]);
        std::str::from_utf8(valid).expect("valid UTF-8 prefix")
    }

    fn next_event(&mut self, text: &mut &str) -> Option<SseEvent> {
        if text.is_empty() {
            return None;
        }
        if self.pending_cr {
            *text = text.strip_prefix('\n').unwrap_or(text);
            if let Some(event) = self.end_pending_cr() {
                return Some(event);
            }
        }
        while let Some(end) = memchr::memchr2(b'\r', b'\n', text.as_bytes()) {
            self.line.push_str(&text[..end]);
            let carriage_return = text.as_bytes()[end] == b'\r';
            let rest = &text[end + 1..];
            *text = rest;
            if carriage_return {
                if rest.is_empty() {
                    self.pending_cr = true;
                    return None;
                }
                *text = rest.strip_prefix('\n').unwrap_or(rest);
            }
            if let Some(event) = self.end_line() {
                return Some(event);
            }
        }
        self.line.push_str(std::mem::take(text));
        None
    }

    /// Ends a line left open by a CR at the end of the body.
    pub(crate) fn end_final_line(&mut self) -> Option<SseEvent> {
        if self.utf8_carry.is_empty() {
            self.end_pending_cr()
        } else {
            None
        }
    }

    fn end_pending_cr(&mut self) -> Option<SseEvent> {
        if std::mem::take(&mut self.pending_cr) {
            self.end_line()
        } else {
            None
        }
    }

    fn end_line(&mut self) -> Option<SseEvent> {
        if self.line.is_empty() {
            return self.dispatch();
        }
        let mut line = std::mem::take(&mut self.line);
        self.field(&line);
        line.clear();
        self.line = line;
        None
    }

    fn field(&mut self, line: &str) {
        if line.starts_with(':') {
            return;
        }
        let (name, value) = line.split_once(':').map_or((line, ""), |(name, value)| {
            (name, value.strip_prefix(' ').unwrap_or(value))
        });
        match name {
            "event" => value.clone_into(&mut self.event),
            "data" => {
                self.data.push_str(value);
                self.data.push('\n');
            }
            "id" if !value.contains('\0') => value.clone_into(&mut self.id),
            "retry" => {
                if let Ok(millis) = value.parse::<u64>() {
                    self.retry = Some(Duration::from_millis(millis));
                }
            }
            _ => {}
        }
    }

    fn dispatch(&mut self) -> Option<SseEvent> {
        let event = std::mem::take(&mut self.event);
        let retry = self.retry.take();
        let mut data = std::mem::take(&mut self.data);
        data.pop()?;
        Some(SseEvent {
            event: if event.is_empty() {
                "message".to_owned()
            } else {
                event
            },
            data,
            id: self.id.clone(),
            retry,
        })
    }

    /// The error for bytes left undecoded at the end of the body.
    pub(crate) fn utf8_error(&mut self) -> Option<std::string::FromUtf8Error> {
        String::from_utf8(std::mem::take(&mut self.utf8_carry)).err()
    }
}

/// Limits the bytes of each event, counting a CRLF pair as one line break.
#[derive(Debug)]
struct EventSizeGuard {
    limit: usize,
    event_bytes: usize,
    line_has_content: bool,
    previous_cr: bool,
}

impl EventSizeGuard {
    pub(crate) const fn new(limit: usize) -> Self {
        Self {
            limit,
            event_bytes: 0,
            line_has_content: false,
            previous_cr: false,
        }
    }

    pub(crate) fn feed<'a>(
        &mut self,
        parser: &'a mut SseParser,
        data: &'a [u8],
    ) -> (impl Iterator<Item = SseEvent> + 'a, bool) {
        let overflow = self.scan(data).err();
        (
            parser.feed(&data[..overflow.unwrap_or(data.len())]),
            overflow.is_some(),
        )
    }

    /// Accounts for `data`. On overflow, returns the end offset of the last
    /// event boundary within `data` (zero if none).
    pub(crate) fn scan(&mut self, data: &[u8]) -> std::result::Result<(), usize> {
        let mut last_boundary = 0;
        let mut offset = 0;
        while offset < data.len() {
            let byte = data[offset];
            if self.previous_cr && byte == b'\n' {
                self.previous_cr = false;
                offset += 1;
                continue;
            }
            if matches!(byte, b'\r' | b'\n') {
                self.previous_cr = byte == b'\r';
                self.event_bytes = self.event_bytes.saturating_add(1);
                if self.event_bytes > self.limit {
                    return Err(last_boundary);
                }
                if !self.line_has_content {
                    self.event_bytes = 0;
                    last_boundary = offset + 1;
                }
                self.line_has_content = false;
                offset += 1;
            } else {
                let end = memchr::memchr2(b'\r', b'\n', &data[offset..])
                    .map_or(data.len(), |run| offset + run);
                self.previous_cr = false;
                self.line_has_content = true;
                self.event_bytes = self.event_bytes.saturating_add(end - offset);
                if self.event_bytes > self.limit {
                    return Err(last_boundary);
                }
                offset = end;
            }
        }
        Ok(())
    }
}

/// Consumes a leading buffered-response comment line from `first`.
///
/// `scanned` counts the bytes of `first` already searched for the line's end,
/// so a comment arriving over many chunks is scanned once.
fn take_buffered_comment(
    first: &mut BytesMut,
    scanned: &mut usize,
    snapshot: &StreamSnapshot,
    body_limit: usize,
) -> Result<bool> {
    let prefix = BUFFERED_RESPONSE_COMMENT.as_bytes();
    if prefix.starts_with(first) {
        return Ok(false);
    }
    if !first.starts_with(prefix) {
        return Ok(true);
    }
    let end = memchr::memchr(b'\n', &first[*scanned..]).map(|end| *scanned + end);
    *scanned = first.len();
    let value = &first[prefix.len()..end.unwrap_or(first.len())];
    let protocol = snapshot.protocol.as_str().as_bytes();
    if let Some(payload) = value
        .strip_prefix(protocol)
        .and_then(|rest| rest.strip_prefix(b" "))
    {
        // Unpadded base64 decodes to at most floor(3 * len / 4) bytes.
        if payload.len() - payload.len().div_ceil(4) > body_limit {
            return Err(Error::BodyTooLarge { limit: body_limit });
        }
        if end.is_some()
            && let Ok(body) = STANDARD_NO_PAD.decode(payload)
        {
            let _ = snapshot.body.set(Bytes::from(body));
        }
    } else if end.is_some() || !protocol.starts_with(value) {
        return Ok(true);
    }
    if let Some(end) = end {
        first.advance(end + 1);
        Ok(true)
    } else {
        Ok(false)
    }
}

fn encode_sse_into(output: &mut String, frame: &SseEvent) {
    if frame.event == COMMENT_EVENT {
        for line in frame.data.split(['\r', '\n']) {
            output.push_str(": ");
            output.push_str(line);
            output.push('\n');
        }
        output.push('\n');
        return;
    }
    if !frame.event.is_empty() && frame.event != "message" && !frame.event.contains(['\r', '\n']) {
        encode_field(output, "event", &frame.event);
    }
    if !frame.id.is_empty() && !frame.id.contains(['\0', '\r', '\n']) {
        encode_field(output, "id", &frame.id);
    }
    if let Some(retry) = frame.retry {
        encode_field(output, "retry", &retry.as_millis().to_string());
    }
    let data = if frame.data.contains('\r') {
        Cow::Owned(frame.data.replace("\r\n", "\n").replace('\r', "\n"))
    } else {
        Cow::Borrowed(frame.data.as_str())
    };
    for line in data.split('\n') {
        encode_field(output, "data", line);
    }
    output.push('\n');
}

fn encode_field(output: &mut String, field: &str, value: &str) {
    output.push_str(field);
    output.push_str(": ");
    output.push_str(value);
    output.push('\n');
}

/// Rewrites bare JSON error lines in an event stream as `data:` events.
///
/// A line that starts with `{` or `[` cannot be an SSE field. When it holds
/// a provider error object (or a one-element array of one), it becomes a
/// complete data event; any other bare line is dropped, as SSE would.
#[derive(Debug)]
struct BareJsonLines {
    limit: usize,
    at_line_start: bool,
    line: Option<Vec<u8>>,
    overflowed: bool,
}

impl BareJsonLines {
    const fn new(limit: usize) -> Self {
        Self {
            limit,
            at_line_start: true,
            line: None,
            overflowed: false,
        }
    }

    fn rewrite(&mut self, data: Bytes) -> Bytes {
        if self.line.is_none() && !self.has_bare_line_start(&data) {
            if let Some(&last) = data.last() {
                self.at_line_start = matches!(last, b'\r' | b'\n');
            }
            return data;
        }
        let mut output = BytesMut::with_capacity(data.len() + 16);
        let mut start = 0;
        while start < data.len() {
            let rest = &data[start..];
            let line_break = memchr::memchr2(b'\r', b'\n', rest);
            if let Some(line) = &mut self.line {
                let text = &rest[..line_break.unwrap_or(rest.len())];
                let room = self.limit.saturating_sub(line.len());
                line.extend_from_slice(&text[..text.len().min(room)]);
                self.overflowed |= text.len() > room;
                if line_break.is_some() {
                    self.flush_line(&mut output);
                    self.at_line_start = true;
                }
                start += text.len() + usize::from(line_break.is_some());
                continue;
            }
            if self.at_line_start && matches!(rest[0], b'{' | b'[') {
                self.line = Some(vec![rest[0]]);
                self.at_line_start = false;
                start += 1;
                continue;
            }
            // Copy through the next line break, where a bare line may start.
            let end = line_break.map_or(rest.len(), |line_break| line_break + 1);
            output.extend_from_slice(&rest[..end]);
            self.at_line_start = line_break.is_some();
            start += end;
        }
        output.freeze()
    }

    fn has_bare_line_start(&self, data: &[u8]) -> bool {
        memchr::memchr2_iter(b'{', b'[', data).any(|offset| {
            if offset == 0 {
                self.at_line_start
            } else {
                matches!(data[offset - 1], b'\r' | b'\n')
            }
        })
    }

    fn finish(&mut self) -> Bytes {
        let mut output = BytesMut::new();
        self.flush_line(&mut output);
        output.freeze()
    }

    fn flush_line(&mut self, output: &mut BytesMut) {
        let Some(line) = self.line.take() else {
            return;
        };
        if std::mem::take(&mut self.overflowed) {
            return;
        }
        if let Some(error) = bare_error(&line) {
            // The blank line before dispatches any event left open above it.
            output.extend_from_slice(b"\ndata: ");
            output.extend_from_slice(error.as_bytes());
            output.extend_from_slice(b"\n\n");
        }
    }
}

/// Returns a bare JSON line's error value as written, unwrapping a
/// one-element array, so the decoder sees the provider's member order.
fn bare_error(line: &[u8]) -> Option<String> {
    let text = std::str::from_utf8(line).ok()?.trim();
    let mut value = serde_json::from_str::<serde_json::Value>(text).ok()?;
    let mut raw = text;
    if let serde_json::Value::Array(items) = &mut value {
        if items.len() != 1 {
            return None;
        }
        value = items.pop()?;
        raw = raw.strip_prefix('[')?.strip_suffix(']')?.trim();
    }
    let object = value.as_object()?;
    let is_error = object.get("error").is_some_and(|error| !error.is_null())
        || object.get("type").and_then(serde_json::Value::as_str) == Some("error");
    is_error.then(|| raw.to_owned())
}

#[cfg(all(test, feature = "http-body"))]
mod tests {
    #[cfg(feature = "http-body")]
    use futures_util::TryStreamExt as _;

    use super::{SseEvent, StreamEncoder, comment, decode_sse, encode_event_body};
    use crate::{AdapterContext, EventStream, Protocol, Result, StreamEvent};

    #[derive(Debug)]
    struct Keepalive;

    impl StreamEncoder for Keepalive {
        fn encode(&mut self, event: StreamEvent, _cx: &AdapterContext) -> Result<Vec<SseEvent>> {
            Ok(match event {
                StreamEvent::Ping => vec![comment("keepalive")],
                _ => vec![super::named("done", "{}")],
            })
        }
    }

    #[tokio::test]
    async fn encoder_comments_reach_the_client_as_comments() {
        let events = EventStream::from_events(vec![
            StreamEvent::Ping,
            StreamEvent::MessageStop {
                stop_reason: crate::StopReason::EndTurn,
            },
        ]);
        let body = encode_event_body(events, Box::new(Keepalive), AdapterContext::default());
        let bytes = http_body_util::BodyExt::collect(body)
            .await
            .unwrap()
            .to_bytes();
        assert_eq!(&bytes[..], b": keepalive\n\nevent: done\ndata: {}\n\n");
    }

    #[tokio::test]
    async fn mapping_events_drops_snapshot_eligibility() {
        let body = http_body_util::Full::new(bytes::Bytes::from_static(
            b"data: {\"id\":\"c\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n",
        ));
        let response = http::Response::builder()
            .header(http::header::CONTENT_TYPE, "text/event-stream")
            .body(body)
            .unwrap();
        let decoded = crate::Translator::builder()
            .internal_stream_snapshots(true)
            .build()
            .decode_response(response, Protocol::ChatCompletions)
            .await
            .unwrap();
        let crate::ModelResponseBody::Stream(events) = decoded.into_body() else {
            panic!("expected a stream");
        };
        assert!(events.snapshot().is_some());
        let mut edited = events.map(std::convert::identity);
        assert!(edited.snapshot().is_none());
        assert!(edited.try_next().await.unwrap().is_some());
    }

    #[test]
    fn trusted_snapshot_obeys_the_decoded_body_limit() {
        use base64::{Engine as _, engine::general_purpose::STANDARD_NO_PAD};
        use bytes::Bytes;

        let protocol = Protocol::ChatCompletions;
        let payload = br#"{"id":"response"}"#;
        let comment = Bytes::from(format!(
            "{}{protocol} {}\n",
            super::BUFFERED_RESPONSE_COMMENT,
            STANDARD_NO_PAD.encode(payload)
        ));
        let push_at_split = |limit, split| {
            let snapshot = super::StreamSnapshot::new(protocol);
            let mut framer = super::SseFramer::new(Some((snapshot.clone(), limit)), 1024);
            let result = framer
                .push(comment.slice(..split), |_| Ok(false))
                .and_then(|_| framer.push(comment.slice(split..), |_| Ok(false)));
            (result, snapshot.replay_body().cloned())
        };

        for split in 0..=comment.len() {
            let (result, replay) = push_at_split(payload.len(), split);
            result.unwrap_or_else(|error| panic!("split at {split}: {error}"));
            assert_eq!(
                replay.as_deref(),
                Some(payload.as_slice()),
                "split at {split}"
            );

            let limit = payload.len() - 1;
            let (result, replay) = push_at_split(limit, split);
            assert!(
                matches!(
                    result,
                    Err(super::SseError::Transport(crate::Error::BodyTooLarge { limit: actual })) if actual == limit
                ),
                "split at {split}: {result:?}"
            );
            assert_eq!(replay, None, "split at {split}");
        }
    }

    #[tokio::test]
    async fn bare_json_errors_survive_any_chunk_split() {
        let input = b"data: {\"ok\":true}\n\n{\"error\":{\"message\":\"x\"}}\r\ndata: [1]\n\n";
        let expected = vec![
            data("{\"ok\":true}"),
            data("{\"error\":{\"message\":\"x\"}}"),
            data("[1]"),
        ];
        for split in 0..=input.len() {
            let chunks: [&[u8]; 2] = input.split_at(split).into();
            assert_eq!(outcomes(&chunks).await, expected, "split at {split}");
        }
        // Bare objects and one-element arrays also work without a trailing newline.
        for line in [
            b"{\"type\":\"error\",\"error\":{}}".as_slice(),
            b"[{\"type\":\"error\",\"error\":{}}]",
        ] {
            assert_eq!(
                outcomes(&[line]).await,
                vec![data("{\"type\":\"error\",\"error\":{}}")]
            );
        }
    }

    #[tokio::test]
    async fn bare_json_errors_obey_the_event_limit_at_eof() {
        let input = format!(r#"{{"error":{{"message":"{}"}}}}"#, "x".repeat(36));
        for suffix in ["", "\n"] {
            let body = http_body_util::Full::new(bytes::Bytes::from(format!("{input}{suffix}")));
            let result = futures_util::StreamExt::collect::<Vec<_>>(decode_sse(body, 64)).await;
            assert!(
                matches!(result.as_slice(), [Err(error)] if error.to_string().contains("64-byte limit"))
            );
        }
    }

    async fn outcomes(chunks: &[&[u8]]) -> Vec<std::result::Result<SseEvent, String>> {
        let frames = chunks.iter().map(|chunk| {
            Ok::<_, std::convert::Infallible>(http_body::Frame::data(
                bytes::Bytes::copy_from_slice(chunk),
            ))
        });
        let body = http_body_util::StreamBody::new(futures_util::stream::iter(frames));
        futures_util::StreamExt::collect::<Vec<_>>(
            decode_sse(body, 1 << 20).map_err(|error| error.to_string()),
        )
        .await
    }

    fn data(data: &str) -> std::result::Result<SseEvent, String> {
        Ok(SseEvent {
            event: "message".to_owned(),
            data: data.to_owned(),
            ..SseEvent::default()
        })
    }

    #[test]
    fn parser_pauses_after_the_requested_event() {
        let mut parser = super::SseParser::default();
        let first = parser
            .feed(b"data: first\n\nid: second\ndata: second\n\n")
            .next();
        assert_eq!(first, data("first").ok());
        assert_eq!(parser.id, "");
    }

    #[tokio::test]
    async fn cr_line_endings_split_anywhere_and_a_final_cr_ends_its_line() {
        let expected = vec![data("a"), data("b")];
        assert_eq!(
            outcomes(&[b"data: a\r", b"\n\r", b"data: b\r", b"\r"]).await,
            expected
        );
        assert_eq!(outcomes(&[b"data: a\r\n\rdata: b\r\r"]).await, expected);
        // An event the body ends inside is dropped.
        assert_eq!(outcomes(&[b"data: a\n\ndata: b\n"]).await, vec![data("a")]);
        assert_eq!(
            outcomes(&[b": mpx-buffered-response-v1 x\rdata: y\r\r"]).await,
            vec![data("y")]
        );
    }

    #[tokio::test]
    async fn fields_follow_the_event_stream_rules() {
        let events = outcomes(&[
            b"retry: +5\nid: 1\ndata\n\nretry: 7\n\n",
            b"data:  q\ndata:r\nid: a\0\nevent: e\n: comment\nunknown: x\n\n",
            b"event:\nid\ndata: s\n\n",
        ])
        .await;
        assert_eq!(
            events,
            vec![
                Ok(SseEvent {
                    event: "message".to_owned(),
                    data: String::new(),
                    id: "1".to_owned(),
                    retry: Some(std::time::Duration::from_millis(5)),
                }),
                Ok(SseEvent {
                    event: "e".to_owned(),
                    data: " q\nr".to_owned(),
                    id: "1".to_owned(),
                    retry: None,
                }),
                data("s"),
            ]
        );
    }

    #[tokio::test]
    async fn only_the_first_bom_is_stripped() {
        assert_eq!(
            outcomes(&[b"\xef", b"\xbb\xbfdata: a\n\n\xef\xbb\xbfdata: b\n\n"]).await,
            vec![data("a")]
        );
    }

    #[tokio::test]
    async fn utf8_split_across_chunks_decodes_and_invalid_utf8_ends_decoding() {
        assert_eq!(
            outcomes(&[b"data: \xe2\x82", b"\xac\n\n", b"data: \xff\n\ndata: c\n\n"]).await,
            vec![
                data("\u{20ac}"),
                Err("UTF8 error: invalid utf-8 sequence of 1 bytes from index 0".to_owned()),
            ]
        );
        // A CR followed by an incomplete character never ends its line.
        assert_eq!(
            outcomes(&[b"data: a\n\r\xe2"]).await,
            vec![Err(
                "UTF8 error: incomplete utf-8 byte sequence from index 0".to_owned()
            )]
        );
        assert_eq!(
            outcomes(&[b"data: \xf0", b"\x9f", b"\x8c", b"\x8d\n\n"]).await,
            vec![data("\u{1f30d}")]
        );
    }
}
