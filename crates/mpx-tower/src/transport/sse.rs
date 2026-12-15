use std::{borrow::Cow, time::Duration};

use async_stream::try_stream;
use bytes::{Buf, Bytes, BytesMut};
use futures_util::{Stream, StreamExt, TryStreamExt};
use http::{HeaderMap, header};
use http_body::{Body as HttpBody, Frame};
use http_body_util::{BodyDataStream, BodyExt, StreamBody};
use sync_wrapper::SyncStream;

use super::{Body, BoxError, box_body_error};
use mpx_codec::{Error, Result, SseEvent, SseEvents};

const COMMENT_EVENT: &str = ":";
/// Detects an SSE content type on an HTTP response.
#[must_use]
pub fn is_event_stream(headers: &HeaderMap) -> bool {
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

/// Bounds the buffered HTTP body while checking its prefix for mislabeled SSE.
#[derive(Debug, Default)]
pub struct ResponseBuffer {
    bytes: BytesMut,
    probe: Option<StreamProbe>,
}

impl ResponseBuffer {
    /// Creates a buffer, optionally looking for mislabeled SSE.
    #[must_use]
    pub fn new(probe: bool) -> Self {
        Self {
            bytes: BytesMut::new(),
            probe: probe.then(StreamProbe::default),
        }
    }

    /// Returns the unread remainder of this chunk when the prefix identifies SSE.
    ///
    /// # Errors
    /// Returns an error if buffering the body would exceed its size limit.
    pub fn push(&mut self, mut chunk: Bytes, limit: usize) -> Result<Option<Bytes>> {
        let room = limit.saturating_sub(self.bytes.len());
        if self.probe.is_none() && chunk.len() > room {
            return Err(Error::BodyTooLarge { limit });
        }
        let tail = chunk.split_off(chunk.len().min(room));
        self.bytes.extend_from_slice(&chunk);
        match self.probe.as_mut().map(|probe| probe.scan(&self.bytes)) {
            Some(ProbeResult::Stream) => return Ok(Some(tail)),
            Some(ProbeResult::Buffered) => self.probe = None,
            Some(ProbeResult::Pending) | None => {}
        }
        if !tail.is_empty() {
            return Err(Error::BodyTooLarge { limit });
        }
        Ok(None)
    }

    /// Returns the collected prefix or complete HTTP body.
    #[must_use]
    pub fn into_bytes(self) -> Bytes {
        self.bytes.freeze()
    }
}

/// Encodes one event for a transport that sends SSE.
#[must_use]
pub fn encode_event(event: &SseEvent) -> Bytes {
    let mut output = String::with_capacity(event.data.len() + 32);
    encode_sse_into(&mut output, event);
    Bytes::from(output)
}

pub(crate) fn encode_sse(frames: SseEvents) -> Body {
    let frames = frames.map_ok(|frame| Frame::data(encode_event(&frame)));
    BodyExt::boxed(StreamBody::new(SyncStream::new(frames)))
}

pub(crate) fn decode_sse<B>(
    body: B,
    event_limit: usize,
) -> impl Stream<Item = std::result::Result<SseEvent, SseError>> + use<B>
where
    B: HttpBody<Data = Bytes>,
    B::Error: Into<BoxError>,
{
    frame_stream(
        BodyDataStream::new(body).map_err(box_body_error),
        SseFramer::new(event_limit),
    )
}

pub(crate) fn frame_stream(
    data: impl Stream<Item = Result<Bytes>>,
    mut framing: SseFramer,
) -> impl Stream<Item = std::result::Result<SseEvent, SseError>> {
    try_stream! {
        let mut data = std::pin::pin!(data);
        while let Some(data) = data.next().await {
            let mut frames = Vec::new();
            let result = framing.push(data.map_err(SseError::Transport)?, |frame| {
                frames.push(frame);
                Ok(false)
            });
            for frame in frames {
                yield frame;
            }
            result?;
        }
        let mut frames = Vec::new();
        let result = framing.finish(|frame| {
            frames.push(frame);
            Ok(false)
        });
        for frame in frames {
            yield frame;
        }
        result?;
    }
}

/// An error while reading or delivering transport frames.
#[derive(Debug, thiserror::Error)]
pub enum SseError {
    /// The transport failed or exceeded a framing limit.
    #[error("Transport error: {0}")]
    Transport(Error),
    /// The transport body was not valid UTF-8.
    #[error("UTF8 error: {0}")]
    Utf8(std::string::FromUtf8Error),
    /// The frame consumer rejected a payload.
    #[error(transparent)]
    Decode(Error),
}

impl From<SseError> for Error {
    fn from(error: SseError) -> Self {
        match error {
            SseError::Transport(error) if error.is_interrupted() => error,
            SseError::Decode(error) => error,
            other => Self::Body {
                message: other.to_string(),
            },
        }
    }
}

/// Incremental framing of transport bytes into complete SSE frames.
#[derive(Debug)]
pub struct SseFramer {
    parser: SseParser,
    prefix: Option<BytesMut>,
    bom_checked: bool,
    event_size: EventSizeGuard,
    bare: BareJsonLines,
}

impl SseFramer {
    /// Creates a framer with a maximum wire size for each frame.
    #[must_use]
    pub fn new(event_limit: usize) -> Self {
        Self {
            parser: SseParser::default(),
            prefix: Some(BytesMut::new()),
            bom_checked: false,
            event_size: EventSizeGuard::new(event_limit),
            bare: BareJsonLines::new(event_limit),
        }
    }

    /// Reads transport bytes and emits complete frames until the callback returns true.
    ///
    /// # Errors
    /// Returns a framing error or an error from the callback.
    pub fn push(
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
            && (!first.is_empty() || data[0] == b'\xef')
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

    /// Flushes framing state at transport EOF.
    ///
    /// # Errors
    /// Returns a framing error or an error from the callback.
    pub fn finish(
        mut self,
        mut emit: impl FnMut(SseEvent) -> Result<bool>,
    ) -> std::result::Result<bool, SseError> {
        // A first line still held for prefix detection is parsed now.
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
/// The parser stops after the first invalid UTF-8 sequence and reports it once
/// the body ends. `retry` accepts any value that parses as `u64`, including a
/// leading `+`, and applies only to the event it precedes. An event that is
/// still open at the end of the body is dropped.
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

#[cfg(test)]
mod tests {
    use futures_util::TryStreamExt as _;
    use http_body_util::BodyExt as _;
    use mpx_codec::SseEvent;

    use super::{decode_sse, encode_sse, looks_like_event_stream};

    #[tokio::test]
    async fn encoder_comments_reach_the_client_as_comments() {
        let events = futures_util::stream::iter([
            Ok(SseEvent {
                event: ":".to_owned(),
                data: "keepalive".to_owned(),
                ..SseEvent::default()
            }),
            Ok(SseEvent {
                event: "done".to_owned(),
                data: "{}".to_owned(),
                ..SseEvent::default()
            }),
        ]);
        let bytes = encode_sse(Box::pin(events))
            .collect()
            .await
            .unwrap()
            .to_bytes();
        assert_eq!(&bytes[..], b": keepalive\n\nevent: done\ndata: {}\n\n");
    }

    #[test]
    fn sse_sniff_requires_a_terminated_sse_line() {
        assert!(looks_like_event_stream(b"data: {}\n\n"));
        assert!(looks_like_event_stream(b": ping\n\ndata: {}\n\n"));
        assert!(looks_like_event_stream(
            b"\xef\xbb\xbf event: x\r\ndata: 1\r\n\r\n"
        ));
        // A JSON-ish body that begins with a colon is not an event stream.
        assert!(!looks_like_event_stream(b":{\"\":tr"));
        assert!(!looks_like_event_stream(b":{\"a\":1}\n"));
        assert!(!looks_like_event_stream(b"{\"id\":1}"));
        // An unterminated line is not enough to commit to a stream.
        assert!(!looks_like_event_stream(b"data: {}"));
        // Blank and comment lines alone, or before garbage, are not a stream.
        assert!(!looks_like_event_stream(b"\n\n\t\n:\n\n\t\xf5\xf5"));
        assert!(!looks_like_event_stream(b": ping\n\n"));
        // Field lines without any data line are not a stream.
        assert!(!looks_like_event_stream(b"id:\n"));
        assert!(!looks_like_event_stream(b"event: x\nretry: 5\n"));
        assert!(looks_like_event_stream(b"id: 1\nevent: x\ndata: {}\n\n"));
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

    async fn outcomes(chunks: &[&[u8]]) -> Vec<Result<SseEvent, String>> {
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

    #[expect(
        clippy::unnecessary_wraps,
        reason = "the helper feeds a sequence whose parser can also return errors"
    )]
    fn data(data: &str) -> Result<SseEvent, String> {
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
            outcomes(&[b": ignored comment\rdata: y\r\r"]).await,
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
