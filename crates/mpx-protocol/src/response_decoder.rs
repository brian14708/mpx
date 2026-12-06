use std::{fmt, sync::Arc};

use bytes::{Bytes, BytesMut};
use http::response::Parts;

use crate::{
    AdapterContext, ApiError, Error, ModelResponse, ProtocolAdapter, Result, StreamEvent,
    openai_responses::ToolCallRestorer,
    sse::{ProbeResult, ResponseEventDecoder, StreamProbe, is_event_stream},
    translator::{classify_context_overflow, error_header_details},
};

/// Bounds the undecided prefix and the complete buffered body for either transport.
#[derive(Default)]
pub(crate) struct ResponseBuffer {
    bytes: BytesMut,
    probe: Option<StreamProbe>,
}

impl ResponseBuffer {
    pub(crate) fn new(probe: bool) -> Self {
        Self {
            bytes: BytesMut::new(),
            probe: probe.then(StreamProbe::default),
        }
    }

    /// Returns the unread remainder of this chunk when the prefix identifies SSE.
    pub(crate) fn push(&mut self, mut chunk: Bytes, limit: usize) -> Result<Option<Bytes>> {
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

    pub(crate) fn into_bytes(self) -> Bytes {
        self.bytes.freeze()
    }
}

/// Final form of an upstream generation response.
#[derive(Debug)]
pub enum DecodedResponse {
    /// A complete JSON response.
    Complete(ModelResponse),
    /// A non-success HTTP response.
    Error(ApiError),
    /// The response was an event stream. Its decoded events were delivered to the observer.
    Stream,
    /// A captured, incomplete prefix of a buffered response.
    Incomplete,
}

/// Incremental response decoder for caller-supplied bytes and response metadata.
pub struct ResponseDecoder {
    adapter: Arc<dyn ProtocolAdapter>,
    cx: AdapterContext,
    head: Parts,
    state: State,
    restore: Option<ToolCallRestorer>,
}

enum State {
    Buffered(ResponseBuffer),
    Stream(Box<ResponseEventDecoder>),
    Terminal,
}

impl ResponseDecoder {
    pub(crate) fn new(head: Parts, adapter: Arc<dyn ProtocolAdapter>, cx: AdapterContext) -> Self {
        let state = if head.status.is_success() && is_event_stream(&head.headers) {
            State::Stream(Box::new(event_decoder(adapter.as_ref(), &cx)))
        } else {
            State::Buffered(ResponseBuffer::new(head.status.is_success()))
        };
        let restore = cx.tool_aliases.clone().map(ToolCallRestorer::new);
        Self {
            adapter,
            cx,
            head,
            state,
            restore,
        }
    }

    /// Whether the headers or buffered bytes identify an event stream.
    #[must_use]
    pub const fn is_stream(&self) -> bool {
        matches!(self.state, State::Stream(_) | State::Terminal)
    }

    /// Consume the next bytes and deliver any decoded events.
    ///
    /// The caller should stop observation at the first error.
    pub fn push(&mut self, mut chunk: Bytes, mut observe: impl FnMut(StreamEvent)) -> Result<()> {
        if let State::Buffered(buffer) = &mut self.state {
            let Some(tail) = buffer.push(chunk, self.cx.options.max_response_bytes)? else {
                return Ok(());
            };
            let prefix = std::mem::take(buffer).into_bytes();
            let mut decoder = event_decoder(self.adapter.as_ref(), &self.cx);
            if decoder.push(prefix, restore_events(&mut self.restore, &mut observe))? {
                self.state = State::Terminal;
                return Ok(());
            }
            self.state = State::Stream(Box::new(decoder));
            chunk = tail;
        }
        if let State::Stream(decoder) = &mut self.state
            && decoder.push(chunk, restore_events(&mut self.restore, observe))?
        {
            self.state = State::Terminal;
        }
        Ok(())
    }

    /// Finish decoding. Set `eof` for a complete body or an observed upstream EOF.
    ///
    /// A captured prefix can contribute events without asking the adapter to synthesize an
    /// EOF outcome. The observer may receive final events before this method reports an error.
    pub fn finish(self, eof: bool, observe: impl FnMut(StreamEvent)) -> Result<DecodedResponse> {
        let Self {
            adapter,
            cx,
            head,
            state,
            mut restore,
        } = self;
        match state {
            State::Terminal => Ok(DecodedResponse::Stream),
            State::Stream(decoder) => {
                if eof {
                    decoder.finish(restore_events(&mut restore, observe))?;
                }
                Ok(DecodedResponse::Stream)
            }
            State::Buffered(_) if !eof => Ok(DecodedResponse::Incomplete),
            State::Buffered(buffer) if head.status.is_success() => {
                let (mut response, _) =
                    decode_complete(adapter.as_ref(), &head, &buffer.into_bytes(), &cx)?;
                if let Some(restore) = restore {
                    restore.complete(&mut response);
                }
                Ok(DecodedResponse::Complete(response))
            }
            State::Buffered(buffer) => Ok(DecodedResponse::Error(decode_error(
                adapter.as_ref(),
                &head,
                &buffer.into_bytes(),
            ))),
        }
    }
}

impl fmt::Debug for ResponseDecoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResponseDecoder")
            .field("protocol", &self.adapter.protocol())
            .field("streaming", &self.is_stream())
            .finish_non_exhaustive()
    }
}

fn restore_events(
    restore: &mut Option<ToolCallRestorer>,
    mut observe: impl FnMut(StreamEvent),
) -> impl FnMut(StreamEvent) {
    move |event| {
        if let Some(restore) = restore {
            restore.push(event, &mut observe);
        } else {
            observe(event);
        }
    }
}

fn event_decoder(adapter: &dyn ProtocolAdapter, cx: &AdapterContext) -> ResponseEventDecoder {
    ResponseEventDecoder::new(adapter.stream_decoder(), cx.clone(), None)
}

pub(crate) fn decode_error(adapter: &dyn ProtocolAdapter, head: &Parts, bytes: &[u8]) -> ApiError {
    let mut error = adapter.decode_error(head, bytes);
    classify_context_overflow(&mut error, Some(head.status));
    error_header_details(&mut error, head);
    error
}

pub(crate) fn decode_complete(
    adapter: &dyn ProtocolAdapter,
    head: &Parts,
    bytes: &[u8],
    cx: &AdapterContext,
) -> Result<(ModelResponse, bool)> {
    let mut response = adapter.decode_response(head, bytes, cx)?;
    let has_tool_calls = crate::response::has_tool_calls(&response.content);
    let stop =
        crate::response::normalize_tool_stop_reason(response.stop_reason.clone(), has_tool_calls);
    let unchanged = stop == response.stop_reason;
    response.stop_reason = stop;
    Ok((response, unchanged))
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;
    use http::Response;

    use crate::{DecodedResponse, Protocol, StreamEvent, Translator};

    #[test]
    fn byte_decoder_handles_chunked_and_mislabeled_sse() {
        const LIMIT: usize = 350;
        let translator = Translator::builder().max_response_bytes(LIMIT).build();
        let wire = include_bytes!("openai_chat/fixtures/stream.sse");
        assert!(wire.len() > LIMIT);
        for (content_type, chunk_size) in [
            ("text/event-stream", 7),
            ("application/json", 7),
            // The first chunk exceeds the buffered body limit, but its prefix identifies SSE.
            ("application/json", wire.len()),
        ] {
            let head = Response::builder()
                .header(http::header::CONTENT_TYPE, content_type)
                .body(())
                .unwrap()
                .into_parts()
                .0;
            let mut decoder = translator
                .response_decoder(Protocol::ChatCompletions, head)
                .unwrap();
            let mut events = Vec::new();
            for chunk in wire.chunks(chunk_size) {
                decoder
                    .push(Bytes::copy_from_slice(chunk), |event| events.push(event))
                    .unwrap();
            }
            assert!(decoder.is_stream());
            assert!(matches!(
                events.first(),
                Some(StreamEvent::MessageStart { .. })
            ));
            assert!(matches!(
                decoder.finish(true, |event| events.push(event)).unwrap(),
                DecodedResponse::Stream
            ));
            assert!(events.iter().any(|event| matches!(
                event, StreamEvent::Usage { usage } if usage.input_tokens == Some(11)
            )));
            assert!(matches!(
                events.last(),
                Some(StreamEvent::MessageStop { .. })
            ));
        }
    }

    #[test]
    fn captured_prefix_does_not_finalize_sse() {
        let translator = Translator::default();
        let head = Response::builder()
            .header(http::header::CONTENT_TYPE, "text/event-stream")
            .body(())
            .unwrap()
            .into_parts()
            .0;
        let mut decoder = translator
            .response_decoder(Protocol::Messages, head)
            .unwrap();
        let mut events = Vec::new();
        decoder.push(Bytes::from_static(br#"data: {"type":"message_start","message":{"id":"m1","model":"m","usage":{"input_tokens":1,"output_tokens":0}}}

"#), |event| {
            events.push(event);
        }).unwrap();
        assert!(matches!(
            decoder.finish(false, |event| events.push(event)).unwrap(),
            DecodedResponse::Stream
        ));
        assert!(
            events
                .iter()
                .any(|event| matches!(event, StreamEvent::MessageStart { .. }))
        );
        assert!(!events.iter().any(StreamEvent::is_terminal));
    }
}
