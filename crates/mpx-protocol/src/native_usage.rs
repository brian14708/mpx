use std::{fmt, sync::Arc};

use http::response::Parts;
use sync_wrapper::SyncWrapper;

use crate::{
    AdapterContext, ProtocolAdapter, StreamDecoder, StreamEvent,
    sse::{EventSizeGuard, SseParser, is_event_stream},
};

enum BodyObserver {
    Json(Box<JsonObserver>),
    Sse(Box<SseObserver>),
}

struct JsonObserver {
    adapter: Arc<dyn ProtocolAdapter>,
    head: Parts,
    bytes: Vec<u8>,
}

struct SseObserver {
    parser: SseParser,
    size: EventSizeGuard,
    decoder: SyncWrapper<Box<dyn StreamDecoder>>,
}

/// A bounded observer for provider usage in a byte-preserving native response.
pub struct NativeUsageObserver {
    cx: AdapterContext,
    body: Option<BodyObserver>,
    remaining: usize,
}

impl fmt::Debug for NativeUsageObserver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NativeUsageObserver")
            .finish_non_exhaustive()
    }
}

impl NativeUsageObserver {
    pub(crate) fn new<B>(
        adapter: Arc<dyn ProtocolAdapter>,
        cx: AdapterContext,
        response: &http::Response<B>,
    ) -> Self {
        let body = if is_event_stream(response.headers()) {
            BodyObserver::Sse(Box::new(SseObserver {
                decoder: SyncWrapper::new(adapter.stream_decoder()),
                parser: SseParser::default(),
                size: EventSizeGuard::new(cx.options.max_sse_event_bytes),
            }))
        } else {
            let mut head = http::Response::new(());
            *head.status_mut() = response.status();
            *head.version_mut() = response.version();
            head.headers_mut().clone_from(response.headers());
            BodyObserver::Json(Box::new(JsonObserver {
                adapter,
                head: head.into_parts().0,
                bytes: Vec::new(),
            }))
        };
        let remaining = cx.options.max_response_bytes;
        Self {
            cx,
            body: Some(body),
            remaining,
        }
    }

    /// Whether this response declares an event stream.
    #[must_use]
    pub const fn is_stream(&self) -> bool {
        matches!(self.body, Some(BodyObserver::Sse(_)))
    }

    /// Observe the next bytes. Invalid or over-limit input ends observation.
    pub fn push(&mut self, bytes: &[u8], mut observe: impl FnMut(StreamEvent)) {
        let Some(remaining) = self.remaining.checked_sub(bytes.len()) else {
            self.body = None;
            return;
        };
        self.remaining = remaining;
        let terminal = match &mut self.body {
            Some(BodyObserver::Json(body)) => {
                body.bytes.extend_from_slice(bytes);
                false
            }
            Some(BodyObserver::Sse(stream)) => {
                let (mut events, overflow) = stream.size.feed(&mut stream.parser, bytes);
                events.any(|event| {
                    stream
                        .decoder
                        .get_mut()
                        .decode(event, &self.cx)
                        .map_or(true, |events| emit(events, &mut observe))
                }) || overflow
            }
            None => false,
        };
        if terminal {
            self.body = None;
        }
    }

    /// Complete observation at EOF. Drop the observer on transport interruption.
    pub fn finish(self, mut observe: impl FnMut(StreamEvent)) {
        match self.body {
            Some(BodyObserver::Json(body)) => {
                if let Ok(response) =
                    body.adapter
                        .decode_response(&body.head, &body.bytes, &self.cx)
                {
                    observe(StreamEvent::MessageStart {
                        id: response.id,
                        model: response.model,
                        extra: None,
                    });
                    observe(StreamEvent::ServiceTier {
                        service_tier: response.service_tier,
                    });
                    observe(StreamEvent::Usage {
                        usage: response.usage,
                    });
                    observe(StreamEvent::MessageStop {
                        stop_reason: response.stop_reason,
                    });
                }
            }
            Some(BodyObserver::Sse(mut stream)) => {
                if stream.parser.utf8_error().is_some() {
                    return;
                }
                let decoder = stream.decoder.get_mut();
                if let Some(event) = stream.parser.end_final_line() {
                    let Ok(events) = decoder.decode(event, &self.cx) else {
                        return;
                    };
                    if emit(events, &mut observe) {
                        return;
                    }
                }
                if let Ok(events) = decoder.finish(&self.cx) {
                    emit(events, &mut observe);
                }
            }
            None => {}
        }
    }
}

fn emit(events: Vec<StreamEvent>, observe: &mut impl FnMut(StreamEvent)) -> bool {
    let mut terminal = false;
    for event in events {
        terminal |= event.is_terminal();
        observe(event);
    }
    terminal
}
