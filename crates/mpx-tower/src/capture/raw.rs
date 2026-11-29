use std::{
    pin::Pin,
    sync::{Arc, Mutex, PoisonError},
    task::{Context, Poll},
};

use bytes::Bytes;
use http_body::{Body, Frame, SizeHint};
use mpx_store::{RawBody, RawExchange};

use super::{Reservation, TranscriptLimits};

#[derive(Clone, Copy)]
pub(super) enum Direction {
    Request,
    Response,
}

#[derive(Debug, Clone)]
pub(super) struct RawCapture(Arc<Mutex<Result<Recording, &'static str>>>);

#[derive(Debug)]
struct Recording {
    exchange: RawExchange,
    remaining: usize,
    allocation: Reservation,
}

impl RawCapture {
    pub(super) fn new(limits: &TranscriptLimits) -> Self {
        Self(Arc::new(Mutex::new(limits.allocate().map(|allocation| {
            Recording {
                exchange: RawExchange::default(),
                remaining: allocation.capacity,
                allocation,
            }
        }))))
    }

    pub(super) fn record(&self, direction: Direction, data: &[u8], complete: bool) {
        let mut state = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let Ok(recording) = &mut *state else {
            return;
        };
        let Some(remaining) = recording.remaining.checked_sub(data.len()) else {
            let discarded = std::mem::replace(&mut *state, Err("size_limit"));
            drop(state);
            drop(discarded);
            return;
        };
        recording.remaining = remaining;
        let slot = match direction {
            Direction::Request => &mut recording.exchange.request,
            Direction::Response => &mut recording.exchange.response,
        };
        let body = slot.get_or_insert_with(RawBody::default);
        body.bytes.extend_from_slice(data);
        body.complete |= complete;
    }

    pub(super) fn observe<E>(
        &self,
        direction: Direction,
        frame: &Poll<Option<Result<Frame<Bytes>, E>>>,
        is_end_stream: impl FnOnce() -> bool,
    ) -> bool {
        match frame {
            Poll::Ready(Some(Ok(frame))) => {
                let complete = is_end_stream();
                self.record(
                    direction,
                    frame.data_ref().map_or(&[], Bytes::as_ref),
                    complete,
                );
                complete
            }
            Poll::Ready(None) => {
                self.record(direction, &[], true);
                true
            }
            _ => false,
        }
    }

    pub(super) fn take(&self) -> Result<(RawExchange, Reservation), &'static str> {
        let mut state = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        std::mem::replace(&mut *state, Err("finished"))
            .map(|recording| (recording.exchange, recording.allocation))
    }
}

/// Observes frames as the caller polls them and forwards the original body unchanged.
pub(crate) struct RawObserver<B> {
    inner: B,
    capture: Option<RawCapture>,
    direction: Direction,
}

impl<B: Body<Data = Bytes>> RawObserver<B> {
    pub(super) fn new(inner: B, capture: Option<&RawCapture>, direction: Direction) -> Self {
        if let Some(capture) = capture {
            capture.record(direction, &[], inner.is_end_stream());
        }
        Self {
            inner,
            capture: capture.cloned(),
            direction,
        }
    }
}

impl<B: Body<Data = Bytes> + Unpin> Body for RawObserver<B> {
    type Data = Bytes;
    type Error = B::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
        let this = self.get_mut();
        let frame = Pin::new(&mut this.inner).poll_frame(cx);
        if let Some(capture) = &this.capture {
            capture.observe(this.direction, &frame, || this.inner.is_end_stream());
        }
        frame
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}
