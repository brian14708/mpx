use std::{
    pin::Pin,
    sync::{Arc, Mutex, PoisonError},
    task::{Context, Poll},
};

use bytes::Bytes;
use http_body::{Body, Frame, SizeHint};
use mpx_store::{RawBody, RawExchange};

use super::{CaptureLimits, Reservation};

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
    request: Option<Bytes>,
    allocation: Reservation,
}

impl Recording {
    fn record(
        &mut self,
        direction: Direction,
        data: &[u8],
        complete: bool,
    ) -> Result<(), &'static str> {
        let slot = match direction {
            Direction::Request => &mut self.exchange.request,
            Direction::Response => &mut self.exchange.response,
        };
        let body = slot.get_or_insert_with(RawBody::default);
        let len = body
            .bytes
            .len()
            .checked_add(data.len())
            .ok_or("size_limit")?;
        let capacity = body.bytes.capacity();
        if len > capacity {
            let required = len - capacity;
            // Grow geometrically when the budget allows it, and use just enough at the limit.
            let preferred = capacity.max(required).min(self.allocation.remaining());
            let growth = if preferred > required && self.allocation.grow(preferred).is_ok() {
                preferred
            } else {
                self.allocation.grow(required)?;
                required
            };
            let target = capacity + growth;
            body.bytes
                .try_reserve_exact(target - body.bytes.len())
                .map_err(|_| "allocation_failed")?;
            let extra = body.bytes.capacity() - target;
            if extra > 0 {
                self.allocation.grow(extra)?;
            }
        }
        body.bytes.extend_from_slice(data);
        if complete && !body.complete {
            body.complete = true;
            let capacity = body.bytes.capacity();
            body.bytes.shrink_to_fit();
            self.allocation.release(capacity - body.bytes.capacity());
        }
        Ok(())
    }
}

impl RawCapture {
    pub(super) fn new(limits: &CaptureLimits) -> Self {
        Self(Arc::new(Mutex::new(Ok(Recording {
            exchange: RawExchange::default(),
            request: None,
            allocation: limits.reservation(),
        }))))
    }

    pub(super) fn share_request(&self, bytes: Bytes) {
        let mut state = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let Ok(recording) = &mut *state else {
            return;
        };
        match recording.allocation.grow(bytes.len()) {
            Ok(()) => recording.request = Some(bytes),
            Err(reason) => *state = Err(reason),
        }
    }

    pub(super) fn record(&self, direction: Direction, data: &[u8], complete: bool) {
        let mut state = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Ok(recording) = &mut *state
            && let Err(reason) = recording.record(direction, data, complete)
        {
            let discarded = std::mem::replace(&mut *state, Err(reason));
            drop(state);
            drop(discarded);
        }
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
        std::mem::replace(&mut *state, Err("finished")).map(|mut recording| {
            if let Some(bytes) = recording.request {
                recording.exchange.request = Some(RawBody {
                    bytes: bytes.into(),
                    complete: true,
                });
            }
            (recording.exchange, recording.allocation)
        })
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

#[cfg(test)]
mod tests {
    use super::{CaptureLimits, Direction, RawCapture};

    #[test]
    fn raw_capture_reclaims_capacity_after_an_overflow() {
        let limits = CaptureLimits {
            per_transcript: 8,
            in_flight: 10,
            ..CaptureLimits::default()
        };
        let first = RawCapture::new(&limits);
        first.record(Direction::Request, b"123", false);
        first.record(Direction::Request, b"456", true);

        let overflow = RawCapture::new(&limits);
        overflow.record(Direction::Request, b"123", true);
        overflow.record(Direction::Response, b"45", true);
        assert_eq!(overflow.take().unwrap_err(), "in_flight_limit");

        let next = RawCapture::new(&limits);
        next.record(Direction::Request, b"1234", true);
        assert_eq!(next.take().unwrap().0.request.unwrap().bytes, b"1234");
        assert_eq!(first.take().unwrap().0.request.unwrap().bytes, b"123456");
    }
}
