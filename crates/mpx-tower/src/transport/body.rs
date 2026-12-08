use bytes::Bytes;
use http_body::{Body as HttpBody, Frame, SizeHint};
use http_body_util::BodyExt;
use mpx_protocol::{BoxError, Error, Result};
use std::{
    pin::Pin,
    task::{Context, Poll},
};
use sync_wrapper::SyncWrapper;

use super::{Body, box_body_error};

/// Boxes a wire body while preserving its frames, trailers, and size hints.
pub fn forward_body<B>(body: B) -> Body
where
    B: HttpBody<Data = Bytes> + Send + 'static,
    B::Error: Into<BoxError>,
{
    RawBody {
        end: body.is_end_stream(),
        size: body.size_hint(),
        inner: SyncWrapper::new(Box::pin(body)),
    }
    .boxed()
}

// Preserve framing and end-of-body signals without requiring the upstream body to be Sync.
struct RawBody<B> {
    inner: SyncWrapper<Pin<Box<B>>>,
    end: bool,
    size: SizeHint,
}

impl<B> HttpBody for RawBody<B>
where
    B: HttpBody<Data = Bytes>,
    B::Error: Into<BoxError>,
{
    type Data = Bytes;
    type Error = Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>>>> {
        let this = self.get_mut();
        let inner = this.inner.get_mut();
        let frame = inner.as_mut().poll_frame(cx);
        this.end = inner.is_end_stream();
        this.size = inner.size_hint();
        frame.map(|frame| frame.map(|frame| frame.map_err(box_body_error)))
    }

    fn is_end_stream(&self) -> bool {
        self.end
    }

    fn size_hint(&self) -> SizeHint {
        self.size
    }
}
