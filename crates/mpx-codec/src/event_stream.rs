use core::{
    pin::Pin,
    task::{Context, Poll},
};

use futures_util::{Stream, TryStreamExt, stream};
use std::collections::VecDeque;

use crate::Result;
use mpx_model::StreamEvent;

/// A named, boxed `Send` stream of normalized events.
///
/// Middleware can map or collect this stream without depending on an async
/// runtime. Use [`EventStream::from_stream`] to wrap any suitable stream.
pub struct EventStream {
    inner: Pin<Box<dyn Stream<Item = Result<StreamEvent>> + Send + 'static>>,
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
            held: VecDeque::new(),
            ended: false,
        }
    }

    /// Creates a stream from an owned sequence, consuming events on demand.
    #[must_use]
    pub fn from_events<I>(events: I) -> Self
    where
        I: IntoIterator<Item = StreamEvent>,
        I::IntoIter: Send + 'static,
    {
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

    /// Observes events as the stream is polled, including during read-ahead.
    #[must_use]
    pub fn observe<F>(self, observer: F) -> Self
    where
        F: FnMut(&Result<StreamEvent>) + Send + 'static,
    {
        use futures_util::StreamExt as _;

        Self::from_stream(self.inspect(observer))
    }

    /// Consume this stream into a complete response without retaining the events.
    ///
    /// This buffers all model output in memory. For incremental processing or
    /// partial capture use [`mpx_model::ResponseAccumulator`]. For HTTP translation
    /// with a configured byte limit, use [`crate::ReplyTranscoder::buffer_stream`].
    ///
    /// # Errors
    /// Returns an error if the stream yields an error or ends without a complete response.
    pub async fn into_response(mut self) -> Result<mpx_model::ModelResponse> {
        let mut response = mpx_model::ResponseAccumulator::new();
        while let Some(event) = self.try_next().await? {
            if let StreamEvent::Error { error } = event {
                return Err(mpx_model::StreamError::Provider { error }.into());
            }
            response.push(event);
        }
        response.finish().map_err(Into::into)
    }

    /// Collects all events into a vector.
    ///
    /// # Errors
    /// Returns the first error yielded by the stream.
    pub async fn into_events(self) -> Result<Vec<StreamEvent>> {
        self.try_collect().await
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
        const MAX_INSPECT_HELD: usize = 1024;
        while !self.ended
            && self.held.len() < MAX_INSPECT_HELD
            && !self.held.back().is_some_and(|item| {
                item.is_err()
                    || matches!(item, Ok(event) if event.is_content() || event.is_terminal())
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
            Some(item) => {
                // Coalesce consecutive keepalive pings so an idle upstream
                // cannot grow the read-ahead buffer without bound.
                if matches!(item, Ok(StreamEvent::Ping))
                    && matches!(self.held.back(), Some(Ok(StreamEvent::Ping)))
                {
                    return;
                }
                self.held.push_back(item);
            }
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
        // FromIterator also accepts iterators borrowing non-static data.
        Self::from_events(Vec::from_iter(iter))
    }
}

impl Stream for EventStream {
    type Item = Result<StreamEvent>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if let Some(item) = self.held.pop_front() {
            return Poll::Ready(Some(item));
        }
        if self.ended {
            return Poll::Ready(None);
        }
        self.inner.as_mut().poll_next(cx)
    }
}

impl core::fmt::Debug for EventStream {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("EventStream").finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use std::{pin::pin, sync::Arc, task::Context, task::Poll};

    use futures_util::{StreamExt as _, stream};
    use mpx_model::{Block, BlockDelta, Extensions, Protocol, ResponseId, StopReason};

    use super::*;

    fn start() -> StreamEvent {
        StreamEvent::MessageStart {
            id: ResponseId::new("response"),
            model: "model".into(),
            protocol: Some(Protocol::Messages),
            extensions: Extensions::default(),
        }
    }

    fn stop() -> StreamEvent {
        StreamEvent::MessageStop {
            stop_reason: StopReason::EndTurn.into(),
        }
    }

    #[tokio::test]
    async fn inspection_coalesces_pings_and_replays_every_held_item() {
        let block = Block::text("");
        let delta = StreamEvent::BlockDelta {
            index: 0,
            delta: BlockDelta::Text("answer".into()),
        };
        let input = [
            start(),
            StreamEvent::Ping,
            StreamEvent::Ping,
            StreamEvent::Usage {
                usage: mpx_model::Usage::default(),
            },
            StreamEvent::BlockStart {
                index: 0,
                block: block.clone(),
            },
            StreamEvent::Ping,
            delta.clone(),
            stop(),
        ];
        let expected = [
            start(),
            StreamEvent::Ping,
            StreamEvent::Usage {
                usage: mpx_model::Usage::default(),
            },
            StreamEvent::BlockStart {
                index: 0,
                block: block.clone(),
            },
        ];
        let mut events = EventStream::from_stream(stream::iter(input.into_iter().map(Ok)));
        events
            .inspect_until_content(|held| {
                assert_eq!(held.len(), expected.len());
                for (item, expected) in held.iter().zip(&expected) {
                    assert_eq!(item.as_ref().unwrap(), expected);
                }
            })
            .await;
        let replayed = events.into_events().await.unwrap();
        assert_eq!(
            replayed,
            [
                start(),
                StreamEvent::Ping,
                StreamEvent::Usage {
                    usage: mpx_model::Usage::default(),
                },
                StreamEvent::BlockStart { index: 0, block },
                StreamEvent::Ping,
                delta,
                stop(),
            ]
        );
    }

    #[tokio::test]
    async fn inspection_stops_on_errors_and_limits_read_ahead() {
        let error = StreamEvent::Error {
            error: Box::new(mpx_model::ApiError::new(
                mpx_model::ApiErrorKind::Overloaded,
                "busy",
            )),
        };
        let mut events = EventStream::from_stream(stream::iter([
            Ok(start()),
            Ok(error.clone()),
            Ok(StreamEvent::BlockStart {
                index: 0,
                block: Block::text("later"),
            }),
        ]));
        assert_eq!(
            events
                .inspect_until_content(<[Result<StreamEvent>]>::len)
                .await,
            2
        );
        let replayed = events.into_events().await.unwrap();
        assert_eq!(replayed.len(), 3);
        assert_eq!(replayed[1], error);

        let mut many = EventStream::from_stream(stream::iter(
            (0..1100)
                .map(|_| {
                    Ok(StreamEvent::Usage {
                        usage: mpx_model::Usage::default(),
                    })
                })
                .chain([Ok(StreamEvent::BlockStart {
                    index: 0,
                    block: Block::text("answer"),
                })]),
        ));
        assert_eq!(
            many.inspect_until_content(<[Result<StreamEvent>]>::len)
                .await,
            1024
        );
        let replayed = many.into_events().await.unwrap();
        assert_eq!(replayed.len(), 1101);
        assert!(matches!(
            replayed.last(),
            Some(StreamEvent::BlockStart { .. })
        ));
    }

    #[tokio::test]
    async fn cancelled_inspection_keeps_read_ahead_items() {
        let inner = async_stream::stream! {
            yield Ok(start());
            futures_util::future::pending::<()>().await;
        };
        let mut events = EventStream::from_stream(inner);
        {
            let waker = futures_util::task::noop_waker();
            let mut context = Context::from_waker(&waker);
            let mut inspection = pin!(events.inspect_until_content(<[Result<StreamEvent>]>::len));
            assert!(matches!(
                inspection.as_mut().poll(&mut context),
                Poll::Pending
            ));
        }
        assert_eq!(events.next().await.unwrap().unwrap(), start());
    }

    #[tokio::test]
    async fn observation_and_mapping_preserve_held_items_without_duplicates() {
        let observed_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = Arc::clone(&observed_count);
        let mut observed = EventStream::from_events([start(), stop()]).observe(move |_| {
            counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        });
        assert_eq!(
            observed
                .inspect_until_content(<[Result<StreamEvent>]>::len)
                .await,
            2
        );
        assert_eq!(observed_count.load(std::sync::atomic::Ordering::Relaxed), 2);
        assert_eq!(observed.next().await.unwrap().unwrap(), start());
        assert_eq!(observed_count.load(std::sync::atomic::Ordering::Relaxed), 2);

        let mut held = EventStream::from_events([
            start(),
            StreamEvent::BlockStart {
                index: 0,
                block: Block::text(""),
            },
            StreamEvent::BlockDelta {
                index: 0,
                delta: BlockDelta::Text("answer".into()),
            },
        ]);
        assert_eq!(
            held.inspect_until_content(<[Result<StreamEvent>]>::len)
                .await,
            2
        );
        let mapped = held.map(|event| match event {
            StreamEvent::BlockDelta { index, delta } => StreamEvent::BlockDelta {
                index,
                delta: match delta {
                    BlockDelta::Text(text) => BlockDelta::Text(text.to_uppercase()),
                    other => other,
                },
            },
            other => other,
        });
        let events = mapped.into_events().await.unwrap();
        assert_eq!(events.len(), 3);
        assert!(matches!(
            &events[2],
            StreamEvent::BlockDelta { delta: BlockDelta::Text(text), .. } if text == "ANSWER"
        ));
    }
}
