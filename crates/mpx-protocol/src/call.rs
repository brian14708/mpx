use std::{
    future::Future,
    pin::Pin,
    task::{Context, Poll, ready},
};

use bon::Builder;
use bytes::Bytes;
use futures_channel::oneshot;
use serde::{Deserialize, Serialize};

use crate::{
    ApiError, ApiErrorKind, Body, Error, Message, ModelRequest, ModelResponse, ModelResponseBody,
    ReplyTranslator, ResponseAccumulator, ResponseId, StopReason, StreamEvent, UpstreamBody,
};

/// An outbound model request and the pending call that will translate its reply.
#[must_use = "send the wire request and finish the pending call with its reply"]
#[derive(Debug)]
pub struct PreparedCall {
    /// Outbound HTTP request. Resolve its URI against the upstream before sending.
    pub wire: http::Request<Bytes>,
    /// Consumed when the upstream responds or the transport fails.
    pub reply: PendingCall,
}

/// A call that is waiting for the upstream reply.
#[must_use = "pass the upstream reply to this call or finish it with a transport error"]
#[derive(Debug)]
pub struct PendingCall {
    reply: ReplyTranslator,
    request: CallRequest,
}

#[derive(Debug)]
struct CallRequest {
    id: String,
    sequence: u64,
    request: ModelRequest,
}

impl CallRequest {
    fn finish(self, outcome: CallOutcome) -> CallRecord {
        CallRecord {
            id: self.id,
            sequence: self.sequence,
            request: self.request,
            outcome,
            tokens: None,
        }
    }

    fn fail(self, source: Error, outcome: Option<CallOutcome>) -> CallFailure {
        let outcome = outcome.unwrap_or_else(|| CallOutcome::Error {
            error: source.to_api_error(),
        });
        CallFailure {
            record: Box::new(self.finish(outcome)),
            source,
        }
    }
}

impl PendingCall {
    pub(crate) const fn new(
        reply: ReplyTranslator,
        id: String,
        sequence: u64,
        request: ModelRequest,
    ) -> Self {
        Self {
            reply,
            request: CallRequest {
                id,
                sequence,
                request,
            },
        }
    }

    /// Returns the selected upstream endpoint.
    #[must_use]
    pub const fn upstream_endpoint(&self) -> &crate::Endpoint {
        self.reply.upstream_endpoint()
    }

    /// Returns the shared translation diagnostics for this call.
    #[must_use]
    pub const fn diagnostics(&self) -> &crate::Diagnostics {
        self.reply.diagnostics()
    }

    /// Decodes the upstream reply and allows edits before encoding it for the client.
    pub async fn decode<B>(self, upstream: http::Response<B>) -> Result<DecodedCall, CallFailure>
    where
        B: UpstreamBody,
    {
        match self.reply.decode(upstream).await {
            Ok(response) => Ok(DecodedCall {
                reply: self.reply,
                request: self.request,
                response,
            }),
            Err(error) => Err(self.request.fail(error, None)),
        }
    }

    /// Decodes the upstream reply and encodes it for the original client.
    pub async fn translate<B>(
        self,
        upstream: http::Response<B>,
    ) -> Result<TranslatedCall, CallFailure>
    where
        B: UpstreamBody,
    {
        self.decode(upstream).await?.encode().await
    }

    /// Finishes a call when the transport fails before returning a reply.
    #[must_use]
    pub fn fail(self, error: ApiError) -> CallRecord {
        self.request.finish(CallOutcome::Error { error })
    }
}

/// A call with an editable reply before client encoding.
#[must_use = "encode the decoded reply to finish the call"]
#[derive(Debug)]
pub struct DecodedCall {
    reply: ReplyTranslator,
    request: CallRequest,
    /// Model response to encode for the client.
    pub response: http::Response<ModelResponseBody>,
}

impl DecodedCall {
    /// Encodes the client reply and returns it with a future for the call record.
    pub async fn encode(self) -> Result<TranslatedCall, CallFailure> {
        let mut outcome = None;
        let response = match self
            .reply
            .encode_call_response(self.response, &mut outcome)
            .await
        {
            Ok(response) => response,
            Err(error) => {
                let outcome = match outcome {
                    Some(EncodedCallOutcome::Complete(outcome)) => Some(outcome),
                    _ => None,
                };
                return Err(self.request.fail(error, outcome));
            }
        };
        let state = match outcome {
            Some(EncodedCallOutcome::Complete(outcome)) => {
                CompletionState::Finished(Some(self.request.finish(outcome)))
            }
            Some(EncodedCallOutcome::Stream(receiver)) => CompletionState::Streaming {
                request: Some(self.request),
                receiver,
            },
            None => {
                return Err(self.request.fail(
                    Error::InvalidRequest {
                        protocol: self.reply.client_context().endpoint().protocol(),
                        message: "call records require a generation response".to_owned(),
                    },
                    None,
                ));
            }
        };
        Ok(TranslatedCall {
            response,
            completion: CallCompletion { state },
        })
    }
}

/// The client reply and a future for its call record.
#[must_use = "send the response and retrieve its call record"]
#[derive(Debug)]
pub struct TranslatedCall {
    response: http::Response<Body>,
    completion: CallCompletion,
}

impl TranslatedCall {
    /// Borrows the HTTP response to send to the client.
    #[must_use]
    pub const fn response(&self) -> &http::Response<Body> {
        &self.response
    }

    /// Splits the HTTP response from its call record future.
    ///
    /// For streaming replies, send or drop the response body before awaiting
    /// the record in the same task.
    pub fn into_parts(self) -> (http::Response<Body>, CallCompletion) {
        (self.response, self.completion)
    }
}

/// A future yielding the call record once the reply finishes.
///
/// A buffered record is ready immediately. A streaming record becomes ready
/// when the response body reaches EOF or is dropped.
#[must_use = "await completion to retrieve the call record"]
#[derive(Debug)]
pub struct CallCompletion {
    state: CompletionState,
}

#[derive(Debug)]
enum CompletionState {
    Finished(Option<CallRecord>),
    Streaming {
        request: Option<CallRequest>,
        receiver: oneshot::Receiver<CallOutcome>,
    },
}

impl Future for CallCompletion {
    type Output = CallRecord;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        match &mut self.get_mut().state {
            CompletionState::Finished(record) => Poll::Ready(
                record
                    .take()
                    .expect("call completion polled after returning its record"),
            ),
            CompletionState::Streaming { request, receiver } => {
                let outcome =
                    ready!(Pin::new(receiver).poll(cx)).unwrap_or(CallOutcome::Interrupted {
                        partial: None,
                        error: None,
                    });
                let request = request
                    .take()
                    .expect("call completion polled after returning its record");
                Poll::Ready(request.finish(outcome))
            }
        }
    }
}

/// A translation failure together with the resulting call record.
#[derive(Debug, thiserror::Error)]
#[error("{source}")]
pub struct CallFailure {
    /// Translation error.
    #[source]
    pub source: Error,
    /// Record of the failed call.
    pub record: Box<CallRecord>,
}

pub(crate) enum EncodedCallOutcome {
    Complete(CallOutcome),
    Stream(oneshot::Receiver<CallOutcome>),
}

pub(crate) struct StreamCallRecorder {
    sender: Option<oneshot::Sender<CallOutcome>>,
    accumulator: ResponseAccumulator,
}

impl StreamCallRecorder {
    pub(crate) fn new(sender: oneshot::Sender<CallOutcome>) -> Self {
        Self {
            sender: Some(sender),
            accumulator: ResponseAccumulator::new(),
        }
    }

    pub(crate) fn push(&mut self, event: &StreamEvent) {
        self.accumulator.push_ref(event);
    }

    pub(crate) fn finish(mut self, error: Option<ApiError>) {
        if let Some(sender) = self.sender.take() {
            let accumulator = std::mem::take(&mut self.accumulator);
            let outcome = if error.is_some() {
                CallOutcome::interrupted(accumulator, error)
            } else {
                CallOutcome::from_accumulator(accumulator)
            };
            let _ = sender.send(outcome);
        }
    }
}

impl Drop for StreamCallRecorder {
    fn drop(&mut self) {
        if let Some(sender) = self.sender.take() {
            let _ = sender.send(CallOutcome::interrupted(
                std::mem::take(&mut self.accumulator),
                None,
            ));
        }
    }
}

/// A terminal reply, API error, or interrupted call.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CallOutcome {
    /// A complete response, including a terminal response that reached its token limit.
    Complete {
        /// The response with its client-visible ID.
        response: ModelResponse,
        /// The message the client can replay if it differs from [`ModelResponse::to_message`].
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reply: Option<Message>,
    },
    /// An API error.
    Error {
        /// Error returned for the call.
        error: ApiError,
    },
    /// A call whose complete outcome could not be captured.
    Interrupted {
        /// Partial response captured before the interruption.
        partial: Option<ModelResponse>,
        /// Error reported when the stream was interrupted.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<ApiError>,
    },
}

impl CallOutcome {
    /// Records a complete response whose replayable message is [`ModelResponse::to_message`].
    #[must_use]
    pub const fn complete(response: ModelResponse) -> Self {
        Self::Complete {
            response,
            reply: None,
        }
    }

    pub(crate) fn from_response(body: &ModelResponseBody) -> Option<Self> {
        match body {
            ModelResponseBody::Complete(response) => Some(Self::complete(response.clone())),
            ModelResponseBody::Error(error) => Some(Self::Error {
                error: error.clone(),
            }),
            _ => None,
        }
    }

    /// Builds an outcome from the stream events observed by the application.
    ///
    /// An observed terminal event completes the response. A stream cut short
    /// retains any partial response and error. An API rejection before output
    /// becomes an error outcome.
    #[must_use]
    pub fn from_accumulator(accumulator: ResponseAccumulator) -> Self {
        if accumulator.is_complete() {
            return Self::complete(accumulator.finish());
        }
        Self::interrupted(accumulator, None)
    }

    pub(crate) fn interrupted(accumulator: ResponseAccumulator, error: Option<ApiError>) -> Self {
        let error = error.or_else(|| accumulator.error().cloned());
        let mut response = accumulator.finish();
        let partial = (response != ModelResponse::default()).then(|| {
            response.stop_reason = StopReason::Incomplete;
            response
        });
        match (partial, error) {
            (None, Some(error))
                if !matches!(
                    error.kind,
                    ApiErrorKind::BadResponse | ApiErrorKind::Interrupted
                ) =>
            {
                Self::Error { error }
            }
            (partial, error) => Self::Interrupted { partial, error },
        }
    }

    pub(crate) fn response_id(&self) -> Option<&str> {
        match self {
            Self::Complete { response, .. } if !response.id.is_empty() => Some(&response.id),
            _ => None,
        }
    }
}

/// One observed call, with its submitted request and outcome.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Builder, Serialize, Deserialize)]
pub struct CallRecord {
    /// Stable call ID assigned by the application within this conversation.
    #[builder(into)]
    pub id: String,
    /// Capture order, assigned when the request arrived. Ties use the call ID.
    pub sequence: u64,
    /// Original model request, including just the messages the caller submitted.
    #[builder(into)]
    pub request: ModelRequest,
    /// Terminal or partial outcome as observed by the application.
    pub outcome: CallOutcome,
    /// Optional token data supplied by an inference backend.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<CallTokens>,
}

/// Rendered and sampled token IDs and their attribution within a recorded call.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct CallTokens {
    /// Exact rendered prompt token IDs, in order.
    pub prompt_ids: Vec<u32>,
    /// Exact sampled token IDs, in generation order.
    pub sampled_ids: Vec<u32>,
    /// Optional submitted message index for each prompt token.
    /// An unassigned token may belong to template scaffolding or prior history.
    pub prompt_message_indices: Option<Vec<Option<usize>>>,
    /// Optional reply content-block index for each sampled token.
    pub sampled_block_indices: Option<Vec<Option<usize>>>,
}

impl CallRecord {
    pub(crate) fn order(&self) -> (u64, &str) {
        (self.sequence, &self.id)
    }

    pub(crate) fn previous_response(&self) -> Option<&ResponseId> {
        self.request
            .continuation
            .as_ref()
            .map(|state| &state.previous_response_id)
    }
}
