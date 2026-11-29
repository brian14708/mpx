use std::{
    fmt,
    pin::Pin,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed},
    },
    task::{Context, Poll},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use bytes::Bytes;
use http::{HeaderMap, Request, Response, header, request::Parts};
use http_body::{Body as HttpBody, Frame, SizeHint};
use http_body_util::BodyExt as _;
use mpx_protocol::{
    ApiError, ApiErrorKind, BlockDelta, Body, ContentBlock, Endpoint, ModelRequest, ModelResponse,
    ModelResponseBody, Operation, Protocol, ResponseAccumulator, StopReason, StreamEvent, Usage,
};
use mpx_store::{
    AttemptLog, Bundle, CallOutcome, CallRecord, ConversationKey, Event, HTTP_REQUEST_CONTENT_TYPE,
    HTTP_RESPONSE_CONTENT_TYPE, LogSource, LogValue, Outcome, RawExchange, Recorder, RequestLog,
    TIME_PER_OUTPUT_TOKEN_NS, TIME_TO_FIRST_TOKEN_NS, TokenUsage, TraceContext,
    encoded_size_within as measure, key_part,
};

mod raw;

use raw::{Direction, RawCapture, RawObserver};

/// Capture authorization set by the host on a raw ingress request.
#[derive(Debug, Clone)]
pub struct CaptureScope {
    /// Authenticated storage owner.
    pub owner: String,
    /// Explicitly authorized conversation. Otherwise, capture uses the decoded session ID.
    pub conversation: Option<ConversationKey>,
}

/// Trusted provider label attached by the host's routing middleware.
#[derive(Debug, Clone)]
pub struct CaptureProvider(pub String);

type Project = dyn Fn(&mut CallRecord) -> bool + Send + Sync;

/// Attaches HTTP exchanges and normalized conversation calls to a store recorder.
#[derive(Clone)]
pub struct StoreCapture {
    recorder: Recorder,
    limits: TranscriptLimits,
    raw_limits: TranscriptLimits,
    sequence: Arc<AtomicU64>,
    project: Option<Arc<Project>>,
    source: Option<LogSource>,
}

impl fmt::Debug for StoreCapture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StoreCapture")
            .field("max_transcript_bytes", &self.limits.per_transcript)
            .field("max_in_flight_bytes", &self.limits.in_flight)
            .finish_non_exhaustive()
    }
}

impl StoreCapture {
    /// Create capture with an 8 MiB per-record limit and 64 MiB of in-flight reservations
    /// each for raw exchanges and normalized conversation calls.
    #[must_use]
    pub fn new(recorder: Recorder) -> Self {
        Self {
            recorder,
            limits: TranscriptLimits::default(),
            raw_limits: TranscriptLimits::default(),
            sequence: Arc::new(AtomicU64::new(unix_ns())),
            project: None,
            source: None,
        }
    }

    /// Set the individual and aggregate budgets for each kind of capture.
    #[must_use]
    pub const fn with_limits(mut self, per_transcript: usize, in_flight: usize) -> Self {
        self.limits.per_transcript = per_transcript;
        self.limits.in_flight = in_flight;
        self.raw_limits.per_transcript = per_transcript;
        self.raw_limits.in_flight = in_flight;
        self
    }

    /// Transform a normalized conversation call before enqueueing it. Return false to omit it.
    ///
    /// Content here is client-facing and may include values restored by redaction middleware.
    #[must_use]
    pub fn with_projection(
        mut self,
        project: impl Fn(&mut CallRecord) -> bool + Send + Sync + 'static,
    ) -> Self {
        self.project = Some(Arc::new(project));
        self
    }

    /// Attach trusted resource and instrumentation scope metadata to captured events.
    #[must_use]
    pub fn with_log_source(mut self, source: LogSource) -> Self {
        self.source = Some(source);
        self
    }

    pub(crate) fn begin(&self, parts: &Parts) -> Option<RequestGuard> {
        let scope = parts.extensions.get::<CaptureScope>()?.clone();
        if key_part(&scope.owner).is_err()
            || scope
                .conversation
                .as_ref()
                .is_some_and(|key| key.owner != scope.owner || key.validate().is_err())
        {
            return None;
        }
        let trace = parts.extensions.get::<TraceContext>().copied().or_else(|| {
            parts
                .headers
                .get("traceparent")?
                .to_str()
                .ok()
                .and_then(parse_traceparent)
        });
        let mut event = new_event(trace, self.source.clone());
        record_content_type(&mut event, HTTP_REQUEST_CONTENT_TYPE, &parts.headers);
        let log = RequestLog {
            owner: scope.owner,
            request_id: uuid::Uuid::new_v4().to_string(),
            conversation: scope.conversation,
            event,
            transcript_omission: None,
            raw: None,
            raw_omission: None,
        };
        Some(RequestGuard {
            started: Instant::now(),
            state: RequestState(Arc::new(Mutex::new(Pending {
                log,
                attempts: Vec::new(),
                raw_limits: self.raw_limits.clone(),
                attempt_reservations: Vec::new(),
                generate: false,
                recording: None,
                call: None,
                awaiting_stream: false,
            }))),
            raw: RawCapture::new(&self.raw_limits),
            capture: self.clone(),
            sequence: self.sequence.fetch_add(1, Relaxed),
            finished: false,
        })
    }
}

#[derive(Debug)]
struct Pending {
    log: RequestLog,
    attempts: Vec<AttemptLog>,
    raw_limits: TranscriptLimits,
    attempt_reservations: Vec<Reservation>,
    /// Whether the endpoint generates a model response, so transcripts apply.
    generate: bool,
    recording: Option<Transcript>,
    call: Option<CallOutcome>,
    awaiting_stream: bool,
}

impl Pending {
    fn use_session(&mut self, session_id: Option<&str>, protocol: Protocol) {
        if self.log.conversation.is_none()
            && let Some(session_id) = session_id
        {
            self.log.conversation =
                ConversationKey::from_session(&self.log.owner, session_id, protocol);
        }
    }

    fn omit_transcript(&mut self, reason: &str) {
        self.recording = None;
        self.log.transcript_omission = Some(reason.into());
    }
}

#[derive(Debug, Clone)]
struct TranscriptLimits {
    per_transcript: usize,
    in_flight: usize,
    reserved: Arc<AtomicUsize>,
}

impl Default for TranscriptLimits {
    fn default() -> Self {
        Self {
            per_transcript: 8 * 1024 * 1024,
            in_flight: 64 * 1024 * 1024,
            reserved: Arc::default(),
        }
    }
}

impl TranscriptLimits {
    fn reserve(&self, request: &ModelRequest) -> Result<Transcript, &'static str> {
        let request_size = measure(request, self.per_transcript).ok_or("size_limit")?;
        let allocation = self.allocate()?;
        Ok(Transcript {
            request: request.clone(),
            remaining: self.per_transcript - request_size,
            allocation,
        })
    }

    fn allocate(&self) -> Result<Reservation, &'static str> {
        let capacity = self.per_transcript;
        self.reserved
            .try_update(Relaxed, Relaxed, |bytes| {
                bytes
                    .checked_add(capacity)
                    .filter(|sum| *sum <= self.in_flight)
            })
            .map_err(|_| "in_flight_limit")?;
        Ok(Reservation {
            reserved: Arc::clone(&self.reserved),
            capacity,
        })
    }
}

#[derive(Debug)]
struct Transcript {
    request: ModelRequest,
    remaining: usize,
    allocation: Reservation,
}

#[derive(Debug)]
struct Reservation {
    reserved: Arc<AtomicUsize>,
    capacity: usize,
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.reserved.fetch_sub(self.capacity, Relaxed);
    }
}

#[derive(Debug, Clone)]
pub(crate) struct RequestState(Arc<Mutex<Pending>>);

impl RequestState {
    fn edit<T>(&self, f: impl FnOnce(&mut Pending) -> T) -> T {
        f(&mut self.0.lock().unwrap_or_else(PoisonError::into_inner))
    }

    pub(crate) fn dispatch(
        &self,
        protocol: Protocol,
        submitted: &ModelRequest,
        provider: Option<&CaptureProvider>,
        wire: &Request<Bytes>,
    ) -> AttemptGuard {
        let (index, raw) = self.edit(|pending| {
            let index = pending.attempts.len();
            let ordinal = u32::try_from(index).expect("attempts bounded by client");
            let request = &mut pending.log.event;
            let trace = request.trace.map(|trace| TraceContext {
                span_id: None,
                ..trace
            });
            let mut event = new_event(trace, request.source.clone());
            event.protocol = Some(protocol.as_str().into());
            event.operation.clone_from(&request.operation);
            event.model = label(&submitted.model);
            event.provider = provider.and_then(|provider| label(&provider.0));
            record_content_type(&mut event, HTTP_REQUEST_CONTENT_TYPE, wire.headers());
            request.provider.clone_from(&event.provider);
            pending.attempts.push(AttemptLog {
                ordinal,
                event,
                raw: None,
                raw_omission: None,
            });
            (index, RawCapture::new(&pending.raw_limits))
        });
        raw.record(Direction::Request, wire.body(), true);
        AttemptGuard {
            state: self.clone(),
            index,
            started: Instant::now(),
            raw,
        }
    }
}

#[derive(Debug)]
pub(crate) struct RequestGuard {
    started: Instant,
    state: RequestState,
    raw: RawCapture,
    capture: StoreCapture,
    sequence: u64,
    finished: bool,
}

impl RequestGuard {
    pub(crate) fn observe_request<B: HttpBody<Data = Bytes>>(
        capture: Option<&Self>,
        body: B,
    ) -> RawObserver<B> {
        RawObserver::new(body, capture.map(|guard| &guard.raw), Direction::Request)
    }

    pub(crate) fn endpoint(&self, endpoint: &Endpoint) {
        self.state.edit(|pending| {
            pending.log.event.protocol = Some(endpoint.protocol().as_str().into());
            pending.log.event.streaming = endpoint.stream();
            let operation = endpoint.operation();
            pending.generate = matches!(operation, Operation::Generate);
            pending.log.event.operation = Some(operation.as_str().into());
        });
    }

    pub(crate) fn submitted(&self, request: &ModelRequest, protocol: Protocol) -> RequestState {
        self.state.edit(|pending| {
            pending.log.event.model = label(&request.model);
            pending.log.event.streaming = request.stream;
            pending.use_session(request.session_id.as_deref(), protocol);
            if !pending.generate {
                return;
            }
            if pending.log.conversation.is_none() {
                pending.log.transcript_omission = Some("conversation_missing".into());
                return;
            }
            match self.capture.limits.reserve(request) {
                Ok(recording) => pending.recording = Some(recording),
                Err(reason) => pending.log.transcript_omission = Some(reason.into()),
            }
        });
        self.state.clone()
    }

    pub(crate) fn use_session(&self, session_id: &str, protocol: Protocol) {
        self.state
            .edit(|pending| pending.use_session(Some(session_id), protocol));
    }

    pub(crate) fn reject(&self, error: &ApiError) {
        self.state.edit(|pending| {
            record_failure(&mut pending.log.event, error.kind);
            if let Some(CallOutcome::Interrupted {
                error: reported, ..
            }) = &mut pending.call
            {
                *reported = Some(error.clone());
            } else {
                capture_outcome(pending, error, || CallOutcome::Error {
                    error: error.clone(),
                });
            }
        });
    }

    pub(crate) fn model(
        &self,
        response: Response<ModelResponseBody>,
    ) -> Response<ModelResponseBody> {
        response.map(|body| match body {
            ModelResponseBody::Complete(response) => {
                self.state.edit(|pending| {
                    record_buffered_response(&mut pending.log.event, &response);
                    capture_outcome(pending, &response, || {
                        CallOutcome::complete(response.clone())
                    });
                });
                ModelResponseBody::Complete(response)
            }
            ModelResponseBody::Error(error) => {
                self.state.edit(|pending| {
                    record_failure(&mut pending.log.event, error.kind);
                    capture_outcome(pending, &error, || CallOutcome::Error {
                        error: error.clone(),
                    });
                });
                ModelResponseBody::Error(error)
            }
            ModelResponseBody::Stream(events) => {
                let remaining = self.state.edit(|pending| {
                    pending.awaiting_stream = true;
                    pending.log.event.streaming = true;
                    pending.recording.as_ref().map(|record| record.remaining)
                });
                let mut observer = StreamCapture {
                    state: self.state.clone(),
                    stream: StreamObserver::new(self.started, remaining),
                };
                ModelResponseBody::Stream(events.observe(move |event| {
                    if !observer.stream.observe(event) {
                        observer
                            .state
                            .edit(|pending| pending.omit_transcript("size_limit"));
                    }
                }))
            }
            other => other,
        })
    }

    pub(crate) fn wrap(mut self, response: Response<Body>) -> Response<Body> {
        let status = response.status();
        self.state.edit(|pending| {
            record_response_head(&mut pending.log.event, status, response.headers());
        });
        let complete = response.body().is_end_stream();
        self.raw.record(Direction::Response, &[], complete);
        if complete {
            self.finish(true);
            return response;
        }
        response.map(|inner| {
            ObservedBody {
                inner: Some(inner),
                guard: self,
            }
            .boxed()
        })
    }

    fn body_failed(&self, error: &ApiError) {
        self.state.edit(|pending| {
            record_failure(&mut pending.log.event, error.kind);
            let Some(CallOutcome::Complete { mut response, .. }) = pending
                .call
                .take_if(|outcome| matches!(outcome, CallOutcome::Complete { .. }))
            else {
                return;
            };
            response.stop_reason = StopReason::Incomplete;
            pending.call = Some(CallOutcome::Interrupted {
                partial: Some(response),
                error: Some(error.clone()),
            });
        });
    }

    fn finish(&mut self, completed: bool) {
        if std::mem::replace(&mut self.finished, true) {
            return;
        }
        let (mut bundle, recording, mut reservations) = self.state.edit(|pending| {
            let event = &mut pending.log.event;
            if event.outcome != Outcome::Error {
                event.outcome = if completed && !pending.awaiting_stream {
                    Outcome::Complete
                } else {
                    Outcome::Interrupted
                };
            }
            finish_time(event, self.started);
            if pending.call.is_none() && pending.recording.is_some() {
                pending.call = Some(CallOutcome::Interrupted {
                    partial: None,
                    error: None,
                });
            }
            (
                Bundle {
                    request: pending.log.clone(),
                    attempts: std::mem::take(&mut pending.attempts),
                    call: None,
                },
                pending.recording.take().zip(pending.call.take()),
                std::mem::take(&mut pending.attempt_reservations),
            )
        });
        if let Some((transcript, outcome)) = recording {
            reservations.push(transcript.allocation);
            let mut call = CallRecord::builder()
                .id(bundle.request.request_id.clone())
                .sequence(self.sequence)
                .request(transcript.request)
                .outcome(outcome)
                .build();
            if self.capture.project.as_ref().is_some_and(|project| {
                !project(&mut call)
                    || call.id != bundle.request.request_id
                    || call.sequence != self.sequence
            }) {
                bundle.request.transcript_omission = Some("projection".into());
            } else if measure(&call, self.capture.limits.per_transcript).is_none() {
                bundle.request.transcript_omission = Some("size_limit".into());
            } else {
                bundle.call = Some(call);
            }
        }
        finish_raw(
            &self.raw,
            &mut bundle.request.raw,
            &mut bundle.request.raw_omission,
            &mut reservations,
        );
        let _ = self.capture.recorder.try_record(bundle);
        drop(reservations);
    }
}

impl Drop for RequestGuard {
    fn drop(&mut self) {
        self.finish(false);
    }
}

fn capture_outcome(
    pending: &mut Pending,
    value: &impl serde::Serialize,
    capture: impl FnOnce() -> CallOutcome,
) {
    let Some(recording) = &pending.recording else {
        return;
    };
    if measure(value, recording.remaining).is_some() {
        pending.call = Some(capture());
    } else {
        pending.omit_transcript("size_limit");
    }
}

struct ObservedBody {
    // Body must drop first so the stream observer can finalize before the request.
    inner: Option<Body>,
    guard: RequestGuard,
}

impl Unpin for ObservedBody {}

impl HttpBody for ObservedBody {
    type Data = Bytes;
    type Error = mpx_protocol::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
        let this = self.get_mut();
        let Some(inner) = &mut this.inner else {
            return Poll::Ready(None);
        };
        let event = Pin::new(&mut *inner).poll_frame(cx);
        let completed = this
            .guard
            .raw
            .observe(Direction::Response, &event, || inner.is_end_stream());
        if completed || matches!(event, Poll::Ready(Some(Err(_)))) {
            drop(this.inner.take());
            if let Poll::Ready(Some(Err(error))) = &event {
                this.guard.body_failed(&error.to_api_error());
            }
            this.guard.finish(completed);
        }
        event
    }

    fn is_end_stream(&self) -> bool {
        self.inner.as_ref().is_none_or(HttpBody::is_end_stream)
    }
    fn size_hint(&self) -> SizeHint {
        self.inner
            .as_ref()
            .map_or_else(|| SizeHint::with_exact(0), HttpBody::size_hint)
    }
}

fn finish_raw(
    capture: &RawCapture,
    exchange: &mut Option<RawExchange>,
    omission: &mut Option<String>,
    reservations: &mut Vec<Reservation>,
) {
    match capture.take() {
        Ok((raw, reservation)) => {
            *exchange = Some(raw);
            reservations.push(reservation);
        }
        Err(reason) => *omission = Some(reason.into()),
    }
}

/// Captures metadata and the normalized conversation response from a client stream.
struct StreamObserver {
    started: Instant,
    transcript: Option<StreamTranscript>,
    metadata: StreamMetadata,
}

impl StreamObserver {
    fn new(started: Instant, remaining: Option<usize>) -> Self {
        Self {
            started,
            transcript: remaining.map(StreamTranscript::new),
            metadata: StreamMetadata::default(),
        }
    }

    /// Returns false when this event dropped the transcript for exceeding its budget.
    fn observe(&mut self, event: &mpx_protocol::Result<StreamEvent>) -> bool {
        self.metadata.observe(event, self.started);
        if let Ok(event) = event
            && self
                .transcript
                .as_mut()
                .is_some_and(|transcript| !transcript.push(event))
        {
            self.transcript = None;
            return false;
        }
        true
    }

    /// Applies stream metadata to `event` and classifies any captured transcript.
    fn finish(&mut self, event: &mut Event) -> Option<CallOutcome> {
        self.metadata.apply(event);
        let transcript = self.transcript.take()?;
        Some(CallOutcome::from_accumulator(
            transcript.accumulator,
            self.metadata.error,
        ))
    }
}

struct StreamCapture {
    state: RequestState,
    stream: StreamObserver,
}

impl Drop for StreamCapture {
    fn drop(&mut self) {
        self.state.edit(|pending| {
            if let Some(outcome) = self.stream.finish(&mut pending.log.event) {
                pending.call = Some(outcome);
            }
            pending.awaiting_stream = !self.stream.metadata.complete;
        });
    }
}

struct StreamTranscript {
    accumulator: ResponseAccumulator,
    remaining: usize,
}

impl StreamTranscript {
    fn new(remaining: usize) -> Self {
        Self {
            accumulator: ResponseAccumulator::new(),
            remaining,
        }
    }

    fn push(&mut self, event: &StreamEvent) -> bool {
        let Some(size) = measure(event, self.remaining) else {
            return false;
        };
        self.remaining -= size;
        self.accumulator.push_ref(event);
        true
    }
}

fn token_usage(usage: &Usage) -> TokenUsage {
    TokenUsage {
        input: Some(usage.input_tokens),
        output: Some(usage.output_tokens),
        cache_read: usage.cached_input_tokens,
        cache_writes: usage.cache_writes.clone(),
        reasoning: usage.reasoning_tokens,
    }
}

fn record_buffered_response(event: &mut Event, response: &ModelResponse) {
    event.response_model = label(&response.model);
    event.service_tier.clone_from(&response.service_tier);
    event.outcome = Outcome::Complete;
    // A decoded buffered response always carries usage, so its zero counts were reported.
    event.usage = token_usage(&response.usage);
}

#[derive(Default)]
struct StreamMetadata {
    complete: bool,
    error: Option<ApiErrorKind>,
    model: Option<String>,
    service_tier: Option<String>,
    usage: Usage,
    /// Whether any report carried input and output counts, so absent counts stay unknown.
    input_reported: bool,
    output_reported: bool,
    first_token_ns: Option<i64>,
}

impl StreamMetadata {
    fn observe(&mut self, event: &mpx_protocol::Result<StreamEvent>, started: Instant) {
        if self.first_token_ns.is_none() && event.as_ref().is_ok_and(has_generated_text) {
            self.first_token_ns =
                Some(i64::try_from(started.elapsed().as_nanos()).unwrap_or(i64::MAX));
        }
        match event {
            Ok(StreamEvent::MessageStart { model, .. }) => self.model = label(model),
            Ok(StreamEvent::ServiceTier { service_tier }) => {
                self.service_tier.clone_from(service_tier);
            }
            Ok(StreamEvent::MessageStop { .. }) => self.complete = true,
            Ok(StreamEvent::Usage { usage }) => {
                self.usage.merge_nonzero(usage);
                self.input_reported = true;
                self.output_reported = true;
            }
            Ok(StreamEvent::UsageUpdate { usage }) => {
                self.usage.apply_update(usage);
                self.input_reported |= usage.input_tokens.is_some();
                self.output_reported |= usage.output_tokens.is_some();
            }
            Ok(StreamEvent::Error { error }) => self.error = Some(error.kind),
            Err(error) => self.error = Some(error.to_api_error().kind),
            _ => {}
        }
    }

    fn apply(&mut self, event: &mut Event) {
        event.response_model = self.model.take();
        event.service_tier = self.service_tier.take();
        let usage = std::mem::take(&mut self.usage);
        event.usage = TokenUsage {
            input: std::mem::take(&mut self.input_reported).then_some(usage.input_tokens),
            output: std::mem::take(&mut self.output_reported).then_some(usage.output_tokens),
            cache_read: usage.cached_input_tokens,
            cache_writes: usage.cache_writes,
            reasoning: usage.reasoning_tokens,
        };
        if let Some(nanos) = self.first_token_ns {
            event
                .attributes
                .insert(TIME_TO_FIRST_TOKEN_NS.into(), LogValue::Integer(nanos));
        }
        if let Some(kind) = self.error {
            event.error = Some(kind.as_str().into());
        }
        event.outcome = if event.error.is_some() {
            Outcome::Error
        } else if self.complete {
            Outcome::Complete
        } else {
            Outcome::Interrupted
        };
    }
}

fn has_generated_text(event: &StreamEvent) -> bool {
    match event {
        StreamEvent::BlockStart { block, .. } => match block {
            ContentBlock::Text { text, .. } | ContentBlock::Refusal { text, .. } => {
                !text.is_empty()
            }
            ContentBlock::Reasoning { text, summary, .. } => {
                !text.is_empty() || summary.iter().any(|part| !part.is_empty())
            }
            ContentBlock::ToolCall { arguments, .. } => {
                let text = arguments.as_str();
                !text.is_empty() && (arguments.is_text() || text != "{}")
            }
            _ => false,
        },
        StreamEvent::BlockDelta {
            delta:
                BlockDelta::Text(text)
                | BlockDelta::ScoredText { text, .. }
                | BlockDelta::Reasoning(text)
                | BlockDelta::ReasoningSummary(text)
                | BlockDelta::Refusal(text)
                | BlockDelta::ToolArguments(text),
            ..
        } => !text.is_empty(),
        _ => false,
    }
}

pub(crate) struct AttemptGuard {
    state: RequestState,
    index: usize,
    started: Instant,
    raw: RawCapture,
}

impl AttemptGuard {
    fn edit(&self, edit: impl FnOnce(&mut Event)) {
        self.state.edit(|state| {
            if let Some(attempt) = state.attempts.get_mut(self.index) {
                edit(&mut attempt.event);
            }
        });
    }

    pub(crate) fn observe_response<B: HttpBody<Data = Bytes>>(
        &self,
        response: Response<B>,
    ) -> Response<RawObserver<Pin<Box<B>>>> {
        let status = response.status();
        self.edit(|event| record_response_head(event, status, response.headers()));
        response.map(|body| RawObserver::new(Box::pin(body), Some(&self.raw), Direction::Response))
    }

    fn failure(&self, kind: ApiErrorKind) {
        self.edit(|event| record_failure(event, kind));
    }

    pub(crate) fn error(&self, error: &ApiError) {
        self.failure(error.kind);
    }

    fn complete(&self) {
        self.edit(|event| {
            if event.error.is_none() {
                event.outcome = Outcome::Complete;
            }
        });
    }

    pub(crate) fn response(
        self,
        response: Response<ModelResponseBody>,
    ) -> Response<ModelResponseBody> {
        response.map(|body| match body {
            ModelResponseBody::Complete(response) => {
                self.edit(|event| record_buffered_response(event, &response));
                ModelResponseBody::Complete(response)
            }
            ModelResponseBody::Error(error) => {
                self.error(&error);
                ModelResponseBody::Error(error)
            }
            ModelResponseBody::Stream(stream) => {
                self.edit(|event| event.streaming = true);
                let mut observation = AttemptStream {
                    metadata: StreamMetadata::default(),
                    guard: self,
                };
                ModelResponseBody::Stream(stream.observe(move |event| {
                    observation
                        .metadata
                        .observe(event, observation.guard.started);
                }))
            }
            ModelResponseBody::Passthrough(body) if !body.is_end_stream() => {
                ModelResponseBody::Passthrough(
                    UpstreamBody {
                        inner: body,
                        attempt: self,
                    }
                    .boxed(),
                )
            }
            other => {
                self.complete();
                other
            }
        })
    }
}

struct UpstreamBody {
    inner: Body,
    attempt: AttemptGuard,
}

impl HttpBody for UpstreamBody {
    type Data = Bytes;
    type Error = mpx_protocol::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
        let result = Pin::new(&mut self.inner).poll_frame(cx);
        match &result {
            Poll::Ready(Some(Err(error))) => self.attempt.failure(error.to_api_error().kind),
            Poll::Ready(None) => self.attempt.complete(),
            Poll::Ready(Some(Ok(_))) if self.inner.is_end_stream() => self.attempt.complete(),
            _ => {}
        }
        result
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }
    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}

struct AttemptStream {
    guard: AttemptGuard,
    metadata: StreamMetadata,
}

impl Drop for AttemptStream {
    fn drop(&mut self) {
        self.guard.edit(|event| self.metadata.apply(event));
    }
}

impl Drop for AttemptGuard {
    fn drop(&mut self) {
        self.state.edit(|pending| {
            let Some(attempt) = pending.attempts.get_mut(self.index) else {
                return;
            };
            finish_time(&mut attempt.event, self.started);
            finish_raw(
                &self.raw,
                &mut attempt.raw,
                &mut attempt.raw_omission,
                &mut pending.attempt_reservations,
            );
        });
    }
}

fn new_event(trace: Option<TraceContext>, source: Option<LogSource>) -> Event {
    Event {
        started_at: unix_ns(),
        observed_at: 0,
        duration_ns: 0,
        protocol: None,
        operation: None,
        provider: None,
        model: None,
        response_model: None,
        service_tier: None,
        status: None,
        outcome: Outcome::Interrupted,
        error: None,
        streaming: false,
        usage: TokenUsage::default(),
        trace,
        attributes: std::collections::BTreeMap::new(),
        source,
    }
}

fn record_content_type(event: &mut Event, key: &str, headers: &HeaderMap) {
    let values: Vec<_> = headers
        .get_all(header::CONTENT_TYPE)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .map(|value| LogValue::String(value.to_owned()))
        .collect();
    if !values.is_empty() {
        event.attributes.insert(key.into(), LogValue::Array(values));
    }
}

/// Records the response status and content type, keeping any error already observed.
fn record_response_head(event: &mut Event, status: http::StatusCode, headers: &HeaderMap) {
    record_content_type(event, HTTP_RESPONSE_CONTENT_TYPE, headers);
    event.status = Some(status.as_u16());
    if status.is_client_error() || status.is_server_error() {
        event.outcome = Outcome::Error;
        event
            .error
            .get_or_insert_with(|| ApiErrorKind::from_status(status).as_str().into());
    }
}

fn record_failure(event: &mut Event, kind: ApiErrorKind) {
    event.error = Some(kind.as_str().into());
    event.outcome = Outcome::Error;
}

fn finish_time(event: &mut Event, started: Instant) {
    event.observed_at = unix_ns();
    event.duration_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    if event.outcome == Outcome::Complete
        && let Some(output) = event.usage.output.filter(|output| *output > 1)
        && let Some(LogValue::Integer(first_token)) = event.attributes.get(TIME_TO_FIRST_TOKEN_NS)
        && let Ok(first_token) = u64::try_from(*first_token)
        && let Some(window) = event.duration_ns.checked_sub(first_token)
        && let Ok(tpot) = i64::try_from(window / (output - 1))
    {
        event
            .attributes
            .insert(TIME_PER_OUTPUT_TOKEN_NS.into(), LogValue::Integer(tpot));
    }
}

fn unix_ns() -> u64 {
    u64::try_from(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos(),
    )
    .unwrap_or(u64::MAX)
}

fn label(value: &str) -> Option<String> {
    (value.len() <= 512
        && !value.is_empty()
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"./_:-".contains(&byte)))
    .then(|| value.to_owned())
}

fn parse_traceparent(value: &str) -> Option<TraceContext> {
    fn decode<const N: usize>(value: &str) -> Option<[u8; N]> {
        if value.len() != N * 2
            || !value
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        {
            return None;
        }
        let mut output = [0; N];
        for (index, byte) in output.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&value[index * 2..index * 2 + 2], 16).ok()?;
        }
        Some(output)
    }

    let mut fields = value.split('-');
    if fields.next()? != "00" {
        return None;
    }
    let trace_id = decode(fields.next()?)?;
    let parent: [u8; 8] = decode(fields.next()?)?;
    let [flags] = decode(fields.next()?)?;
    if fields.next().is_some() || trace_id == [0; 16] || parent == [0; 8] {
        return None;
    }
    Some(TraceContext {
        trace_id,
        // The header's span ID belongs to the caller.
        span_id: None,
        flags,
    })
}
