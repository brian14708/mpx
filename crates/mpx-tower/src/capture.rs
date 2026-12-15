use crate::transport::Body;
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
use http::{
    HeaderMap, Method, Request, Response, Uri, Version, header,
    request::Parts,
    uri::{Authority, Scheme},
};
use http_body::{Body as HttpBody, Frame, SizeHint};
use http_body_util::BodyExt as _;
use mpx_codec::{Diagnostics, Endpoint, ModelResponseBody, Operation, RequestContext, Transcoder};
use mpx_graph::{CallKind, CallOutcome, CallRecord, classify_call};
use mpx_model::json::encoded_size_within as measure;
use mpx_model::{
    ApiError, ApiErrorKind, Block, BlockDelta, ModelRequest, ModelResponse, Protocol,
    RequestUsageHints, ResponseAccumulator, StopReason, StreamEvent, Usage,
};
use mpx_store::{
    AttemptLog, Bundle, ConversationKey, HttpHeader, HttpMetadata, LogSource, Outcome, RawExchange,
    Recorder, RequestCompletion, RequestLog, StreamEnd, TraceContext, key_part,
};
use sync_wrapper::SyncWrapper;

mod native;
mod raw;

use native::{CapturedResponse, DecodedResponse, NativeDecoding, NativeRequest};
use raw::{Direction, RawCapture, RawObserver};

/// Capture authorization set by the host on a raw ingress request.
#[derive(Debug, Clone)]
pub struct CaptureScope {
    /// Authenticated storage owner.
    pub owner: String,
    /// Explicitly authorized conversation. Otherwise, capture uses the decoded session ID.
    pub conversation: Option<ConversationKey>,
}

/// Original inbound path, set by trusted routing middleware before it changes the URI.
#[derive(Debug, Clone)]
pub struct CapturePath(String);

impl CapturePath {
    /// Keep only the path, never the query or authority.
    #[must_use]
    pub fn from_uri(uri: &Uri) -> Self {
        Self(uri.path().to_owned())
    }
}

/// Trusted provider label attached by the host's routing middleware.
///
/// Supplies the default non-secret response ID scope for graph resolution.
/// Hosts routing multiple accounts can set a finer scope on the captured call.
#[derive(Debug, Clone)]
pub struct CaptureProvider(pub String);

/// Provider protocol to use for session headers on native routes without a model request.
#[derive(Debug, Clone, Copy)]
pub struct CaptureProtocol(pub Protocol);

type Project = dyn Fn(&mut CallRecord) -> bool + Send + Sync;

/// Attaches HTTP exchanges and normalized conversation calls to a store recorder.
///
/// Enable `mpx-tower/store` and `mpx-store/sqlite` to record to a local file.
/// Attach a [`CaptureScope`] with the authenticated owner to each request.
/// Keep the recorder so you can drain it with [`Recorder::shutdown`] on exit.
///
/// ```
/// use mpx_codec::Transcoder;
/// use mpx_store::{Recorder, RecorderConfig, Sqlite};
/// use mpx_tower::{IngressLayer, StoreCapture};
///
/// async fn setup_capture() -> mpx_store::Result<(Sqlite, Recorder, IngressLayer)> {
///     let db = Sqlite::open("requests.sqlite3").await?;
///     let recorder = Recorder::new(db.clone(), RecorderConfig::default())?;
///     let ingress = IngressLayer::new(Transcoder::default())
///         .with_store_capture(StoreCapture::new(recorder.clone()));
///     Ok((db, recorder, ingress))
/// }
/// ```
#[derive(Clone)]
pub struct StoreCapture {
    sink: Arc<dyn Fn(Bundle) + Send + Sync>,
    limits: CaptureLimits,
    raw_limits: CaptureLimits,
    sequence: Arc<AtomicU64>,
    project: Option<Arc<Project>>,
    source: Option<LogSource>,
    gateway_scheme: Option<Scheme>,
    fallback_session: Option<Arc<str>>,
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
    /// Create capture with a 32 MiB per-record limit and 64 MiB of in-flight reservations
    /// each for raw exchanges and normalized conversation calls.
    #[must_use]
    pub fn new(recorder: Recorder) -> Self {
        Self::from_sink(move |bundle| {
            let _ = recorder.try_record(bundle);
        })
    }

    /// Deliver each finalized capture bundle to a host-supplied sink.
    /// The sink runs synchronously and should return promptly.
    #[must_use]
    pub fn from_sink(sink: impl Fn(Bundle) + Send + Sync + 'static) -> Self {
        Self {
            sink: Arc::new(sink),
            limits: CaptureLimits::default(),
            raw_limits: CaptureLimits::default(),
            sequence: Arc::new(AtomicU64::new(unix_ns())),
            project: None,
            source: None,
            gateway_scheme: None,
            fallback_session: None,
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

    /// Supply the listener's scheme for incoming requests that carry only a path.
    #[must_use]
    pub fn with_gateway_scheme(mut self, scheme: Scheme) -> Self {
        self.gateway_scheme = Some(scheme);
        self
    }

    /// Group requests without a capture conversation or a client session ID.
    #[must_use]
    pub fn with_fallback_session(mut self, session_id: impl Into<Arc<str>>) -> Self {
        self.fallback_session = Some(session_id.into());
        self
    }

    /// Record the final upstream headers after transport middleware has modified them.
    /// Call immediately before sending the request. Credential values are redacted.
    pub fn record_upstream_headers<B>(request: &mut Request<B>) {
        if let Some(attempt) = request.extensions_mut().remove::<CapturedAttempt>() {
            attempt.edit(|event| record_request_headers(&mut event.http, request.headers()));
        }
    }

    pub(crate) fn begin(&self, parts: &mut Parts, transcoder: &Transcoder) -> Option<RequestGuard> {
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
                .and_then(TraceContext::from_traceparent)
        });
        let capture_path = parts.extensions.remove::<CapturePath>();
        let native = (parts.extensions.get::<crate::Passthrough>().is_some()
            || parts
                .extensions
                .get::<Endpoint>()
                .is_some_and(Endpoint::is_passthrough))
        .then(|| {
            let protocol = parts.extensions.get::<CaptureProtocol>().map(|hint| hint.0);
            NativeRequest::new(parts, transcoder.clone(), protocol)
        });
        let path = capture_path.as_ref().map(|path| path.0.as_str());
        let mut http = request_head(&parts.method, &parts.uri, &parts.headers, path);
        if parts.uri.scheme().is_none() {
            http.scheme = self
                .gateway_scheme
                .as_ref()
                .map(|scheme| scheme.as_str().into());
        }
        http.version = http_version(parts.version);
        // Share the log before decoding so rejected requests can retain their warnings.
        let diagnostics = parts
            .extensions
            .get_or_insert_default::<RequestContext>()
            .diagnostics()
            .clone();
        let mut log = RequestLog::new(
            scope.owner,
            uuid::Uuid::new_v4().to_string(),
            new_event(trace, self.source.clone(), http),
        );
        log.conversation = scope.conversation;
        Some(RequestGuard {
            started: Instant::now(),
            diagnostics,
            state: RequestState {
                pending: Arc::new(Mutex::new(Pending {
                    log,
                    session_id: None,
                    attempts: Vec::new(),
                    raw_limits: self.raw_limits.clone(),
                    transcript_limits: self.limits.clone(),
                    attempt_reservations: Vec::new(),
                    recording: None,
                    native_response: None,
                    awaiting_stream: false,
                })),
            },
            raw: RawCapture::new(&self.raw_limits),
            headers: parts.headers.clone(),
            native,
            capture: self.clone(),
            sequence: self.sequence.fetch_add(1, Relaxed),
            finished: false,
        })
    }
}

#[derive(Debug)]
struct Pending {
    log: RequestLog,
    session_id: Option<String>,
    attempts: Vec<AttemptLog>,
    raw_limits: CaptureLimits,
    transcript_limits: CaptureLimits,
    attempt_reservations: Vec<Reservation>,
    recording: Option<PendingCall>,
    /// Native response decoded as it streamed, with the index of the attempt that produced it.
    native_response: Option<(usize, CapturedResponse)>,
    awaiting_stream: bool,
}

impl Pending {
    fn use_session(&mut self, session_id: Option<&str>) {
        if let Some(session_id) = normalized_session(session_id) {
            self.session_id.get_or_insert_with(|| session_id.to_owned());
            if self.log.conversation.is_none() {
                self.log.conversation = ConversationKey::from_session(&self.log.owner, session_id);
            }
        }
    }

    fn omit_transcript(&mut self, reason: &str) {
        self.recording = None;
        self.log.transcript_omission = Some(reason.into());
    }
}

#[derive(Debug, Clone)]
struct CaptureLimits {
    per_transcript: usize,
    in_flight: usize,
    reserved: Arc<AtomicUsize>,
}

impl Default for CaptureLimits {
    fn default() -> Self {
        Self {
            per_transcript: 32 * 1024 * 1024,
            in_flight: 64 * 1024 * 1024,
            reserved: Arc::default(),
        }
    }
}

impl CaptureLimits {
    fn reserve(&self, request: &ModelRequest) -> Result<PendingCall, &'static str> {
        let mut allocation = self.reservation();
        allocation.grow_for(request)?;
        Ok(PendingCall {
            request: request.clone(),
            request_bytes: allocation.bytes,
            outcome: None,
            allocation,
        })
    }

    fn reservation(&self) -> Reservation {
        Reservation {
            limits: self.clone(),
            bytes: 0,
        }
    }
}

#[derive(Debug)]
struct PendingCall {
    request: ModelRequest,
    request_bytes: usize,
    outcome: Option<CallOutcome>,
    allocation: Reservation,
}

#[derive(Debug)]
struct Reservation {
    limits: CaptureLimits,
    bytes: usize,
}

impl Reservation {
    const fn remaining(&self) -> usize {
        self.limits.per_transcript - self.bytes
    }

    fn grow_for(&mut self, value: &impl serde::Serialize) -> Result<(), &'static str> {
        self.grow(measure(value, self.remaining()).ok_or("size_limit")?)
    }

    fn fit(&mut self, value: &impl serde::Serialize) -> Result<(), &'static str> {
        let bytes = measure(value, self.limits.per_transcript).ok_or("size_limit")?;
        if bytes > self.bytes {
            self.grow(bytes - self.bytes)?;
        } else {
            self.release(self.bytes - bytes);
        }
        Ok(())
    }

    fn grow(&mut self, additional: usize) -> Result<(), &'static str> {
        if additional > self.remaining() {
            return Err("size_limit");
        }
        self.limits
            .reserved
            .try_update(Relaxed, Relaxed, |bytes| {
                bytes
                    .checked_add(additional)
                    .filter(|sum| *sum <= self.limits.in_flight)
            })
            .map_err(|_| "in_flight_limit")?;
        self.bytes += additional;
        Ok(())
    }

    fn release(&mut self, bytes: usize) {
        if bytes != 0 {
            self.bytes -= bytes;
            self.limits.reserved.fetch_sub(bytes, Relaxed);
        }
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.release(self.bytes);
    }
}

#[derive(Debug, Clone)]
pub(crate) struct RequestState {
    pending: Arc<Mutex<Pending>>,
}

impl RequestState {
    fn edit<T>(&self, f: impl FnOnce(&mut Pending) -> T) -> T {
        f(&mut self.pending.lock().unwrap_or_else(PoisonError::into_inner))
    }

    pub(crate) fn dispatch(
        &self,
        protocol: Option<Protocol>,
        native: Option<Protocol>,
        submitted: &ModelRequest,
        provider: Option<&CaptureProvider>,
        wire: &Request<Bytes>,
        streaming_upload: bool,
    ) -> AttemptGuard {
        let wire_protocol = native.or(protocol);
        let RequestUsageHints {
            model,
            service_tier,
            cache_write,
        } = if wire.method() == Method::POST && !streaming_upload {
            wire.extensions()
                .get::<RequestUsageHints>()
                .cloned()
                .or_else(|| {
                    let protocol = wire_protocol?;
                    let json = serde_json::from_slice(wire.body()).ok()?;
                    Some(mpx_codec::request_usage_hints(protocol, json))
                })
                .unwrap_or_default()
        } else {
            RequestUsageHints::default()
        };
        let wire_model = model.filter(|value| valid_label(value));
        let http = request_head(wire.method(), wire.uri(), wire.headers(), None);
        let (index, raw) = self.edit(|pending| {
            let index = pending.attempts.len();
            let ordinal = u32::try_from(index).expect("attempts bounded by client");
            let request = &mut pending.log.event;
            let trace = request.trace.map(|trace| TraceContext {
                span_id: None,
                ..trace
            });
            let mut event = new_event(trace, request.source.clone(), http);
            event.protocol = wire_protocol.map(|protocol| protocol.as_str().into());
            event.operation = if native.is_some() {
                Some(Operation::Generate.as_str().into())
            } else {
                request.operation.clone()
            };
            event.model = wire_model.or_else(|| label(&submitted.model));
            event.provider = provider.and_then(|provider| label(&provider.0));
            request.provider.clone_from(&event.provider);
            pending.attempts.push(AttemptLog {
                ordinal,
                estimate: None,
                event,
                sent_tier: service_tier
                    .filter(|value| valid_label(value.text()))
                    .map(|tier| tier.text().to_owned()),
                cache_write_hint: cache_write,
                usage_incomplete: false,
                raw: None,
                raw_omission: None,
            });
            (index, RawCapture::new(&pending.raw_limits))
        });
        if !streaming_upload {
            raw.share_request(wire.body().clone());
        }
        AttemptGuard {
            attempt: CapturedAttempt {
                state: self.clone(),
                index,
            },
            started: Instant::now(),
            raw,
            native,
            streaming_upload,
        }
    }
}

pub(crate) struct RequestGuard {
    started: Instant,
    diagnostics: Diagnostics,
    state: RequestState,
    raw: RawCapture,
    headers: HeaderMap,
    capture: StoreCapture,
    sequence: u64,
    finished: bool,
    native: Option<NativeRequest>,
}

impl RequestGuard {
    pub(crate) fn observe_request<B: HttpBody<Data = Bytes>>(
        capture: Option<&Self>,
        body: B,
    ) -> RawObserver<B> {
        RawObserver::new(body, capture.map(|guard| &guard.raw), Direction::Request)
    }

    pub(crate) fn endpoint(&self, endpoint: Option<&Endpoint>) {
        self.state.edit(|pending| {
            let event = &mut pending.log.event;
            if let Some(endpoint) = endpoint {
                event.protocol = Some(endpoint.protocol().as_str().into());
                event.streaming = endpoint.stream();
                if endpoint.is_compaction() {
                    pending.log.call_kind = Some(CallKind::Compaction);
                }
            }
            event.operation = Some(
                endpoint
                    .map_or(Operation::Passthrough, Endpoint::operation)
                    .as_str()
                    .into(),
            );
        });
    }

    pub(crate) fn submitted(
        &self,
        request: &ModelRequest,
        endpoint: Option<&Endpoint>,
    ) -> RequestState {
        self.state.edit(|pending| {
            pending.log.event.model = label(&request.model);
            pending.log.event.streaming = request.stream;
            if self.native.is_none() {
                pending.use_session(
                    request
                        .session_id
                        .as_deref()
                        .or(self.capture.fallback_session.as_deref()),
                );
            }
            if !endpoint.is_some_and(Endpoint::is_generation) {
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

    pub(crate) fn use_session(&self, session_id: &str) {
        self.state
            .edit(|pending| pending.use_session(Some(session_id)));
    }

    pub(crate) fn reject(&self, error: &ApiError) {
        self.state.edit(|pending| {
            record_failure(&mut pending.log.event, error.kind);
            if let Some(CallOutcome::Interrupted {
                error: reported, ..
            }) = pending
                .recording
                .as_mut()
                .and_then(|recording| recording.outcome.as_mut())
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
        response: Response<crate::ResponseBody>,
    ) -> Response<crate::ResponseBody> {
        response.map(|body| match body {
            crate::ResponseBody::Model(ModelResponseBody::Complete(response)) => {
                self.state.edit(|pending| {
                    record_buffered_response(&mut pending.log.event, &response);
                    capture_outcome(pending, &response, || {
                        CallOutcome::complete(response.clone())
                    });
                });
                crate::ResponseBody::Model(ModelResponseBody::Complete(response))
            }
            crate::ResponseBody::Model(ModelResponseBody::Error(error)) => {
                self.state.edit(|pending| {
                    record_failure(&mut pending.log.event, error.kind);
                    capture_outcome(pending, &error, || CallOutcome::Error {
                        error: error.clone(),
                    });
                });
                crate::ResponseBody::Model(ModelResponseBody::Error(error))
            }
            crate::ResponseBody::Model(ModelResponseBody::Stream(events)) => {
                let recording = self.state.edit(|pending| {
                    pending.awaiting_stream = true;
                    pending.log.event.streaming = true;
                    pending.recording.take()
                });
                let mut observer = StreamCapture {
                    state: self.state.clone(),
                    started: self.started,
                    transcript: recording.map(|recording| (recording, ResponseAccumulator::new())),
                    omission: None,
                    metadata: StreamMetadata::default(),
                };
                crate::ResponseBody::Model(ModelResponseBody::Stream(
                    events.observe(move |event| observer.observe(event)),
                ))
            }
            other => other,
        })
    }

    pub(crate) fn wrap(mut self, response: Response<Body>) -> Response<Body> {
        self.state.edit(|pending| {
            record_response_head(&mut pending.log.event, &response);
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
            let Some(recording) = &mut pending.recording else {
                return;
            };
            let Some(CallOutcome::Complete { mut response, .. }) = recording
                .outcome
                .take_if(|outcome| matches!(outcome, CallOutcome::Complete { .. }))
            else {
                return;
            };
            response.stop_reason = StopReason::Incomplete.into();
            recording.outcome = Some(CallOutcome::Interrupted {
                partial: Some(response),
                error: Some(error.clone()),
            });
        });
    }

    fn downstream_cancelled(&self) {
        self.state.edit(|pending| {
            let event = &mut pending.log.event;
            if let Some(attempt) = pending
                .attempts
                .last_mut()
                .filter(|attempt| attempt.event.streaming)
            {
                event.streaming = true;
                if attempt.event.outcome == Outcome::Interrupted {
                    attempt
                        .event
                        .stream_end
                        .get_or_insert(StreamEnd::ClientCancelled);
                }
                if event.outcome == Outcome::Error {
                    event.stream_end = event.stream_end.or(attempt.event.stream_end);
                }
            }
            if event.streaming && event.outcome != Outcome::Error {
                event.stream_end = Some(StreamEnd::ClientCancelled);
            }
        });
    }

    fn finish(&mut self, completed: bool) {
        if std::mem::replace(&mut self.finished, true) {
            return;
        }
        let mut finished = self.state.edit(|pending| {
            if self.native.is_none() {
                pending.use_session(self.capture.fallback_session.as_deref());
            }
            let event = &mut pending.log.event;
            if event.outcome != Outcome::Error {
                event.outcome = if completed && !pending.awaiting_stream {
                    Outcome::Complete
                } else {
                    Outcome::Interrupted
                };
            }
            finish_time(event, self.started);
            let attempts = std::mem::take(&mut pending.attempts);
            // Only the final attempt's response reached the client.
            let native_response = pending
                .native_response
                .take()
                .and_then(|(index, response)| {
                    (Some(index) == attempts.len().checked_sub(1)).then_some(response)
                });
            Finished {
                bundle: Bundle {
                    request: pending.log.clone(),
                    attempts,
                    call: None,
                },
                session_id: pending.session_id.take(),
                recording: pending.recording.take(),
                native_response,
                reservations: std::mem::take(&mut pending.attempt_reservations),
            }
        });
        let Bundle {
            request, attempts, ..
        } = &mut finished.bundle;
        request.diagnostics = self.diagnostics.entries();
        if request.event.protocol.is_none()
            && let Some(attempt) = attempts.last()
            && attempt.event.operation.as_deref() == Some(Operation::Generate.as_str())
        {
            let event = &mut request.event;
            event.operation.clone_from(&attempt.event.operation);
            event.model.clone_from(&attempt.event.model);
            event
                .response_model
                .clone_from(&attempt.event.response_model);
            event.service_tier.clone_from(&attempt.event.service_tier);
            event.usage.clone_from(&attempt.event.usage);
            event.streaming = attempt.event.streaming;
            event.stream_end = event.stream_end.or(attempt.event.stream_end);
            event.time_to_first_token_ns = attempt.event.time_to_first_token_ns;
            event.time_per_output_token_ns = attempt.event.time_per_output_token_ns;
        }
        finish_raw(
            &self.raw,
            &mut request.raw,
            &mut request.raw_omission,
            &mut finished.reservations,
        );
        if self.native.is_some() || finished.recording.is_some() {
            // Decoding, projection, and sizing a call can take milliseconds of CPU.
            offload(|| self.record(finished));
        } else {
            self.record(finished);
        }
    }

    /// Complete the bundle's native decoding and transcript, then deliver it to the sink.
    fn record(&self, finished: Finished) {
        let Finished {
            mut bundle,
            mut session_id,
            recording,
            native_response,
            mut reservations,
        } = finished;
        let mut captured = recording.map(|recording| {
            Ok((
                recording.request,
                recording.outcome.unwrap_or(CallOutcome::interrupted(None)),
                recording.allocation,
            ))
        });
        if let Some(native) = &self.native {
            let endpoint = native.endpoint(&self.headers);
            if endpoint.as_ref().is_some_and(Endpoint::is_compaction) {
                bundle.request.call_kind = Some(CallKind::Compaction);
            }
            let request =
                native.decode_request(&self.headers, &bundle, self.capture.limits.per_transcript);
            let model = request
                .as_ref()
                .ok()
                .and_then(|request| label(&request.model))
                .or_else(|| endpoint.as_ref()?.model_from_path().map(str::to_owned));
            if let Some(model) = model {
                bundle.request.event.model = Some(model.clone());
                if let Some(attempt) = bundle.attempts.last_mut() {
                    attempt.event.model = Some(model);
                }
            }
            let session = normalized_session(
                match &request {
                    Ok(request) => request.session_id.as_deref(),
                    Err(error) => error.session.as_deref(),
                }
                .or(self.capture.fallback_session.as_deref()),
            );
            if bundle.request.conversation.is_none() {
                bundle.request.conversation = session.and_then(|session| {
                    ConversationKey::from_session(&bundle.request.owner, session)
                });
            }
            session_id = session.map(str::to_owned);
            if bundle.request.event.operation.as_deref() == Some(Operation::Generate.as_str()) {
                captured = Some(
                    request
                        .map_err(|error| error.reason)
                        .and_then(|mut request| {
                            if request.model.is_empty()
                                && let Some(model) = bundle
                                    .request
                                    .event
                                    .model
                                    .as_ref()
                                    .filter(|model| valid_label(model))
                            {
                                request.model.clone_from(model);
                            }
                            let (outcome, mut allocation) =
                                native.response(&bundle, native_response, &self.capture.limits)?;
                            allocation.grow_for(&request)?;
                            Ok((request, outcome, allocation))
                        }),
                );
            }
        }
        if let Some(captured) = captured {
            self.finish_call(
                &mut bundle,
                captured,
                session_id.as_deref(),
                &mut reservations,
            );
        } else if bundle.request.call_kind.is_none() {
            let session =
                observed_session(session_id.as_deref(), bundle.request.conversation.as_ref())
                    .unwrap_or_default();
            bundle.request.call_kind = classify_capture(session, &self.headers, None);
        }
        (self.capture.sink)(bundle);
        drop(reservations);
    }

    fn finish_call(
        &self,
        bundle: &mut Bundle,
        captured: Result<(ModelRequest, CallOutcome, Reservation), &'static str>,
        session_id: Option<&str>,
        reservations: &mut Vec<Reservation>,
    ) {
        let session =
            observed_session(session_id, bundle.request.conversation.as_ref()).unwrap_or_default();
        let captured = captured.and_then(|(request, outcome, mut allocation)| {
            if bundle.request.conversation.is_none() {
                return Err("conversation_missing");
            }
            let mut call = CallRecord::builder()
                .id(bundle.request.request_id.clone())
                .sequence(self.sequence)
                .request(request)
                .outcome(outcome)
                .maybe_user_agent(bundle.request.event.http.user_agent.clone())
                .build();
            let inferred_kind = classify_capture(session, &self.headers, Some(&mut call));
            call.links
                .response_scope
                .clone_from(&bundle.request.event.provider);
            call.links.trace = bundle.request.event.trace.or_else(|| {
                self.headers
                    .get("traceparent")
                    .and_then(|h| h.to_str().ok())
                    .and_then(TraceContext::from_traceparent)
            });
            if let Some(headers) = &bundle.request.event.http.response_headers {
                let mut ids = headers
                    .iter()
                    .filter(|h| matches!(h.name.as_str(), "request-id" | "x-request-id"))
                    .map(|h| h.value.as_str());
                if let Some(first) = ids.next()
                    && ids.all(|v| v == first)
                    && valid_label(first)
                {
                    call.links.request_id = Some(first.to_owned());
                }
            }
            bundle.request.call_kind = bundle.request.call_kind.or(inferred_kind);
            if let Some(kind) = bundle.request.call_kind {
                call.kind = kind;
            }
            if let Some(project) = &self.capture.project
                && (!project(&mut call)
                    || call.id != bundle.request.request_id
                    || call.sequence != self.sequence)
            {
                return Err("projection");
            }
            allocation.fit(&call)?;
            Ok((call, allocation))
        });
        match captured {
            Ok((call, allocation)) => {
                bundle.request.call_kind = Some(call.kind);
                bundle.call = Some(call);
                reservations.push(allocation);
            }
            Err(reason) => {
                if bundle.request.call_kind.is_none() {
                    bundle.request.call_kind = classify_capture(session, &self.headers, None);
                }
                bundle.request.transcript_omission = Some(reason.into());
            }
        }
    }
}

/// A request's captured state, collected when it finishes, awaiting its transcript.
struct Finished {
    bundle: Bundle,
    session_id: Option<String>,
    recording: Option<PendingCall>,
    native_response: Option<CapturedResponse>,
    reservations: Vec<Reservation>,
}

/// Run CPU-bound capture work without stalling other tasks scheduled on this runtime worker.
///
/// The work still completes before returning, so the sink sees each bundle by the time the
/// response body finishes. Outside a multi-threaded runtime it runs inline.
fn offload<T>(work: impl FnOnce() -> T) -> T {
    use tokio::runtime::{Handle, RuntimeFlavor};
    if Handle::try_current()
        .is_ok_and(|handle| handle.runtime_flavor() == RuntimeFlavor::MultiThread)
    {
        tokio::task::block_in_place(work)
    } else {
        work()
    }
}

impl Drop for RequestGuard {
    fn drop(&mut self) {
        self.finish(false);
    }
}

fn classify_capture(
    session: &str,
    headers: &HeaderMap,
    call: Option<&mut CallRecord>,
) -> Option<CallKind> {
    let headers = headers
        .iter()
        .filter(|(_, value)| !value.is_sensitive())
        .filter_map(|(name, value)| Some((name.as_str(), value.to_str().ok()?)))
        .collect::<Vec<_>>();
    classify_call(session, &headers, call)
}

fn capture_outcome(
    pending: &mut Pending,
    value: &impl serde::Serialize,
    capture: impl FnOnce() -> CallOutcome,
) {
    let Some(recording) = &mut pending.recording else {
        return;
    };
    // An encoding error can replace an already captured model response.
    if recording.outcome.take().is_some() {
        recording
            .allocation
            .release(recording.allocation.bytes - recording.request_bytes);
    }
    match recording.allocation.grow_for(value) {
        Ok(()) => recording.outcome = Some(capture()),
        Err(reason) => pending.omit_transcript(reason),
    }
}

struct ObservedBody {
    // Body must drop first so the stream observer can finalize before the request.
    inner: Option<Body>,
    guard: RequestGuard,
}

impl Drop for ObservedBody {
    fn drop(&mut self) {
        if let Some(inner) = self.inner.take() {
            drop(inner);
            self.guard.downstream_cancelled();
        }
    }
}

impl Unpin for ObservedBody {}

impl HttpBody for ObservedBody {
    type Data = Bytes;
    type Error = mpx_codec::Error;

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
struct StreamCapture {
    state: RequestState,
    started: Instant,
    transcript: Option<(PendingCall, ResponseAccumulator)>,
    omission: Option<&'static str>,
    metadata: StreamMetadata,
}

impl StreamCapture {
    fn observe(&mut self, event: &mpx_codec::Result<StreamEvent>) {
        self.metadata.observe_result(event, self.started);
        let (Ok(event), Some((recording, transcript))) = (event, &mut self.transcript) else {
            return;
        };
        match recording.allocation.grow_for(event) {
            Ok(()) => transcript.push_ref(event),
            Err(reason) => {
                self.transcript = None;
                self.omission = Some(reason);
            }
        }
    }
}

impl Drop for StreamCapture {
    fn drop(&mut self) {
        self.state.edit(|pending| {
            self.metadata.apply(&mut pending.log.event);
            if let Some((mut recording, transcript)) = self.transcript.take() {
                recording.outcome = Some(outcome_from_accumulator(transcript, self.metadata.error));
                pending.recording = Some(recording);
            } else if let Some(reason) = self.omission {
                pending.omit_transcript(reason);
            }
            pending.awaiting_stream = !self.metadata.complete;
        });
    }
}

/// Classifies an accumulated stream. `error` is a transport failure observed outside the
/// stream's own error events.
fn outcome_from_accumulator(
    accumulator: ResponseAccumulator,
    error: Option<ApiErrorKind>,
) -> CallOutcome {
    let complete = accumulator.is_complete() && error.is_none();
    let error = accumulator
        .error()
        .cloned()
        .or_else(|| error.map(|kind| ApiError::new(kind, kind.as_str())));
    let mut response = accumulator.into_partial();
    if complete {
        return CallOutcome::complete(response);
    }
    // An interrupted stream can end before any response data arrives.
    response.stop_reason = StopReason::Incomplete.into();
    if response
        != ModelResponse::builder()
            .stop_reason(StopReason::Incomplete)
            .build()
    {
        return CallOutcome::Interrupted {
            partial: Some(response),
            error,
        };
    }
    match error {
        Some(error)
            if !matches!(
                error.kind,
                ApiErrorKind::BadResponse | ApiErrorKind::Interrupted
            ) =>
        {
            CallOutcome::Error { error }
        }
        error => CallOutcome::Interrupted {
            partial: None,
            error,
        },
    }
}

fn record_buffered_response(event: &mut RequestCompletion, response: &ModelResponse) {
    event.response_model = label(&response.model);
    event.service_tier = response.reported_speed().and_then(label).or_else(|| {
        response
            .service_tier
            .as_ref()
            .map(|tier| tier.text().to_owned())
    });
    event.outcome = Outcome::Complete;
    event.usage = response.usage.counters_only();
}

#[derive(Default)]
struct StreamMetadata {
    complete: bool,
    error: Option<ApiErrorKind>,
    protocol: Option<Protocol>,
    model: Option<String>,
    service_tier: Option<String>,
    speed: Option<String>,
    usage: Usage,
    first_token_ns: Option<u64>,
    end: Option<StreamEnd>,
}

impl StreamMetadata {
    fn finish_native(&mut self, result: &mpx_codec::Result<DecodedResponse>) {
        let end = match result {
            Ok(DecodedResponse::Complete(response)) => {
                self.model = label(&response.model);
                self.service_tier = response
                    .service_tier
                    .as_ref()
                    .map(|tier| tier.text().to_owned());
                self.speed = response.reported_speed().and_then(label);
                self.usage = response.usage.counters_only();
                self.complete = true;
                StreamEnd::Complete
            }
            Err(error) if error.is_interrupted() => StreamEnd::UpstreamTruncated,
            _ => StreamEnd::ObservationIncomplete,
        };
        self.end.get_or_insert(end);
    }

    fn observe_result(&mut self, event: &mpx_codec::Result<StreamEvent>, started: Instant) {
        match event {
            Ok(event) => self.observe(event, started),
            Err(error) => self.failed(error.to_api_error().kind),
        }
    }

    fn observe(&mut self, event: &StreamEvent, started: Instant) {
        if self.first_token_ns.is_none() && has_generated_text(event) {
            self.first_token_ns =
                Some(u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX));
        }
        match event {
            StreamEvent::MessageStart {
                model, protocol, ..
            } => {
                if protocol.is_some() {
                    self.protocol = *protocol;
                }
                self.model = label(model);
            }
            StreamEvent::ServiceTier { service_tier } => {
                self.service_tier = service_tier.as_ref().map(|tier| tier.text().to_owned());
            }
            StreamEvent::MessageStop { .. } => {
                self.complete = true;
                self.end = Some(StreamEnd::Complete);
            }
            StreamEvent::Usage { usage } | StreamEvent::UsageUpdate { usage } => {
                if let Some(speed) = usage.reported_speed().and_then(label) {
                    self.speed = Some(speed);
                }
                if matches!(event, StreamEvent::Usage { .. }) {
                    self.usage = usage.counters_only();
                } else {
                    self.usage.apply_counters(usage);
                }
            }
            StreamEvent::Error { error } => self.failed(error.kind),
            _ => {}
        }
    }

    const fn failed(&mut self, kind: ApiErrorKind) {
        self.error = Some(kind);
        self.end = Some(match kind {
            ApiErrorKind::Interrupted => StreamEnd::UpstreamTruncated,
            ApiErrorKind::BadResponse => StreamEnd::ObservationIncomplete,
            _ => StreamEnd::ProviderError,
        });
    }

    fn apply_accounting(&mut self, event: &mut RequestCompletion) {
        event.response_model = self.model.take();
        event.service_tier = self.speed.take().or_else(|| self.service_tier.take());
        event.usage = std::mem::take(&mut self.usage);
        event.time_to_first_token_ns = self.first_token_ns.or(event.time_to_first_token_ns);
        if event.streaming {
            event.stream_end = self.end.or(event.stream_end);
        }
    }

    fn apply(&mut self, event: &mut RequestCompletion) {
        self.apply_accounting(event);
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
            Block::Text(part) => !part.text().is_empty(),
            Block::Refusal(mpx_model::RefusalBlock { text, .. }) => !text.is_empty(),
            Block::Reasoning(block) => {
                let (text, summary) = block.content().parts();
                !text.is_empty() || summary.iter().any(|part| !part.text.is_empty())
            }
            Block::ToolCall(mpx_model::ToolCallBlock { arguments, .. }) => !arguments.is_trivial(),
            _ => false,
        },
        StreamEvent::BlockDelta {
            delta:
                BlockDelta::Text(text)
                | BlockDelta::Reasoning(text)
                | BlockDelta::SummaryPart { text, .. }
                | BlockDelta::Refusal(text)
                | BlockDelta::ToolArguments(text),
            ..
        } => !text.is_empty(),
        _ => false,
    }
}

#[derive(Debug, Clone)]
struct CapturedAttempt {
    state: RequestState,
    index: usize,
}

impl CapturedAttempt {
    fn edit(&self, edit: impl FnOnce(&mut RequestCompletion)) {
        self.state.edit(|state| {
            if let Some(attempt) = state.attempts.get_mut(self.index) {
                edit(&mut attempt.event);
            }
        });
    }
}

pub(crate) struct AttemptGuard {
    attempt: CapturedAttempt,
    started: Instant,
    raw: RawCapture,
    native: Option<Protocol>,
    streaming_upload: bool,
}

impl AttemptGuard {
    fn edit(&self, edit: impl FnOnce(&mut RequestCompletion)) {
        self.attempt.edit(edit);
    }

    pub(crate) fn attach(&self, request: &mut Request<Bytes>) {
        request.extensions_mut().insert(self.attempt.clone());
    }

    pub(crate) fn observe_request(&self, body: Body) -> Body {
        RawObserver::new(body, Some(&self.raw), Direction::Request).boxed()
    }

    pub(crate) fn observe_response<B: HttpBody<Data = Bytes>>(
        &self,
        response: Response<B>,
    ) -> Response<RawObserver<Pin<Box<B>>>> {
        self.edit(|event| {
            record_response_head(event, &response);
            event.http.version = http_version(response.version());
        });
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
        response: Response<crate::ResponseBody>,
        transcoder: &Transcoder,
    ) -> Response<crate::ResponseBody> {
        let (head, body) = response.into_parts();
        let body = match body {
            crate::ResponseBody::Model(ModelResponseBody::Complete(response)) => {
                self.edit(|event| record_buffered_response(event, &response));
                crate::ResponseBody::Model(ModelResponseBody::Complete(response))
            }
            crate::ResponseBody::Model(ModelResponseBody::Error(error)) => {
                self.error(&error);
                crate::ResponseBody::Model(ModelResponseBody::Error(error))
            }
            crate::ResponseBody::Model(ModelResponseBody::Stream(stream)) => {
                self.edit(|event| event.streaming = true);
                let mut observation = AttemptStream {
                    metadata: StreamMetadata::default(),
                    guard: self,
                };
                crate::ResponseBody::Model(ModelResponseBody::Stream(stream.observe(
                    move |event| {
                        observation
                            .metadata
                            .observe_result(event, observation.guard.started);
                    },
                )))
            }
            crate::ResponseBody::Passthrough(body) if !body.is_end_stream() => {
                let native = self.native_capture(transcoder, &head);
                crate::ResponseBody::Passthrough(
                    UpstreamBody {
                        inner: body,
                        attempt: self,
                        native,
                    }
                    .boxed(),
                )
            }
            other => {
                self.complete();
                other
            }
        };
        Response::from_parts(head, body)
    }

    fn native_capture(
        &self,
        transcoder: &Transcoder,
        head: &http::response::Parts,
    ) -> Option<NativeCapture> {
        if !head.status.is_success()
            || head
                .headers
                .get(header::CONTENT_ENCODING)
                .is_some_and(|value| value != "identity")
        {
            return None;
        }
        let mut response = Response::new(());
        *response.status_mut() = head.status;
        *response.version_mut() = head.version;
        response.headers_mut().clone_from(&head.headers);
        let limits = self
            .attempt
            .state
            .edit(|pending| pending.transcript_limits.clone());
        let decoding = NativeDecoding::new(
            transcoder.clone(),
            self.native?,
            response.into_parts().0,
            limits.reservation(),
        );
        if decoding.is_stream() {
            self.edit(|event| event.streaming = true);
        }
        Some(NativeCapture {
            decoding: Some(SyncWrapper::new(decoding)),
            metadata: StreamMetadata::default(),
            response: None,
        })
    }
}

struct UpstreamBody {
    inner: Body,
    attempt: AttemptGuard,
    native: Option<NativeCapture>,
}

struct NativeCapture {
    decoding: Option<SyncWrapper<NativeDecoding>>,
    metadata: StreamMetadata,
    response: Option<CapturedResponse>,
}

impl NativeCapture {
    fn push(&mut self, bytes: Bytes, started: Instant) -> bool {
        self.decoding.as_mut().is_some_and(|decoding| {
            decoding
                .get_mut()
                .push(bytes, |event| self.metadata.observe(event, started))
        })
    }

    /// Finish once, recording final events in the transcript even after an early EOF.
    fn finish(&mut self, complete: bool, eof: bool, started: Instant) {
        let Some(decoding) = self.decoding.take() else {
            return;
        };
        self.response = Some(decoding.into_inner().finish(
            complete,
            eof,
            Some((&mut self.metadata, started)),
        ));
    }
}

impl Drop for UpstreamBody {
    fn drop(&mut self) {
        if let Some(native) = &mut self.native {
            native.finish(false, false, self.attempt.started);
            let index = self.attempt.attempt.index;
            self.attempt.attempt.state.edit(|pending| {
                if let Some(response) = native.response.take() {
                    pending.native_response = Some((index, response));
                }
                if let Some(attempt) = pending.attempts.get_mut(index) {
                    attempt.usage_incomplete =
                        !native.metadata.complete || native.metadata.error.is_some();
                    native.metadata.apply_accounting(&mut attempt.event);
                    if let Some(kind) = native.metadata.error
                        && attempt.event.error.is_none()
                    {
                        // A native SSE error is a provider failure even though the
                        // byte-preserving HTTP response can finish normally with 200.
                        record_failure(&mut attempt.event, kind);
                        record_failure(&mut pending.log.event, kind);
                    }
                }
            });
        }
    }
}

impl HttpBody for UpstreamBody {
    type Data = Bytes;
    type Error = mpx_codec::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
        let result = Pin::new(&mut self.inner).poll_frame(cx);
        let complete = matches!(&result, Poll::Ready(None))
            || matches!(&result, Poll::Ready(Some(Ok(_)))) && self.inner.is_end_stream();
        let started = self.attempt.started;
        if let Some(native) = &mut self.native {
            let streaming = match &result {
                Poll::Ready(Some(Ok(frame))) => frame
                    .data_ref()
                    .is_some_and(|data| native.push(data.clone(), started)),
                _ => false,
            };
            if complete {
                native.finish(true, true, started);
            } else if let Poll::Ready(Some(Err(error))) = &result
                && error.to_api_error().kind == ApiErrorKind::Interrupted
            {
                // Upstream EOF mid-stream: flush the decoder so final events are kept.
                native.finish(false, true, started);
            }
            if streaming {
                self.attempt.edit(|event| event.streaming = true);
            }
        }
        if let Poll::Ready(Some(Err(error))) = &result {
            self.attempt.failure(error.to_api_error().kind);
        } else if complete {
            self.attempt.complete();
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
        self.attempt.state.edit(|pending| {
            let Some(attempt) = pending.attempts.get_mut(self.attempt.index) else {
                return;
            };
            finish_time(&mut attempt.event, self.started);
            finish_raw(
                &self.raw,
                &mut attempt.raw,
                &mut attempt.raw_omission,
                &mut pending.attempt_reservations,
            );
            if self.streaming_upload
                && let Some(protocol) = self.native
                && let Some(body) = attempt.raw.as_ref().and_then(|raw| raw.request.as_ref())
                && body.complete
            {
                let RequestUsageHints {
                    model,
                    service_tier,
                    cache_write,
                } = serde_json::from_slice(&body.bytes).map_or_else(
                    |_| RequestUsageHints::default(),
                    |json| mpx_codec::request_usage_hints(protocol, json),
                );
                attempt.event.model = model.filter(|value| valid_label(value));
                attempt.sent_tier = service_tier
                    .filter(|value| valid_label(value.text()))
                    .map(|tier| tier.text().to_owned());
                attempt.cache_write_hint = cache_write;
            }
        });
    }
}

fn new_event(
    trace: Option<TraceContext>,
    source: Option<LogSource>,
    http: HttpMetadata,
) -> RequestCompletion {
    RequestCompletion {
        http,
        trace,
        source,
        ..RequestCompletion::new(unix_ns(), 0, Outcome::Interrupted)
    }
}

fn request_head(
    method: &Method,
    uri: &Uri,
    headers: &HeaderMap,
    path: Option<&str>,
) -> HttpMetadata {
    let path = path.unwrap_or_else(|| uri.path());
    // Query parameters may carry credentials. Keep the path and any available
    // scheme and authority, without serializing the original request URI.
    let (url, host) = if let (Some(scheme), Some(authority)) = (uri.scheme_str(), uri.authority()) {
        let authority = authority_without_userinfo(authority);
        (Some(format!("{scheme}://{authority}{path}")), None)
    } else {
        let host = headers
            .get(header::HOST)
            .filter(|value| !value.is_sensitive())
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.parse::<Authority>().ok())
            .map(|host| authority_without_userinfo(&host).to_owned());
        ((!path.is_empty()).then(|| path.to_owned()), host)
    };
    let mut http = HttpMetadata {
        method: Some(method.as_str().to_owned()),
        url,
        host,
        ..HttpMetadata::default()
    };
    record_request_headers(&mut http, headers);
    http
}

fn record_request_headers(http: &mut HttpMetadata, headers: &HeaderMap) {
    http.request_content_types = content_types(headers);
    http.user_agent = headers
        .get(header::USER_AGENT)
        .filter(|value| !value.is_sensitive())
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    http.request_headers = Some(capture_headers(headers));
}

fn authority_without_userinfo(authority: &Authority) -> &str {
    let authority = authority.as_str();
    authority
        .rsplit_once('@')
        .map_or(authority, |(_, host)| host)
}

fn http_version(version: Version) -> Option<String> {
    let version = match version {
        Version::HTTP_09 => "0.9",
        Version::HTTP_10 => "1.0",
        Version::HTTP_11 => "1.1",
        Version::HTTP_2 => "2",
        Version::HTTP_3 => "3",
        _ => return None,
    };
    Some(version.into())
}

fn content_types(headers: &HeaderMap) -> Vec<String> {
    headers
        .get_all(header::CONTENT_TYPE)
        .iter()
        .filter(|value| !value.is_sensitive())
        .filter_map(|value| value.to_str().ok())
        .map(str::to_owned)
        .collect()
}

fn capture_headers(headers: &HeaderMap) -> Vec<HttpHeader> {
    headers
        .iter()
        .map(|(name, value)| {
            let name = name.as_str();
            let redact = value.is_sensitive()
                || matches!(
                    name,
                    "authorization"
                        | "proxy-authorization"
                        | "cookie"
                        | "set-cookie"
                        | "x-api-key"
                        | "api-key"
                        | "x-goog-api-key"
                        | "x-auth-token"
                );
            HttpHeader {
                name: name.to_owned(),
                value: if redact {
                    "[redacted]".to_owned()
                } else {
                    value.as_bytes().iter().copied().map(char::from).collect()
                },
            }
        })
        .collect()
}

/// Records the response status and content type, keeping any error already observed.
fn record_response_head<B>(event: &mut RequestCompletion, response: &Response<B>) {
    let status = response.status();
    event.http.response_content_types = content_types(response.headers());
    event.http.response_headers = Some(capture_headers(response.headers()));
    event.http.status = Some(status.as_u16());
    if status.is_client_error() || status.is_server_error() {
        event.outcome = Outcome::Error;
        event
            .error
            .get_or_insert_with(|| mpx_codec::error_kind(status).as_str().into());
        if event.streaming {
            event.stream_end.get_or_insert(StreamEnd::ProviderError);
        }
    }
}

fn record_failure(event: &mut RequestCompletion, kind: ApiErrorKind) {
    event.error = Some(kind.as_str().into());
    event.outcome = Outcome::Error;
    if event.streaming && kind == ApiErrorKind::Interrupted {
        event.stream_end = Some(StreamEnd::UpstreamTruncated);
    }
}

fn finish_time(event: &mut RequestCompletion, started: Instant) {
    event.observed_at = unix_ns();
    event.duration_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    if event.outcome == Outcome::Complete
        && let Some(output) = event.usage.output_tokens.filter(|output| *output > 1)
        && let Some(first_token) = event.time_to_first_token_ns
        && let Some(window) = event.duration_ns.checked_sub(first_token)
    {
        event.time_per_output_token_ns = Some(window / (output - 1));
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

fn normalized_session(session_id: Option<&str>) -> Option<&str> {
    session_id.map(str::trim).filter(|id| !id.is_empty())
}

/// The session used for agent observation: the explicit session id, else the conversation key's.
fn observed_session<'a>(
    session_id: Option<&'a str>,
    conversation: Option<&'a ConversationKey>,
) -> Option<&'a str> {
    session_id.or_else(|| conversation.map(|key| key.conversation.as_str()))
}

fn label(value: &str) -> Option<String> {
    valid_label(value).then(|| value.to_owned())
}

fn valid_label(value: &str) -> bool {
    value.len() <= 512
        && !value.is_empty()
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"./_:-".contains(&byte))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headers_keep_repeated_values_and_redact_credentials() {
        let mut headers = HeaderMap::new();
        headers.append("x-repeat", http::HeaderValue::from_static("first"));
        headers.append("x-repeat", http::HeaderValue::from_static("second"));
        headers.insert(
            header::AUTHORIZATION,
            http::HeaderValue::from_static("test-token"),
        );
        headers.insert(
            header::SET_COOKIE,
            http::HeaderValue::from_static("session=test"),
        );
        let mut sensitive = http::HeaderValue::from_static("test-secret");
        sensitive.set_sensitive(true);
        headers.insert("x-custom-secret", sensitive);
        headers.insert("x-octets", http::HeaderValue::from_bytes(&[0xff]).unwrap());

        let captured = capture_headers(&headers);
        let values = |name| {
            captured
                .iter()
                .filter(|header| header.name == name)
                .map(|header| header.value.as_str())
                .collect::<Vec<_>>()
        };
        assert_eq!(values("x-repeat"), ["first", "second"]);
        assert_eq!(values("x-octets"), ["ÿ"]);
        for name in ["authorization", "set-cookie", "x-custom-secret"] {
            assert_eq!(values(name), ["[redacted]"]);
        }
    }

    #[test]
    fn request_url_capture_omits_query_strings_and_user_info() {
        let mut headers = HeaderMap::new();
        headers.insert(header::HOST, http::HeaderValue::from_static("[::1]:8080"));
        let http = request_head(
            &Method::POST,
            &"/v1/messages?key=fixture-only".parse().unwrap(),
            &headers,
            None,
        );
        assert_eq!(http.method.as_deref(), Some("POST"));
        assert_eq!(http.url.as_deref(), Some("/v1/messages"));
        assert_eq!(http.host.as_deref(), Some("[::1]:8080"));

        let upstream = request_head(
            &Method::POST,
            &"https://user:pass@example.test:8443/v1/responses?key=fixture-only"
                .parse()
                .unwrap(),
            &HeaderMap::new(),
            None,
        );
        assert_eq!(
            upstream.url.as_deref(),
            Some("https://example.test:8443/v1/responses"),
        );
    }
}
