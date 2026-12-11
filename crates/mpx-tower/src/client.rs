use crate::transport::{Body, UpstreamBody, is_passthrough_request};
use std::{
    collections::HashMap,
    future::poll_fn,
    sync::Arc,
    task::{Context, Poll},
    time::{Duration, SystemTime},
};

use async_stream::stream as async_stream;
use futures_util::{StreamExt, TryStreamExt};
use http::{Request as HttpRequest, Response as HttpResponse, StatusCode, header};
use tower_layer::Layer;
use tower_service::Service;

use mpx_protocol::{
    ApiError, ApiErrorKind, EventStream, ModelRequest, ModelResponse, ModelResponseBody,
    ResponseAccumulator, StreamEvent, Translator, Usage, adapter::ProtocolAdapter,
};

use crate::{BoxError, ResponseBody, ServiceError, Upstream, UpstreamService, upstream::ResponseFuture};

const INITIAL_RETRY_DELAY: Duration = Duration::from_millis(250);
const MAX_RETRY_DELAY: Duration = Duration::from_secs(60);

/// Retry, continuation, and streaming timeouts shared by [`ClientLayer`] and [`Client`].
///
/// Supply this to [`ClientLayer::with_config`].
/// Defaults to two retries, four continuations, and a three-second
/// wait for the first stream event.
#[derive(Debug, Clone, Copy)]
pub struct ClientConfig {
    /// Total retries shared across continuation requests. Zero disables retries.
    pub retry_limit: usize,
    /// Maximum number of follow-up requests after a paused turn.
    /// When the limit is reached, the caller receives the remaining pause.
    pub continuation_limit: usize,
    /// How long to wait for the first content event of a stream before returning
    /// response headers and committing to the stream.
    pub first_event_timeout: Duration,
    /// Whether to retry a reply that ended normally with no text, no tool calls,
    /// and no counted visible output tokens (see [`ModelResponse::is_empty_reply`]).
    /// Off by default.
    pub retry_empty_replies: bool,
}

impl Default for ClientConfig {
    fn default() -> Self {
        Self {
            retry_limit: 2,
            continuation_limit: 4,
            first_event_timeout: Duration::from_secs(3),
            retry_empty_replies: false,
        }
    }
}

/// A Tower model client that retries transient upstream responses and continues paused turns.
///
/// The client uses an injected HTTP transport and keeps retries and continuations on the
/// selected upstream. It retries HTTP 408, 429, and 5xx responses, as well as transient
/// SSE errors and interrupted streams before any content event (see
/// [`StreamEvent::is_content`]) is sent; events before the content are held back and
/// replayed. It can also retry once after the upstream protocol repairs an HTTP
/// 400 rejection, using the same retry budget. A stream whose first content
/// event takes longer than the first-event timeout
/// (three seconds by default) is committed to without retrying, so response headers are
/// not held back. A valid `Retry-After` or `retry-after-ms` sets the
/// delay, otherwise a decoded provider retry hint is used if present. If the delay
/// exceeds 60 seconds, the response is returned to the caller. A 429 that reports
/// exhausted quota, credit, or billing is returned without retrying. Other retries use
/// exponential backoff. Transport failures and native passthrough requests go directly to the
/// caller.
///
/// The client resumes paused Anthropic turns with assistant history and Gemini turns
/// with the provider's continuation token. It returns one response with combined usage.
#[derive(Debug, Clone)]
pub struct Client<C> {
    upstream: UpstreamService<C>,
    config: ClientConfig,
}

/// Tower layer that constructs a [`Client`] around an HTTP transport.
#[derive(Debug, Clone)]
pub struct ClientLayer {
    translator: Translator,
    default_upstream: Option<Upstream>,
    config: ClientConfig,
}

impl ClientLayer {
    /// Creates a layer with the default translator, two retries, and four continuations.
    #[must_use]
    pub fn new() -> Self {
        Self {
            translator: Translator::default(),
            default_upstream: None,
            config: ClientConfig::default(),
        }
    }

    /// Sets the translator used to encode upstream requests and decode responses.
    #[must_use]
    pub fn with_translator(mut self, translator: Translator) -> Self {
        self.translator = translator;
        self
    }

    /// Sets the upstream used when a request has no [`Upstream`] extension.
    #[must_use]
    pub fn default_upstream(mut self, upstream: Upstream) -> Self {
        self.default_upstream = Some(upstream);
        self
    }

    /// Sets the retry, continuation, and timeout configuration.
    #[must_use]
    pub const fn with_config(mut self, config: ClientConfig) -> Self {
        self.config = config;
        self
    }
}

impl Default for ClientLayer {
    fn default() -> Self {
        Self::new()
    }
}

impl<C> Layer<C> for ClientLayer {
    type Service = Client<C>;

    fn layer(&self, transport: C) -> Self::Service {
        let mut upstream = UpstreamService::new(transport, self.translator.clone());
        if let Some(default) = &self.default_upstream {
            upstream = upstream.default_upstream(default.clone());
        }
        Client {
            upstream,
            config: self.config,
        }
    }
}

impl<C> Client<C> {
    /// Creates a client with the built-in adapters, two retries, and four continuations.
    ///
    /// Requests must carry an [`Upstream`] extension. Use [`ClientLayer`] to configure
    /// a default upstream or customize translation and recovery.
    #[must_use]
    pub fn new(transport: C) -> Self {
        ClientLayer::new().layer(transport)
    }
}

impl<C, B> Service<HttpRequest<ModelRequest>> for Client<C>
where
    C: Service<HttpRequest<Body>, Response = HttpResponse<B>> + Clone + Send + 'static,
    C::Future: Send + 'static,
    C::Error: Into<BoxError>,
    B: UpstreamBody,
{
    type Response = HttpResponse<ResponseBody>;
    type Error = ServiceError;
    type Future = ResponseFuture;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.upstream.poll_ready(cx)
    }

    fn call(&mut self, mut request: HttpRequest<ModelRequest>) -> Self::Future {
        if is_passthrough_request(&request)
            || self
                .upstream
                .upstream_for(&request)
                .is_some_and(|upstream| upstream.protocol.is_none())
        {
            return self.upstream.call(request);
        }
        let config = self.config;
        let continuation_adapter = (config.continuation_limit > 0)
            .then(|| self.upstream.continuation_adapter(&request))
            .flatten();
        if config.retry_limit == 0 && continuation_adapter.is_none() {
            return self.upstream.call(request);
        }
        if config.retry_limit > 0 {
            self.upstream.apply_cached_repair(&mut request);
        }
        let first = self.upstream.dispatch(&request);
        let mut exchange = Exchange {
            upstream: self.upstream.clone(),
            request,
            retries: config.retry_limit,
            repaired_request: false,
            continuation_adapter,
            continuations: config.continuation_limit,
            retry_delay: INITIAL_RETRY_DELAY,
            first_event_timeout: config.first_event_timeout,
            retry_empty_replies: config.retry_empty_replies,
        };
        Box::pin(async move {
            let response = exchange.receive(first).await?;
            if exchange.continuation_adapter.is_none() {
                return Ok(response);
            }
            let (parts, body) = response.into_parts();
            match body {
                ResponseBody::Model(ModelResponseBody::Complete(complete)) => {
                    exchange
                        .continue_buffered(HttpResponse::from_parts(
                            parts,
                            ResponseBody::Model(ModelResponseBody::Complete(complete)),
                        ))
                        .await
                }
                ResponseBody::Model(ModelResponseBody::Stream(events)) => {
                    let events = exchange.continue_stream(events);
                    Ok(HttpResponse::from_parts(
                        parts,
                        ResponseBody::Model(ModelResponseBody::Stream(events)),
                    ))
                }
                body => Ok(HttpResponse::from_parts(parts, body)),
            }
        })
    }
}

struct Exchange<C> {
    upstream: UpstreamService<C>,
    request: HttpRequest<ModelRequest>,
    retries: usize,
    repaired_request: bool,
    continuation_adapter: Option<Arc<dyn ProtocolAdapter>>,
    continuations: usize,
    retry_delay: Duration,
    first_event_timeout: Duration,
    retry_empty_replies: bool,
}

impl<C, B> Exchange<C>
where
    C: Service<HttpRequest<Body>, Response = HttpResponse<B>> + Clone + Send + 'static,
    C::Future: Send + 'static,
    C::Error: Into<BoxError>,
    B: UpstreamBody,
{
    async fn dispatch(&mut self) -> Result<ResponseFuture, ServiceError> {
        poll_fn(|cx| self.upstream.poll_ready(cx)).await?;
        Ok(self.upstream.dispatch(&self.request))
    }

    async fn receive(
        &mut self,
        mut attempt: ResponseFuture,
    ) -> Result<HttpResponse<ResponseBody>, ServiceError> {
        loop {
            let mut response = match attempt.await {
                // A body cut while it was collected reached no one.
                Err(ServiceError::UpstreamResponse(mpx_protocol::Error::Interrupted {
                    ..
                })) if self.retries > 0 => {
                    self.retries -= 1;
                    attempt = self.dispatch().await?;
                    continue;
                }
                response => response?,
            };
            if self.retries == 0 {
                return Ok(response);
            }
            let status = response.status();
            if status == StatusCode::BAD_REQUEST
                && !self.repaired_request
                && self.upstream.prepare_retry(&mut self.request, &response)
            {
                self.repaired_request = true;
                self.retries -= 1;
                drop(response);
                attempt = self.dispatch().await?;
                continue;
            }
            let retry = match response.body_mut() {
                ResponseBody::Model(ModelResponseBody::Error(error)) => ((status.is_server_error()
                    || matches!(
                        status,
                        StatusCode::REQUEST_TIMEOUT | StatusCode::TOO_MANY_REQUESTS
                    ))
                    && !quota_exhausted(error))
                .then_some(Retry {
                    provider_delay: error.retry_after,
                }),
                ResponseBody::Model(ModelResponseBody::Stream(events)) => {
                    retryable_before_content(
                        events,
                        self.first_event_timeout,
                        self.retry_empty_replies,
                    )
                    .await
                }
                ResponseBody::Model(ModelResponseBody::Complete(reply)) => {
                    (self.retry_empty_replies && reply.is_empty_reply()).then(Retry::default)
                }
                _ => None,
            };
            let Some(retry) = retry else {
                return Ok(response);
            };
            let delay = retry_after(response.headers())
                .or(retry.provider_delay)
                .unwrap_or(self.retry_delay);
            if delay > MAX_RETRY_DELAY {
                return Ok(response);
            }
            drop(response);
            self.retries -= 1;
            self.retry_delay = (self.retry_delay * 2).min(MAX_RETRY_DELAY);
            if !delay.is_zero() {
                futures_timer::Delay::new(delay).await;
            }
            attempt = self.dispatch().await?;
        }
    }

    fn prepare_continuation(&mut self, paused: &ModelResponse) -> bool {
        if self.continuations > 0
            && let Some(adapter) = &self.continuation_adapter
            && adapter.prepare_continuation(self.request.body_mut(), paused)
        {
            self.continuations -= 1;
            return true;
        }
        false
    }

    async fn resume(&mut self) -> Result<HttpResponse<ResponseBody>, ServiceError> {
        let attempt = self.dispatch().await?;
        self.receive(attempt).await
    }

    async fn continue_buffered(
        mut self,
        mut response: HttpResponse<ResponseBody>,
    ) -> Result<HttpResponse<ResponseBody>, ServiceError> {
        let mut merged: Option<ModelResponse> = None;
        let use_final_id = self
            .continuation_adapter
            .as_deref()
            .is_some_and(ProtocolAdapter::continuation_uses_final_id);
        loop {
            let (parts, body) = response.into_parts();
            let current = match body {
                ResponseBody::Model(ModelResponseBody::Complete(response)) => response,
                ResponseBody::Model(ModelResponseBody::Stream(mut events)) => {
                    let mut segment = ResponseAccumulator::new();
                    while let Some(event) = events
                        .try_next()
                        .await
                        .map_err(ServiceError::UpstreamResponse)?
                    {
                        segment.push(event);
                    }
                    if let Some(error) = segment.error().cloned() {
                        let status = error.http_status();
                        let mut response = HttpResponse::from_parts(
                            parts,
                            ResponseBody::Model(ModelResponseBody::Error(error)),
                        );
                        *response.status_mut() = status;
                        return Ok(response);
                    }
                    segment.finish()
                }
                body => return Ok(HttpResponse::from_parts(parts, body)),
            };
            let next = if self.prepare_continuation(&current) {
                Some(self.resume().await?)
            } else {
                None
            };
            let combined = match merged.take() {
                Some(mut combined) => {
                    if use_final_id && !current.id.is_empty() {
                        combined.id = current.id;
                    }
                    let offset = combined.content.len();
                    combined.logprobs.extend(
                        current
                            .logprobs
                            .into_iter()
                            .map(|(index, scores)| (offset + index, scores)),
                    );
                    combined.content.extend(current.content);
                    combined.usage.add_segment(&current.usage);
                    combined.service_tier = current.service_tier;
                    combined.stop_reason = current.stop_reason;
                    combined.extensions = current.extensions;
                    combined
                }
                None => current,
            };
            if let Some(next) = next {
                merged = Some(combined);
                response = next;
            } else {
                let response = HttpResponse::from_parts(
                    parts,
                    ResponseBody::Model(ModelResponseBody::Complete(combined)),
                );
                return Ok(response);
            }
        }
    }

    async fn resume_stream(&mut self) -> Result<EventStream, ApiError> {
        let response = self.resume().await.map_err(|error| error.to_api_error())?;
        match response.into_body() {
            ResponseBody::Model(ModelResponseBody::Stream(events)) => Ok(events),
            ResponseBody::Model(ModelResponseBody::Complete(response)) => {
                Ok(EventStream::from_events(response.into_stream_events()))
            }
            ResponseBody::Model(ModelResponseBody::Error(error)) => Err(error),
            _ => Err(ApiError::new(
                ApiErrorKind::BadResponse,
                "expected a continuation response",
            )),
        }
    }

    #[allow(clippy::too_many_lines)]
    fn continue_stream(mut self, mut events: EventStream) -> EventStream {
        EventStream::from_stream(async_stream! {
            let mut next_index = 0;
            let mut started = false;
            let mut has_service_tier = false;
            let mut usage = Usage::default();
            let adapter = self.continuation_adapter.as_deref();
            let token_field = adapter.and_then(ProtocolAdapter::continuation_token_field);
            let use_final_id = adapter.is_some_and(ProtocolAdapter::continuation_uses_final_id);
            let rewrite_metadata = token_field.is_some() || use_final_id;
            let mut response_id = String::new();
            loop {
                let mut indices = HashMap::new();
                let mut segment = (self.continuations > 0 || rewrite_metadata)
                    .then(ResponseAccumulator::new);
                let mut segment_usage = Usage::default();
                loop {
                    let mut event = match events.next().await {
                        Some(Ok(event)) => event,
                        Some(Err(error)) => {
                            yield Err(error);
                            return;
                        }
                        None => return,
                    };
                    if let Some(segment) = &mut segment {
                        accumulate_segment_event(segment, &event, token_field.is_some());
                    }
                    match &mut event {
                        StreamEvent::UsageUpdate { usage } => {
                            segment_usage.apply_update(usage);
                            continue;
                        }
                        StreamEvent::Usage { usage } => {
                            segment_usage.clone_from(usage);
                            continue;
                        }
                        StreamEvent::MessageStart { .. } if started => {
                            if std::mem::take(&mut has_service_tier) {
                                yield Ok(StreamEvent::ServiceTier { service_tier: None });
                            }
                            continue;
                        }
                        StreamEvent::MessageStart {
                            id,
                            protocol,
                            extensions,
                            ..
                        } => {
                            started = true;
                            response_id.clone_from(id);
                            if let Some(field) = token_field
                                && let Some(protocol) = *protocol
                            {
                                extensions.remove_wire_field(protocol, field);
                            }
                        }
                        StreamEvent::ServiceTier { service_tier } => {
                            has_service_tier = service_tier.is_some();
                        }
                        StreamEvent::ResponseMetadata { .. } if rewrite_metadata => continue,
                        StreamEvent::ResponseId { .. } if use_final_id => continue,
                        StreamEvent::BlockStart { index, .. }
                        | StreamEvent::BlockDelta { index, .. }
                        | StreamEvent::BlockStop { index } => {
                            *index = *indices.entry(*index).or_insert_with(|| {
                                let index = next_index;
                                next_index += 1;
                                index
                            });
                        }
                        StreamEvent::MessageStop { .. } => {
                            let current = segment.take().map(ResponseAccumulator::finish);
                            usage.add_segment(&segment_usage);
                            if let Some(current) = &current
                                && self.prepare_continuation(current)
                            {
                                break;
                            }
                            if rewrite_metadata && let Some(current) = current {
                                for event in final_segment_metadata(current, use_final_id, &response_id) {
                                    yield Ok(event);
                                }
                            }
                            yield Ok(StreamEvent::Usage { usage });
                            yield Ok(event);
                            return;
                        }
                        StreamEvent::Error { .. } => {
                            yield Ok(event);
                            return;
                        }
                        _ => {}
                    }
                    yield Ok(event);
                }
                drop(events);
                match self.resume_stream().await {
                    Ok(next) => events = next,
                    Err(error) => {
                        yield Ok(StreamEvent::Error {
                            error: Box::new(error),
                        });
                        return;
                    }
                }
            }
        })
    }
}

// Token-based continuations only need response metadata, not buffered content.
fn accumulate_segment_event(
    segment: &mut ResponseAccumulator,
    event: &StreamEvent,
    metadata_only: bool,
) {
    if !metadata_only
        || matches!(
            event,
            StreamEvent::MessageStart { .. }
                | StreamEvent::ResponseMetadata { .. }
                | StreamEvent::ResponseId { .. }
                | StreamEvent::ServiceTier { .. }
                | StreamEvent::MessageStop { .. }
        )
    {
        segment.push_ref(event);
    }
}

fn final_segment_metadata(
    response: ModelResponse,
    use_final_id: bool,
    initial_id: &str,
) -> impl Iterator<Item = StreamEvent> {
    let id = (use_final_id && !response.id.is_empty() && response.id != initial_id)
        .then_some(StreamEvent::ResponseId { id: response.id });
    let metadata = (!response.extensions.is_empty()).then_some(StreamEvent::ResponseMetadata {
        extensions: response.extensions,
    });
    id.into_iter().chain(metadata)
}

#[derive(Default)]
struct Retry {
    provider_delay: Option<Duration>,
}

/// Waits up to `timeout` for the first content event and returns a retry
/// decision if the stream failed transiently before it or, when `empty_replies`
/// is set, ended as an empty, uncounted reply. Events read ahead are replayed.
/// On timeout the stream is committed to: its headers are returned at once
/// and no retry happens.
async fn retryable_before_content(
    events: &mut EventStream,
    timeout: Duration,
    empty_replies: bool,
) -> Option<Retry> {
    let retryable = events.inspect_until_content(|held| match held.last() {
        Some(Ok(StreamEvent::Error { error })) => {
            (retryable_stream_error(error) && !quota_exhausted(error)).then_some(Retry {
                provider_delay: error.retry_after,
            })
        }
        Some(Ok(StreamEvent::MessageStop { .. })) if empty_replies => {
            let mut reply = ResponseAccumulator::new();
            reply.extend(held.iter().filter_map(|item| item.as_ref().ok()).cloned());
            reply.is_empty_reply().then(Retry::default)
        }
        _ => None,
    });
    match futures_util::future::select(
        std::pin::pin!(retryable),
        futures_timer::Delay::new(timeout),
    )
    .await
    {
        futures_util::future::Either::Left((retryable, _)) => retryable,
        futures_util::future::Either::Right(_) => None,
    }
}

fn retryable_stream_error(error: &ApiError) -> bool {
    match error.kind {
        ApiErrorKind::RateLimit
        | ApiErrorKind::Overloaded
        | ApiErrorKind::Timeout
        | ApiErrorKind::Interrupted => true,
        ApiErrorKind::Upstream => matches!(
            error.code.as_deref(),
            Some(
                "api_error"
                    | "server_error"
                    | "internal_error"
                    | "INTERNAL"
                    | "rate_limit_exceeded"
            )
        ),
        _ => false,
    }
}

/// Returns whether an error reports exhausted quota, credit, or billing,
/// which retrying cannot fix, rather than a short rate limit.
fn quota_exhausted(error: &ApiError) -> bool {
    const SPENT: [&str; 9] = [
        "insufficient_quota",
        "insufficient quota",
        "billing",
        "credit",
        "insufficient balance",
        "insufficient_balance",
        "payment required",
        "exceeded your current quota",
        "budget has been exceeded",
    ];
    let text = format!(
        "{} {}",
        error.code.as_deref().unwrap_or_default(),
        error.message
    )
    .to_ascii_lowercase();
    if SPENT.iter().any(|needle| text.contains(needle)) {
        return true;
    }
    // A per-minute or per-second quota is a rate limit that clears shortly.
    let short_window = [
        "per minute",
        "per second",
        "per_minute",
        "per_second",
        "rpm",
        "tpm",
    ]
    .iter()
    .any(|needle| text.contains(needle));
    (text.contains("quota exceeded") || text.contains("quota exhausted")) && !short_window
}

/// Parses `retry-after-ms`, or `Retry-After` as seconds (fractional allowed)
/// or an HTTP date.
fn retry_after(headers: &http::HeaderMap) -> Option<Duration> {
    let header_str = |name| {
        headers
            .get(name)
            .and_then(|value| value.to_str().ok())
            .map(str::trim)
    };
    let duration = |seconds: f64| {
        (seconds.is_finite() && seconds >= 0.0)
            .then(|| Duration::try_from_secs_f64(seconds).unwrap_or(Duration::MAX))
    };
    if let Some(millis) = header_str("retry-after-ms").and_then(|value| value.parse::<f64>().ok())
        && let Some(delay) = duration(millis / 1000.0)
    {
        return Some(delay);
    }
    let value = header_str(header::RETRY_AFTER.as_str())?;
    if let Ok(seconds) = value.parse::<f64>() {
        return duration(seconds);
    }
    let time = httpdate::parse_http_date(value).ok()?;
    Some(time.duration_since(SystemTime::now()).unwrap_or_default())
}
