use std::{
    fmt,
    future::Future,
    pin::Pin,
    sync::{Arc, Mutex, PoisonError},
    task::{Context, Poll},
};

use bytes::Bytes;
use http::Uri;
use tower_service::Service;

use http_body_util::{BodyExt, Full};
use mpx_protocol::{
    Body, BoxError, Error, ModelRequest, ModelResponseBody, PreparedRequest, Protocol,
    ReplyTranslator, ResponseId, Translator, UpstreamBody, UpstreamScope, adapter::ProtocolAdapter,
};

use crate::ServiceError;

pub(crate) type ResponseFuture =
    Pin<Box<dyn Future<Output = Result<http::Response<ModelResponseBody>, ServiceError>> + Send>>;

enum Dispatch {
    Upstream(
        http::Request<Bytes>,
        ReplyTranslator,
        Protocol,
        Option<Body>,
    ),
    Local(http::Response<ModelResponseBody>),
}

#[derive(Clone)]
pub(crate) struct NativeUpload(Arc<Mutex<Option<Body>>>);

impl NativeUpload {
    pub(crate) fn new(body: Body) -> Self {
        Self(Arc::new(Mutex::new(Some(body))))
    }

    fn take(&self) -> Result<Body, ServiceError> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
            .ok_or_else(|| {
                Error::Internal {
                    message: "native upload has already been dispatched".into(),
                }
                .into()
            })
    }
}

/// A selected upstream protocol and base URI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Upstream {
    /// Protocol used to encode requests and decode responses.
    pub protocol: Protocol,
    /// Base URI supplying scheme, authority, and an optional path prefix.
    pub base_uri: Uri,
}

impl Upstream {
    /// Creates an upstream target.
    #[must_use]
    pub const fn new(protocol: Protocol, base_uri: Uri) -> Self {
        Self { protocol, base_uri }
    }

    fn apply(&self, uri: &mut Uri) -> Result<(), ServiceError> {
        if self.base_uri.query().is_some() {
            return Err(ServiceError::InvalidUpstreamUri(
                "base URI must not contain a query".to_owned(),
            ));
        }
        let mut parts = self.base_uri.clone().into_parts();
        let prefix = self.base_uri.path().trim_end_matches('/');
        let suffix = uri
            .path_and_query()
            .map_or("/", http::uri::PathAndQuery::as_str);
        let path = if prefix.is_empty() {
            suffix.to_owned()
        } else {
            format!("{prefix}{suffix}")
        };
        parts.path_and_query = Some(path.parse().map_err(|error: http::uri::InvalidUri| {
            ServiceError::InvalidUpstreamUri(error.to_string())
        })?);
        *uri = Uri::from_parts(parts)
            .map_err(|error| ServiceError::InvalidUpstreamUri(error.to_string()))?;
        Ok(())
    }
}

/// Stable provider/account identity attached by host routing middleware.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpstreamIdentity(pub String);

/// A provider resource authorized for reuse by the current caller.
///
/// Hosts attach this extension after consulting their provider-resource registry.
/// The response ID, selected upstream, and account identity must all match.
#[derive(Debug, Clone)]
pub struct ContinuationOrigin {
    /// Provider-issued response ID.
    pub response_id: ResponseId,
    /// Upstream on which the response was created.
    pub upstream: Upstream,
    /// Account identity on which the response was created.
    pub identity: UpstreamIdentity,
}

fn validate_origin(
    request: &http::Request<ModelRequest>,
    upstream: &Upstream,
) -> mpx_protocol::Result<()> {
    let Some(continuation) = request.body().continuation.as_ref() else {
        return Ok(());
    };
    if upstream.protocol != Protocol::Responses {
        return Ok(());
    }
    let extensions = request.extensions();
    if extensions
        .get::<ContinuationOrigin>()
        .is_some_and(|origin| {
            origin.upstream == *upstream
                && origin.response_id == continuation.previous_response_id
                && extensions.get::<UpstreamIdentity>() == Some(&origin.identity)
                && !origin.identity.0.is_empty()
        })
    {
        return Ok(());
    }
    Err(Error::InvalidRequest {
        protocol: upstream.protocol,
        message: "previous_response_id has no authorized origin on the selected provider account"
            .to_owned(),
    })
}

/// A [`crate::ModelService`] that dispatches through an injected HTTP transport.
#[derive(Debug, Clone)]
pub struct UpstreamService<C> {
    transport: C,
    translator: Translator,
    default_upstream: Option<Upstream>,
}

impl<C> UpstreamService<C> {
    /// Creates a service with no implicit upstream.
    ///
    /// Requests must then carry an [`Upstream`] extension.
    #[must_use]
    pub const fn new(transport: C, translator: Translator) -> Self {
        Self {
            transport,
            translator,
            default_upstream: None,
        }
    }

    /// Sets the upstream used when a request has no [`Upstream`] extension.
    #[must_use]
    pub fn default_upstream(mut self, upstream: Upstream) -> Self {
        self.default_upstream = Some(upstream);
        self
    }

    pub(crate) fn upstream_for<'a>(
        &'a self,
        request: &'a http::Request<ModelRequest>,
    ) -> Option<&'a Upstream> {
        request
            .extensions()
            .get::<Upstream>()
            .or(self.default_upstream.as_ref())
    }

    pub(crate) fn continuation_adapter(
        &self,
        request: &http::Request<ModelRequest>,
    ) -> Option<Arc<dyn ProtocolAdapter>> {
        let protocol = self.upstream_for(request)?.protocol;
        let adapter = self.translator.adapter(protocol)?;
        adapter.capabilities().pause_turn.then_some(adapter)
    }

    pub(crate) fn prepare_retry(
        &self,
        request: &mut http::Request<ModelRequest>,
        response: &http::Response<ModelResponseBody>,
    ) -> bool {
        self.scope_for(request).is_some_and(|upstream| {
            if self
                .translator
                .prepare_cache_retry(request, &upstream, response)
            {
                return true;
            }
            let ModelResponseBody::Error(error) = response.body() else {
                return false;
            };
            self.translator
                .prepare_retry_for_upstream(request, &upstream, response.status(), error)
        })
    }

    pub(crate) fn apply_cached_repair(&self, request: &mut http::Request<ModelRequest>) {
        if let Some(upstream) = self.scope_for(request) {
            self.translator.apply_cached_repair(request, &upstream);
        }
    }

    fn scope_for(&self, request: &http::Request<ModelRequest>) -> Option<UpstreamScope> {
        self.upstream_for(request)
            .map(|upstream| Self::scope(upstream, request))
    }

    fn scope(upstream: &Upstream, request: &http::Request<ModelRequest>) -> UpstreamScope {
        UpstreamScope {
            protocol: upstream.protocol,
            base_uri: upstream.base_uri.clone(),
            account_id: request
                .extensions()
                .get::<UpstreamIdentity>()
                .map(|identity| identity.0.clone()),
        }
    }

    /// Encodes the request for its upstream, or answers it locally.
    fn prepare(&self, request: &http::Request<ModelRequest>) -> Result<Dispatch, ServiceError> {
        let upstream = self
            .upstream_for(request)
            .ok_or(ServiceError::MissingUpstream)?;
        if let Some(response) = self
            .translator
            .local_token_count(request, upstream.protocol)?
        {
            return Ok(Dispatch::Local(response));
        }
        validate_origin(request, upstream)?;
        let scope = Self::scope(upstream, request);
        let PreparedRequest { mut wire, reply } = self
            .translator
            .encode_request_for_upstream(request, &scope)?;
        upstream.apply(wire.uri_mut())?;
        let upload = request
            .extensions()
            .get::<NativeUpload>()
            .map(NativeUpload::take)
            .transpose()?;
        Ok(Dispatch::Upstream(wire, reply, upstream.protocol, upload))
    }
}

#[cfg(feature = "store")]
fn native_generation_protocol(
    protocol: Protocol,
    provider: Option<&crate::CaptureProvider>,
    wire: &http::Request<Bytes>,
    translator: &Translator,
) -> Option<Protocol> {
    use mpx_protocol::{Operation, PromptCacheProfile};
    if protocol != Protocol::Passthrough || wire.method() != http::Method::POST {
        return None;
    }
    let profile = wire
        .extensions()
        .get::<PromptCacheProfile>()
        .copied()
        .unwrap_or(PromptCacheProfile::Unknown);
    let provider = provider.map(|provider| provider.0.as_str());
    if provider == Some("gemini") {
        let head = http::Request::post(wire.uri().clone())
            .body(())
            .ok()?
            .into_parts()
            .0;
        let endpoint = translator.detect(&head).ok()?;
        return (matches!(endpoint.operation(), Operation::Generate)
            && matches!(
                endpoint.protocol(),
                Protocol::GenerateContent | Protocol::Interactions
            ))
        .then_some(endpoint.protocol());
    }
    let path = wire.uri().path();
    let compatible = matches!(
        profile,
        PromptCacheProfile::Kimi | PromptCacheProfile::Alibaba
    );
    let openai = provider == Some("openai")
        || matches!(
            profile,
            PromptCacheProfile::OpenAi
                | PromptCacheProfile::OpenAiDeployment { .. }
                | PromptCacheProfile::OpenRouterOpenAi
        );
    if (provider == Some("anthropic") || compatible || profile == PromptCacheProfile::Anthropic)
        && path.ends_with("/v1/messages")
    {
        Some(Protocol::Messages)
    } else if (openai || compatible) && path.ends_with("/v1/responses") {
        Some(Protocol::Responses)
    } else if (openai
        || compatible
        || matches!(
            profile,
            PromptCacheProfile::OpenRouterClaude | PromptCacheProfile::OpenRouterGemini
        ))
        && path.ends_with("/v1/chat/completions")
    {
        Some(Protocol::ChatCompletions)
    } else {
        None
    }
}

impl<C, B> Service<http::Request<ModelRequest>> for UpstreamService<C>
where
    C: Service<http::Request<Body>, Response = http::Response<B>> + Clone,
    C::Future: Send + 'static,
    C::Error: Into<BoxError>,
    B: UpstreamBody,
{
    type Response = http::Response<ModelResponseBody>;
    type Error = ServiceError;
    type Future = ResponseFuture;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.transport.poll_ready(cx).map_err(transport_error)
    }

    fn call(&mut self, request: http::Request<ModelRequest>) -> Self::Future {
        self.dispatch(&request)
    }
}

impl<C, B> UpstreamService<C>
where
    C: Service<http::Request<Body>, Response = http::Response<B>> + Clone,
    C::Future: Send + 'static,
    C::Error: Into<BoxError>,
    B: UpstreamBody,
{
    pub(crate) fn dispatch(&mut self, request: &http::Request<ModelRequest>) -> ResponseFuture {
        // Prepare before the round trip so the model request need not outlive dispatch.
        let response = match self.prepare(request) {
            Ok(Dispatch::Upstream(wire, reply, protocol, upload)) => {
                #[cfg(not(feature = "store"))]
                let _ = protocol;
                #[cfg(feature = "store")]
                let (wire, observation) = {
                    let mut wire = wire;
                    let observation = request
                        .extensions()
                        .get::<crate::capture::RequestState>()
                        .map(|state| {
                            let provider = request.extensions().get::<crate::CaptureProvider>();
                            state.dispatch(
                                protocol,
                                native_generation_protocol(
                                    protocol,
                                    provider,
                                    &wire,
                                    &self.translator,
                                ),
                                request.body(),
                                provider,
                                &wire,
                                upload.is_some(),
                            )
                        });
                    if let Some(observation) = &observation {
                        observation.attach(&mut wire);
                    }
                    (wire, observation)
                };
                #[cfg(feature = "store")]
                let upload = match (&observation, upload) {
                    (Some(observation), Some(body)) => Some(observation.observe_request(body)),
                    (_, upload) => upload,
                };
                let wire = wire.map(|bytes| {
                    upload
                        .unwrap_or_else(|| Full::new(bytes).map_err(|never| match never {}).boxed())
                });
                let response = self.transport.call(wire);
                #[cfg(feature = "store")]
                let translator = self.translator.clone();
                return Box::pin(async move {
                    let response = response.await.map_err(transport_error);
                    #[cfg(feature = "store")]
                    if let Some(observation) = observation {
                        let decoded = match response {
                            Ok(response) => reply
                                .decode(observation.observe_response(response))
                                .await
                                .map_err(ServiceError::UpstreamResponse),
                            Err(error) => Err(error),
                        };
                        return match decoded {
                            Ok(response) => Ok(observation.response(response, &translator)),
                            Err(error) => {
                                observation.error(&error.to_api_error());
                                Err(error)
                            }
                        };
                    }
                    reply
                        .decode(response?)
                        .await
                        .map_err(ServiceError::UpstreamResponse)
                });
            }
            Ok(Dispatch::Local(response)) => Ok(response),
            Err(error) => Err(error),
        };
        // Dropping the ready handle releases any reservation made by poll_ready.
        self.transport = self.transport.clone();
        Box::pin(std::future::ready(response))
    }
}

fn transport_error(error: impl Into<BoxError>) -> ServiceError {
    ServiceError::Transport(error.into())
}

impl fmt::Display for Upstream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {}", self.protocol, self.base_uri)
    }
}
