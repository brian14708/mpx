use std::{
    fmt,
    sync::Arc,
    time::{Duration, Instant},
};

use bytes::Bytes;
#[cfg(feature = "http-body")]
use futures_util::{Stream, StreamExt, TryStreamExt, stream};
use http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};
#[cfg(feature = "http-body")]
use http_body::Body as HttpBody;
#[cfg(feature = "http-body")]
use http_body_util::{
    BodyDataStream, BodyExt, Full, LengthLimitError, Limited, combinators::BoxBody,
};
#[cfg(feature = "http-body")]
use serde_json::Value;

use crate::{
    AdapterContext, ApiError, ApiErrorKind, ClientContext, Diagnostic, DiagnosticKind, Diagnostics,
    Endpoint, Error, LossPolicy, ModelRequest, PromptCacheProfile, Protocol, ProtocolAdapter,
    RequestContext, Result, Route, RouteCapabilities, Support, UpstreamScope,
    anthropic_messages::MessagesAdapter,
    gemini::GenerateContentAdapter,
    http_headers::{forward_header, is_forbidden_request_header, request_headers},
    interactions::InteractionsAdapter,
    openai_chat::ChatCompletionsAdapter,
    openai_responses::{ResponsesAdapter, ToolAliases},
    operation::Operation,
    passthrough,
    prelude::*,
    prompt_cache::{self, CacheDestination, CacheRestrictions, CacheSource, SentCache},
    protocol_adapter::{AdapterOptions, ReplayPolicy},
    request_context::OriginalRequestBody,
    upstream_cache::UpstreamCache,
    validate::{history_may_change, needs_repair, repair_history, validate_request},
};

#[cfg(feature = "http-body")]
use crate::{
    BoxError, ModelResponseBody, TokenCount, json,
    response_decoder::{ResponseBuffer, decode_complete, decode_error},
    sse::{
        StreamSnapshot, decode_event_stream, encode_event_body, encode_events, is_event_stream,
        prepend_buffered_response,
    },
};

/// HTTP body type returned by [`Translator`] response encoders.
#[cfg(feature = "http-body")]
pub type Body = BoxBody<Bytes, Error>;

/// An upstream HTTP response body the translator can decode.
///
/// Implemented for every [`http_body::Body`] yielding [`Bytes`] whose error
/// converts into a [`BoxError`].
#[cfg(feature = "http-body")]
pub trait UpstreamBody: HttpBody<Data = Bytes, Error: Into<BoxError>> + Send + 'static {}

#[cfg(feature = "http-body")]
impl<B> UpstreamBody for B where B: HttpBody<Data = Bytes, Error: Into<BoxError>> + Send + 'static {}

/// Outbound HTTP bytes paired with the translator for that attempt's reply.
#[derive(Debug)]
pub struct PreparedRequest {
    /// Wire request. Resolve its URI against the upstream origin before sending.
    pub wire: http::Request<Bytes>,
    /// Upstream decoder and original-client encoder for this request.
    pub reply: ReplyTranslator,
}

/// Translates a prepared request's upstream response back to its client.
#[derive(Debug, Clone)]
pub struct ReplyTranslator {
    client: ClientContext,
    upstream: UpstreamReply,
}

impl ReplyTranslator {
    /// Returns the original client's response preferences.
    #[must_use]
    pub const fn client_context(&self) -> &ClientContext {
        &self.client
    }

    /// Returns the selected upstream operation and protocol.
    #[must_use]
    pub const fn upstream_endpoint(&self) -> &Endpoint {
        &self.upstream.endpoint
    }

    /// Returns the shared log of request and response translation diagnostics.
    #[must_use]
    pub const fn diagnostics(&self) -> &Diagnostics {
        &self.upstream.diagnostics
    }

    /// Create a byte-fed decoder for a prepared generation request's response.
    ///
    /// Tool names and arguments are restored to their original client representation.
    pub fn response_decoder(
        &self,
        mut head: http::response::Parts,
    ) -> Result<crate::ResponseDecoder> {
        let endpoint = self.upstream_endpoint();
        let protocol = endpoint.protocol();
        if !matches!(endpoint.operation(), Operation::Generate) {
            return Err(Error::InvalidRequest {
                protocol,
                message: "expected a generation response".into(),
            });
        }
        head.extensions.insert(self.upstream.diagnostics.clone());
        self.upstream.translator.response_decoder_for(
            protocol,
            head,
            self.upstream.tool_aliases.clone(),
        )
    }

    /// Record a provider rejection of this attempt's cache controls.
    ///
    /// Returns true when the request can be re-encoded using the learned limits.
    pub fn prepare_cache_retry(
        &self,
        request: &http::Request<ModelRequest>,
        scope: &UpstreamScope,
        status: StatusCode,
        error: &ApiError,
    ) -> bool {
        status == StatusCode::BAD_REQUEST
            && self.upstream.sent_cache.as_ref().is_some_and(|sent| {
                self.upstream
                    .translator
                    .retry_cache_rejection(request, scope, sent, error)
            })
    }

    /// Decodes the provider's response and restores translated tool names.
    #[cfg(feature = "http-body")]
    pub async fn decode<B>(
        &self,
        upstream: http::Response<B>,
    ) -> Result<http::Response<ModelResponseBody>>
    where
        B: UpstreamBody,
    {
        let mut response = self
            .upstream
            .decode(upstream, self.client.endpoint())
            .await?;
        if let Some(cache) = &self.upstream.sent_cache {
            response.extensions_mut().insert(cache.clone());
        }
        Ok(response)
    }

    /// Encodes an edited or synthesized response in the original client's format.
    #[cfg(feature = "http-body")]
    pub async fn encode(
        &self,
        mut response: http::Response<ModelResponseBody>,
    ) -> Result<http::Response<Body>> {
        response
            .extensions_mut()
            .insert(self.upstream.diagnostics.clone());
        self.upstream
            .translator
            .encode_response(response, &self.client)
            .await
    }

    /// Decodes an upstream response and encodes it for the original client.
    #[cfg(feature = "http-body")]
    pub async fn translate<B>(&self, upstream: http::Response<B>) -> Result<http::Response<Body>>
    where
        B: UpstreamBody,
    {
        self.encode(self.decode(upstream).await?).await
    }
}

/// Decoding context for one request prepared for an upstream.
#[derive(Debug, Clone)]
struct UpstreamReply {
    translator: Translator,
    endpoint: Endpoint,
    diagnostics: Diagnostics,
    tool_aliases: Option<Arc<ToolAliases>>,
    sent_cache: Option<SentCache>,
}

#[cfg(feature = "http-body")]
impl UpstreamReply {
    async fn decode<B>(
        &self,
        mut upstream: http::Response<B>,
        client: &Endpoint,
    ) -> Result<http::Response<ModelResponseBody>>
    where
        B: UpstreamBody,
    {
        upstream.extensions_mut().insert(self.diagnostics.clone());
        let response = self
            .translator
            .decode_response_for(
                upstream,
                self.endpoint.clone(),
                Some(client),
                self.tool_aliases.clone(),
            )
            .await?;
        let Some(tool_aliases) = &self.tool_aliases else {
            return Ok(response);
        };
        Ok(response.map(|body| match body {
            ModelResponseBody::Complete(mut response) => {
                response.visit_blocks_mut(&mut |block| tool_aliases.restore(block));
                ModelResponseBody::Complete(response)
            }
            ModelResponseBody::Stream(events) => {
                ModelResponseBody::Stream(tool_aliases.restore_stream(events))
            }
            other => other,
        }))
    }
}

/// Controls whether routes may return local token-count estimates.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum TokenCountPolicy {
    /// Require a native token-counting endpoint.
    #[default]
    ExactOnly,
    /// Allow local estimates on routes that permit them.
    AllowEstimate,
}

enum CountMethod {
    Native,
    Estimate,
}

/// Reconciles the decoded body's session identifiers with the session headers.
///
/// Primary identifiers must agree. Fallback headers only participate when the
/// request carries no primary session ID.
fn request_session_id(
    protocol: Protocol,
    adapter: Option<&dyn ProtocolAdapter>,
    headers: &HeaderMap,
    request: Option<&ModelRequest>,
    body_hint: Option<&str>,
) -> Result<Option<String>> {
    let mut session = request
        .and_then(|request| request.session_id.as_deref())
        .or(body_hint)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned);
    let header_names = [
        "x-session-id",
        "x-session-affinity",
        "x-deepseek-harness-session-id",
    ]
    .into_iter()
    .chain(
        adapter
            .map_or(&[][..], ProtocolAdapter::session_headers)
            .iter()
            .copied(),
    );
    let check = |session: &mut Option<String>, value: &str| {
        let value = value.trim();
        if !value.is_empty() {
            match session.as_deref() {
                Some(current) if current != value => {
                    return Err(Error::InvalidRequest {
                        protocol,
                        message: "conflicting session identifiers".to_owned(),
                    });
                }
                None => *session = Some(value.to_owned()),
                Some(_) => {}
            }
        }
        Ok(())
    };
    let check_header = |session: &mut Option<String>, name: &str| -> Result<()> {
        for value in headers
            .get_all(name)
            .iter()
            .filter_map(|value| value.to_str().ok())
        {
            check(session, value)?;
        }
        Ok(())
    };
    for name in header_names {
        check_header(&mut session, name)?;
    }
    if let Some((adapter, request)) = adapter.zip(request) {
        for value in adapter.body_session_ids(request) {
            check(&mut session, &value)?;
        }
    }
    if session.is_none() {
        for name in adapter.map_or(&[][..], ProtocolAdapter::fallback_session_headers) {
            check_header(&mut session, name)?;
        }
    }
    Ok(session)
}

#[derive(Clone)]
#[cfg(feature = "http-body")]
struct OriginalBody<T> {
    protocol: Protocol,
    body: Bytes,
    value: Arc<T>,
}

struct TranslatorInner {
    adapters: Vec<(Protocol, Arc<dyn ProtocolAdapter>)>,
    cache_rejections: UpstreamCache<(String, PromptCacheProfile), CacheRestrictions>,
    options: Arc<AdapterOptions>,
    routes: Vec<Route>,
    token_count_policy: TokenCountPolicy,
}

impl fmt::Debug for TranslatorInner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TranslatorInner")
            .field(
                "protocols",
                &self
                    .adapters
                    .iter()
                    .map(|(protocol, _)| protocol)
                    .collect::<Vec<_>>(),
            )
            .field("options", &self.options)
            .field("routes", &self.routes)
            .field("token_count_policy", &self.token_count_policy)
            .finish_non_exhaustive()
    }
}

/// A clone-cheap registry of protocol adapters that translates HTTP requests and responses.
///
/// `Translator::default()` registers all built-in protocol adapters. Use
/// [`Translator::builder`] to add routes, change translation policy, or replace a
/// protocol adapter without changing middleware. Clones share learned upstream
/// capabilities.
#[derive(Debug, Clone)]
pub struct Translator {
    inner: Arc<TranslatorInner>,
}

impl Translator {
    /// Selects an endpoint without consuming the request body.
    ///
    /// Requests with no configured or recognized model route use raw HTTP passthrough.
    pub fn detect(&self, parts: &http::request::Parts) -> Result<Endpoint> {
        let configured = parts.extensions.get::<Endpoint>().cloned().or_else(|| {
            self.inner
                .routes
                .iter()
                .find_map(|route| route.detect(parts))
        });
        let endpoint = if let Some(endpoint) = configured {
            endpoint
        } else {
            Operation::detect_endpoint(parts)?
                .or_else(|| {
                    self.inner
                        .adapters
                        .iter()
                        .find_map(|(_, adapter)| adapter.detect_endpoint(parts))
                })
                .unwrap_or_else(|| Protocol::Passthrough.into())
        };
        passthrough::resolve_endpoint(endpoint, &parts.method, &parts.uri)
    }

    /// Returns the registered adapter for the protocol.
    #[must_use]
    pub fn adapter(&self, protocol: Protocol) -> Option<Arc<dyn ProtocolAdapter>> {
        self.find_adapter(protocol).cloned()
    }

    /// Prepares a corrected generation request after an upstream HTTP 400.
    ///
    /// Returns true when the upstream adapter repaired the request and the
    /// caller can dispatch it again. Strict loss policy leaves the original
    /// request and error to the caller.
    pub fn prepare_retry(
        &self,
        request: &mut http::Request<ModelRequest>,
        upstream: Protocol,
        status: StatusCode,
        error: &ApiError,
    ) -> bool {
        self.repair_request(request, upstream, |adapter, request| {
            status == StatusCode::BAD_REQUEST && adapter.prepare_retry(request, error)
        })
    }

    /// Applies learned capabilities before the first upstream dispatch.
    ///
    /// Call after routing and model selection, on routes where request repair
    /// is enabled. Returns true if the upstream adapter edited the request.
    pub fn apply_cached_repair(
        &self,
        request: &mut http::Request<ModelRequest>,
        upstream: &UpstreamScope,
    ) -> bool {
        self.repair_request(request, upstream.protocol, |adapter, request| {
            adapter.apply_cached_repair(request, upstream)
        })
    }

    /// Prepares a corrected request after an upstream HTTP 400 and allows the
    /// adapter to learn capabilities for the selected upstream and model.
    ///
    /// Returns true if the request can be dispatched again. The caller
    /// controls the retry budget.
    pub fn prepare_retry_for_upstream(
        &self,
        request: &mut http::Request<ModelRequest>,
        upstream: &UpstreamScope,
        status: StatusCode,
        error: &ApiError,
    ) -> bool {
        self.repair_request(request, upstream.protocol, |adapter, request| {
            status == StatusCode::BAD_REQUEST
                && adapter.prepare_retry_for_upstream(request, upstream, error)
        })
    }

    fn repair_request(
        &self,
        request: &mut http::Request<ModelRequest>,
        upstream: Protocol,
        repair: impl FnOnce(&dyn ProtocolAdapter, &mut http::Request<ModelRequest>) -> bool,
    ) -> bool {
        if self.inner.options.loss_policy == LossPolicy::Reject
            || request
                .context()
                .and_then(RequestContext::endpoint)
                .is_some_and(|endpoint| {
                    endpoint.is_native() || *endpoint.operation() != Operation::Generate
                })
        {
            return false;
        }
        let repaired = self
            .find_adapter(upstream)
            .is_some_and(|adapter| repair(adapter.as_ref(), request));
        if repaired {
            request.context_mut().disable_replay();
        }
        repaired
    }

    /// Returns the capabilities of the registered adapter, including any overrides.
    /// Returns `None` when the protocol has no registered adapter.
    #[must_use]
    pub fn capabilities(&self, protocol: Protocol) -> Option<crate::adapter::Capabilities> {
        self.find_adapter(protocol)
            .map(|adapter| adapter.capabilities())
    }

    fn find_adapter(&self, protocol: Protocol) -> Option<&Arc<dyn ProtocolAdapter>> {
        self.inner
            .adapters
            .iter()
            .find_map(|(name, adapter)| (*name == protocol).then_some(adapter))
    }

    fn protocol_adapter(&self, protocol: Protocol) -> Result<&dyn ProtocolAdapter> {
        self.registered_adapter(protocol).map(Arc::as_ref)
    }

    fn registered_adapter(&self, protocol: Protocol) -> Result<&Arc<dyn ProtocolAdapter>> {
        self.find_adapter(protocol)
            .ok_or_else(|| Error::InvalidRequest {
                protocol,
                message: format!("no adapter is registered for {protocol}"),
            })
    }

    /// Resolves a session ID from HTTP headers for routes served without decoding a request body.
    ///
    /// # Errors
    /// Returns an error if the applicable headers contain conflicting session IDs.
    pub fn session_id_from_headers(
        &self,
        protocol: Protocol,
        headers: &HeaderMap,
    ) -> Result<Option<String>> {
        request_session_id(
            protocol,
            self.find_adapter(protocol).map(Arc::as_ref),
            &request_headers(headers),
            None,
            None,
        )
    }

    /// Reconcile a provider's wire session hint with the original request headers.
    ///
    /// Use this for native observation when the full request cannot be translated.
    /// Returns `None` when the adapter cannot extract a body session hint.
    pub fn session_id_from_wire_hint(
        &self,
        protocol: Protocol,
        headers: &HeaderMap,
        bytes: &[u8],
    ) -> Result<Option<String>> {
        let Some(adapter) = self.find_adapter(protocol) else {
            return Ok(None);
        };
        let Some(hint) = adapter.body_session_hint(bytes) else {
            return Ok(None);
        };
        request_session_id(
            protocol,
            Some(adapter.as_ref()),
            &request_headers(headers),
            None,
            Some(&hint),
        )
    }

    /// Decodes a collected client request and attaches its [`RequestContext`].
    pub fn decode_request(
        &self,
        request: http::Request<Bytes>,
    ) -> Result<http::Request<ModelRequest>> {
        self.decode_request_for(request, None)
    }

    fn decode_request_for(
        &self,
        request: http::Request<Bytes>,
        target: Option<Protocol>,
    ) -> Result<http::Request<ModelRequest>> {
        let (mut parts, body) = request.into_parts();
        let endpoint = self.detect(&parts)?;
        crate::interactions::validate_resource_body(&endpoint, &body)?;
        let diagnostics = parts
            .extensions
            .get_or_insert_default::<RequestContext>()
            .diagnostics()
            .clone();
        let cx = AdapterContext::new(Arc::clone(&self.inner.options), diagnostics.clone());
        let adapter = if endpoint.is_native() || endpoint.operation().is_local() {
            None
        } else {
            Some(self.protocol_adapter(endpoint.protocol())?)
        };
        let recorded = diagnostics.emissions();
        let ((mut decoded, replay), cache_source) = match adapter {
            Some(adapter) if endpoint.is_count_tokens() => (
                (
                    adapter.decode_count_tokens_request(&endpoint, &parts, &body, &cx)?,
                    ReplayPolicy::Reencode,
                ),
                CacheSource::default(),
            ),
            Some(adapter) => {
                let protocol = endpoint.protocol();
                let profile = parts
                    .extensions
                    .get::<RequestContext>()
                    .and_then(RequestContext::source_prompt_cache_profile)
                    .unwrap_or_else(|| PromptCacheProfile::for_protocol(protocol));
                prompt_cache::decode(protocol, profile, &body, |bytes, probe| {
                    let mut cx = cx.clone();
                    cx.cache_probe = probe.map(Arc::from);
                    if target.is_none_or(|target| target == protocol) {
                        adapter.decode_request_with_replay(&endpoint, &parts, bytes, &cx)
                    } else {
                        Ok((
                            adapter.decode_request(&endpoint, &parts, bytes, &cx)?,
                            ReplayPolicy::Reencode,
                        ))
                    }
                })?
            }
            None => (
                (ModelRequest::default(), ReplayPolicy::Reencode),
                CacheSource::default(),
            ),
        };
        let replayable = replay == ReplayPolicy::Unchanged && diagnostics.emissions() == recorded;
        if let Some(model) = endpoint.model_from_path() {
            model.clone_into(&mut decoded.model);
        }
        decoded.stream = !endpoint.is_count_tokens() && (decoded.stream || endpoint.stream());
        let endpoint = endpoint.with_stream(decoded.stream);
        let client = ClientContext::from_request(endpoint, &decoded, body.clone(), &parts.headers);
        // Keep the body-derived session ID in the replay baseline so header overrides reach the wire.
        let original = if client.endpoint().is_native() {
            Some(OriginalRequestBody::Passthrough(body))
        } else if replayable {
            Some(OriginalRequestBody::Model {
                body,
                value: Arc::new(decoded.clone()),
            })
        } else {
            None
        };
        decoded.session_id = request_session_id(
            client.endpoint().protocol(),
            adapter,
            client.headers(),
            Some(&decoded),
            None,
        )?;
        parts.extensions.remove::<Endpoint>();
        let context = parts.extensions.get_or_insert_default::<RequestContext>();
        context.client = Some(client);
        context.original = original;
        context.cache_source = cache_source;
        Ok(http::Request::from_parts(parts, decoded))
    }

    /// Translates a collected client request into the wire request for `protocol`.
    ///
    /// This decodes the client request and encodes it for the upstream in one
    /// step. The returned [`PreparedRequest`] carries the outbound bytes and the
    /// [`ReplyTranslator`] that returns the upstream's response in the client's
    /// own format, so it is the request-side counterpart of
    /// [`Self::response_decoder`].
    ///
    /// Middleware that must inspect or edit the model request in between should
    /// call [`Self::decode_request`] and [`Self::encode_request`] separately.
    pub fn translate_request(
        &self,
        request: http::Request<Bytes>,
        protocol: Protocol,
    ) -> Result<PreparedRequest> {
        let decoded = self.decode_request_for(request, Some(protocol))?;
        self.encode_request(&decoded, protocol)
    }

    /// Encodes a model request for a selected upstream protocol.
    ///
    /// Uses the model request's attached [`RequestContext`] when present. A
    /// request without client context gets replies encoded in the upstream's
    /// own protocol.
    ///
    /// The request is borrowed so retry and continuation layers can amend and
    /// encode it again. Model requests use an allowlist and omit inbound queries.
    /// Raw HTTP requests preserve the route's query and omit inbound credentials,
    /// cookies, and hop-by-hop headers.
    /// The caller authorizes any provider-side continuation before sending.
    pub fn encode_request(
        &self,
        request: &http::Request<ModelRequest>,
        protocol: Protocol,
    ) -> Result<PreparedRequest> {
        self.encode_routed(request, protocol, None, None)
    }

    /// Encodes for the selected upstream, using the verified route profile and learned capabilities.
    /// Gemini cached-content references also require a matching verified origin recorded with
    /// [`RequestContext::set_source_prompt_cache_scope`].
    pub fn encode_request_for_upstream(
        &self,
        request: &http::Request<ModelRequest>,
        scope: &UpstreamScope,
    ) -> Result<PreparedRequest> {
        self.encode_routed(request, scope.protocol, Some(scope), None)
    }

    /// Learns a rejection of an emitted cache field. Returns true only if the
    /// original model request can be re-encoded under the narrowed capability.
    #[cfg(feature = "http-body")]
    pub fn prepare_cache_retry(
        &self,
        request: &http::Request<ModelRequest>,
        scope: &UpstreamScope,
        response: &http::Response<ModelResponseBody>,
    ) -> bool {
        if response.status() != StatusCode::BAD_REQUEST {
            return false;
        }
        let ModelResponseBody::Error(error) = response.body() else {
            return false;
        };
        let Some(sent) = response.extensions().get::<SentCache>() else {
            return false;
        };
        self.retry_cache_rejection(request, scope, sent, error)
    }

    fn retry_cache_rejection(
        &self,
        request: &http::Request<ModelRequest>,
        scope: &UpstreamScope,
        sent: &SentCache,
        error: &ApiError,
    ) -> bool {
        let rejected = sent.rejected(error);
        if !rejected.any() {
            return false;
        }
        let profile = cache_profile(request, scope.protocol, Some(scope));
        let key = (scope.clone(), (request.body().model.clone(), profile));
        let now = Instant::now();
        self.inner
            .cache_rejections
            .merge(key, rejected, now, CacheRestrictions::merge);
        self.encode_routed(
            request,
            scope.protocol,
            Some(scope),
            Some(Diagnostics::default()),
        )
        .is_ok()
    }

    fn encode_routed(
        &self,
        request: &http::Request<ModelRequest>,
        protocol: Protocol,
        scope: Option<&UpstreamScope>,
        diagnostics_override: Option<Diagnostics>,
    ) -> Result<PreparedRequest> {
        let context = request.context();
        let client = context.and_then(RequestContext::client_context);
        let source = context.and_then(RequestContext::endpoint);
        let capabilities = context.and_then(RequestContext::route_capabilities);
        let endpoint = match source {
            Some(source) if source.operation().is_local() => {
                return Err(Error::InvalidRequest {
                    protocol: source.protocol(),
                    message: "the endpoint is served locally and has no outbound request"
                        .to_owned(),
                });
            }
            Some(source) if source.is_count_tokens() => {
                if matches!(
                    self.count_method(capabilities, protocol)?,
                    CountMethod::Estimate
                ) {
                    return Err(Error::LossPolicy {
                        message: "this route requires a local token count estimate".to_owned(),
                    });
                }
                Endpoint::from(protocol).with_operation(Operation::CountTokens)?
            }
            Some(source) if source.is_native() => source.clone(),
            Some(_) if protocol == Protocol::Passthrough => {
                return Err(Error::InvalidRequest {
                    protocol,
                    message: "a model request requires a model upstream".to_owned(),
                });
            }
            _ => Endpoint::from(protocol),
        };
        let mut endpoint =
            passthrough::resolve_endpoint(endpoint, request.method(), request.uri())?;
        let source_protocol = source.map_or(protocol, Endpoint::protocol);
        let diagnostics = diagnostics_override
            .or_else(|| context.map(RequestContext::diagnostics).cloned())
            .unwrap_or_default();
        let cx = AdapterContext::new(Arc::clone(&self.inner.options), diagnostics.clone());
        let original = context.and_then(|context| context.original.as_ref());
        let profile = cache_profile(request, protocol, scope);
        let origin = context.and_then(RequestContext::source_prompt_cache_scope);
        // A native cache reference requires an explicitly verified origin.
        let verified_origin = origin.is_some() && origin == scope;
        let origin_matches = match (origin, scope) {
            (Some(_), _) => verified_origin,
            (None, None) => true,
            (None, Some(scope)) => {
                scope.account_id.is_none()
                    && profile != PromptCacheProfile::Unknown
                    && PromptCacheProfile::for_upstream(&scope.base_uri) == profile
            }
        };
        let default_source = CacheSource::default();
        let cache_source = context.map_or(&default_source, |context| &context.cache_source);
        let restrictions = scope
            .and_then(|scope| {
                self.inner.cache_rejections.get(
                    &(scope.clone(), (request.body().model.clone(), profile)),
                    Instant::now(),
                )
            })
            .unwrap_or_default();
        let mut tool_aliases = None;
        let mut encoded = if let Some(route) = endpoint.native_target() {
            if endpoint.protocol() != Protocol::Passthrough && endpoint.protocol() != protocol {
                return Err(Error::InvalidRequest {
                    protocol,
                    message: "a passthrough route requires an upstream of its own protocol"
                        .to_owned(),
                });
            }
            let body = match original {
                Some(
                    OriginalRequestBody::Passthrough(body)
                    | OriginalRequestBody::Model { body, .. },
                ) => body.clone(),
                None => Bytes::new(),
            };
            passthrough::encode_request(
                &route,
                endpoint.protocol(),
                endpoint.stream(),
                body,
                request.headers(),
            )?
        } else {
            let adapter = self.protocol_adapter(protocol)?;
            let adapter_capabilities = adapter.capabilities();
            // Copied only when a step below must change the client's request.
            let mut prepared = std::borrow::Cow::Borrowed(request.body());
            let count_tokens = endpoint.is_count_tokens();
            prompt_cache::validate(&prepared, source_protocol, protocol, verified_origin)?;
            if count_tokens && prepared.stream {
                prepared.to_mut().stream = false;
            }
            if prepared.continuation.is_some()
                && (!adapter_capabilities.server_continuation || source_protocol != protocol)
            {
                return Err(Error::InvalidRequest {
                    protocol,
                    message: "server-side continuation requires its origin provider and protocol"
                        .to_owned(),
                });
            }
            let recorded = diagnostics.emissions();
            if prepared
                .logprobs
                .is_some_and(|scores| scores.enabled.unwrap_or_else(|| scores.top.is_some()))
                && !adapter_capabilities.logprob_requests
            {
                cx.diagnose(
                    DiagnosticKind::Dropped,
                    protocol,
                    "request.logprobs",
                    "the selected adapter has no normalized logprob request controls",
                )?;
            }
            if let Some(prefill) = prepared.assistant_prefill
                && (!adapter_capabilities.assistant_prefill
                    || (prefill == crate::AssistantPrefill::Reasoning
                        && !adapter_capabilities.reasoning_prefill))
            {
                return Err(Error::InvalidRequest {
                    protocol,
                    message: "the adapter does not support this assistant prefill".to_owned(),
                });
            }
            if needs_media_normalization(&prepared) {
                normalize_inline_media(prepared.to_mut(), protocol, &diagnostics);
            }
            let wrap_custom_tools = !matches!(protocol, Protocol::ChatCompletions | Protocol::Responses)
                && (prepared.tools.iter().any(|tool| matches!(tool, crate::Tool::Custom { .. }))
                    || prepared.messages.iter().flat_map(|message| &message.content).any(|block| matches!(block, crate::ContentBlock::ToolCall { arguments, .. } if arguments.is_text())));
            if protocol != Protocol::Responses
                && (source_protocol == Protocol::Responses
                    || wrap_custom_tools
                    || (source.is_none() && ToolAliases::has_responses_tools(&prepared)))
            {
                let mappings = ToolAliases::translate(prepared.to_mut(), protocol)?;
                if !mappings.is_empty() {
                    tool_aliases = Some(Arc::new(mappings));
                }
            }
            let repaired = self.inner.options.repair_history
                && needs_repair(source_protocol, protocol)
                && history_may_change(&prepared)
                && repair_history(prepared.to_mut(), protocol, &cx)?;
            // Repairs must reach the wire, so a repaired request is not replayed.
            let replayable = !repaired && diagnostics.emissions() == recorded;
            validate_request(&prepared, protocol, source_protocol, &diagnostics)?;
            if let Some(manifest) = capabilities {
                manifest.validate(&prepared, protocol)?;
            }
            let override_profile = request
                .extensions()
                .get::<crate::ModelCapabilities>()
                .filter(|profile| profile.protocol() == protocol);
            let replay = match original {
                Some(OriginalRequestBody::Model { body, value })
                    if replayable
                        && override_profile.is_none()
                        && source_protocol == protocol
                        && prompt_cache::replay_allowed(
                            cache_source,
                            profile,
                            restrictions.any(),
                            origin_matches,
                        )
                        && &*prepared == value.as_ref()
                        && prompt_cache::replay_honors_opt_out(
                            protocol, profile, &prepared, body,
                        ) =>
                {
                    Some(body)
                }
                _ => None,
            };
            let replayed = replay.and_then(|body| adapter.replay_request(&prepared, body.clone()));
            let mut encoded = if let Some(replayed) = replayed {
                replayed?
            } else {
                let model_capabilities = override_profile.copied().unwrap_or_else(|| {
                    crate::ModelCapabilities::for_model(protocol, &prepared.model)
                });
                let mut cx = cx
                    .with_count_tokens(count_tokens)
                    .with_model_capabilities(model_capabilities);
                cx.cache_profile = Some(profile);
                cx.preserve_cache_parts = prompt_cache::preserve_parts(&prepared, cache_source);
                if let Some(body) = replay {
                    let mut encoded = adapter.encode_request(&prepared, client, &cx)?;
                    *encoded.body_mut() = body.clone();
                    encoded
                } else if count_tokens {
                    let encoded = adapter.encode_request(&prepared, client, &cx)?;
                    adapter.encode_count_tokens_request(encoded, &prepared, &cx)?
                } else {
                    let destination = CacheDestination {
                        protocol,
                        profile,
                        source: cache_source,
                        translated: source_protocol != protocol,
                        origin_matches,
                        restrictions,
                    };
                    cx.check_unmarked_chat = destination.can_skip_chat_cache_processing(&prepared);
                    let project = |bytes: &[u8], probe: &str| {
                        let mut probe_cx = AdapterContext::default();
                        probe_cx.cache_probe = Some(Arc::from(probe));
                        let endpoint = Endpoint::from(protocol);
                        let (parts, ()) = http::Request::new(()).into_parts();
                        adapter.decode_request(&endpoint, &parts, bytes, &probe_cx)
                    };
                    if prompt_cache::supports_controls(protocol)
                        && let Some(wire) = adapter.encode_request_json(&prepared, client, &cx)
                    {
                        prompt_cache::encode_json(destination, &prepared, wire?, &cx, project)?
                    } else {
                        let mut encoded = adapter.encode_request(&prepared, client, &cx)?;
                        prompt_cache::encode(destination, &prepared, &mut encoded, &cx, project)?;
                        encoded
                    }
                }
            };
            if replay.is_some()
                && !count_tokens
                && let Some(sent) = SentCache::from_bytes(protocol, encoded.body())
            {
                encoded.extensions_mut().insert(sent);
            }
            endpoint = endpoint.with_stream(prepared.stream);
            encoded
        };
        if endpoint.protocol() != Protocol::Passthrough {
            let headers = encoded.headers_mut();
            let forward_headers = &self.inner.options.forward_headers;
            if let Some(client) = client {
                self.protocol_adapter(protocol)?.apply_request_headers(
                    source_protocol,
                    client.headers(),
                    headers,
                );
                for name in forward_headers {
                    forward_header(client.headers(), headers, name);
                }
            }
            let session_header = HeaderName::from_static("x-session-id");
            if forward_headers.contains(&session_header) {
                let session_id = request
                    .body()
                    .session_id
                    .as_deref()
                    .filter(|value| !value.is_empty())
                    .and_then(|value| HeaderValue::from_str(value).ok())
                    .filter(|value| value.to_str().is_ok());
                if let Some(session_id) = session_id {
                    headers.insert(session_header, session_id);
                } else {
                    headers.remove(session_header);
                }
            }
        }
        let sent_cache = encoded.extensions_mut().remove::<SentCache>();
        encoded.extensions_mut().insert(profile);
        let client = client
            .cloned()
            .unwrap_or_else(|| ClientContext::new(endpoint.clone()));
        Ok(PreparedRequest {
            wire: encoded,
            reply: ReplyTranslator {
                client,
                upstream: UpstreamReply {
                    translator: self.clone(),
                    endpoint,
                    diagnostics,
                    tool_aliases,
                    sent_cache,
                },
            },
        })
    }

    /// Returns a local reply when the endpoint calls for an estimated token count.
    ///
    /// Returns `None` for model requests and native token-count operations.
    /// Returns an error when the selected route cannot count tokens under the configured policy.
    #[cfg(feature = "http-body")]
    pub fn local_token_count(
        &self,
        request: &http::Request<ModelRequest>,
        protocol: Protocol,
    ) -> Result<Option<http::Response<ModelResponseBody>>> {
        let Some(context) = request.context() else {
            return Ok(None);
        };
        let Some(endpoint) = context
            .endpoint()
            .filter(|endpoint| endpoint.is_count_tokens())
        else {
            return Ok(None);
        };
        if matches!(
            self.count_method(context.route_capabilities(), protocol)?,
            CountMethod::Native
        ) {
            return Ok(None);
        }
        let diagnostics = context.diagnostics();
        let count = estimate_token_count(request.body(), endpoint, diagnostics);
        let mut response = http::Response::new(ModelResponseBody::TokenCount(count));
        response.extensions_mut().insert(diagnostics.clone());
        Ok(Some(response))
    }

    fn count_method(
        &self,
        capabilities: Option<&RouteCapabilities>,
        protocol: Protocol,
    ) -> Result<CountMethod> {
        let native = self
            .capabilities(protocol)
            .is_some_and(|capabilities| capabilities.count_tokens);
        let support = capabilities.map_or(
            if native {
                Support::Native
            } else {
                Support::Translated
            },
            |route| route.token_count,
        );
        match support {
            Support::Native if native => Ok(CountMethod::Native),
            Support::Translated
                if self.inner.token_count_policy == TokenCountPolicy::AllowEstimate =>
            {
                Ok(CountMethod::Estimate)
            }
            _ => Err(Error::LossPolicy {
                message: format!(
                    "the selected {protocol} route cannot provide a token count under the configured policy"
                ),
            }),
        }
    }

    /// Create a generation response decoder for caller-supplied bytes. The response head
    /// carries status and provider headers and can come from any transport.
    pub fn response_decoder(
        &self,
        protocol: Protocol,
        head: http::response::Parts,
    ) -> Result<crate::ResponseDecoder> {
        self.response_decoder_for(protocol, head, None)
    }

    fn response_decoder_for(
        &self,
        protocol: Protocol,
        head: http::response::Parts,
        tool_aliases: Option<Arc<ToolAliases>>,
    ) -> Result<crate::ResponseDecoder> {
        let adapter = Arc::clone(self.registered_adapter(protocol)?);
        let diagnostics = head
            .extensions
            .get::<Diagnostics>()
            .cloned()
            .unwrap_or_default();
        let mut cx = AdapterContext::new(Arc::clone(&self.inner.options), diagnostics);
        cx.tool_aliases = tool_aliases;
        Ok(crate::ResponseDecoder::new(head, adapter, cx))
    }

    /// Decodes an upstream response using a protocol or the endpoint attached by
    /// [`Translator::encode_request`]. Use that endpoint for native passthrough routes.
    #[cfg(feature = "http-body")]
    pub async fn decode_response<B>(
        &self,
        response: http::Response<B>,
        endpoint: impl Into<Endpoint>,
    ) -> Result<http::Response<ModelResponseBody>>
    where
        B: UpstreamBody,
    {
        self.decode_response_for(response, endpoint.into(), None, None)
            .await
    }

    #[cfg(feature = "http-body")]
    async fn decode_response_for<B: UpstreamBody>(
        &self,
        response: http::Response<B>,
        endpoint: Endpoint,
        client: Option<&Endpoint>,
        tool_aliases: Option<Arc<ToolAliases>>,
    ) -> Result<http::Response<ModelResponseBody>> {
        let (mut parts, body) = response.into_parts();
        if endpoint.is_native() {
            return Ok(passthrough::decode_response(parts, body));
        }
        let response_limit = self.inner.options.max_response_bytes;
        let count_tokens = endpoint.is_count_tokens();
        let protocol = endpoint.protocol();
        let same_protocol = client.is_none_or(|client| client.protocol() == protocol);
        if count_tokens && parts.status.is_success() {
            let bytes = collect_upstream(body, response_limit).await?;
            let count: Value = json::from_slice(protocol, &bytes)?;
            let field = self.count_tokens_field(protocol);
            let count = count[field].as_u64().ok_or_else(|| Error::Body {
                message: format!("{protocol} token count reply has no exact {field} count"),
            })?;
            return Ok(http::Response::from_parts(
                parts,
                ModelResponseBody::TokenCount(TokenCount::Exact(count)),
            ));
        }
        let adapter = self.protocol_adapter(protocol)?;
        if !parts.status.is_success() {
            let bytes = collect_upstream(body, response_limit).await?;
            let error = decode_error(adapter, &parts, &bytes);
            if same_protocol {
                parts.extensions.insert(OriginalBody {
                    protocol,
                    body: bytes,
                    value: Arc::new(error.clone()),
                });
            }
            return Ok(http::Response::from_parts(
                parts,
                ModelResponseBody::Error(error),
            ));
        }
        let diagnostics = parts
            .extensions
            .get::<Diagnostics>()
            .cloned()
            .unwrap_or_default();
        parts.extensions.insert(diagnostics.clone());
        let mut cx = AdapterContext::new(Arc::clone(&self.inner.options), diagnostics);
        cx.tool_aliases = tool_aliases;
        let body = BodyDataStream::new(body).map_err(box_body_error);
        if is_event_stream(&parts.headers) {
            return Ok(decoded_stream_response(parts, body, adapter, cx));
        }
        let mut body = Box::pin(body);
        let mut buffer = ResponseBuffer::new(true);
        while let Some(chunk) = body.try_next().await? {
            if let Some(tail) = buffer
                .push(chunk, response_limit)
                .map_err(|error| match error {
                    Error::BodyTooLarge { limit } => upstream_body_limit(limit),
                    error => error,
                })?
            {
                let prefix = buffer.into_bytes();
                let body = stream::iter([Ok(prefix), Ok(tail)]).chain(body);
                return Ok(decoded_stream_response(parts, body, adapter, cx));
            }
        }
        let bytes = buffer.into_bytes();
        let (response, unchanged) = decode_complete(adapter, &parts, &bytes, &cx)?;
        // Re-encode corrected responses; keep wire bytes only for targets that can replay them.
        let replayable = same_protocol
            && (self.inner.options.internal_stream_snapshots
                || client.is_none_or(|client| !client.stream()));
        if unchanged && replayable {
            parts.extensions.insert(OriginalBody {
                protocol,
                body: bytes,
                value: Arc::new(response.clone()),
            });
        }
        Ok(http::Response::from_parts(
            parts,
            ModelResponseBody::Complete(response),
        ))
    }

    /// Encodes a model response for the original client protocol.
    #[cfg(feature = "http-body")]
    pub async fn encode_response(
        &self,
        response: http::Response<ModelResponseBody>,
        client: &ClientContext,
    ) -> Result<http::Response<Body>> {
        let (mut parts, body) = response.into_parts();
        let body = match body {
            ModelResponseBody::Passthrough(body) => {
                if !client.endpoint().is_native() {
                    return Err(Error::InvalidRequest {
                        protocol: client.endpoint().protocol(),
                        message: "a passthrough response requires a passthrough client endpoint"
                            .to_owned(),
                    });
                }
                return Ok(passthrough::encode_response(parts, body));
            }
            body => body,
        };
        // Re-encoded responses carry only allowlisted upstream headers, the
        // same set whether the client streams, buffers, or receives an error.
        let forwarded = crate::response_headers::model_headers(&parts.headers);
        let content_type = parts.headers.remove(header::CONTENT_TYPE);
        parts.headers.clear();
        if let Some(content_type) = content_type {
            parts.headers.insert(header::CONTENT_TYPE, content_type);
        }
        let mut encoded = self.encode_model_response(parts, body, client).await?;
        crate::response_headers::apply(encoded.headers_mut(), &forwarded);
        Ok(encoded)
    }

    #[cfg(feature = "http-body")]
    async fn encode_model_response(
        &self,
        mut parts: http::response::Parts,
        body: ModelResponseBody,
        client: &ClientContext,
    ) -> Result<http::Response<Body>> {
        let client_adapter = || self.protocol_adapter(client.endpoint().protocol());
        let diagnostics = parts
            .extensions
            .get::<Diagnostics>()
            .cloned()
            .unwrap_or_default();
        let cx = AdapterContext::new(Arc::clone(&self.inner.options), diagnostics);
        match body {
            ModelResponseBody::Passthrough(_) => Err(Error::Internal {
                message: "passthrough bodies are encoded before model responses".to_owned(),
            }),
            ModelResponseBody::TokenCount(count) => {
                if !client.endpoint().is_count_tokens() {
                    return Err(Error::InvalidRequest {
                        protocol: client.endpoint().protocol(),
                        message: "count returned for an endpoint that does not accept token counts"
                            .to_owned(),
                    });
                }
                let count = serde_json::json!({
                    self.count_tokens_field(client.endpoint().protocol()): count.value()
                });
                let mut response =
                    json_response(parts.status, bytes_body(Bytes::from(count.to_string())));
                response.extensions_mut().extend(parts.extensions);
                Ok(response)
            }
            ModelResponseBody::Complete(mut response) => {
                let adapter = client_adapter()?;
                if !client.endpoint().stream()
                    && !response.logprobs.is_empty()
                    && !adapter.capabilities().buffered_logprobs
                {
                    cx.diagnose(
                        DiagnosticKind::Dropped,
                        client.endpoint().protocol(),
                        "response.logprobs",
                        "the client adapter cannot emit token scores",
                    )?;
                }
                let snapshots = self.inner.options.internal_stream_snapshots;
                let stream = client.endpoint().stream();
                let original = parts
                    .extensions
                    .remove::<OriginalBody<crate::ModelResponse>>()
                    .filter(|original| {
                        (!stream || snapshots)
                            && original.protocol == client.endpoint().protocol()
                            && original.value.as_ref() == &response
                    })
                    .map(|original| original.body);
                if stream {
                    // A complete response already knows the prompt counts Messages emits up front.
                    let opening_usage =
                        (client.endpoint().protocol() == Protocol::Messages).then(|| {
                            crate::Usage {
                                input_tokens: response.usage.input_tokens,
                                cached_input_tokens: response.usage.cached_input_tokens,
                                cache_writes: response.usage.cache_writes.clone(),
                                ..crate::Usage::default()
                            }
                        });
                    // Snapshots re-encode the complete response below; otherwise it is consumed.
                    let stream_events = if snapshots {
                        response.clone()
                    } else {
                        std::mem::take(&mut response)
                    }
                    .into_stream_events_with_opening_usage(opening_usage);
                    // Encode up front so failures surface before the response starts.
                    let events = bytes_body(encode_events(
                        stream_events,
                        adapter.stream_encoder(client),
                        &cx,
                    )?);
                    if !snapshots {
                        return Ok(stream_response(parts, events));
                    }
                    let complete_json = original.map_or_else(
                        || {
                            adapter
                                .encode_response(&response, client, &cx)
                                .map(http::Response::into_body)
                        },
                        Ok,
                    )?;
                    let body = prepend_buffered_response(
                        events,
                        client.endpoint().protocol(),
                        &complete_json,
                    );
                    return Ok(stream_response(parts, body));
                }
                if let Some(original) = original {
                    return Ok(replay_json_response(parts, original));
                }
                let mut encoded = adapter.encode_response(&response, client, &cx)?;
                encoded.extensions_mut().extend(parts.extensions);
                Ok(encoded.map(bytes_body))
            }
            ModelResponseBody::Error(error) => {
                if client.endpoint().protocol() == Protocol::Passthrough {
                    return Ok(encode_response_error(
                        passthrough::encode_error(&error),
                        parts,
                        error.status(),
                    ));
                }
                if let Some(original) = parts.extensions.remove::<OriginalBody<ApiError>>()
                    && original.protocol == client.endpoint().protocol()
                    && original.value.as_ref() == &error
                {
                    let content_type = parts.headers.get(header::CONTENT_TYPE).cloned();
                    let mut response = replay_json_response(parts, original.body);
                    if let Some(content_type) = content_type {
                        response
                            .headers_mut()
                            .insert(header::CONTENT_TYPE, content_type);
                    }
                    return Ok(response);
                }
                Ok(encode_response_error(
                    client_adapter()?.encode_error(&error).map(bytes_body),
                    parts,
                    error.status(),
                ))
            }
            ModelResponseBody::Stream(mut events) => {
                let adapter = client_adapter()?;
                if !client.endpoint().stream() {
                    let snapshot = events.snapshot().cloned();
                    let mut accumulator = crate::ResponseAccumulator::new();
                    let limit = self.inner.options.max_response_bytes;
                    let mut bytes = 0_usize;
                    while let Some(event) = events.try_next().await? {
                        bytes = bytes.saturating_add(crate::sse::serialized_size(&event)?);
                        if bytes > limit {
                            return Err(Error::Body {
                                message: format!(
                                    "buffered upstream stream exceeds the {limit}-byte limit"
                                ),
                            });
                        }
                        accumulator.push(event);
                    }
                    let encoded = if let Some(error) = accumulator.error() {
                        encode_response_error(
                            adapter.encode_error(error).map(bytes_body),
                            parts,
                            error.status(),
                        )
                    } else if let Some(upstream) = snapshot
                        && upstream.protocol == client.endpoint().protocol()
                        && let Some(bytes) = upstream.replay_body()
                        && adapter.decode_response(&parts, bytes, &cx).is_ok()
                    {
                        replay_json_response(parts, bytes.clone())
                    } else {
                        let mut encoded =
                            adapter.encode_response(&accumulator.finish(), client, &cx)?;
                        encoded.extensions_mut().extend(parts.extensions);
                        encoded.map(bytes_body)
                    };
                    return Ok(encoded);
                }
                let body = encode_event_body(events, adapter.stream_encoder(client), cx);
                Ok(stream_response(parts, body))
            }
        }
    }

    /// Names the count field of a protocol's token-count reply.
    #[cfg(feature = "http-body")]
    fn count_tokens_field(&self, protocol: Protocol) -> &'static str {
        self.find_adapter(protocol).map_or_else(
            || protocol.count_tokens_field(),
            |adapter| adapter.count_tokens_field(),
        )
    }

    #[cfg(feature = "http-body")]
    pub(crate) fn responses_resource(&self, response: &crate::ModelResponse) -> Result<Bytes> {
        let cx = AdapterContext::new(Arc::clone(&self.inner.options), Diagnostics::new());
        let client = ClientContext::new(Protocol::Responses);
        let encoded = self
            .protocol_adapter(Protocol::Responses)?
            .encode_response(response, &client, &cx)?;
        Ok(encoded.into_body())
    }

    /// Encodes an error in a selected protocol, useful at ingress boundaries.
    #[must_use]
    #[cfg(feature = "http-body")]
    pub fn encode_error(&self, protocol: Protocol, error: &ApiError) -> http::Response<Body> {
        if let Some(adapter) = self.find_adapter(protocol) {
            return adapter.encode_error(error).map(bytes_body);
        }
        passthrough::encode_error(error)
    }
}

/// Discards wire body snapshots so encoding uses the edited response or events.
#[cfg(feature = "http-body")]
pub(crate) fn disable_response_replay(response: &mut http::Response<ModelResponseBody>) {
    let extensions = response.extensions_mut();
    extensions.remove::<OriginalBody<crate::ModelResponse>>();
    extensions.remove::<OriginalBody<ApiError>>();
    if let ModelResponseBody::Stream(events) = response.body_mut() {
        events.disable_replay();
    }
}

#[cfg(feature = "http-body")]
fn replay_json_response(parts: http::response::Parts, bytes: Bytes) -> http::Response<Body> {
    let mut response = json_response(parts.status, bytes_body(bytes));
    *response.extensions_mut() = parts.extensions;
    response
}

/// Builds an upstream POST with a JSON body, accepting SSE when `stream`.
pub(crate) fn json_request<B>(uri: &str, stream: bool, body: B) -> Result<http::Request<B>> {
    http::Request::post(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::ACCEPT, accept(stream))
        .body(body)
        .map_err(Error::http)
}

/// The `Accept` value for a streamed or buffered upstream response.
pub(crate) const fn accept(stream: bool) -> &'static str {
    if stream {
        "text/event-stream"
    } else {
        "application/json"
    }
}

pub(crate) fn json_response<B>(status: StatusCode, body: B) -> http::Response<B> {
    let mut response = http::Response::new(body);
    *response.status_mut() = status;
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    response
}

#[cfg(feature = "http-body")]
fn encode_response_error(
    mut response: http::Response<Body>,
    parts: http::response::Parts,
    error_status: StatusCode,
) -> http::Response<Body> {
    *response.status_mut() = if parts.status.is_success() {
        error_status
    } else {
        parts.status
    };
    response.extensions_mut().extend(parts.extensions);
    response
}

/// Builds a client event stream; the caller has already reduced the
/// upstream headers to the forwarded allowlist.
#[cfg(feature = "http-body")]
fn stream_response(mut parts: http::response::Parts, body: Body) -> http::Response<Body> {
    parts.headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream"),
    );
    parts
        .headers
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    http::Response::from_parts(parts, body)
}

impl Default for Translator {
    fn default() -> Self {
        Self::builder().build()
    }
}

#[bon::bon]
impl Translator {
    /// Configures a translator with all built-in adapters registered.
    #[builder(
        builder_type(name = TranslatorBuilder, doc {
            /// Fluent configuration for [`Translator`].
        }),
        finish_fn(name = build, doc {
            /// Builds an immutable translator that is cheap to clone.
        }),
        derive(Debug),
    )]
    #[allow(clippy::too_many_arguments)]
    pub fn builder(
        /// Adapter overrides in registration order. The last adapter for a protocol wins.
        #[builder(default)]
        adapters: Vec<Arc<dyn ProtocolAdapter>>,
        /// Routes checked in order before adapter detection.
        #[builder(default)]
        routes: Vec<Route>,
        /// Controls whether routes can return local token-count estimates.
        #[builder(default)]
        token_count_policy: TokenCountPolicy,
        /// Controls how translation loss is reported.
        loss_policy: Option<LossPolicy>,
        /// Fallback for the required Anthropic Messages `max_tokens` field. Unset, the
        /// model's known output limit is used, or 8192 for an unknown model.
        default_max_tokens: Option<u32>,
        /// Preferred prompt-cache lifetime for translated requests. Each
        /// adapter can map it to a lifetime supported by its protocol. Defaults to one hour.
        default_prompt_cache_duration: Option<Duration>,
        /// Repairs tool history for translated routes and for Messages, Gemini
        /// `generateContent`, and Chat Completions targets.
        repair_history: Option<bool>,
        /// Allows translated tool-call IDs to carry reasoning seals or mark thinking for replay.
        seal_reasoning_in_tool_ids: Option<bool>,
        /// Maximum encoded size of a sealed or marked tool-call ID.
        max_sealed_id_bytes: Option<usize>,
        /// Allows descriptive text fallbacks for unsupported content.
        content_fallbacks: Option<bool>,
        /// Maximum size of a complete upstream response body.
        max_response_bytes: Option<usize>,
        /// Maximum size of an individual upstream SSE event.
        max_sse_event_bytes: Option<usize>,
        /// Additional upstream headers to allow. Credential and transport headers are
        /// filtered out. Adapter-generated headers take precedence. The outgoing
        /// `x-session-id` comes from [`ModelRequest::session_id`].
        forward_headers: Option<Vec<HeaderName>>,
        /// Enables internal JSON snapshot comments for trusted MPX-to-MPX traffic.
        /// This emits snapshots on streamed complete replies and accepts upstream
        /// snapshots for buffered replay. Leave disabled for untrusted upstreams.
        internal_stream_snapshots: Option<bool>,
    ) -> Self {
        let builtins = [
            Arc::new(InteractionsAdapter) as Arc<dyn ProtocolAdapter>,
            Arc::new(MessagesAdapter),
            Arc::new(ResponsesAdapter::default()),
            Arc::new(ChatCompletionsAdapter),
            Arc::new(GenerateContentAdapter),
        ];
        let mut registered_adapters = Vec::new();
        for adapter in adapters.into_iter().rev().chain(builtins) {
            let protocol = adapter.protocol();
            if !registered_adapters
                .iter()
                .any(|(name, _)| name == &protocol)
            {
                registered_adapters.push((protocol, adapter));
            }
        }
        let defaults = AdapterOptions::default();
        let mut options = AdapterOptions {
            loss_policy: loss_policy.unwrap_or(defaults.loss_policy),
            default_max_tokens: default_max_tokens.or(defaults.default_max_tokens),
            default_prompt_cache_duration: default_prompt_cache_duration
                .or(defaults.default_prompt_cache_duration),
            repair_history: repair_history.unwrap_or(defaults.repair_history),
            seal_reasoning_in_tool_ids: seal_reasoning_in_tool_ids
                .unwrap_or(defaults.seal_reasoning_in_tool_ids),
            max_sealed_id_bytes: max_sealed_id_bytes.unwrap_or(defaults.max_sealed_id_bytes),
            content_fallbacks: content_fallbacks.unwrap_or(defaults.content_fallbacks),
            max_response_bytes: max_response_bytes.unwrap_or(defaults.max_response_bytes),
            max_sse_event_bytes: max_sse_event_bytes.unwrap_or(defaults.max_sse_event_bytes),
            forward_headers: forward_headers.unwrap_or(defaults.forward_headers),
            internal_stream_snapshots: internal_stream_snapshots
                .unwrap_or(defaults.internal_stream_snapshots),
        };
        options
            .forward_headers
            .retain(|name| !is_forbidden_request_header(name.as_str()));
        Self {
            inner: Arc::new(TranslatorInner {
                adapters: registered_adapters,
                cache_rejections: UpstreamCache::new(256, Duration::from_mins(15)),
                options: Arc::new(options),
                routes,
                token_count_policy,
            }),
        }
    }
}

fn cache_profile(
    request: &http::Request<ModelRequest>,
    protocol: Protocol,
    scope: Option<&UpstreamScope>,
) -> PromptCacheProfile {
    request
        .context()
        .and_then(RequestContext::prompt_cache_profile)
        .unwrap_or_else(|| {
            scope.map_or_else(
                || PromptCacheProfile::for_protocol(protocol),
                |scope| PromptCacheProfile::for_upstream(&scope.base_uri),
            )
        })
}

#[cfg(feature = "http-body")]
pub(crate) async fn collect_upstream<B>(body: B, limit: usize) -> Result<Bytes>
where
    B: HttpBody<Data = Bytes>,
    B::Error: Into<BoxError>,
{
    Limited::new(body, limit)
        .collect()
        .await
        .map(http_body_util::Collected::to_bytes)
        .map_err(|error| {
            if error.is::<LengthLimitError>() {
                upstream_body_limit(limit)
            } else {
                box_body_error(error)
            }
        })
}

#[cfg(feature = "http-body")]
fn upstream_body_limit(limit: usize) -> Error {
    Error::Body {
        message: format!("upstream response exceeds the {limit}-byte limit"),
    }
}

/// Decodes an upstream event-stream body into a streaming response.
#[cfg(feature = "http-body")]
fn decoded_stream_response(
    parts: http::response::Parts,
    body: impl Stream<Item = Result<Bytes>> + Send + 'static,
    adapter: &dyn ProtocolAdapter,
    cx: AdapterContext,
) -> http::Response<ModelResponseBody> {
    let protocol = adapter.protocol();
    let snapshot = cx
        .options
        .internal_stream_snapshots
        .then(|| StreamSnapshot::new(protocol));
    let stream = decode_event_stream(
        body,
        adapter.stream_decoder(),
        cx,
        protocol,
        snapshot.clone(),
    );
    let stream = match snapshot {
        Some(snapshot) => stream.with_snapshot(snapshot),
        None => stream,
    };
    http::Response::from_parts(parts, ModelResponseBody::Stream(stream))
}

#[cfg(feature = "http-body")]
pub(crate) fn bytes_body(bytes: Bytes) -> Body {
    Full::new(bytes).map_err(|never| match never {}).boxed()
}

#[cfg(feature = "http-body")]
pub(crate) fn box_body_error(error: impl Into<BoxError>) -> Error {
    let error = error.into();
    Error::Interrupted {
        message: error.to_string(),
    }
}

/// Fills an upstream error's status, request ID, and retry delay from its response head.
pub(crate) fn error_header_details(error: &mut ApiError, parts: &http::response::Parts) {
    let header = |name: &str| {
        parts
            .headers
            .get(name)
            .and_then(|value| value.to_str().ok())
            .map(str::trim)
    };
    error.status.get_or_insert(parts.status.as_u16());
    if error.request_id.is_none() {
        error.request_id = ["request-id", "x-request-id"]
            .into_iter()
            .find_map(header)
            .filter(|id| !id.is_empty())
            .map(str::to_owned);
    }
    if error.retry_after.is_none() {
        let seconds = |text: &str| {
            text.parse::<f64>()
                .ok()
                .filter(|seconds| seconds.is_finite() && *seconds >= 0.0)
                .and_then(|seconds| Duration::try_from_secs_f64(seconds).ok())
        };
        error.retry_after = header("retry-after-ms")
            .and_then(seconds)
            .map(|delay| delay / 1000)
            .or_else(|| header(header::RETRY_AFTER.as_str()).and_then(seconds));
    }
}

/// Reclassifies an upstream context-window overflow so every client protocol
/// can emit its native overflow error, which clients use to auto-compact.
///
/// Matches the provider's message or code, and HTTP 413 from a model API.
pub(crate) fn classify_context_overflow(error: &mut ApiError, status: Option<StatusCode>) {
    if matches!(
        error.kind,
        ApiErrorKind::ContextLengthExceeded
            | ApiErrorKind::Authentication
            | ApiErrorKind::Permission
            | ApiErrorKind::RateLimit
    ) {
        return;
    }
    if status == Some(StatusCode::PAYLOAD_TOO_LARGE)
        || crate::error::is_context_overflow(&error.message)
        || error
            .code
            .as_deref()
            .is_some_and(crate::error::is_context_overflow)
    {
        error.kind = ApiErrorKind::ContextLengthExceeded;
    }
}

/// Approximates a request's input tokens when no upstream can count them.
///
/// The estimate is about one token per four bytes of the serialized prompt
/// (instructions, messages, and tools), with each inline media item counted
/// as a fixed 1024 tokens instead of its encoded size. It is approximate.
#[cfg(feature = "http-body")]
fn estimate_token_count(
    request: &ModelRequest,
    endpoint: &Endpoint,
    diagnostics: &Diagnostics,
) -> TokenCount {
    diagnostics.push(Diagnostic {
        severity: crate::DiagnosticSeverity::Warning,
        kind: DiagnosticKind::Approximated,
        protocol: endpoint.protocol(),
        path: "count_tokens".to_owned(),
        message: "the selected route returns a local token count estimate".to_owned(),
    });
    TokenCount::Estimated(estimate_input_tokens(request))
}

#[cfg(feature = "http-body")]
fn estimate_input_tokens(request: &ModelRequest) -> u64 {
    const MEDIA_TOKENS: u64 = 1024;
    let mut media = 0_u64;
    let mut prompt = std::borrow::Cow::Borrowed(request);
    if any_media_source(request, |_| true) {
        prompt.to_mut().visit_blocks_mut(&mut |block| {
            if let Some(source) = block.media_source_mut() {
                media = media.saturating_add(MEDIA_TOKENS);
                *source = crate::MediaSource::Url {
                    url: String::new(),
                    media_type: None,
                };
            }
        });
    }
    let bytes = [
        crate::sse::serialized_size(&prompt.instructions),
        crate::sse::serialized_size(&prompt.messages),
        crate::sse::serialized_size(&prompt.tools),
    ]
    .into_iter()
    .map(Result::unwrap_or_default)
    .fold(0_usize, usize::saturating_add);
    u64::try_from(bytes)
        .unwrap_or(u64::MAX)
        .div_ceil(4)
        .saturating_add(media)
}

/// Rewrites URL-safe or unpadded inline base64 media as standard base64.
///
/// The rewrite is lossless, so it is recorded without consulting the loss policy.
/// Whether any inline media in `request` needs base64 normalization.
fn needs_media_normalization(request: &ModelRequest) -> bool {
    any_media_source(request, crate::MediaSource::needs_base64_normalization)
}

fn any_media_source(
    request: &ModelRequest,
    predicate: impl Fn(&crate::MediaSource) -> bool,
) -> bool {
    fn any(
        blocks: &[crate::ContentBlock],
        predicate: &impl Fn(&crate::MediaSource) -> bool,
    ) -> bool {
        blocks.iter().any(|block| match block {
            crate::ContentBlock::Image { source, .. }
            | crate::ContentBlock::File { source, .. }
            | crate::ContentBlock::Audio { source, .. } => predicate(source),
            crate::ContentBlock::ToolResult { content, .. } => any(content, predicate),
            _ => false,
        })
    }
    any(&request.instructions, &predicate)
        || request
            .messages
            .iter()
            .any(|message| any(&message.content, &predicate))
}

fn normalize_inline_media(request: &mut ModelRequest, target: Protocol, diagnostics: &Diagnostics) {
    let mut changed = false;
    request.visit_blocks_mut(&mut |block| {
        if let Some(source) = block.media_source_mut() {
            changed |= source.normalize_base64();
        }
    });
    if changed {
        diagnostics.push(Diagnostic {
            severity: crate::DiagnosticSeverity::Info,
            kind: DiagnosticKind::Approximated,
            protocol: target,
            path: "messages.content.source".to_owned(),
            message: "URL-safe or unpadded inline base64 was rewritten as standard base64"
                .to_owned(),
        });
    }
}

/// Returns the current Unix time in seconds, for `created`.
pub(crate) fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}

#[cfg(test)]
mod sniff_tests {
    use crate::sse::looks_like_event_stream;

    #[test]
    fn sse_sniff_requires_a_terminated_sse_line() {
        assert!(looks_like_event_stream(b"data: {}\n\n"));
        assert!(looks_like_event_stream(b": ping\n\ndata: {}\n\n"));
        assert!(looks_like_event_stream(
            b"\xef\xbb\xbf event: x\r\ndata: 1\r\n\r\n"
        ));
        // A JSON-ish body that begins with a colon is not an event stream.
        assert!(!looks_like_event_stream(b":{\"\":tr"));
        assert!(!looks_like_event_stream(b":{\"a\":1}\n"));
        assert!(!looks_like_event_stream(b"{\"id\":1}"));
        // An unterminated line is not enough to commit to a stream.
        assert!(!looks_like_event_stream(b"data: {}"));
        // Blank and comment lines alone, or before garbage, are not a stream.
        assert!(!looks_like_event_stream(b"\n\n\t\n:\n\n\t\xf5\xf5"));
        assert!(!looks_like_event_stream(b": ping\n\n"));
        // Field lines without any data line are not a stream.
        assert!(!looks_like_event_stream(b"id:\n"));
        assert!(!looks_like_event_stream(b"event: x\nretry: 5\n"));
        assert!(looks_like_event_stream(b"id: 1\nevent: x\ndata: {}\n\n"));
    }
}
