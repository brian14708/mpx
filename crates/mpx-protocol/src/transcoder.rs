use std::{
    fmt,
    sync::Arc,
    time::{Duration, Instant},
};

use futures_util::{TryStreamExt, stream};
use http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};
use serde_json::{Value, value::RawValue};

use crate::{
    ApiError, ApiErrorKind, ClientContext, Codec, CodecContext, ContentBlock, Diagnostic,
    DiagnosticKind, DiagnosticStage, Diagnostics, Endpoint, Error, LossPolicy, ModelRequest,
    ModelResponseBody, Protocol, RequestContext, RequestExt as _, ResponseStreamDecoder, Result,
    RouteMatcher, TokenCount, UpstreamScope, WireResponseBody,
    anthropic_messages::MessagesCodec,
    capability::{RouteCapabilities, TokenCountMode},
    gemini::GenerateContentCodec,
    headers::{
        apply_response_headers, forward_header, is_forbidden_request_header, model_headers,
        request_headers,
    },
    interactions::InteractionsCodec,
    json, native_content,
    openai_chat::ChatCompletionsCodec,
    openai_responses::{ResponsesCodec, ToolAliases},
    operation::Operation,
    prompt_cache::{self, CacheEncodeContext, DecodedCache, RejectedCacheFields, SentCacheFields},
    protocol_codec::CodecOptions,
    sse::{decode_event_stream, encode_event_stream, encode_events},
    upstream_cache::UpstreamCache,
    validate::{history_may_change, needs_repair, repair_history, validate_request},
    wire::{decode_complete, decode_error},
};

/// Outbound request paired with the transcoder for that attempt's reply.
#[derive(Debug)]
pub struct PreparedRequest {
    /// Wire request. Resolve its URI against the upstream origin before sending.
    pub wire: http::Request<Box<RawValue>>,
    /// Upstream decoder and original-client encoder for this request.
    pub reply: ReplyTranscoder,
}

/// Translates a prepared request's upstream response back to its client.
#[derive(Debug, Clone)]
pub struct ReplyTranscoder {
    client: ClientContext,
    transcoder: Transcoder,
    endpoint: Endpoint,
    diagnostics: Diagnostics,
    tool_aliases: Option<Arc<ToolAliases>>,
    sent_cache_fields: Option<SentCacheFields>,
}

impl ReplyTranscoder {
    /// Returns the original client's response preferences.
    #[must_use]
    pub const fn client_context(&self) -> &ClientContext {
        &self.client
    }

    /// Returns the selected upstream operation and protocol.
    #[must_use]
    pub const fn upstream_endpoint(&self) -> &Endpoint {
        &self.endpoint
    }

    /// Returns the shared log of request and response translation diagnostics.
    #[must_use]
    pub const fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    /// Decodes raw JSON or already-framed SSE for this attempt.
    pub fn decode_reply(
        &self,
        mut upstream: http::Response<WireResponseBody>,
    ) -> Result<http::Response<ModelResponseBody>> {
        let endpoint = self.upstream_endpoint();
        upstream.extensions_mut().insert(self.diagnostics.clone());
        let mut response =
            self.transcoder
                .decode_reply_for(upstream, endpoint, self.tool_aliases.clone())?;
        if let Some(cache) = &self.sent_cache_fields {
            response.extensions_mut().insert(cache.clone());
        }
        Ok(response)
    }

    /// Options the caller can use when collecting and framing an upstream reply.
    #[must_use]
    pub fn codec_options(&self) -> &CodecOptions {
        self.transcoder.codec_options()
    }

    /// Creates an incremental decoder for the provider's already-framed SSE payloads.
    pub fn response_stream_decoder(&self) -> Result<ResponseStreamDecoder> {
        let endpoint = self.upstream_endpoint();
        if !endpoint.is_generation() || endpoint.is_compaction() {
            return Err(Error::InvalidRequest {
                protocol: Some(endpoint.protocol()),
                message: "expected a streaming-capable generation endpoint".to_owned(),
            });
        }
        self.transcoder.response_stream_decoder_for(
            endpoint.protocol(),
            self.diagnostics.clone(),
            self.tool_aliases.clone(),
        )
    }

    /// Buffers a streamed reply into a complete or error reply when the client
    /// expects a non-streaming response.
    pub async fn buffer_stream(
        &self,
        mut response: http::Response<ModelResponseBody>,
    ) -> Result<http::Response<ModelResponseBody>> {
        response.extensions_mut().insert(self.diagnostics.clone());
        self.transcoder.buffer_stream(response, &self.client).await
    }

    /// Encodes a model reply as raw JSON or parsed SSE frames in the client's protocol.
    ///
    /// When encoding a streamed reply for a non-streaming client, call
    /// [`Self::buffer_stream`] first.
    pub fn encode_reply(
        &self,
        mut response: http::Response<ModelResponseBody>,
    ) -> Result<http::Response<WireResponseBody>> {
        response.extensions_mut().insert(self.diagnostics.clone());
        self.transcoder.encode_reply(response, &self.client)
    }
}

/// Controls whether routes may return local token-count estimates.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum TokenCountPolicy {
    /// Require a native token-counting endpoint.
    #[default]
    NativeOnly,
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
    protocol: Option<Protocol>,
    codec: Option<&dyn Codec>,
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
        codec
            .map_or(&[][..], Codec::session_headers)
            .iter()
            .copied(),
    );
    let check = |session: &mut Option<String>, value: &str| {
        let value = value.trim();
        if !value.is_empty() {
            match session.as_deref() {
                Some(current) if current != value => {
                    let message = "conflicting session identifiers".to_owned();
                    return Err(Error::InvalidRequest { protocol, message });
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
    if let Some((codec, request)) = codec.zip(request) {
        for value in codec.body_session_ids(request) {
            check(&mut session, &value)?;
        }
    }
    if session.is_none() {
        for name in codec.map_or(&[][..], Codec::fallback_session_headers) {
            check_header(&mut session, name)?;
        }
    }
    Ok(session)
}

struct TranscoderInner {
    codecs: Vec<(Protocol, Arc<dyn Codec>)>,
    rejected_cache_fields: UpstreamCache<String, RejectedCacheFields>,
    options: Arc<CodecOptions>,
    routes: Vec<RouteMatcher>,
    token_count_policy: TokenCountPolicy,
}

impl fmt::Debug for TranscoderInner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TranscoderInner")
            .field(
                "protocols",
                &self
                    .codecs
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

/// A shareable registry of codecs for parsed model requests and replies.
///
/// `Transcoder::default()` registers all built-in protocol codecs. Use
/// [`Transcoder::builder`] to add routes, change translation policy, or replace a
/// protocol codec without changing middleware. Clones share learned upstream
/// capabilities.
#[derive(Debug, Clone)]
pub struct Transcoder {
    inner: Arc<TranscoderInner>,
}

impl Transcoder {
    /// Classifies a parsed request head using the configured routes and codecs.
    ///
    /// Unlike [`Self::detect`], falls back to a passthrough endpoint for a
    /// recognized protocol path without a matching route or operation.
    #[must_use]
    pub fn classify(&self, parts: &http::request::Parts) -> Option<Endpoint> {
        self.detect(parts)
            .or_else(|| Protocol::hint(parts).map(Endpoint::passthrough))
    }

    /// Finds endpoint metadata, including the model in the path and the stream flag.
    ///
    /// An explicit endpoint or configured route can identify a protocol for
    /// caller-handled HTTP. Unmatched requests have no endpoint.
    #[must_use]
    pub fn detect(&self, parts: &http::request::Parts) -> Option<Endpoint> {
        parts
            .extensions
            .get::<Endpoint>()
            .cloned()
            .or_else(|| {
                self.inner
                    .routes
                    .iter()
                    .find_map(|route| route.detect(parts))
            })
            .or_else(|| Operation::detect_endpoint(parts))
            .or_else(|| {
                self.inner
                    .codecs
                    .iter()
                    .find_map(|(_, codec)| codec.detect_endpoint(parts))
            })
    }

    fn require_endpoint(&self, parts: &http::request::Parts) -> Result<Endpoint> {
        self.detect(parts)
            .filter(|endpoint| !endpoint.is_passthrough())
            .ok_or_else(|| Error::NotFound {
                path: parts.uri.path().to_owned(),
            })
    }

    /// Returns the registered codec for the protocol.
    #[must_use]
    pub fn codec(&self, protocol: Protocol) -> Option<Arc<dyn Codec>> {
        self.find_codec(protocol).cloned()
    }

    /// Applies learned capabilities before the first upstream dispatch.
    ///
    /// Call after routing and model selection, on routes where request repair
    /// is enabled. Returns true if the upstream codec edited the request.
    pub fn apply_cached_repair(
        &self,
        request: &mut http::Request<ModelRequest>,
        upstream: &UpstreamScope,
    ) -> bool {
        self.repair_request(request, upstream.protocol, |codec, request| {
            codec.apply_cached_repair(request, upstream)
        })
    }

    /// Prepares a corrected request after an upstream HTTP 400 error response,
    /// handling both learned prompt-cache rejections and codec-specific parameter
    /// repairs.
    ///
    /// Returns true if the request can be dispatched again. The caller
    /// controls the retry budget.
    pub fn prepare_retry(
        &self,
        request: &mut http::Request<ModelRequest>,
        upstream: &UpstreamScope,
        status: StatusCode,
        extensions: &http::Extensions,
        error: &ApiError,
    ) -> bool {
        if status != StatusCode::BAD_REQUEST {
            return false;
        }
        if extensions
            .get::<SentCacheFields>()
            .is_some_and(|sent| self.retry_cache_rejection(request, upstream, sent, error))
        {
            return true;
        }
        self.prepare_codec_retry(request, upstream, status, error)
    }

    /// Prepares a corrected request from a status and API error without a
    /// decoded response envelope (codec-specific parameter repairs only).
    pub(crate) fn prepare_codec_retry(
        &self,
        request: &mut http::Request<ModelRequest>,
        upstream: &UpstreamScope,
        status: StatusCode,
        error: &ApiError,
    ) -> bool {
        self.repair_request(request, upstream.protocol, |codec, request| {
            status == StatusCode::BAD_REQUEST && codec.prepare_retry(request, upstream, error)
        })
    }

    fn repair_request(
        &self,
        request: &mut http::Request<ModelRequest>,
        upstream: Protocol,
        repair: impl FnOnce(&dyn Codec, &mut http::Request<ModelRequest>) -> bool,
    ) -> bool {
        if self.inner.options.loss_policy == LossPolicy::Reject
            || request
                .context()
                .and_then(RequestContext::endpoint)
                .is_some_and(|endpoint| !endpoint.is_generation())
        {
            return false;
        }
        self.find_codec(upstream)
            .is_some_and(|codec| repair(codec.as_ref(), request))
    }

    fn find_codec(&self, protocol: Protocol) -> Option<&Arc<dyn Codec>> {
        self.inner
            .codecs
            .iter()
            .find_map(|(name, codec)| (*name == protocol).then_some(codec))
    }

    fn protocol_codec(&self, protocol: Protocol) -> Result<&dyn Codec> {
        self.registered_codec(protocol).map(Arc::as_ref)
    }

    fn registered_codec(&self, protocol: Protocol) -> Result<&Arc<dyn Codec>> {
        self.find_codec(protocol)
            .ok_or_else(|| Error::InvalidRequest {
                protocol: Some(protocol),
                message: format!("no codec is registered for {protocol}"),
            })
    }

    /// Resolves a session ID from HTTP headers for routes served without decoding a request body.
    /// With no protocol, only the common session headers apply.
    ///
    /// # Errors
    /// Returns an error if the applicable headers contain conflicting session IDs.
    pub fn session_id_from_headers(
        &self,
        protocol: impl Into<Option<Protocol>>,
        headers: &HeaderMap,
    ) -> Result<Option<String>> {
        let protocol = protocol.into();
        request_session_id(
            protocol,
            protocol.and_then(|protocol| self.find_codec(protocol).map(Arc::as_ref)),
            &request_headers(headers),
            None,
            None,
        )
    }

    /// Reconcile a provider's wire session hint with the original request headers.
    ///
    /// Use this for native observation when the full request cannot be translated.
    /// Returns `None` when the codec cannot extract a body session hint.
    pub fn session_id_from_wire(
        &self,
        protocol: Protocol,
        headers: &HeaderMap,
        body: &RawValue,
    ) -> Result<Option<String>> {
        let Some(codec) = self.find_codec(protocol) else {
            return Ok(None);
        };
        let Some(hint) = codec.body_session_hint(body) else {
            return Ok(None);
        };
        request_session_id(
            Some(protocol),
            Some(codec.as_ref()),
            &request_headers(headers),
            None,
            Some(&hint),
        )
    }

    /// Decodes a client JSON request and attaches its [`RequestContext`].
    pub fn decode_request(
        &self,
        request: http::Request<Box<RawValue>>,
    ) -> Result<http::Request<ModelRequest>> {
        let (parts, body) = request.into_parts();
        let endpoint = self.require_endpoint(&parts)?;
        if endpoint.is_local() {
            return Err(Error::InvalidRequest {
                protocol: Some(endpoint.protocol()),
                message: "expected a JSON model endpoint".to_owned(),
            });
        }
        self.decode_request_for(parts, Some(body), endpoint)
    }

    /// Initializes a supported bodyless operation from its parsed request head.
    pub fn decode_request_head(
        &self,
        parts: http::request::Parts,
    ) -> Result<http::Request<ModelRequest>> {
        let endpoint = self.require_endpoint(&parts)?;
        if !endpoint.is_local() {
            return Err(Error::InvalidRequest {
                protocol: Some(endpoint.protocol()),
                message: "expected a local endpoint".to_owned(),
            });
        }
        self.decode_request_for(parts, None, endpoint)
    }

    fn decode_request_for(
        &self,
        mut parts: http::request::Parts,
        body: Option<Box<RawValue>>,
        endpoint: Endpoint,
    ) -> Result<http::Request<ModelRequest>> {
        let cx = CodecContext::new(
            Arc::clone(&self.inner.options),
            parts
                .extensions
                .get_or_insert_default::<RequestContext>()
                .diagnostics()
                .clone(),
        )
        .with_stage(DiagnosticStage::ClientRequestDecode);
        let codec = if endpoint.is_local() {
            None
        } else {
            Some(self.protocol_codec(endpoint.protocol())?)
        };
        let payload = || body.as_deref().expect("model endpoint has JSON");
        let (mut decoded, decoded_cache) = match codec {
            Some(codec) if endpoint.is_count_tokens() => (
                codec.decode_count_tokens_request(&endpoint, &parts, payload(), &cx)?,
                DecodedCache::default(),
            ),
            Some(codec) => {
                let protocol = endpoint.protocol();
                prompt_cache::decode_request_cache(protocol, payload(), |raw| {
                    codec.decode_request(&endpoint, &parts, raw, &cx)
                })?
            }
            None => (ModelRequest::default(), DecodedCache::default()),
        };
        if !endpoint.is_local() {
            let protocol = endpoint.protocol();
            decoded.protocol.get_or_insert(protocol);
            for message in &mut decoded.messages {
                message.stamp_protocol(protocol);
            }
        }
        if let Some(model) = endpoint.model_from_path() {
            model.clone_into(&mut decoded.model);
        }
        let stream = !endpoint.is_count_tokens() && (decoded.stream || endpoint.stream());
        let endpoint = endpoint.with_stream(stream);
        decoded.stream = endpoint.stream();
        let client =
            ClientContext::from_request(endpoint, &decoded, body.as_deref(), &parts.headers);
        decoded.session_id = request_session_id(
            Some(client.endpoint().protocol()),
            codec,
            client.headers(),
            Some(&decoded),
            None,
        )?;
        parts.extensions.remove::<Endpoint>();
        let context = parts.extensions.get_or_insert_default::<RequestContext>();
        context.client = Some(client);
        context.decoded_cache = decoded_cache;
        Ok(http::Request::from_parts(parts, decoded))
    }

    /// Encodes a model request for a selected upstream protocol.
    ///
    /// Uses the model request's attached [`RequestContext`] when present. A
    /// request without client context gets replies encoded in the upstream's
    /// own protocol.
    ///
    /// The request is borrowed so retry and continuation layers can amend and
    /// encode it again. Model requests use an allowlist and omit inbound queries.
    /// The caller authorizes any provider-side continuation before sending.
    pub fn encode_request(
        &self,
        request: &http::Request<ModelRequest>,
        protocol: Protocol,
    ) -> Result<PreparedRequest> {
        self.encode_routed(request, protocol, None, None)
    }

    /// Encodes for the selected upstream, using its verified scope and learned capabilities.
    /// Gemini cached-content references also require a matching verified origin recorded with
    /// [`RequestContext::set_source_prompt_cache_scope`].
    pub fn encode_request_for_upstream(
        &self,
        request: &http::Request<ModelRequest>,
        scope: &UpstreamScope,
    ) -> Result<PreparedRequest> {
        self.encode_routed(request, scope.protocol, Some(scope), None)
    }

    fn retry_cache_rejection(
        &self,
        request: &http::Request<ModelRequest>,
        scope: &UpstreamScope,
        sent: &SentCacheFields,
        error: &ApiError,
    ) -> bool {
        let rejected = sent.rejected(error);
        if !rejected.any_rejected() {
            return false;
        }
        let key = (scope.clone(), request.body().model.clone());
        let now = Instant::now();
        self.inner
            .rejected_cache_fields
            .merge(key, rejected, now, RejectedCacheFields::merge);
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
        if source.is_some_and(Endpoint::is_passthrough) {
            return Err(Error::InvalidRequest {
                protocol: Some(protocol),
                message: "expected a model route; the caller handles passthrough".to_owned(),
            });
        }
        let mut endpoint = match source {
            Some(source) if source.is_local() => {
                return Err(Error::InvalidRequest {
                    protocol: Some(source.protocol()),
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
                Endpoint::from(protocol).with_operation(Operation::CountTokens)
            }
            Some(source) if source.is_compaction() => {
                if protocol != Protocol::Responses {
                    return Err(Error::invalid_request(
                        protocol,
                        "Responses compaction requires a Responses upstream",
                    ));
                }
                Endpoint::responses_compaction()
            }
            _ => Endpoint::from(protocol),
        };
        let source_protocol = source.map_or(protocol, Endpoint::protocol);
        let diagnostics = diagnostics_override
            .or_else(|| context.map(RequestContext::diagnostics).cloned())
            .unwrap_or_default();
        let cx = CodecContext::new(Arc::clone(&self.inner.options), diagnostics.clone())
            .with_stage(DiagnosticStage::UpstreamRequestEncode);
        let origin = context.and_then(RequestContext::source_prompt_cache_scope);
        // A native cache reference requires an explicitly verified origin.
        let verified_origin = origin.is_some() && origin == scope;
        let origin_matches = match (origin, scope) {
            (Some(origin), Some(scope)) => origin == scope,
            (None, None) => true,
            _ => false,
        };
        let default_decoded = DecodedCache::default();
        let decoded_cache = context.map_or(&default_decoded, |context| &context.decoded_cache);
        let rejected_fields = scope
            .and_then(|scope| {
                self.inner.rejected_cache_fields.get(
                    &(scope.clone(), request.body().model.clone()),
                    Instant::now(),
                )
            })
            .unwrap_or_default();
        let mut tool_aliases = None;
        let mut encoded = {
            let codec = self.protocol_codec(protocol)?;
            let codec_capabilities = codec.capabilities();
            // Copied only when a step below must change the client's request.
            let mut prepared = std::borrow::Cow::Borrowed(request.body());
            let count_tokens = endpoint.is_count_tokens();
            prompt_cache::validate_request_cache(
                &prepared,
                source_protocol,
                protocol,
                verified_origin,
            )?;
            if count_tokens && prepared.stream {
                prepared.to_mut().stream = false;
            }
            if prepared.continuation.is_some()
                && (!codec_capabilities.server_continuation || source_protocol != protocol)
            {
                return Err(Error::InvalidRequest {
                    protocol: Some(protocol),
                    message: "server-side continuation requires its origin provider and protocol"
                        .to_owned(),
                });
            }
            let wrap_custom_tools =
                !matches!(protocol, Protocol::ChatCompletions | Protocol::Responses)
                    && (prepared
                        .tools
                        .iter()
                        .any(|tool| matches!(tool, crate::Tool::Custom { .. }))
                        || prepared
                            .messages
                            .iter()
                            .any(|message| has_custom_tool_call(&message.content, protocol)));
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
            native_content::project_request(&mut prepared, protocol, &cx)?;
            if needs_media_normalization(&prepared) {
                normalize_inline_media(prepared.to_mut(), protocol, &cx);
            }
            if self.inner.options.repair_history
                && needs_repair(source_protocol, protocol)
                && history_may_change(&prepared)
            {
                repair_history(prepared.to_mut(), protocol, &cx)?;
            }
            validate_request(&prepared, &endpoint, source_protocol, &cx)?;
            if let Some(manifest) = capabilities {
                manifest.validate(&prepared, protocol)?;
            }
            let mut cx = cx;
            if let Some(profile) = context
                .and_then(RequestContext::model_capabilities)
                .filter(|profile| profile.protocol() == protocol)
                .copied()
            {
                cx = cx.with_model_capabilities(profile);
            }
            let encoded = if count_tokens {
                let count_cx = cx.clone().with_count_tokens(true);
                let encoded = codec.encode_request(&prepared, client, &count_cx)?;
                codec.encode_count_tokens_request(encoded, &prepared, &cx)?
            } else {
                cx.preserve_cache_parts =
                    prompt_cache::requires_cache_sites(&prepared, decoded_cache);
                let encode_context = CacheEncodeContext {
                    protocol,
                    decoded: decoded_cache,
                    translated: source_protocol != protocol,
                    origin_matches,
                    rejected_fields,
                };
                cx.check_unmarked_chat = encode_context.is_cache_free_chat(&prepared);
                let mut encoded = codec.encode_request(&prepared, client, &cx)?;
                let project = |raw: &RawValue| {
                    let (parts, ()) = http::Request::new(()).into_parts();
                    codec.decode_request(&endpoint, &parts, raw, &CodecContext::default())
                };
                prompt_cache::encode_request_cache(
                    encode_context,
                    &prepared,
                    &mut encoded,
                    &cx,
                    project,
                )?;
                encoded
            };
            endpoint = endpoint.with_stream(prepared.stream);
            encoded
        };
        self.forward_request_headers(
            source_protocol,
            protocol,
            client,
            request.body().session_id.as_deref(),
            encoded.headers_mut(),
        )?;
        let sent_cache_fields = encoded.extensions_mut().remove::<SentCacheFields>();
        let client = client
            .cloned()
            .unwrap_or_else(|| ClientContext::new(endpoint.clone()));
        Ok(PreparedRequest {
            wire: encoded,
            reply: ReplyTranscoder {
                client,
                transcoder: self.clone(),
                endpoint,
                diagnostics,
                tool_aliases,
                sent_cache_fields,
            },
        })
    }

    /// Applies the registered model protocol's forwarding rules to a parsed request head.
    pub fn forward_request_headers(
        &self,
        source: Protocol,
        target: Protocol,
        client: Option<&ClientContext>,
        session_id: Option<&str>,
        headers: &mut HeaderMap,
    ) -> Result<()> {
        let forward_headers = &self.inner.options.forward_headers;
        if let Some(client) = client {
            self.protocol_codec(target)?
                .apply_request_headers(source, client.headers(), headers);
            for name in forward_headers {
                forward_header(client.headers(), headers, name);
            }
        }
        let name = HeaderName::from_static("x-session-id");
        if forward_headers.contains(&name) {
            let session_id = session_id
                .filter(|value| !value.is_empty())
                .and_then(|value| HeaderValue::from_str(value).ok())
                .filter(|value| value.to_str().is_ok());
            if let Some(session_id) = session_id {
                headers.insert(name, session_id);
            } else {
                headers.remove(name);
            }
        }
        Ok(())
    }

    /// Returns a local reply when the endpoint calls for an estimated token count.
    ///
    /// Returns `None` for model requests and native token-count operations.
    /// Returns an error when the selected route cannot count tokens under the configured policy.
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
            .find_codec(protocol)
            .is_some_and(|codec| codec.capabilities().count_tokens);
        let mode = capabilities.map_or(
            if native {
                TokenCountMode::Native
            } else {
                TokenCountMode::Estimate
            },
            |route| route.token_count,
        );
        match mode {
            TokenCountMode::Native if native => Ok(CountMethod::Native),
            TokenCountMode::Estimate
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

    /// Returns the transcoder configuration used by codecs and HTTP transports.
    #[must_use]
    pub fn codec_options(&self) -> &CodecOptions {
        &self.inner.options
    }

    /// Creates an incremental decoder for parsed SSE frames in a provider protocol.
    pub fn response_stream_decoder(&self, protocol: Protocol) -> Result<ResponseStreamDecoder> {
        self.response_stream_decoder_for(protocol, Diagnostics::default(), None)
    }

    fn response_stream_decoder_for(
        &self,
        protocol: Protocol,
        diagnostics: Diagnostics,
        tool_aliases: Option<Arc<ToolAliases>>,
    ) -> Result<ResponseStreamDecoder> {
        let mut cx = CodecContext::new(Arc::clone(&self.inner.options), diagnostics)
            .with_stage(DiagnosticStage::UpstreamResponseDecode);
        cx.tool_aliases = tool_aliases;
        Ok(ResponseStreamDecoder::new(
            self.protocol_codec(protocol)?.stream_decoder(),
            cx,
        ))
    }

    /// Decodes a parsed reply for a generation or token-count endpoint.
    pub fn decode_reply(
        &self,
        response: http::Response<WireResponseBody>,
        endpoint: impl Into<Endpoint>,
    ) -> Result<http::Response<ModelResponseBody>> {
        self.decode_reply_for(response, &endpoint.into(), None)
    }

    fn decode_reply_for(
        &self,
        response: http::Response<WireResponseBody>,
        endpoint: &Endpoint,
        tool_aliases: Option<Arc<ToolAliases>>,
    ) -> Result<http::Response<ModelResponseBody>> {
        let (mut parts, body) = response.into_parts();
        if endpoint.is_passthrough() || endpoint.is_local() {
            return Err(Error::InvalidRequest {
                protocol: Some(endpoint.protocol()),
                message: "expected a generation or token-count endpoint".to_owned(),
            });
        }
        let protocol = endpoint.protocol();
        let codec = self.protocol_codec(protocol)?;
        let diagnostics = parts
            .extensions
            .get_or_insert_default::<Diagnostics>()
            .clone();
        let body = match body {
            WireResponseBody::Json(raw) => {
                if parts.status.is_success() && endpoint.is_count_tokens() {
                    let count: Value = json::from_raw(protocol, &raw)?;
                    let field = self.count_tokens_field(protocol);
                    let count = count[field].as_u64().ok_or_else(|| Error::Body {
                        message: format!("{protocol} token count reply has no valid {field} count"),
                    })?;
                    ModelResponseBody::TokenCount(TokenCount::Upstream(count))
                } else if parts.status.is_success() {
                    let mut cx = CodecContext::new(Arc::clone(&self.inner.options), diagnostics)
                        .with_stage(DiagnosticStage::UpstreamResponseDecode);
                    cx.tool_aliases = tool_aliases;
                    let response = decode_complete(codec, &parts, &raw, &cx)?;
                    ModelResponseBody::Complete(response)
                } else {
                    let error = decode_error(codec, &parts, &raw);
                    ModelResponseBody::Error(error)
                }
            }
            WireResponseBody::Sse(frames)
                if parts.status.is_success()
                    && !endpoint.is_count_tokens()
                    && !endpoint.is_compaction() =>
            {
                let decoder =
                    self.response_stream_decoder_for(protocol, diagnostics, tool_aliases)?;
                ModelResponseBody::Stream(decode_event_stream(frames, decoder, protocol))
            }
            WireResponseBody::Sse(_) => {
                return Err(Error::InvalidRequest {
                    protocol: Some(protocol),
                    message: "expected a JSON reply for errors, token counts, and compaction"
                        .to_owned(),
                });
            }
        };
        Ok(http::Response::from_parts(parts, body))
    }

    /// Buffers a streamed reply into a complete or error reply when the client
    /// expects a non-streaming response.
    pub async fn buffer_stream(
        &self,
        response: http::Response<ModelResponseBody>,
        client: &ClientContext,
    ) -> Result<http::Response<ModelResponseBody>> {
        if client.endpoint().stream() || !matches!(response.body(), ModelResponseBody::Stream(_)) {
            return Ok(response);
        }
        let (mut parts, body) = response.into_parts();
        let ModelResponseBody::Stream(mut events) = body else {
            unreachable!();
        };
        let protocol = client.endpoint().protocol();
        let diagnostics = parts
            .extensions
            .get_or_insert_default::<Diagnostics>()
            .clone();
        let cx = CodecContext::new(Arc::clone(&self.inner.options), diagnostics)
            .with_stage(DiagnosticStage::ClientResponseEncode);
        let mut accumulator = crate::ResponseAccumulator::new();
        let mut projection = native_content::StreamProjection::new(protocol);
        let limit = self.inner.options.max_response_bytes;
        let mut bytes = 0_usize;
        while let Some(event) = events.try_next().await? {
            bytes = bytes.saturating_add(event.estimated_bytes());
            if bytes > limit {
                return Err(Error::Body {
                    message: format!("buffered upstream stream exceeds the {limit}-byte limit"),
                });
            }
            accumulator.extend(projection.push(event, &cx)?);
        }
        let body = if let Some(error) = accumulator.error() {
            ModelResponseBody::Error(error.clone())
        } else if !accumulator.is_complete() {
            return Err(Error::Interrupted {
                message: "generation stream ended without a terminal event".to_owned(),
            });
        } else {
            ModelResponseBody::Complete(accumulator.finish())
        };
        Ok(http::Response::from_parts(parts, body))
    }

    /// Encodes a model reply for a caller that will handle HTTP or SSE framing.
    ///
    /// This method is synchronous. When encoding a [`ModelResponseBody::Stream`]
    /// for a non-streaming client, call [`Self::buffer_stream`] first.
    pub fn encode_reply(
        &self,
        response: http::Response<ModelResponseBody>,
        client: &ClientContext,
    ) -> Result<http::Response<WireResponseBody>> {
        if client.endpoint().is_passthrough() || client.endpoint().is_local() {
            return Err(Error::InvalidRequest {
                protocol: Some(client.endpoint().protocol()),
                message: "expected a generation or token-count endpoint".to_owned(),
            });
        }
        let (parts, body) = response.into_parts();
        self.encode_model_response(parts, body, client)
    }

    fn encode_model_response(
        &self,
        mut parts: http::response::Parts,
        body: ModelResponseBody,
        client: &ClientContext,
    ) -> Result<http::Response<WireResponseBody>> {
        let forwarded = model_headers(&parts.headers);
        let content_type = parts.headers.remove(header::CONTENT_TYPE);
        parts.headers.clear();
        if let Some(content_type) = content_type {
            parts.headers.insert(header::CONTENT_TYPE, content_type);
        }
        let mut encoded = self.encode_model_payload(parts, body, client)?;
        apply_response_headers(encoded.headers_mut(), &forwarded);
        Ok(encoded)
    }

    fn encode_model_payload(
        &self,
        mut parts: http::response::Parts,
        body: ModelResponseBody,
        client: &ClientContext,
    ) -> Result<http::Response<WireResponseBody>> {
        let protocol = client.endpoint().protocol();
        let client_codec = || self.protocol_codec(protocol);
        let diagnostics = parts
            .extensions
            .get_or_insert_default::<Diagnostics>()
            .clone();
        let cx = CodecContext::new(Arc::clone(&self.inner.options), diagnostics)
            .with_stage(DiagnosticStage::ClientResponseEncode);
        match body {
            ModelResponseBody::TokenCount(count) => {
                if !client.endpoint().is_count_tokens() {
                    return Err(Error::InvalidRequest {
                        protocol: Some(protocol),
                        message: "count returned for an endpoint that does not accept token counts"
                            .to_owned(),
                    });
                }
                let mut count = serde_json::json!({
                    self.count_tokens_field(protocol): count.value()
                });
                if protocol == Protocol::Responses {
                    count["object"] = serde_json::json!("response.input_tokens");
                }
                let mut response = json_response(
                    parts.status,
                    WireResponseBody::Json(json::to_raw(protocol, &count)?),
                );
                response.extensions_mut().extend(parts.extensions);
                Ok(response)
            }
            ModelResponseBody::Complete(mut response) => {
                let codec = client_codec()?;
                native_content::project_response(&mut response, protocol, &cx)?;
                let stream = client.endpoint().stream();
                if stream {
                    // A complete response already knows the prompt counts Messages emits up front.
                    let opening_usage = (protocol == Protocol::Messages).then(|| crate::Usage {
                        input_tokens: response.usage.input_tokens,
                        cached_input_tokens: response.usage.cached_input_tokens,
                        cache_writes: response.usage.cache_writes.clone(),
                        ..crate::Usage::default()
                    });
                    let stream_events =
                        response.into_stream_events_with_opening_usage(opening_usage);
                    let frames = encode_events(stream_events, codec.stream_encoder(client), &cx)?;
                    let frames = stream::iter(frames.into_iter().map(Ok));
                    return Ok(stream_response(
                        parts,
                        WireResponseBody::Sse(Box::pin(frames)),
                    ));
                }
                let mut encoded = codec.encode_response(&response, client, &cx)?;
                encoded.extensions_mut().extend(parts.extensions);
                Ok(encoded.map(WireResponseBody::Json))
            }
            ModelResponseBody::Error(error) => Ok(encode_response_error(
                client_codec()?
                    .encode_error(&error)
                    .map(WireResponseBody::Json),
                parts,
                error.http_status(),
            )),
            ModelResponseBody::Stream(events) => {
                let codec = client_codec()?;
                if !client.endpoint().stream() {
                    return Err(Error::InvalidRequest {
                        protocol: Some(protocol),
                        message: "buffer the stream with `buffer_stream` before encoding a non-streaming reply"
                            .to_owned(),
                    });
                }
                let frames =
                    encode_event_stream(events, codec.stream_encoder(client), protocol, cx);
                Ok(stream_response(parts, WireResponseBody::Sse(frames)))
            }
        }
    }

    /// Names the count field of a protocol's token-count reply.
    fn count_tokens_field(&self, protocol: Protocol) -> &'static str {
        self.find_codec(protocol).map_or_else(
            || protocol.count_tokens_field(),
            |codec| codec.count_tokens_field(),
        )
    }

    /// Encodes an API error as JSON for the selected model protocol.
    pub fn encode_api_error(
        &self,
        protocol: Protocol,
        error: &ApiError,
    ) -> Result<http::Response<Box<RawValue>>> {
        Ok(self.protocol_codec(protocol)?.encode_error(error))
    }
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

fn encode_response_error<B>(
    mut response: http::Response<B>,
    parts: http::response::Parts,
    error_status: StatusCode,
) -> http::Response<B> {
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
fn stream_response<B>(mut parts: http::response::Parts, body: B) -> http::Response<B> {
    parts.headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream"),
    );
    parts
        .headers
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    http::Response::from_parts(parts, body)
}

impl Default for Transcoder {
    fn default() -> Self {
        Self::builder().build()
    }
}

#[bon::bon]
impl Transcoder {
    /// Configures a transcoder with all built-in codecs registered.
    #[builder(
        builder_type(name = TranscoderBuilder, doc {
            /// Fluent configuration for [`Transcoder`].
        }),
        finish_fn(name = build, doc {
            /// Builds an immutable transcoder that is cheap to clone.
        }),
        derive(Debug),
    )]
    #[allow(clippy::too_many_arguments)]
    pub fn builder(
        /// Codec overrides in registration order. The last codec for a model
        /// protocol wins.
        #[builder(default)]
        codecs: Vec<Arc<dyn Codec>>,
        /// Routes checked in order before codec detection.
        #[builder(default)]
        routes: Vec<RouteMatcher>,
        /// Controls whether routes can return local token-count estimates.
        #[builder(default)]
        token_count_policy: TokenCountPolicy,
        /// Controls how translation loss is reported.
        loss_policy: Option<LossPolicy>,
        /// Fallback for the required Anthropic Messages `max_tokens` field. Uses
        /// the model profile's default or the protocol default when unset.
        default_max_tokens: Option<u32>,
        /// Preferred prompt-cache lifetime for translated requests without a client
        /// preference. Messages defaults to five minutes.
        default_prompt_cache_duration: Option<Duration>,
        /// Use provider-managed cache placement for translated Messages requests.
        /// Enable this for backends that support top-level `cache_control`.
        #[builder(default)]
        messages_automatic_cache: bool,
        /// Synthesize missing reasoning history for Chat Completions backends
        /// that require it around tool calls.
        #[builder(default)]
        chat_reasoning_history: bool,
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
        /// filtered out. Codec-generated headers take precedence. The outgoing
        /// `x-session-id` comes from [`ModelRequest::session_id`].
        forward_headers: Option<Vec<HeaderName>>,
    ) -> Self {
        let builtins = [
            Arc::new(InteractionsCodec) as Arc<dyn Codec>,
            Arc::new(MessagesCodec),
            Arc::new(ResponsesCodec),
            Arc::new(ChatCompletionsCodec),
            Arc::new(GenerateContentCodec),
        ];
        let mut registered_codecs = Vec::new();
        for codec in codecs.into_iter().rev().chain(builtins) {
            let protocol = codec.protocol();
            if !registered_codecs.iter().any(|(name, _)| name == &protocol) {
                registered_codecs.push((protocol, codec));
            }
        }
        let defaults = CodecOptions::default();
        let mut options = CodecOptions {
            loss_policy: loss_policy.unwrap_or(defaults.loss_policy),
            default_max_tokens: default_max_tokens.or(defaults.default_max_tokens),
            default_prompt_cache_duration,
            messages_automatic_cache,
            chat_reasoning_history,
            repair_history: repair_history.unwrap_or(defaults.repair_history),
            seal_reasoning_in_tool_ids: seal_reasoning_in_tool_ids
                .unwrap_or(defaults.seal_reasoning_in_tool_ids),
            max_sealed_id_bytes: max_sealed_id_bytes.unwrap_or(defaults.max_sealed_id_bytes),
            content_fallbacks: content_fallbacks.unwrap_or(defaults.content_fallbacks),
            max_response_bytes: max_response_bytes.unwrap_or(defaults.max_response_bytes),
            max_sse_event_bytes: max_sse_event_bytes.unwrap_or(defaults.max_sse_event_bytes),
            forward_headers: forward_headers.unwrap_or(defaults.forward_headers),
        };
        options
            .forward_headers
            .retain(|name| !is_forbidden_request_header(name.as_str()));
        Self {
            inner: Arc::new(TranscoderInner {
                codecs: registered_codecs,
                rejected_cache_fields: UpstreamCache::new(256, Duration::from_mins(15)),
                options: Arc::new(options),
                routes,
                token_count_policy,
            }),
        }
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
/// (messages and tools), with each inline media item counted
/// as a fixed 1024 tokens instead of its encoded size. It is approximate.
fn estimate_token_count(
    request: &ModelRequest,
    endpoint: &Endpoint,
    diagnostics: &Diagnostics,
) -> TokenCount {
    diagnostics.push(Diagnostic {
        stage: DiagnosticStage::UpstreamRequestEncode,
        severity: crate::DiagnosticSeverity::Warning,
        kind: DiagnosticKind::Approximated,
        protocol: endpoint.protocol(),
        path: "count_tokens".to_owned(),
        message: "the selected route returns a local token count estimate".to_owned(),
    });
    TokenCount::Estimated(estimate_input_tokens(request))
}

fn estimate_input_tokens(request: &ModelRequest) -> u64 {
    const MEDIA_TOKENS: u64 = 1024;
    let mut media = 0_u64;
    let mut prompt = std::borrow::Cow::Borrowed(request);
    if any_media_source(request, |_| true) {
        prompt.to_mut().visit_blocks_mut(|block| {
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
        json::wire_size(&prompt.messages),
        json::wire_size(&prompt.tools),
    ]
    .into_iter()
    .map(Result::unwrap_or_default)
    .fold(0_usize, usize::saturating_add);
    u64::try_from(bytes)
        .unwrap_or(u64::MAX)
        .div_ceil(4)
        .saturating_add(media)
}

fn has_custom_tool_call(content: &[ContentBlock], target: Protocol) -> bool {
    content.iter().any(|block| match block {
        ContentBlock::ToolCall { arguments, .. } => arguments.is_text(),
        ContentBlock::Native {
            protocol, fallback, ..
        } if *protocol != target => has_custom_tool_call(fallback, target),
        _ => false,
    })
}

/// Whether any inline media in `request` needs base64 normalization.
fn needs_media_normalization(request: &ModelRequest) -> bool {
    any_media_source(request, crate::MediaSource::needs_base64_normalization)
}

fn any_media_source(
    request: &ModelRequest,
    predicate: impl Fn(&crate::MediaSource) -> bool,
) -> bool {
    fn any(blocks: &[ContentBlock], predicate: &impl Fn(&crate::MediaSource) -> bool) -> bool {
        blocks.iter().any(|block| match block {
            ContentBlock::Image { source, .. }
            | ContentBlock::File { source, .. }
            | ContentBlock::Audio { source, .. } => predicate(source),
            ContentBlock::ToolResult { content, .. } => any(content, predicate),
            _ => false,
        })
    }
    request
        .messages
        .iter()
        .any(|message| any(&message.content, &predicate))
}

fn normalize_inline_media(request: &mut ModelRequest, target: Protocol, cx: &CodecContext) {
    let mut changed = false;
    request.visit_blocks_mut(|block| {
        if let Some(source) = block.media_source_mut() {
            changed |= source.normalize_base64();
        }
    });
    if changed {
        cx.report_lossless(
            DiagnosticKind::Approximated,
            target,
            "messages.content.source",
            "URL-safe or unpadded inline base64 was rewritten as standard base64",
        );
    }
}

/// Returns the current Unix time in seconds, for `created`.
pub(crate) fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}
