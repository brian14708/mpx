use std::{
    borrow::Cow,
    fmt,
    sync::Arc,
    time::{Duration, Instant},
};

use futures_util::{TryStreamExt, stream};
use http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};
use serde_json::{Value, value::RawValue};

use crate::{
    ClientContext, CodecContext, Diagnostics, Endpoint, Error, LossPolicy, ModelResponseBody,
    RequestContext, RequestExt as _, ResponseStreamDecoder, Result, RouteMatcher, UpstreamScope,
    WireResponseBody,
    codec::for_protocol,
    headers::{forward_header, is_forbidden_reencoded_request_header, model_headers},
    json, native_content,
    openai_responses::ToolAliases,
    operation,
    prompt_cache::{self, CacheEncodeContext, DecodedCache},
    session,
    sse::{decode_event_stream, encode_event_stream, encode_events},
    upstream_cache::{CacheAttempt, CacheRejection, CacheRejections},
    validate::{history_may_change, needs_repair, repair_history, validate_request},
    wire::{decode_complete, decode_error},
};
use mpx_model::{
    Block, Diagnostic, DiagnosticKind, DiagnosticStage, ModelRequest, Protocol, TokenCount,
    capability::{RouteCapabilities, TokenCountMode},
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
    cache_attempt: Option<Arc<CacheAttempt>>,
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
    ///
    /// # Errors
    /// Returns an error when the endpoint or payload is invalid or the reply cannot be decoded.
    pub fn decode_reply(
        &self,
        mut upstream: http::Response<WireResponseBody>,
    ) -> Result<http::Response<ModelResponseBody>> {
        let endpoint = self.upstream_endpoint();
        upstream.extensions_mut().insert(self.diagnostics.clone());
        let mut response =
            self.transcoder
                .decode_reply_for(upstream, endpoint, self.tool_aliases.clone())?;
        if response.status() == StatusCode::BAD_REQUEST
            && let Some(attempt) = &self.cache_attempt
            && let ModelResponseBody::Error(error) = response.body()
            && let Some(rejection) = attempt.rejection(error)
        {
            response.extensions_mut().insert(rejection);
        }
        Ok(response)
    }

    /// Limits to apply when collecting and framing this attempt's reply.
    #[must_use]
    pub fn response_limits(&self) -> ResponseLimits {
        self.transcoder.response_limits()
    }

    /// Creates an incremental decoder for the provider's already-framed SSE payloads.
    ///
    /// # Errors
    /// Returns an error unless the attempt targets a streaming-capable generation endpoint.
    pub fn response_stream_decoder(&self) -> Result<ResponseStreamDecoder> {
        let endpoint = self.upstream_endpoint();
        if !matches!(endpoint, Endpoint::Generate { .. }) {
            return Err(Error::InvalidRequest {
                protocol: Some(endpoint.protocol()),
                message: "expected a streaming-capable generation endpoint".to_owned(),
            });
        }
        Ok(self.transcoder.response_stream_decoder_for(
            endpoint.protocol(),
            self.diagnostics.clone(),
            self.tool_aliases.clone(),
        ))
    }

    /// Buffers a streamed reply into a complete or error reply when the client
    /// expects a non-streaming response.
    ///
    /// # Errors
    /// Returns an error when the stream fails, exceeds configured response limits,
    /// or cannot be buffered.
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
    ///
    /// # Errors
    /// Returns an error when the response does not match the client endpoint or cannot be encoded.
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

const fn count_tokens_field(protocol: Protocol) -> &'static str {
    match protocol {
        Protocol::GenerateContent => crate::gemini::COUNT_TOKENS_FIELD,
        _ => "input_tokens",
    }
}

struct TranscoderInner {
    cache_rejections: CacheRejections,
    options: Arc<Options>,
}

impl fmt::Debug for TranscoderInner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TranscoderInner")
            .field("options", &self.options)
            .finish_non_exhaustive()
    }
}

/// Translates provider requests and replies through the shared model.
///
/// Each [`Protocol`] selects one built-in codec. [`Transcoder::builder`] configures
/// routes, translation policy, and response limits. Clones share learned
/// prompt-cache constraints for each upstream and model.
///
/// The caller supplies parsed JSON bodies and framed SSE events, selects the
/// destination model, and handles network I/O. Each [prepared request](PreparedRequest)
/// carries a [reply translator](ReplyTranscoder) for that attempt.
///
/// # Translate a request and reply
///
/// This example uses a local fixture for the upstream reply.
///
/// ```
/// use mpx_codec::{Transcoder, WireResponseBody};
/// use mpx_model::Protocol;
/// use serde_json::{Value, value::RawValue};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let transcoder = Transcoder::default();
/// let body: Box<RawValue> = serde_json::from_str(
///     r#"{"model":"client-alias","max_completion_tokens":64,"messages":[{"role":"user","content":"Hello"}]}"#,
/// )?;
/// let request = http::Request::post("/v1/chat/completions").body(body)?;
/// let mut decoded = transcoder.decode_request(request)?;
/// decoded.body_mut().model = "target-model".into();
/// let prepared = transcoder.encode_request(&decoded, Protocol::Messages)?;
/// assert_eq!(prepared.wire.uri().path(), "/v1/messages");
/// let outbound: Value = serde_json::from_str(prepared.wire.body().get())?;
/// assert_eq!(outbound["model"], "target-model");
///
/// let upstream = serde_json::from_str(r#"{
///     "id":"msg_1","type":"message","role":"assistant","model":"target-model",
///     "content":[{"type":"text","text":"Hello"}],"stop_reason":"end_turn",
///     "usage":{"input_tokens":1,"output_tokens":1}
/// }"#)?;
/// let decoded = prepared.reply.decode_reply(http::Response::new(WireResponseBody::Json(upstream)))?;
/// let reply = prepared.reply.encode_reply(decoded)?;
/// let WireResponseBody::Json(body) = reply.into_body() else {
///     panic!("expected a buffered reply");
/// };
/// let reply: Value = serde_json::from_str(body.get())?;
/// assert_eq!(reply["choices"][0]["message"]["content"], "Hello");
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct Transcoder {
    inner: Arc<TranscoderInner>,
}

impl Transcoder {
    /// Classifies a parsed request head using configured and built-in routes.
    ///
    /// Unlike [`Self::detect`], falls back to a passthrough endpoint for a
    /// recognized protocol path without a matching route or operation.
    #[must_use]
    pub fn classify(&self, parts: &http::request::Parts) -> Option<Endpoint> {
        self.detect(parts)
            .or_else(|| operation::hint(parts).map(Endpoint::passthrough))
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
                    .options
                    .routes
                    .iter()
                    .find_map(|route| route.detect(parts))
            })
            .or_else(|| Endpoint::detect(parts))
    }

    fn require_endpoint(&self, parts: &http::request::Parts) -> Result<Endpoint> {
        self.detect(parts)
            .filter(|endpoint| !endpoint.is_passthrough())
            .ok_or_else(|| Error::NotFound {
                path: parts.uri.path().to_owned(),
            })
    }

    /// Decode a prevalidated client JSON request and attach its [`RequestContext`].
    /// For a string or byte buffer, use [`Self::decode_json_request`].
    ///
    /// # Errors
    /// Returns an error for an unknown route, unsupported endpoint, invalid JSON, or invalid request.
    pub fn decode_request(
        &self,
        request: http::Request<Box<RawValue>>,
    ) -> Result<http::Request<ModelRequest>> {
        let (parts, body) = request.into_parts();
        let endpoint = self.json_endpoint(&parts)?;
        self.decode_request_for(parts, Some(&body), endpoint)
    }

    /// Decode a string or byte buffer without copying it into a boxed JSON value.
    ///
    /// The caller collects and bounds the body. The returned request owns its
    /// model data and can outlive the input buffer.
    ///
    /// ```
    /// use http::Request;
    /// use mpx_codec::Transcoder;
    /// use mpx_model::Protocol;
    ///
    /// fn main() -> mpx_codec::Result<()> {
    ///     let transcoder = Transcoder::default();
    ///     let incoming = Request::post("/v1/chat/completions")
    ///         .body(r#"{"model":"m","messages":[{"role":"user","content":"Hello"}]}"#)
    ///         .unwrap();
    ///     let request = transcoder.decode_json_request(incoming)?;
    ///     let prepared = transcoder.encode_request(&request, Protocol::Responses)?;
    ///     assert_eq!(prepared.wire.uri().path(), "/v1/responses");
    ///     Ok(())
    /// }
    /// ```
    ///
    /// # Errors
    /// Returns an error for an unknown route, invalid JSON, or an invalid request.
    pub fn decode_json_request(
        &self,
        request: http::Request<impl AsRef<[u8]>>,
    ) -> Result<http::Request<ModelRequest>> {
        let (parts, body) = request.into_parts();
        let endpoint = self.json_endpoint(&parts)?;
        let raw: &RawValue = serde_json::from_slice(body.as_ref())
            .map_err(|error| crate::error::json(endpoint.protocol(), &error))?;
        self.decode_request_for(parts, Some(raw), endpoint)
    }

    fn json_endpoint(&self, parts: &http::request::Parts) -> Result<Endpoint> {
        let endpoint = self.require_endpoint(parts)?;
        if endpoint.is_local() {
            return Err(Error::InvalidRequest {
                protocol: Some(endpoint.protocol()),
                message: "expected a JSON model endpoint".to_owned(),
            });
        }
        Ok(endpoint)
    }

    /// Initializes a supported bodyless operation from its parsed request head.
    ///
    /// # Errors
    /// Returns an error for an unknown route, non-local endpoint, or invalid request.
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
        body: Option<&RawValue>,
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
        let protocol = endpoint.protocol();
        let (mut decoded, decoded_cache) = if let Some(body) = body {
            let codec = for_protocol(protocol);
            let decode = |raw: &RawValue| codec.decode_request(&endpoint, raw, &cx);
            let (mut decoded, cache) = if endpoint.is_count_tokens() {
                let raw = if protocol == Protocol::GenerateContent {
                    crate::gemini::count_tokens_generation_body(body).unwrap_or(body)
                } else {
                    body
                };
                (decode(raw)?, DecodedCache::default())
            } else {
                prompt_cache::decode_request_cache(protocol, body, decode)?
            };
            decoded.protocol.get_or_insert(protocol);
            for message in &mut decoded.messages {
                crate::message::stamp_protocol(message, protocol);
            }
            (decoded, cache)
        } else {
            (ModelRequest::default(), DecodedCache::default())
        };
        if let Some(model) = endpoint.model_from_path() {
            model.clone_into(&mut decoded.model);
        }
        let stream = decoded.stream || endpoint.stream();
        let endpoint = endpoint.with_stream(stream);
        decoded.stream = endpoint.stream();
        let mut client = ClientContext::from_request(endpoint, &decoded, body, &parts.headers);
        session::reconcile(&mut client, &mut decoded)?;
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
    /// own protocol. The body's [origin protocol](ModelRequest::protocol)
    /// still governs translation of stored history and continuation state.
    ///
    /// The request is borrowed so retry and continuation layers can amend and
    /// encode it again. Model requests use an allowlist and omit inbound queries.
    /// The caller authorizes any provider-side continuation before sending.
    ///
    /// # Errors
    /// Returns an error for an unknown or unsupported route, loss-policy rejection, or encoding failure.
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
    ///
    /// # Errors
    /// Returns an error for an unknown or unsupported route, cache-origin mismatch,
    /// loss-policy rejection, or encoding failure.
    pub fn encode_request_for_upstream(
        &self,
        request: &http::Request<ModelRequest>,
        scope: &UpstreamScope,
    ) -> Result<PreparedRequest> {
        self.encode_routed(request, scope.protocol, Some(scope), None)
    }

    /// Learns which prompt-cache fields the upstream rejected on this attempt.
    ///
    /// Pass the extensions of the response decoded by [`ReplyTranscoder::decode_reply`].
    /// Returns true if the same request can be encoded with the learned constraint.
    /// The caller controls the retry budget and dispatch.
    #[must_use]
    pub fn prepare_cache_retry(
        &self,
        request: &http::Request<ModelRequest>,
        extensions: &http::Extensions,
    ) -> bool {
        let Some(rejection) = extensions.get::<CacheRejection>() else {
            return false;
        };
        if self.inner.options.loss_policy == LossPolicy::Reject
            || request.body().model != rejection.target.model
            || request
                .context()
                .and_then(RequestContext::endpoint)
                .is_some_and(|endpoint| !endpoint.is_generation())
        {
            return false;
        }
        self.inner
            .cache_rejections
            .record(rejection, Instant::now());
        let scope = &rejection.target.scope;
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
        let capabilities = context.and_then(RequestContext::route_capabilities);
        let endpoint = self
            .upstream_endpoint(context, protocol)?
            .with_stream(request.body().stream);
        let profile = context.and_then(RequestContext::model_capabilities);
        let diagnostics = diagnostics_override
            .or_else(|| context.map(RequestContext::diagnostics).cloned())
            .unwrap_or_default();
        let mut cx = CodecContext::new(Arc::clone(&self.inner.options), diagnostics.clone())
            .with_stage(DiagnosticStage::UpstreamRequestEncode)
            .with_request_route(client, request.body(), protocol, profile);
        let source_protocol = cx.source_protocol().unwrap_or(protocol);
        let origin = context.and_then(RequestContext::source_prompt_cache_scope);
        // A native cache reference requires an explicitly verified origin.
        let origin_matches = origin == scope;
        prompt_cache::validate_request_cache(
            request.body(),
            source_protocol,
            protocol,
            origin.is_some() && origin_matches,
        )?;
        let mut prepared = Cow::Borrowed(request.body());
        let tool_aliases = prepare_request(&mut prepared, &endpoint, capabilities, &cx)?;
        let default_decoded = DecodedCache::default();
        let decoded_cache = context.map_or(&default_decoded, |context| &context.decoded_cache);
        cx.preserve_cache_parts = !endpoint.is_count_tokens()
            && prompt_cache::requires_cache_sites(&prepared, decoded_cache);
        let codec = for_protocol(protocol);
        let mut encoded = codec.encode_request(&endpoint, &prepared, &cx)?;
        let cache_attempt = if endpoint.is_count_tokens() {
            None
        } else {
            let encode_context = CacheEncodeContext {
                protocol,
                decoded: decoded_cache,
                translated: source_protocol != protocol,
                origin_matches,
                scope,
                rejections: &self.inner.cache_rejections,
            };
            prompt_cache::encode_request_cache(
                encode_context,
                &prepared,
                &mut encoded,
                &cx,
                |raw| codec.decode_request(&endpoint, raw, &CodecContext::default()),
            )?
            .map(Arc::new)
        };
        self.forward_request_headers(
            source_protocol,
            protocol,
            client,
            request.body().session_id.as_deref(),
            encoded.headers_mut(),
        );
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
                cache_attempt,
            },
        })
    }

    /// Applies the model API's forwarding rules to a parsed request head.
    pub fn forward_request_headers(
        &self,
        source: Protocol,
        target: Protocol,
        client: Option<&ClientContext>,
        session_id: Option<&str>,
        headers: &mut HeaderMap,
    ) {
        let forward_headers = &self.inner.options.forward_headers;
        if source == target
            && let Some(client) = client
        {
            for name in ["anthropic-beta", "openai-beta"] {
                forward_header(client.headers(), headers, &HeaderName::from_static(name));
            }
        }
        for name in forward_headers {
            if name == "x-session-id" || client.is_some_and(|c| c.session_aliases.contains(name)) {
                let value = session_id
                    .filter(|value| !value.is_empty())
                    .and_then(|value| HeaderValue::from_str(value).ok())
                    .filter(|value| value.to_str().is_ok());
                if let Some(value) = value {
                    headers.insert(name, value);
                } else {
                    headers.remove(name);
                }
            } else if let Some(client) = client {
                forward_header(client.headers(), headers, name);
            }
        }
    }

    /// Returns a local reply when the endpoint calls for an estimated token count.
    ///
    /// Returns `None` for model requests and native token-count operations.
    ///
    /// # Errors
    /// Returns an error when the selected route cannot provide a token count under the configured policy.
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
        if !self.requires_count_estimate(context.route_capabilities(), protocol)? {
            return Ok(None);
        }
        let diagnostics = context.diagnostics();
        let count = estimate_token_count(request.body(), endpoint, diagnostics);
        let mut response = http::Response::new(ModelResponseBody::TokenCount(count));
        response.extensions_mut().insert(diagnostics.clone());
        Ok(Some(response))
    }

    fn upstream_endpoint(
        &self,
        context: Option<&RequestContext>,
        target: Protocol,
    ) -> Result<Endpoint> {
        match context.and_then(RequestContext::endpoint) {
            Some(Endpoint::Passthrough { .. }) => Err(Error::invalid_request(
                target,
                "the caller handles passthrough requests",
            )),
            Some(source @ (Endpoint::ListModels { .. } | Endpoint::GetModel { .. })) => {
                Err(Error::invalid_request(
                    source.protocol(),
                    "the endpoint is served locally and has no outbound request",
                ))
            }
            Some(Endpoint::CountTokens { .. }) => {
                if self.requires_count_estimate(
                    context.and_then(RequestContext::route_capabilities),
                    target,
                )? {
                    return Err(Error::LossPolicy {
                        message: "this route requires a local token count estimate".to_owned(),
                    });
                }
                Ok(Endpoint::count_tokens(target))
            }
            Some(Endpoint::ResponsesCompaction) if target != Protocol::Responses => {
                Err(Error::invalid_request(
                    target,
                    "Responses compaction requires a Responses upstream",
                ))
            }
            Some(Endpoint::ResponsesCompaction) => Ok(Endpoint::ResponsesCompaction),
            Some(Endpoint::Generate { .. }) | None => Ok(Endpoint::from(target)),
        }
    }

    fn requires_count_estimate(
        &self,
        capabilities: Option<&RouteCapabilities>,
        protocol: Protocol,
    ) -> Result<bool> {
        let native = matches!(
            protocol,
            Protocol::Responses | Protocol::Messages | Protocol::GenerateContent
        );
        match (capabilities.map(|route| route.token_count), native) {
            (None | Some(TokenCountMode::Native), true) => Ok(false),
            (Some(TokenCountMode::Estimate), _) | (None, false)
                if self.inner.options.token_count_policy == TokenCountPolicy::AllowEstimate =>
            {
                Ok(true)
            }
            _ => Err(Error::LossPolicy {
                message: format!(
                    "the selected {protocol} route cannot provide a token count under the configured policy"
                ),
            }),
        }
    }

    /// Limits for collecting HTTP bodies and framing SSE events.
    #[must_use]
    pub fn response_limits(&self) -> ResponseLimits {
        ResponseLimits {
            max_response_bytes: self.inner.options.max_response_bytes,
            max_sse_event_bytes: self.inner.options.max_sse_event_bytes,
        }
    }

    /// Creates an incremental decoder for parsed SSE frames in a provider protocol.
    #[must_use]
    pub fn response_stream_decoder(&self, protocol: Protocol) -> ResponseStreamDecoder {
        self.response_stream_decoder_for(protocol, Diagnostics::default(), None)
    }

    fn response_stream_decoder_for(
        &self,
        protocol: Protocol,
        diagnostics: Diagnostics,
        tool_aliases: Option<Arc<ToolAliases>>,
    ) -> ResponseStreamDecoder {
        let mut cx = CodecContext::new(Arc::clone(&self.inner.options), diagnostics)
            .with_stage(DiagnosticStage::UpstreamResponseDecode);
        cx.tool_aliases = tool_aliases;
        ResponseStreamDecoder::new(for_protocol(protocol).stream_decoder(), cx)
    }

    /// Decodes a parsed reply for a generation or token-count endpoint.
    ///
    /// # Errors
    /// Returns an error when the endpoint or payload is invalid, the reply exceeds configured limits,
    /// or the provider reply cannot be decoded.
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
        let diagnostics = parts
            .extensions
            .get_or_insert_default::<Diagnostics>()
            .clone();
        let body = match body {
            WireResponseBody::Json(raw) => {
                if parts.status.is_success() && endpoint.is_count_tokens() {
                    let count: Value = json::from_raw(protocol, &raw)?;
                    let field = count_tokens_field(protocol);
                    let count = count[field].as_u64().ok_or_else(|| Error::Body {
                        message: format!("{protocol} token count reply has no valid {field} count"),
                    })?;
                    ModelResponseBody::TokenCount(TokenCount::Upstream(count))
                } else if parts.status.is_success() {
                    let mut cx = CodecContext::new(Arc::clone(&self.inner.options), diagnostics)
                        .with_stage(DiagnosticStage::UpstreamResponseDecode);
                    cx.tool_aliases = tool_aliases;
                    let response = decode_complete(protocol, &raw, &cx)?;
                    ModelResponseBody::Complete(response)
                } else {
                    let error = decode_error(protocol, &parts, &raw);
                    ModelResponseBody::Error(error)
                }
            }
            WireResponseBody::Sse(frames)
                if parts.status.is_success() && matches!(endpoint, Endpoint::Generate { .. }) =>
            {
                let decoder = self.response_stream_decoder_for(protocol, diagnostics, tool_aliases);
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
    ///
    /// # Errors
    /// Returns an error when the stream fails, exceeds configured response limits,
    /// or cannot be buffered.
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
        let mut accumulator = mpx_model::ResponseAccumulator::new();
        let mut projection = native_content::StreamProjection::new(protocol);
        let limit = self.inner.options.max_response_bytes;
        let mut remaining = limit;
        while let Some(event) = events.try_next().await? {
            remaining = crate::response::remaining_budget(&event, remaining).ok_or_else(|| {
                Error::Body {
                    message: format!("buffered upstream stream exceeds the {limit}-byte limit"),
                }
            })?;
            accumulator.extend(projection.push(event, &cx)?);
            if accumulator.error().is_some() {
                break;
            }
        }
        let body = match crate::response::finish_with_diagnostics(accumulator, &cx, protocol) {
            Ok(reply) => ModelResponseBody::Complete(reply),
            Err(Error::Stream(mpx_model::StreamError::Provider { error })) => {
                ModelResponseBody::Error(*error)
            }
            Err(error) => return Err(error),
        };
        Ok(http::Response::from_parts(parts, body))
    }

    /// Encodes a model reply for a caller that will handle HTTP or SSE framing.
    ///
    /// This method is synchronous. When encoding a [`ModelResponseBody::Stream`]
    /// for a non-streaming client, call [`Self::buffer_stream`] first.
    ///
    /// # Errors
    /// Returns an error when the response does not match the client endpoint, violates a loss policy,
    /// or cannot be encoded.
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
        let (mut parts, body) = response.into_parts();
        parts.headers = model_headers(&parts.headers);
        let protocol = client.endpoint().protocol();
        let codec = for_protocol(protocol);
        let diagnostics = parts
            .extensions
            .get_or_insert_default::<Diagnostics>()
            .clone();
        let cx = CodecContext::new(Arc::clone(&self.inner.options), diagnostics)
            .with_stage(DiagnosticStage::ClientResponseEncode);
        let body = match body {
            ModelResponseBody::Complete(_) | ModelResponseBody::Stream(_)
                if client.endpoint().is_count_tokens() =>
            {
                return Err(Error::invalid_request(
                    protocol,
                    "expected a token count or an API error for a count endpoint",
                ));
            }
            ModelResponseBody::TokenCount(count) => {
                if !client.endpoint().is_count_tokens() {
                    return Err(Error::InvalidRequest {
                        protocol: Some(protocol),
                        message: "count returned for an endpoint that does not accept token counts"
                            .to_owned(),
                    });
                }
                let mut count = serde_json::json!({
                    count_tokens_field(protocol): count.value()
                });
                if protocol == Protocol::Responses {
                    count["object"] = serde_json::json!("response.input_tokens");
                }
                WireResponseBody::Json(json::to_raw(protocol, &count)?)
            }
            ModelResponseBody::Complete(mut response) => {
                native_content::project_response(&mut response, protocol, &cx)?;
                if client.endpoint().stream() {
                    // A complete response already knows the prompt counts Messages emits up front.
                    let opening_usage = (protocol == Protocol::Messages).then(|| {
                        mpx_model::Usage::builder()
                            .maybe_input_tokens(response.usage.input_tokens)
                            .maybe_cached_input_tokens(response.usage.cached_input_tokens)
                            .cache_writes(response.usage.cache_writes.clone())
                            .build()
                    });
                    let stream_events =
                        response.into_stream_events_with_opening_usage(opening_usage);
                    let frames = encode_events(stream_events, codec.stream_encoder(client), &cx)?;
                    WireResponseBody::sse(stream::iter(frames.into_iter().map(Ok)))
                } else {
                    parts.status = StatusCode::OK;
                    WireResponseBody::Json(codec.encode_response(&response, client, &cx)?)
                }
            }
            ModelResponseBody::Error(error) => {
                if parts.status.is_success() {
                    parts.status = crate::http_status(&error);
                }
                WireResponseBody::Json(codec.encode_error(&error))
            }
            ModelResponseBody::Stream(events) => {
                if !client.endpoint().stream() {
                    return Err(Error::InvalidRequest {
                        protocol: Some(protocol),
                        message: "buffer the stream with `buffer_stream` before encoding a non-streaming reply"
                            .to_owned(),
                    });
                }
                WireResponseBody::Sse(encode_event_stream(
                    events,
                    codec.stream_encoder(client),
                    protocol,
                    cx,
                ))
            }
        };
        let stream = matches!(body, WireResponseBody::Sse(_));
        parts.headers.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static(response_media_type(stream)),
        );
        if stream {
            parts
                .headers
                .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        }
        Ok(http::Response::from_parts(parts, body))
    }
}

/// Builds an upstream POST with a JSON body, accepting SSE when `stream`.
pub(crate) fn json_request<B>(uri: &str, stream: bool, body: B) -> Result<http::Request<B>> {
    http::Request::post(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::ACCEPT, response_media_type(stream))
        .body(body)
        .map_err(|error| crate::error::http(&error))
}

/// Media type for the requested response format.
const fn response_media_type(stream: bool) -> &'static str {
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

impl Default for Transcoder {
    fn default() -> Self {
        Self::builder().build()
    }
}

/// Memory limits shared by the transport and response decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResponseLimits {
    /// Maximum bytes in a buffered response or across the decoded SSE frames.
    pub max_response_bytes: usize,
    /// Maximum bytes in a single server-sent event.
    pub max_sse_event_bytes: usize,
}

#[derive(Debug, bon::Builder)]
#[builder(
    builder_type(name = TranscoderBuilder, vis = "pub", doc {
        /// Fluent configuration for [`Transcoder`].
    }),
    finish_fn(name = into_options, vis = ""),
    derive(Debug),
)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "each boolean configures an independent translation policy"
)]
pub(crate) struct Options {
    /// Routes checked in order before built-in routes.
    #[builder(default)]
    routes: Vec<RouteMatcher>,
    /// Controls whether routes can return local token-count estimates.
    #[builder(default)]
    token_count_policy: TokenCountPolicy,
    /// Whether loss diagnostics are warnings or errors.
    #[builder(default)]
    pub(crate) loss_policy: LossPolicy,
    /// `max_tokens` supplied when Anthropic Messages omits its required value.
    ///
    /// `None` uses the selected model profile's default, or the
    /// [protocol default](mpx_model::capability::ModelCapabilities::for_protocol).
    pub(crate) default_max_tokens: Option<u32>,
    /// Preferred prompt-cache lifetime for translated requests without a client preference.
    pub(crate) default_prompt_cache_duration: Option<Duration>,
    /// Use provider-managed cache placement for translated Messages requests
    /// without a client preference.
    #[builder(default)]
    pub(crate) messages_automatic_cache: bool,
    /// Synthesize missing reasoning history for Chat Completions backends
    /// that require it around tool calls.
    #[builder(default)]
    pub(crate) chat_reasoning_history: bool,
    /// Whether to repair unmatched, split, and misplaced tool history for
    /// translated routes and for Messages, `generateContent`, and Chat
    /// Completions targets.
    #[builder(default = true)]
    pub(crate) repair_history: bool,
    /// Whether call IDs may carry a reasoning seal or mark a thinking block for replay.
    #[builder(default = true)]
    pub(crate) seal_reasoning_in_tool_ids: bool,
    /// Maximum encoded size of a sealed or marked tool-call identifier.
    #[builder(default = 2048)]
    pub(crate) max_sealed_id_bytes: usize,
    /// Whether unsupported rich content may become descriptive text.
    #[builder(default = true)]
    pub(crate) content_fallbacks: bool,
    /// Maximum bytes in a complete normalized upstream response.
    #[builder(default = 16 * 1024 * 1024)]
    pub(crate) max_response_bytes: usize,
    /// Maximum bytes in one upstream SSE event, including its wire fields.
    #[builder(default = 32 * 1024 * 1024)]
    pub(crate) max_sse_event_bytes: usize,
    /// Additional inbound headers to forward. Credential and transport headers
    /// are filtered out. Codec-generated headers take precedence. Session
    /// aliases are rewritten from [`ModelRequest::session_id`].
    #[builder(default)]
    pub(crate) forward_headers: Vec<HeaderName>,
}

impl Default for Options {
    fn default() -> Self {
        Self::builder().into_options()
    }
}

impl Transcoder {
    /// Configures translation policy, route overrides, and limits.
    pub fn builder() -> TranscoderBuilder {
        Options::builder()
    }
}

impl<S: transcoder_builder::State> TranscoderBuilder<S> {
    /// Builds an immutable transcoder that is cheap to clone.
    #[must_use]
    pub fn build(self) -> Transcoder
    where
        S: transcoder_builder::IsComplete,
    {
        let mut options = self.into_options();
        options
            .forward_headers
            .retain(|name| !is_forbidden_reencoded_request_header(name.as_str()));
        Transcoder {
            inner: Arc::new(TranscoderInner {
                cache_rejections: CacheRejections::default(),
                options: Arc::new(options),
            }),
        }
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
    diagnostics.push(
        Diagnostic::builder()
            .stage(DiagnosticStage::UpstreamRequestEncode)
            .severity(mpx_model::DiagnosticSeverity::Warning)
            .kind(DiagnosticKind::Approximated)
            .protocol(endpoint.protocol())
            .path("count_tokens".to_owned())
            .message("the selected route returns a local token count estimate".to_owned())
            .build(),
    );
    TokenCount::Estimated(estimate_input_tokens(request))
}

fn estimate_input_tokens(request: &ModelRequest) -> u64 {
    const MEDIA_TOKENS: u64 = 1024;
    let mut media = 0_u64;
    let mut prompt = Cow::Borrowed(request);
    if crate::media::active_blocks(request).any(|block| block.media_source().is_some()) {
        prompt.to_mut().visit_blocks_mut(|mut block| {
            if let Some(source) = block.media_source_mut() {
                media = media.saturating_add(MEDIA_TOKENS);
                *source = mpx_model::MediaSource::Url {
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

/// Copy only when a projection changes the request. Keep the client request
/// available for subsequent attempts, even if this one fails validation.
fn prepare_request(
    prepared: &mut Cow<'_, ModelRequest>,
    endpoint: &Endpoint,
    capabilities: Option<&RouteCapabilities>,
    cx: &CodecContext,
) -> Result<Option<Arc<ToolAliases>>> {
    let protocol = endpoint.protocol();
    let source_protocol = cx.source_protocol().unwrap_or(protocol);
    if endpoint.is_count_tokens() && prepared.stream {
        prepared.to_mut().stream = false;
    }
    if let Some(previous) = &prepared.previous_response_id {
        if source_protocol != protocol || crate::continuation_id_field(protocol).is_none() {
            return Err(Error::invalid_request(
                protocol,
                "server-side continuation requires its origin provider and protocol",
            ));
        }
        if previous.as_str().trim().is_empty() {
            return Err(Error::invalid_request(
                protocol,
                "server-side continuation requires a nonempty response ID",
            ));
        }
    }
    // Translate Responses input declarations before generic projection
    // can discard the native additional_tools items that carry them.
    let wrap_custom_tools = !matches!(protocol, Protocol::ChatCompletions | Protocol::Responses)
        && (prepared
            .tools
            .iter()
            .any(|tool| matches!(tool, mpx_model::Tool::Custom { .. }))
            || prepared
                .messages
                .iter()
                .any(|message| has_custom_tool_call(&message.content, protocol)));
    let mappings = if protocol != Protocol::Responses
        && (source_protocol == Protocol::Responses
            || wrap_custom_tools
            || ToolAliases::has_responses_tools(prepared))
    {
        Some(ToolAliases::translate(prepared.to_mut(), protocol)?)
    } else if protocol == Protocol::GenerateContent {
        Some(ToolAliases::gemini_functions(prepared)?)
    } else {
        None
    };

    native_content::project_request(prepared, protocol, cx)?;
    crate::media::normalize_inline_media(prepared, protocol, cx);
    if cx.options.repair_history
        && needs_repair(source_protocol, protocol)
        && history_may_change(prepared)
    {
        repair_history(prepared.to_mut(), protocol, cx)?;
    }
    validate_request(prepared, endpoint, source_protocol, cx)?;
    if let Some(manifest) = capabilities {
        manifest
            .validate(prepared)
            .map_err(|err| Error::invalid_request(protocol, err.to_string()))?;
    }
    crate::provider::project_controls(prepared, endpoint, capabilities, cx)?;
    crate::media::project_files(prepared, protocol, cx)?;
    Ok(mappings.filter(|aliases| !aliases.is_empty()).map(Arc::new))
}

fn has_custom_tool_call(content: &[Block], target: Protocol) -> bool {
    content.iter().any(|block| match block {
        Block::ToolCall(mpx_model::ToolCallBlock { arguments, .. }) => arguments.is_text(),
        Block::Native(mpx_model::NativeBlock {
            protocol, fallback, ..
        }) if *protocol != target => has_custom_tool_call(fallback, target),
        _ => false,
    })
}

/// Returns the current Unix time in seconds, for `created`.
pub(crate) fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}
