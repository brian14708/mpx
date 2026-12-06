use std::{fmt, sync::Arc, time::Duration};

use bon::Builder;
use bytes::Bytes;
use http::{HeaderMap, HeaderName};
use serde_json::{Map, Value};

use crate::{
    ApiError, Diagnostic, DiagnosticKind, DiagnosticSeverity, Diagnostics, Endpoint, Error,
    LossPolicy, ModelCapabilities, ModelRequest, ModelResponse, Protocol, Result, StreamDecoder,
    StreamEncoder,
    http_headers::{forward_header, request_headers, strip_oauth_betas},
    openai_responses::ResponseEcho,
};

/// Features an adapter can provide, queryable without matching protocol names.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Builder)]
pub struct Capabilities {
    /// Whether a final assistant message can be used as a prefill.
    #[builder(default)]
    pub assistant_prefill: bool,
    /// Whether a prefill can continue reasoning with no visible answer yet.
    #[builder(default)]
    pub reasoning_prefill: bool,
    /// Whether the provider supports continuation by response identifier.
    #[builder(default)]
    pub server_continuation: bool,
    /// Whether an upstream can pause and resume generation in another request.
    #[builder(default)]
    pub pause_turn: bool,
    /// Whether incremental responses are supported.
    #[builder(default = true)]
    pub streaming: bool,
    /// Whether client function tools are supported.
    #[builder(default = true)]
    pub tool_calls: bool,
    /// Whether reasoning controls and blocks are supported.
    #[builder(default)]
    pub reasoning: bool,
    /// Whether normalized logprob request controls are supported.
    #[builder(default)]
    pub logprob_requests: bool,
    /// Whether buffered responses can carry normalized token scores.
    #[builder(default)]
    pub buffered_logprobs: bool,
    /// Whether the provider counts input tokens natively, through
    /// [`ProtocolAdapter::encode_count_tokens_request`].
    #[builder(default)]
    pub count_tokens: bool,
}

impl Default for Capabilities {
    fn default() -> Self {
        Self::builder().build()
    }
}

/// Client request state needed to encode its response faithfully.
#[derive(Clone)]
pub struct ClientContext {
    endpoint: Endpoint,
    include_usage: bool,
    response_echo: Option<ResponseEcho>,
    model: String,
    headers: HeaderMap,
}

impl fmt::Debug for ClientContext {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ClientContext")
            .field("protocol", &self.endpoint.protocol())
            .field("stream", &self.endpoint().stream())
            .field("include_usage", &self.include_usage)
            .finish_non_exhaustive()
    }
}

impl ClientContext {
    /// Creates minimal client state for a protocol or a configured endpoint.
    #[must_use]
    pub fn new(endpoint: impl Into<Endpoint>) -> Self {
        Self {
            endpoint: endpoint.into(),
            include_usage: false,
            response_echo: None,
            model: String::new(),
            headers: HeaderMap::new(),
        }
    }

    /// Returns the original client's endpoint.
    #[must_use]
    pub const fn endpoint(&self) -> &Endpoint {
        &self.endpoint
    }

    /// Whether a Chat Completions stream should include a final usage chunk.
    #[must_use]
    pub const fn include_usage(&self) -> bool {
        self.include_usage
    }

    /// Sets whether a Chat Completions stream should include a final usage chunk.
    #[must_use]
    pub const fn with_include_usage(mut self, include_usage: bool) -> Self {
        self.include_usage = include_usage;
        self
    }

    /// Sets the request configuration to echo in Responses output.
    ///
    /// Only fields the Responses API echoes are retained.
    #[must_use]
    pub fn with_response_echo(mut self, fields: Map<String, Value>) -> Self {
        self.response_echo = Some(ResponseEcho::from_fields(fields));
        self
    }

    pub(crate) fn from_request(
        endpoint: Endpoint,
        request: &ModelRequest,
        wire: Bytes,
        headers: &HeaderMap,
    ) -> Self {
        let mut headers = request_headers(headers);
        strip_oauth_betas(&mut headers);
        Self {
            include_usage: crate::Extra::has_marker(
                request.extra.as_ref(),
                Protocol::ChatCompletions,
                crate::openai_chat::INCLUDE_USAGE,
            ),
            model: request.model.clone(),
            response_echo: (endpoint.protocol() == Protocol::Responses)
                .then(|| ResponseEcho::from_request(wire)),
            headers,
            ..Self::new(endpoint)
        }
    }

    /// Returns the model requested by the client, when available.
    #[must_use]
    pub fn request_model(&self) -> &str {
        if self.model.is_empty() {
            self.endpoint.model_from_path().unwrap_or_default()
        } else {
            &self.model
        }
    }

    /// Returns inbound HTTP headers eligible for use in upstream requests.
    ///
    /// The decoder receives the original headers through [`http::request::Parts`].
    #[must_use]
    pub const fn headers(&self) -> &HeaderMap {
        &self.headers
    }

    /// Returns the request fields a Responses object echoes.
    ///
    /// Only the request's configuration is echoed, as `OpenAI` does: never its
    /// input or transport options.
    pub(crate) const fn responses_echo(&self) -> Option<&ResponseEcho> {
        self.response_echo.as_ref()
    }
}

/// Configuration passed to adapters by a [`crate::Translator`].
///
/// Set these values through [`crate::Translator::builder`]; adapters read
/// them from [`AdapterContext::options`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct AdapterOptions {
    /// Whether loss diagnostics are warnings or errors.
    pub loss_policy: LossPolicy,
    /// `max_tokens` supplied when Anthropic Messages omits its required value.
    ///
    /// `None` uses the model's known output limit, or 8192 for an unknown model.
    pub default_max_tokens: Option<u32>,
    /// Preferred prompt-cache lifetime for translated requests without a client preference.
    pub default_prompt_cache_duration: Option<Duration>,
    /// Whether to repair unmatched, split, and misplaced tool history for
    /// translated routes and for Messages, `generateContent`, and Chat
    /// Completions targets.
    pub repair_history: bool,
    /// Whether call IDs may carry a reasoning seal or mark a thinking block for replay.
    pub seal_reasoning_in_tool_ids: bool,
    /// Maximum encoded size of a sealed or marked tool-call identifier.
    pub max_sealed_id_bytes: usize,
    /// Whether unsupported rich content may become descriptive text.
    pub content_fallbacks: bool,
    /// Maximum bytes in a complete normalized upstream response.
    pub max_response_bytes: usize,
    /// Maximum bytes in one upstream SSE event, including its wire fields.
    pub max_sse_event_bytes: usize,
    /// Additional inbound headers safe to forward upstream.
    pub forward_headers: Vec<HeaderName>,
    /// Whether to emit and accept internal JSON snapshot comments for trusted MPX hops.
    /// Off by default.
    pub internal_stream_snapshots: bool,
}

impl Default for AdapterOptions {
    fn default() -> Self {
        Self {
            loss_policy: LossPolicy::Warn,
            default_max_tokens: None,
            default_prompt_cache_duration: Some(Duration::from_hours(1)),
            repair_history: true,
            seal_reasoning_in_tool_ids: true,
            max_sealed_id_bytes: 2048,
            content_fallbacks: true,
            max_response_bytes: 16 * 1024 * 1024,
            max_sse_event_bytes: 32 * 1024 * 1024,
            forward_headers: Vec::new(),
            internal_stream_snapshots: false,
        }
    }
}

/// Mutable state for one sans-IO encode or decode operation.
#[derive(Debug, Clone)]
pub struct AdapterContext {
    /// Shared immutable adapter configuration.
    pub options: Arc<AdapterOptions>,
    /// Invocation-local shared diagnostics.
    pub diagnostics: Diagnostics,
    count_tokens: bool,
    model_capabilities: Option<ModelCapabilities>,
    pub(crate) cache_probe: Option<Arc<str>>,
    pub(crate) cache_profile: Option<crate::PromptCacheProfile>,
    pub(crate) check_unmarked_chat: bool,
    pub(crate) preserve_cache_parts: bool,
    pub(crate) tool_aliases: Option<Arc<crate::openai_responses::ToolAliases>>,
}

impl Default for AdapterContext {
    fn default() -> Self {
        Self::new(Arc::new(AdapterOptions::default()), Diagnostics::new())
    }
}

impl AdapterContext {
    /// Creates a context from configuration and a shared diagnostics handle.
    #[must_use]
    pub const fn new(options: Arc<AdapterOptions>, diagnostics: Diagnostics) -> Self {
        Self {
            options,
            diagnostics,
            count_tokens: false,
            model_capabilities: None,
            cache_probe: None,
            cache_profile: None,
            check_unmarked_chat: false,
            preserve_cache_parts: false,
            tool_aliases: None,
        }
    }

    /// Marks a request encoded for a native token-count endpoint.
    #[must_use]
    pub const fn with_count_tokens(mut self, count_tokens: bool) -> Self {
        self.count_tokens = count_tokens;
        self
    }

    /// Whether the request is encoded for a native token-count endpoint rather
    /// than for generation, so output limits are not sent.
    #[must_use]
    pub const fn counts_tokens(&self) -> bool {
        self.count_tokens
    }

    /// Supplies the resolved destination profile for outbound encoding.
    #[must_use]
    pub const fn with_model_capabilities(mut self, profile: ModelCapabilities) -> Self {
        self.model_capabilities = Some(profile);
        self
    }

    /// Returns the destination profile, with built-in defaults for standalone adapters.
    #[must_use]
    pub fn model_capabilities(&self, protocol: Protocol, model: &str) -> ModelCapabilities {
        self.model_capabilities
            .filter(|profile| profile.protocol() == protocol)
            .unwrap_or_else(|| ModelCapabilities::for_model(protocol, model))
    }

    /// Records a loss, returning an error when [`LossPolicy::Reject`] is active.
    pub fn diagnose(
        &self,
        kind: DiagnosticKind,
        protocol: Protocol,
        path: impl Into<String>,
        message: impl Into<String>,
    ) -> Result<()> {
        self.diagnose_with_severity(DiagnosticSeverity::Warning, kind, protocol, path, message)
    }

    /// Records a translation detail at informational severity.
    pub(crate) fn note(
        &self,
        kind: DiagnosticKind,
        protocol: Protocol,
        path: impl Into<String>,
        message: impl Into<String>,
    ) -> Result<()> {
        self.diagnose_with_severity(DiagnosticSeverity::Info, kind, protocol, path, message)
    }

    /// Records a translation change at the given severity. Strict loss policy
    /// rejects both informational and warning diagnostics.
    pub fn diagnose_with_severity(
        &self,
        severity: DiagnosticSeverity,
        kind: DiagnosticKind,
        protocol: Protocol,
        path: impl Into<String>,
        message: impl Into<String>,
    ) -> Result<()> {
        let diagnostic = Diagnostic {
            severity,
            kind,
            protocol,
            path: path.into(),
            message: message.into(),
        };
        let error = (self.options.loss_policy == LossPolicy::Reject).then(|| Error::LossPolicy {
            message: format!("{}: {}", diagnostic.path, diagnostic.message),
        });
        self.diagnostics.push(diagnostic);
        error.map_or(Ok(()), Err)
    }
}

/// How an unchanged native generation request may be encoded.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ReplayPolicy {
    /// Allow byte-for-byte replay when it matches the destination wire contract.
    #[default]
    Unchanged,
    /// Always encode the normalized request.
    Reencode,
}

/// A synchronous, sans-IO adapter between one wire protocol and the model types.
///
/// Replace a built-in adapter through [`crate::TranslatorBuilder::adapters`].
/// Explicit [`crate::Route`] overrides precede adapter detection. All methods are
/// object-safe and runtime-agnostic.
///
/// To extend a wire format, use [`crate::Translator::adapter`] to obtain the built-in
/// adapter and delegate the methods it shares with yours. For example, an adapter
/// can inspect a version header in [`Self::decode_request`] and set a provider header
/// in [`Self::encode_request`] while reusing the built-in response and stream codecs.
pub trait ProtocolAdapter: fmt::Debug + Send + Sync + 'static {
    /// Returns the protocol family implemented by this adapter.
    fn protocol(&self) -> Protocol;

    /// Recognizes an inbound endpoint before the request body is collected.
    ///
    /// A replacement adapter inherits the protocol's routes by default.
    fn detect_endpoint(&self, parts: &http::request::Parts) -> Option<Endpoint> {
        self.protocol().detect_endpoint(parts)
    }

    /// Returns capabilities used by translation and continuation policy.
    fn capabilities(&self) -> Capabilities {
        self.protocol().capabilities()
    }

    /// Lists primary provider session headers.
    fn session_headers(&self) -> &[&str] {
        self.protocol().session_headers()
    }

    /// Lists session headers used when no primary session ID is present.
    fn fallback_session_headers(&self) -> &[&str] {
        self.protocol().fallback_session_headers()
    }

    /// Lists session identifiers a decoded request body carries in addition to
    /// [`ModelRequest::session_id`], such as a session embedded in a user identifier.
    ///
    /// The translator reconciles these with the other body and primary header IDs.
    /// The default uses the built-in family's body fields.
    fn body_session_ids(&self, request: &ModelRequest) -> Vec<String> {
        self.protocol().body_session_ids(request)
    }

    /// Reads session metadata from the wire when the full request could not be normalized.
    ///
    /// The translator reconciles this hint with the provider's primary headers.
    fn body_session_hint(&self, _bytes: &[u8]) -> Option<String> {
        None
    }

    /// Prepares the next request for a paused upstream response.
    ///
    /// Return `true` after editing the request. Return `false` and leave the request
    /// as received when the response cannot be continued. The default uses the
    /// protocol's built-in rules when the adapter advertises [`Capabilities::pause_turn`].
    fn prepare_continuation(&self, request: &mut ModelRequest, response: &ModelResponse) -> bool {
        self.capabilities().pause_turn && self.protocol().prepare_continuation(request, response)
    }

    /// Repairs a model request after the upstream rejects one of its parameters.
    ///
    /// Return `true` after editing the request for redispatch. Return `false`
    /// without editing it when there is no known repair. The translator calls
    /// this hook for generation requests rejected with HTTP 400.
    fn prepare_retry(&self, _request: &mut http::Request<ModelRequest>, _error: &ApiError) -> bool {
        false
    }

    /// Applies a learned upstream constraint before the first dispatch.
    ///
    /// Return true if the request was edited. The default makes no changes.
    fn apply_cached_repair(
        &self,
        _request: &mut http::Request<ModelRequest>,
        _upstream: &crate::UpstreamScope,
    ) -> bool {
        false
    }

    /// Repairs a rejected request and may learn constraints for this upstream.
    ///
    /// Return true if the request was edited. By default this delegates to
    /// [`Self::prepare_retry`].
    fn prepare_retry_for_upstream(
        &self,
        request: &mut http::Request<ModelRequest>,
        _upstream: &crate::UpstreamScope,
        error: &ApiError,
    ) -> bool {
        self.prepare_retry(request, error)
    }

    /// Returns the response extension field carrying a continuation token, when used.
    ///
    /// An adapter returning a field name can prepare a streaming follow-up from segment
    /// metadata alone. The client withholds the token until it decides whether to resume.
    fn continuation_token_field(&self) -> Option<&'static str> {
        self.protocol().continuation_token_field()
    }

    /// Whether a combined response uses the final segment's ID.
    fn continuation_uses_final_id(&self) -> bool {
        self.protocol().continuation_uses_final_id()
    }

    /// Builds the upstream request around a client's original, unedited body.
    ///
    /// The translator calls this instead of [`ProtocolAdapter::encode_request`]
    /// when a same-protocol request is replayed byte for byte, so the body is
    /// not serialized only to be discarded. Return `None` (the default) to fall
    /// back to a full encode; the original body still replaces the encoded one.
    fn replay_request(
        &self,
        _request: &ModelRequest,
        _body: Bytes,
    ) -> Option<Result<http::Request<Bytes>>> {
        None
    }

    /// Decodes a complete JSON request body with its inbound HTTP metadata.
    fn decode_request(
        &self,
        endpoint: &Endpoint,
        parts: &http::request::Parts,
        body: &[u8],
        cx: &AdapterContext,
    ) -> Result<ModelRequest>;

    /// Decodes a generation request and declares whether its body can be replayed.
    ///
    /// Adapters can decide while reading their native wire fields. The default
    /// allows byte-for-byte replay of unchanged requests to the same protocol.
    /// Edited requests and token-count operations always use the encoder.
    fn decode_request_with_replay(
        &self,
        endpoint: &Endpoint,
        parts: &http::request::Parts,
        body: &[u8],
        cx: &AdapterContext,
    ) -> Result<(ModelRequest, ReplayPolicy)> {
        self.decode_request(endpoint, parts, body, cx)
            .map(|request| (request, ReplayPolicy::Unchanged))
    }

    /// Encodes a JSON upstream request with the original client context, when available.
    ///
    /// For a token-count operation, [`AdapterContext::counts_tokens`] is set and the
    /// result is passed to [`ProtocolAdapter::encode_count_tokens_request`].
    fn encode_request(
        &self,
        req: &ModelRequest,
        client: Option<&ClientContext>,
        cx: &AdapterContext,
    ) -> Result<http::Request<Bytes>>;

    /// Builds an upstream generation request with its JSON object still editable.
    /// The translator calls this when re-encoding a request in a protocol
    /// that supports prompt-cache controls. It applies those controls
    /// before serializing the object.
    /// Return `None` to use [`Self::encode_request`], the default.
    /// Return the same request head and JSON object that the byte encoder would emit.
    fn encode_request_json(
        &self,
        _req: &ModelRequest,
        _client: Option<&ClientContext>,
        _cx: &AdapterContext,
    ) -> Option<Result<http::Request<Value>>> {
        None
    }

    /// Decodes a token-count request body.
    ///
    /// The default unwraps the generation request a built-in family's count
    /// body carries, then calls [`ProtocolAdapter::decode_request`].
    fn decode_count_tokens_request(
        &self,
        endpoint: &Endpoint,
        parts: &http::request::Parts,
        body: &[u8],
        cx: &AdapterContext,
    ) -> Result<ModelRequest> {
        match self.protocol().count_tokens_generation_body(body) {
            Some(generation) => self.decode_request(endpoint, parts, &generation, cx),
            None => self.decode_request(endpoint, parts, body, cx),
        }
    }

    /// Rewrites an encoded generation request as a native token-count request.
    ///
    /// Called only when [`Capabilities::count_tokens`] is set. `generation` is the
    /// output of [`ProtocolAdapter::encode_request`] for `request`.
    /// The default applies the built-in family's
    /// endpoint, wrapping, and field rules.
    fn encode_count_tokens_request(
        &self,
        generation: http::Request<Bytes>,
        request: &ModelRequest,
        _cx: &AdapterContext,
    ) -> Result<http::Request<Bytes>> {
        self.protocol()
            .encode_count_tokens_request(generation, request)
    }

    /// Names the count field of a token-count reply in this protocol.
    ///
    /// Used to decode a native count reply and to encode a count for a client.
    fn count_tokens_field(&self) -> &'static str {
        self.protocol().count_tokens_field()
    }

    /// Decodes a complete JSON success response.
    fn decode_response(
        &self,
        parts: &http::response::Parts,
        body: &[u8],
        cx: &AdapterContext,
    ) -> Result<ModelResponse>;

    /// Decodes a non-success body without discarding its provider error data.
    fn decode_error(&self, parts: &http::response::Parts, body: &[u8]) -> ApiError;

    /// Encodes a complete success response for the original client.
    fn encode_response(
        &self,
        response: &ModelResponse,
        client: &ClientContext,
        cx: &AdapterContext,
    ) -> Result<http::Response<Bytes>>;

    /// Encodes an error in this protocol's wire shape.
    fn encode_error(&self, error: &ApiError) -> http::Response<Bytes>;

    /// Creates a stateful decoder for upstream SSE frames.
    fn stream_decoder(&self) -> Box<dyn StreamDecoder>;

    /// Creates a stateful encoder for the original client's SSE stream.
    fn stream_encoder(&self, client: &ClientContext) -> Box<dyn StreamEncoder>;

    /// Adds protocol-specific headers from the filtered client headers.
    ///
    /// The translator fills in additional configured headers after this hook.
    /// Headers already set by the encoder or this hook take precedence.
    fn apply_request_headers(
        &self,
        source: Protocol,
        inbound: &HeaderMap,
        outbound: &mut HeaderMap,
    ) {
        if source == self.protocol() {
            for name in ["anthropic-beta", "openai-beta"] {
                forward_header(inbound, outbound, &HeaderName::from_static(name));
            }
        }
    }
}
