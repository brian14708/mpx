use std::{
    fmt,
    sync::{Arc, OnceLock},
};

use bon::Builder;
use bytes::Bytes;
use http::{HeaderMap, HeaderName};
use serde_json::{Map, Value};

use crate::{
    ApiError, Diagnostic, DiagnosticKind, Diagnostics, Endpoint, Error, LossPolicy, ModelRequest,
    ModelResponse, Protocol, Result, StreamDecoder, StreamEncoder,
    http_headers::{forward_header, request_headers, strip_oauth_betas},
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

#[derive(Debug)]
struct RequestBody {
    bytes: Bytes,
    echo: OnceLock<Map<String, Value>>,
}

#[derive(Clone)]
enum ResponseEcho {
    Request(Arc<RequestBody>),
    Fields(Arc<Map<String, Value>>),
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
    pub fn with_response_echo(mut self, mut fields: Map<String, Value>) -> Self {
        fields.retain(|key, _| ECHOED.contains(&key.as_str()));
        self.response_echo = Some(ResponseEcho::Fields(Arc::new(fields)));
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
            response_echo: (endpoint.protocol() == Protocol::Responses).then(|| {
                ResponseEcho::Request(Arc::new(RequestBody {
                    bytes: wire,
                    echo: OnceLock::new(),
                }))
            }),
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
    pub(crate) fn responses_echo(&self) -> Map<String, Value> {
        match &self.response_echo {
            Some(ResponseEcho::Request(request)) => request
                .echo
                .get_or_init(|| {
                    serde_json::from_slice::<EchoedFields>(&request.bytes)
                        .map(|echoed| echoed.0)
                        .unwrap_or_default()
                })
                .clone(),
            Some(ResponseEcho::Fields(fields)) => fields.as_ref().clone(),
            None => Map::new(),
        }
    }
}

/// Model request fields a Responses object echoes.
const ECHOED: [&str; 15] = [
    "model",
    "instructions",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "reasoning",
    "text",
    "temperature",
    "top_p",
    "max_output_tokens",
    "previous_response_id",
    "store",
    "metadata",
    "truncation",
    "user",
];

/// The [`ECHOED`] fields of a JSON object, parsed without materializing the rest.
struct EchoedFields(Map<String, Value>);

impl<'de> serde::Deserialize<'de> for EchoedFields {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        struct Visitor;

        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = EchoedFields;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON object")
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut access: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut fields = Map::new();
                while let Some(key) = access.next_key::<String>()? {
                    if ECHOED.contains(&key.as_str()) {
                        fields.insert(key, access.next_value()?);
                    } else {
                        access.next_value::<serde::de::IgnoredAny>()?;
                    }
                }
                Ok(EchoedFields(fields))
            }
        }

        deserializer.deserialize_map(Visitor)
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
    /// Whether to repair unmatched, split, and misplaced tool history for
    /// translated routes and for Messages, `generateContent`, and Chat
    /// Completions targets.
    pub repair_history: bool,
    /// Whether a cross-protocol reasoning seal may be carried in a call ID.
    pub seal_reasoning_in_tool_ids: bool,
    /// Maximum encoded size of a sealed tool-call identifier.
    pub max_sealed_id_bytes: usize,
    /// Whether unsupported rich content may become descriptive text.
    pub content_fallbacks: bool,
    /// Maximum bytes in a complete normalized upstream response.
    pub max_response_bytes: usize,
    /// Maximum bytes in one upstream SSE event, including its wire fields.
    pub max_sse_event_bytes: usize,
    /// Additional inbound headers safe to forward upstream.
    pub forward_headers: Vec<HeaderName>,
    /// Whether streamed complete responses carry an internal JSON snapshot
    /// comment for a downstream mpx hop. Off by default.
    pub internal_stream_snapshots: bool,
}

impl Default for AdapterOptions {
    fn default() -> Self {
        Self {
            loss_policy: LossPolicy::Warn,
            default_max_tokens: None,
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
    /// Whether the encoder is reconstructing the original request for replay.
    pub(crate) replay_baseline: bool,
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
            replay_baseline: false,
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

    pub(crate) fn for_replay(&self) -> Self {
        let mut options = (*self.options).clone();
        options.loss_policy = LossPolicy::Warn;
        Self {
            options: Arc::new(options),
            diagnostics: Diagnostics::new(),
            count_tokens: self.count_tokens,
            replay_baseline: true,
        }
    }

    /// Records a loss, returning an error when [`LossPolicy::Reject`] is active.
    pub fn diagnose(
        &self,
        kind: DiagnosticKind,
        protocol: Protocol,
        path: impl Into<String>,
        message: impl Into<String>,
    ) -> Result<()> {
        let path = path.into();
        let message = message.into();
        self.diagnostics.push(Diagnostic {
            kind,
            protocol,
            path: path.clone(),
            message: message.clone(),
        });
        if self.options.loss_policy == LossPolicy::Reject {
            return Err(Error::LossPolicy {
                message: format!("{path}: {message}"),
            });
        }
        Ok(())
    }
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

    /// Lists provider session headers in descending priority.
    fn session_headers(&self) -> &[&str] {
        self.protocol().session_headers()
    }

    /// Lists session headers consulted after the request body's session ID.
    fn fallback_session_headers(&self) -> &[&str] {
        self.protocol().fallback_session_headers()
    }

    /// Lists session identifiers a decoded request body carries in addition to
    /// [`ModelRequest::session_id`], such as a session embedded in a user identifier.
    ///
    /// The translator rejects a request whose body and headers name different
    /// sessions, and adopts one of these when no other source names a session.
    /// The default uses the built-in family's body fields.
    fn body_session_ids(&self, request: &ModelRequest) -> Vec<String> {
        self.protocol().body_session_ids(request)
    }

    /// Prepares the next request for a paused upstream response.
    ///
    /// Return `true` after editing the request. Return `false` and leave the request
    /// as received when the response cannot be continued. The default uses the
    /// protocol's built-in rules when the adapter advertises [`Capabilities::pause_turn`].
    fn prepare_continuation(&self, request: &mut ModelRequest, response: &ModelResponse) -> bool {
        self.capabilities().pause_turn && self.protocol().prepare_continuation(request, response)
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

    /// Whether the original client request can be replayed as sent.
    ///
    /// Return `false` when the adapter must rewrite native JSON even for an
    /// unedited request.
    fn can_replay_request(&self, _request: &ModelRequest) -> bool {
        true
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

    /// Whether the client's token-count body can be replayed as the generation
    /// body passed to [`ProtocolAdapter::encode_count_tokens_request`].
    ///
    /// Return `false` when the count body has another shape. The default
    /// follows the built-in family, then [`ProtocolAdapter::can_replay_request`].
    fn can_replay_count_tokens_request(&self, request: &ModelRequest) -> bool {
        self.protocol().replays_count_tokens_request() && self.can_replay_request(request)
    }

    /// Rewrites an encoded generation request as a native token-count request.
    ///
    /// Called only when [`Capabilities::count_tokens`] is set. `generation` is the
    /// output of [`ProtocolAdapter::encode_request`] for `request`, or the
    /// client's replayed body. The default applies the built-in family's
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
