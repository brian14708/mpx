use std::fmt;

use http::{HeaderMap, HeaderName, Request};
use serde_json::value::RawValue;
#[cfg(test)]
use serde_json::{Map, Value};

use crate::{
    Diagnostics, Endpoint, Result, UpstreamScope, headers::filtered_request_headers, openai_chat,
    openai_responses::ResponseEcho, prompt_cache::DecodedCache,
};
use mpx_model::{
    ModelRequest, Protocol,
    capability::{ModelCapabilities, RouteCapabilities},
};

/// Client request state needed to encode its response faithfully.
#[derive(Clone)]
pub struct ClientContext {
    endpoint: Endpoint,
    include_usage: bool,
    response_echo: Option<ResponseEcho>,
    model: String,
    headers: HeaderMap,
    // Inbound header names that carried the resolved session ID. Keep the
    // original values for client context only, never for upstream forwarding.
    pub(crate) session_aliases: Vec<HeaderName>,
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
            session_aliases: Vec::new(),
        }
    }

    /// Returns the original client's endpoint.
    #[must_use]
    pub const fn endpoint(&self) -> &Endpoint {
        &self.endpoint
    }

    /// Changes whether the client expects a streamed reply.
    #[must_use]
    pub fn with_stream(mut self, stream: bool) -> Self {
        self.endpoint = self.endpoint.with_stream(stream);
        self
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
    #[cfg(test)]
    #[must_use]
    pub(crate) fn with_response_echo(mut self, fields: Map<String, Value>) -> Self {
        self.response_echo = Some(ResponseEcho::from_fields(fields));
        self
    }

    /// Builds client metadata with the permitted headers from a parsed request.
    #[must_use]
    pub fn from_headers(endpoint: Endpoint, headers: &HeaderMap) -> Self {
        Self {
            headers: filtered_request_headers(headers),
            ..Self::new(endpoint)
        }
    }

    pub(crate) fn from_request(
        endpoint: Endpoint,
        request: &ModelRequest,
        wire: Option<&RawValue>,
        headers: &HeaderMap,
    ) -> Self {
        Self {
            include_usage: endpoint.protocol() == Protocol::ChatCompletions
                && wire.is_some_and(openai_chat::include_usage),
            model: request.model.clone(),
            response_echo: wire
                .filter(|_| endpoint.protocol() == Protocol::Responses)
                .map(ResponseEcho::from_request),
            ..Self::from_headers(endpoint, headers)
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

/// Metadata shared by request translation and model middleware.
///
/// The transcoder attaches this context during decode. Middleware can also
/// attach it to a raw HTTP or programmatically constructed model request to
/// supply route capabilities or share its diagnostics log.
/// Set an [`Endpoint`] extension on the raw HTTP request to override detection.
#[derive(Clone, Default)]
pub struct RequestContext {
    pub(crate) client: Option<ClientContext>,
    pub(crate) diagnostics: Diagnostics,
    pub(crate) decoded_cache: DecodedCache,
    source_prompt_cache_scope: Option<UpstreamScope>,
    model_capabilities: Option<ModelCapabilities>,
    route_capabilities: Option<RouteCapabilities>,
}

impl fmt::Debug for RequestContext {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RequestContext")
            .field("client", &self.client)
            .field("model_capabilities", &self.model_capabilities)
            .field("route_capabilities", &self.route_capabilities)
            .finish_non_exhaustive()
    }
}

impl RequestContext {
    /// Creates context for a programmatically constructed model request.
    /// Attach it as an extension to supply the original client's reply format.
    #[must_use]
    pub fn new(client: ClientContext) -> Self {
        Self {
            client: Some(client),
            ..Self::default()
        }
    }

    /// Replaces the client metadata from the previous request.
    pub fn set_client_context(&mut self, client: ClientContext) {
        self.client = Some(client);
    }

    /// Returns the detected client endpoint, when available.
    #[must_use]
    pub fn endpoint(&self) -> Option<&Endpoint> {
        self.client.as_ref().map(ClientContext::endpoint)
    }

    /// Returns the original client's response preferences, when available.
    #[must_use]
    pub const fn client_context(&self) -> Option<&ClientContext> {
        self.client.as_ref()
    }

    /// Returns the shared translation diagnostics.
    #[must_use]
    pub const fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    /// Returns the selected destination model's wire capability overrides.
    #[must_use]
    pub const fn model_capabilities(&self) -> Option<&ModelCapabilities> {
        self.model_capabilities.as_ref()
    }

    /// Sets or clears the selected destination model's wire capability overrides.
    ///
    /// Resolve a new profile when the destination provider or model changes.
    /// Passing `None` uses protocol defaults and permits native replay for an
    /// unchanged protocol and model ID. Supply a profile with unresolved
    /// identity for a route whose model equivalence is unknown.
    ///
    /// ```
    /// use mpx_codec::{RequestExt, Transcoder};
    /// use mpx_model::{Message, ModelRequest, Protocol};
    /// use mpx_model::capability::ModelCapabilities;
    /// use mpx_model::ReasoningEffort::{High, Low};
    ///
    /// # fn main() -> mpx_codec::Result<()> {
    /// let body = ModelRequest::builder()
    ///     .model("target")
    ///     .messages([Message::user("Explain the proof.")])
    ///     .reasoning(High)
    ///     .build();
    /// let mut request = http::Request::new(body);
    /// let mut profile = ModelCapabilities::for_protocol(Protocol::Responses);
    /// profile.reasoning_efforts = [Low].into();
    /// request.context_mut().set_model_capabilities(profile);
    ///
    /// let attempt = Transcoder::default().encode_request(&request, Protocol::Responses)?;
    /// assert_eq!(attempt.reply.diagnostics().entries()[0].path, "reasoning.effort");
    /// assert_eq!(request.body().reasoning_effort(), Some(High));
    /// # Ok(())
    /// # }
    /// ```
    pub fn set_model_capabilities(&mut self, capabilities: impl Into<Option<ModelCapabilities>>) {
        self.model_capabilities = capabilities.into();
    }

    /// Returns the selected route's capability overrides.
    #[must_use]
    pub const fn route_capabilities(&self) -> Option<&RouteCapabilities> {
        self.route_capabilities.as_ref()
    }

    /// Sets or clears the selected route's capability overrides.
    pub fn set_route_capabilities(&mut self, capabilities: impl Into<Option<RouteCapabilities>>) {
        self.route_capabilities = capabilities.into();
    }

    /// Records the verified inbound cache route, including account identity when available.
    /// Use this before decode to validate origin-scoped opaque cache fields.
    pub fn set_source_prompt_cache_scope(&mut self, scope: UpstreamScope) {
        self.source_prompt_cache_scope = Some(scope);
    }

    pub(crate) const fn source_prompt_cache_scope(&self) -> Option<&UpstreamScope> {
        self.source_prompt_cache_scope.as_ref()
    }

    /// Discards opaque cache controls that cannot be inspected in the model body.
    /// Typed cache policy and source routing metadata are retained. A prewarm
    /// request is rejected rather than silently turned into ordinary generation.
    ///
    /// # Errors
    /// Returns an error when opaque controls include a prewarm request.
    pub fn discard_opaque_cache_metadata(&mut self) -> Result<()> {
        if let Some(protocol) = self.endpoint().map(Endpoint::protocol) {
            self.decoded_cache.discard_opaque(protocol)?;
        }
        Ok(())
    }
}

mod sealed {
    pub trait Sealed {}
    impl<B> Sealed for http::Request<B> {}
}

/// Accessors for the [`RequestContext`] attached to an HTTP request.
///
/// Import `mpx_codec::RequestExt` to use these methods on raw HTTP requests
/// before decoding and on model requests in middleware.
pub trait RequestExt: sealed::Sealed {
    /// Returns the attached translation context, when present.
    fn context(&self) -> Option<&RequestContext>;

    /// Returns the attached translation context, attaching an empty one first if needed.
    fn context_mut(&mut self) -> &mut RequestContext;
}

impl<B> RequestExt for Request<B> {
    fn context(&self) -> Option<&RequestContext> {
        self.extensions().get::<RequestContext>()
    }

    fn context_mut(&mut self) -> &mut RequestContext {
        self.extensions_mut()
            .get_or_insert_default::<RequestContext>()
    }
}
