use std::fmt;

use crate::{
    ClientContext, Diagnostics, Endpoint, Result, UpstreamScope,
    capability::{ModelCapabilities, RouteCapabilities},
    prompt_cache::DecodedCache,
};
use http::Request;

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
    /// Passing `None` uses protocol defaults.
    pub const fn set_model_capabilities(&mut self, capabilities: Option<ModelCapabilities>) {
        self.model_capabilities = capabilities;
    }

    /// Returns the selected route's capability overrides.
    #[must_use]
    pub const fn route_capabilities(&self) -> Option<&RouteCapabilities> {
        self.route_capabilities.as_ref()
    }

    /// Sets or clears the selected route's capability overrides.
    pub const fn set_route_capabilities(&mut self, capabilities: Option<RouteCapabilities>) {
        self.route_capabilities = capabilities;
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
/// Import `mpx_protocol::RequestExt` to use these methods on raw HTTP requests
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
