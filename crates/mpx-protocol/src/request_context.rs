use std::{fmt, sync::Arc};

use bytes::Bytes;
use http::Request;

use crate::{ClientContext, Diagnostics, Endpoint, ModelRequest, Protocol, RouteCapabilities};

/// Metadata shared by request translation and model middleware.
///
/// The translator attaches this context during decode. Middleware can also
/// attach it to a raw HTTP or programmatically constructed model request to
/// supply route capabilities or share its diagnostics log.
/// Set an [`Endpoint`] extension on the raw HTTP request to override detection.
#[derive(Clone, Default)]
pub struct RequestContext {
    pub(crate) client: Option<ClientContext>,
    pub(crate) original: Option<OriginalRequestBody>,
    diagnostics: Diagnostics,
    route_capabilities: Option<RouteCapabilities>,
}

impl fmt::Debug for RequestContext {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RequestContext")
            .field("client", &self.client)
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

    /// Returns the selected route's capability overrides.
    #[must_use]
    pub const fn route_capabilities(&self) -> Option<&RouteCapabilities> {
        self.route_capabilities.as_ref()
    }

    /// Sets or clears the selected route's capability overrides.
    pub const fn set_route_capabilities(&mut self, capabilities: Option<RouteCapabilities>) {
        self.route_capabilities = capabilities;
    }

    /// Encodes subsequent upstream requests from the current model body
    /// instead of replaying the client's original bytes.
    /// Raw passthrough keeps its original HTTP body.
    pub fn disable_replay(&mut self) {
        if matches!(self.original, Some(OriginalRequestBody::Model { .. })) {
            self.original = None;
        }
    }
}

#[derive(Clone)]
pub(crate) enum OriginalRequestBody {
    Model {
        protocol: Protocol,
        body: Bytes,
        value: Arc<ModelRequest>,
    },
    Passthrough(Bytes),
}

mod sealed {
    pub trait Sealed {}
    impl<B> Sealed for http::Request<B> {}
    impl Sealed for http::Response<crate::ModelResponseBody> {}
}

/// Accessors for the [`RequestContext`] attached to an HTTP request.
///
/// Import through [`crate::prelude`]. Works on raw requests before decoding
/// and on model requests flowing through middleware.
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

/// Operations on a decoded model response.
///
/// Import through [`crate::prelude`].
pub trait ResponseExt: sealed::Sealed {
    /// Discards the upstream wire snapshots so encoding uses the edited response
    /// or events instead of replaying the provider's original bytes.
    /// Use this when replacing the response or when the output must contain
    /// only fields available to middleware through the model representation.
    fn disable_replay(&mut self);
}

impl ResponseExt for http::Response<crate::ModelResponseBody> {
    fn disable_replay(&mut self) {
        crate::translator::disable_response_replay(self);
    }
}
