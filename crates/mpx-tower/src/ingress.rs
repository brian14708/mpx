use crate::transport::{Body, HttpTranslator as _, ResponsesSocket, forward_body};
use std::{
    fmt,
    future::{Future, poll_fn},
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
};

use bytes::Bytes;
use http_body::Body as HttpBody;
use http_body_util::BodyExt;
use tower_layer::Layer;
use tower_service::Service;

#[cfg(feature = "store")]
use mpx_protocol::ClientContext;
use mpx_protocol::{
    ApiError, ApiErrorKind, BoxError, Endpoint, Error as ProtocolError, ModelRequest,
    RequestContext, ResponseScope, ResponsesStore, Translator, prelude::*,
};

use crate::{
    ContinuationOrigin, ModelService, ServiceError,
    transport::{
        bytes_body, decode_request, encode_http_error, encode_native_response, json_bytes,
        route_http_request,
    },
    upstream::NativeUpload,
};

/// Tower layer that collects client bodies and translates raw HTTP to and from model requests and responses.
///
/// The wrapped model service must be [`Clone`]. Each request drives readiness on
/// its own clone of the service after the body has been collected and decoded,
/// which keeps slow client uploads from consuming model-service capacity and lets
/// concurrent requests wait for readiness independently. Wrap a service that
/// cannot be cloned in `tower::buffer::Buffer`.
#[derive(Clone)]
pub struct IngressLayer {
    translator: Translator,
    stream_passthrough_requests: bool,
    responses_store: Option<ResponsesStore>,
    response_scope_resolver: Option<ResponseScopeResolver>,
    #[cfg(feature = "store")]
    capture: Option<crate::StoreCapture>,
    /// Custom mapper for inner-service errors; [`api_error`] when unset.
    error_mapper: Option<ErrorMapper>,
}

type ErrorMapper = Arc<dyn Fn(&BoxError) -> ApiError + Send + Sync>;
type ResponseScopeResolver =
    Arc<dyn Fn(&http::Request<ModelRequest>) -> Option<ResponseScope> + Send + Sync>;

impl fmt::Debug for IngressLayer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IngressLayer")
            .field("translator", &self.translator)
            .finish_non_exhaustive()
    }
}

impl IngressLayer {
    /// Creates an ingress layer without a request-body size limit.
    #[must_use]
    pub const fn new(translator: Translator) -> Self {
        Self {
            translator,
            stream_passthrough_requests: false,
            responses_store: None,
            response_scope_resolver: None,
            #[cfg(feature = "store")]
            capture: None,
            error_mapper: None,
        }
    }

    /// Streams raw passthrough uploads to an inner [`crate::UpstreamService`] or [`crate::Client`].
    #[must_use]
    pub const fn stream_passthrough_requests(mut self) -> Self {
        self.stream_passthrough_requests = true;
        self
    }

    /// Enables scoped retention and replay for Responses requests.
    #[must_use]
    pub fn with_responses_store(mut self, store: ResponsesStore) -> Self {
        self.responses_store = Some(store);
        self
    }

    /// Resolves a scope for normalized Responses generation after decoding.
    ///
    /// Install this resolver only behind authentication. It must check the caller's
    /// access to the conversation before granting a scope. An explicit
    /// [`ResponseScope`] extension on the request takes precedence. Resource
    /// GET/DELETE requests require an explicit extension because they have no body.
    #[must_use]
    pub fn with_response_scope_resolver<F>(mut self, resolver: F) -> Self
    where
        F: Fn(&http::Request<ModelRequest>) -> Option<ResponseScope> + Send + Sync + 'static,
    {
        self.response_scope_resolver = Some(Arc::new(resolver));
        self
    }

    /// Records traffic carrying the host-provided [`crate::CaptureScope`] extension.
    #[cfg(feature = "store")]
    #[must_use]
    pub fn with_store_capture(mut self, capture: crate::StoreCapture) -> Self {
        self.capture = Some(capture);
        self
    }

    /// Sets the mapper used for errors returned by the normalized service.
    ///
    /// The default mapper recognizes protocol and service errors and classifies
    /// other errors as internal failures. The mapper runs after request body
    /// collection and decoding, so it can classify errors from any Tower layer
    /// used inside ingress.
    #[must_use]
    pub fn with_error_mapper<F>(mut self, mapper: F) -> Self
    where
        F: Fn(&BoxError) -> ApiError + Send + Sync + 'static,
    {
        self.error_mapper = Some(Arc::new(mapper));
        self
    }

    fn map_error(&self, error: &BoxError) -> ApiError {
        self.error_mapper
            .as_ref()
            .map_or_else(|| api_error(error), |mapper| mapper(error))
    }
}

impl<S> Layer<S> for IngressLayer {
    type Service = Ingress<S>;

    fn layer(&self, inner: S) -> Self::Service {
        Ingress {
            inner,
            layer: self.clone(),
        }
    }
}

/// Raw-HTTP ingress service produced by [`IngressLayer`].
///
/// [`Service::poll_ready`] always returns ready. Ingress may answer a request
/// without calling the model service (local responses or decode errors),
/// so it does not reserve inner-service capacity up front. Instead,
/// each call clones the model service and waits for that clone to become ready
/// once the request has been decoded, the documented Tower pattern for
/// services that buffer their requests.
#[derive(Clone)]
pub struct Ingress<S> {
    inner: S,
    layer: IngressLayer,
}

impl<S: fmt::Debug> fmt::Debug for Ingress<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Ingress")
            .field("inner", &self.inner)
            .field("translator", &self.layer.translator)
            .finish_non_exhaustive()
    }
}

impl<S, B> Service<http::Request<B>> for Ingress<S>
where
    S: ModelService + Clone + Send + 'static,
    S::Future: Send + 'static,
    B: HttpBody<Data = Bytes> + Send + 'static,
    B::Error: Into<BoxError>,
{
    type Response = http::Response<Body>;
    type Error = BoxError;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    /// Always ready; the model service's readiness is driven per request on a
    /// clone, after the request body has been decoded.
    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: http::Request<B>) -> Self::Future {
        let layer = self.layer.clone();
        let inner = self.inner.clone();
        let (parts, body) = request.into_parts();
        #[cfg(feature = "store")]
        let mut parts = parts;
        #[cfg(feature = "store")]
        let capture = layer
            .capture
            .as_ref()
            .and_then(|capture| capture.begin(&mut parts, &layer.translator));
        Box::pin(async move {
            let response = serve_http(
                &layer,
                inner,
                parts,
                body,
                #[cfg(feature = "store")]
                capture.as_ref(),
            )
            .await;
            #[cfg(feature = "store")]
            let response = if let Some(capture) = capture {
                capture.wrap(response)
            } else {
                response
            };
            Ok(response)
        })
    }
}

async fn serve_http<S, B>(
    layer: &IngressLayer,
    inner: S,
    mut parts: http::request::Parts,
    body: B,
    #[cfg(feature = "store")] capture: Option<&crate::capture::RequestGuard>,
) -> http::Response<Body>
where
    S: ModelService + Send,
    S::Future: Send + 'static,
    B: HttpBody<Data = Bytes> + Send + 'static,
    B::Error: Into<BoxError>,
{
    let translator = &layer.translator;
    #[cfg(feature = "store")]
    let body = Box::pin(body);
    #[cfg(feature = "store")]
    let body = crate::capture::RequestGuard::observe_request(capture, body);
    let result = async {
        let endpoint = route_http_request(translator, &mut parts)
            .map_err(|error| (None, error.to_api_error()))?;
        let protocol = endpoint.as_ref().map(Endpoint::protocol);
        #[cfg(feature = "store")]
        if let Some(capture) = capture {
            capture.endpoint(endpoint.as_ref());
        }
        if let Some(endpoint) = &endpoint
            && let Some(result) =
                endpoint.local_response(&parts, layer.responses_store.as_ref(), translator)
        {
            #[cfg(feature = "store")]
            if let Some(capture) = capture
                && let Ok(Some(session_id)) =
                    translator.session_id_from_headers(protocol, &parts.headers)
            {
                capture.use_session(&session_id);
            }
            return result
                .map(|response| response.map(|json| bytes_body(json_bytes(json))))
                .map_err(|error| (protocol, error.to_api_error()));
        }
        serve(
            layer,
            inner,
            parts,
            body,
            endpoint,
            #[cfg(feature = "store")]
            capture,
        )
        .await
        .map_err(|error| (protocol, error))
    }
    .await;
    result.unwrap_or_else(|(protocol, error)| {
        #[cfg(feature = "store")]
        if let Some(capture) = capture {
            capture.reject(&error);
        }
        encode_http_error(translator, protocol, &error)
    })
}

/// Runs one request through decode, the inner service, and encode.
async fn serve<S, B>(
    layer: &IngressLayer,
    mut inner: S,
    mut parts: http::request::Parts,
    body: B,
    endpoint: Option<Endpoint>,
    #[cfg(feature = "store")] capture: Option<&crate::capture::RequestGuard>,
) -> Result<http::Response<Body>, ApiError>
where
    S: ModelService + Send,
    S::Future: Send + 'static,
    B: HttpBody<Data = Bytes> + Send + 'static,
    B::Error: Into<BoxError>,
{
    let translator = &layer.translator;
    let native = endpoint.as_ref().is_none_or(Endpoint::is_native);
    let bytes = if layer.stream_passthrough_requests && endpoint.is_none() {
        parts
            .extensions
            .insert(NativeUpload::new(forward_body(body)));
        Bytes::new()
    } else {
        body.collect()
            .await
            .map_err(|error| {
                let error: BoxError = error.into();
                ApiError::new(
                    ApiErrorKind::InvalidRequest,
                    format!("HTTP request body error: {error}"),
                )
            })?
            .to_bytes()
    };
    let bytes = if native {
        bytes
    } else {
        decode_content_encoding(&mut parts.headers, bytes, None)?
    };
    let mut decoded =
        decode_request(translator, parts, bytes, endpoint).map_err(|error| error.to_api_error())?;
    let client = decoded
        .context()
        .and_then(RequestContext::client_context)
        .cloned();
    let diagnostics = decoded.context_mut().diagnostics().clone();
    #[cfg(feature = "store")]
    if let Some(capture) = capture {
        let state = capture.submitted(decoded.body(), client.as_ref().map(ClientContext::endpoint));
        decoded.extensions_mut().insert(state);
    }
    let retention =
        if let Some((store, client)) = layer.responses_store.as_ref().zip(client.as_ref()) {
            if ResponsesStore::supports_turn(client.endpoint())
                && decoded.extensions().get::<ResponseScope>().is_none()
                && let Some(scope) = layer
                    .response_scope_resolver
                    .as_ref()
                    .and_then(|resolve| resolve(&decoded))
            {
                decoded.extensions_mut().insert(scope);
            }
            let has_provider_origin = decoded.extensions().get::<ContinuationOrigin>().is_some();
            store.prepare_turn(client, &mut decoded, has_provider_origin)?
        } else {
            None
        };
    let response = if let Some(response) = ResponsesSocket::warmup_response(&decoded) {
        response
    } else {
        poll_fn(|cx| inner.poll_ready(cx)).await.map_err(|error| {
            let error: BoxError = error.into();
            layer.map_error(&error)
        })?;
        inner
            .call(decoded)
            .await
            .map_err(|error| layer.map_error(&error.into()))?
    };
    let response = match retention {
        Some(retention) => retention.retain(response),
        None => response,
    };
    #[cfg(feature = "store")]
    let response = if let Some(capture) = capture {
        capture.model(response)
    } else {
        response
    };
    let (mut parts, body) = response.into_parts();
    parts.extensions.insert(diagnostics);
    let response = http::Response::from_parts(parts, body);
    match client {
        Some(client) => translator.encode_response(response, &client).await,
        None => encode_native_response(translator, response, None),
    }
    .map_err(|error| error.to_api_error())
}

fn api_error(error: &BoxError) -> ApiError {
    if let Some(error) = error.downcast_ref::<mpx_redact::Error>()
        && let Some(error) = crate::redaction::classify_error(error)
    {
        return error;
    }
    if let Some(error) = error.downcast_ref::<ProtocolError>() {
        return error.to_api_error();
    }
    if let Some(error) = error.downcast_ref::<ServiceError>() {
        return error.to_api_error();
    }
    ApiError::new(ApiErrorKind::Internal, error.to_string())
}

/// Decodes a `gzip`, `deflate`, or `zstd` request body before JSON decoding.
pub(crate) fn decode_content_encoding(
    headers: &mut http::HeaderMap,
    bytes: Bytes,
    limit: Option<usize>,
) -> Result<Bytes, ApiError> {
    use std::io::Read;

    let codings = headers
        .get_all(http::header::CONTENT_ENCODING)
        .iter()
        .map(|value| value.to_str().map(str::to_owned))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| unsupported_encoding("a non-ASCII value"))?;
    let codings = codings
        .iter()
        .flat_map(|value| value.split(','))
        .map(|coding| coding.trim().to_ascii_lowercase())
        .filter(|coding| !coding.is_empty() && coding != "identity")
        .collect::<Vec<_>>();
    if codings.is_empty() {
        return Ok(bytes);
    }
    let mut body = bytes;
    // Codings are listed in the order they were applied.
    for coding in codings.iter().rev() {
        let invalid_encoding = |error| {
            ApiError::new(
                ApiErrorKind::InvalidRequest,
                format!("request body is not valid {coding}: {error}"),
            )
        };
        let decode = |reader: &mut dyn Read| -> Result<Vec<u8>, ApiError> {
            let mut output = Vec::new();
            if let Some(limit) = limit {
                reader
                    .take((limit as u64).saturating_add(1))
                    .read_to_end(&mut output)
                    .map_err(invalid_encoding)?;
                if output.len() > limit {
                    return Err(ApiError::new(
                        ApiErrorKind::BodyTooLarge,
                        "decoded body exceeds capture limit",
                    ));
                }
            } else {
                reader.read_to_end(&mut output).map_err(invalid_encoding)?;
            }
            Ok(output)
        };
        let decoded = match coding.as_str() {
            "gzip" | "x-gzip" => decode(&mut flate2::read::MultiGzDecoder::new(&body[..]))?,
            "deflate" => {
                // HTTP deflate is zlib-wrapped, but some clients send raw deflate.
                decode(&mut flate2::read::ZlibDecoder::new(&body[..]))
                    .or_else(|_| decode(&mut flate2::read::DeflateDecoder::new(&body[..])))?
            }
            "zstd" => decode(
                &mut zstd::stream::read::Decoder::with_buffer(body.as_ref())
                    .map_err(invalid_encoding)?,
            )?,
            other => return Err(unsupported_encoding(other)),
        };
        body = Bytes::from(decoded);
    }
    headers.remove(http::header::CONTENT_ENCODING);
    headers.remove(http::header::CONTENT_LENGTH);
    Ok(body)
}

fn unsupported_encoding(coding: &str) -> ApiError {
    ApiError::new(
        ApiErrorKind::Unsupported,
        format!("unsupported request Content-Encoding: {coding}"),
    )
}
