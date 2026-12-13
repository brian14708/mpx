//! HTTP and SSE framing for callers of the parsed protocol API.

mod body;
mod passthrough;
mod socket;
mod sse;

use std::future::Future;

use bytes::Bytes;
use futures_util::{Stream, StreamExt, TryStreamExt, stream};
use http::{Request, Response, header};
use http_body::Body as HttpBody;
use http_body_util::{
    BodyDataStream, BodyExt, Full, LengthLimitError, Limited, combinators::BoxBody,
};
use serde_json::value::RawValue;

use mpx_protocol::{
    ApiError, ClientContext, Diagnostics, Endpoint, Error, ModelRequest, ModelResponseBody,
    PreparedRequest, Protocol, ReplyTranscoder, RequestContext, RequestExt as _, Result,
    Transcoder, UpstreamScope, WireResponseBody, codec::CodecOptions,
    headers::passthrough_response_headers,
};

pub use body::forward_body;
pub use passthrough::NativeRoute;
pub use socket::ResponsesSocket;
pub use sse::{ResponseBuffer, SseError, SseFramer, encode_event, is_event_stream};

/// An owned, thread-safe error used at asynchronous HTTP and middleware boundaries.
pub type BoxError = Box<dyn std::error::Error + Send + Sync + 'static>;

/// HTTP body type for the gateway transport.
pub type Body = BoxBody<Bytes, Error>;

/// A gateway response body: either a normalized model reply or an opaque HTTP passthrough body.
#[allow(clippy::large_enum_variant)]
#[derive(Debug)]
pub enum ResponseBody {
    /// A decoded model response, stream, token count, or API error.
    Model(ModelResponseBody),
    /// An opaque HTTP body for a native passthrough route.
    Passthrough(Body),
}

impl From<ModelResponseBody> for ResponseBody {
    fn from(body: ModelResponseBody) -> Self {
        Self::Model(body)
    }
}

/// Request extension that forwards HTTP through ingress using the original
/// method and path by default. Attach a [`NativeRoute`] to override them.
///
/// Insert this before ingress to bypass protocol detection and configured routes.
#[derive(Clone, Copy, Debug)]
pub struct Passthrough;

/// An upstream HTTP body that can deliver owned byte chunks.
pub trait UpstreamBody: HttpBody<Data = Bytes, Error: Into<BoxError>> + Send + 'static {}
impl<B> UpstreamBody for B where B: HttpBody<Data = Bytes, Error: Into<BoxError>> + Send + 'static {}

/// A collected HTTP request prepared for dispatch, with its reply handling.
#[derive(Debug)]
pub struct PreparedHttpRequest {
    /// Outbound request before the host applies its upstream origin.
    pub wire: Request<Bytes>,
    /// Translates a model reply or forwards a caller-owned passthrough reply.
    pub reply: HttpReplyTranscoder,
}

/// Reply handling paired with a prepared HTTP request.
#[derive(Debug, Clone)]
pub struct HttpReplyTranscoder(Reply);

#[derive(Debug, Clone)]
enum Reply {
    Model(ReplyTranscoder),
    Native {
        transcoder: Transcoder,
        client: Option<ClientContext>,
        diagnostics: Diagnostics,
    },
}

impl HttpReplyTranscoder {
    /// The original client's protocol and response preferences, when identified.
    #[must_use]
    pub const fn client_context(&self) -> Option<&ClientContext> {
        match &self.0 {
            Reply::Model(reply) => Some(reply.client_context()),
            Reply::Native { client, .. } => client.as_ref(),
        }
    }

    /// The prepared upstream endpoint, when identified.
    #[must_use]
    pub const fn upstream_endpoint(&self) -> Option<&Endpoint> {
        match &self.0 {
            Reply::Model(reply) => Some(reply.upstream_endpoint()),
            Reply::Native {
                client: Some(client),
                ..
            } => Some(client.endpoint()),
            Reply::Native { client: None, .. } => None,
        }
    }

    /// Shared translation diagnostics for this attempt.
    #[must_use]
    pub const fn diagnostics(&self) -> &Diagnostics {
        match &self.0 {
            Reply::Model(reply) => reply.diagnostics(),
            Reply::Native { diagnostics, .. } => diagnostics,
        }
    }
}

/// HTTP transport integration for a parsed protocol transcoder.
pub trait HttpTranscoder {
    /// Parses the HTTP body and resolves the ingress endpoint.
    ///
    /// # Errors
    /// Returns an error for invalid input or an endpoint that rejects the body.
    fn decode_http_request(&self, request: Request<Bytes>) -> Result<Request<ModelRequest>>;

    /// Encodes and serializes an outbound model request.
    ///
    /// # Errors
    /// Returns an error when the upstream cannot represent the request.
    fn encode_http_request(
        &self,
        request: &Request<ModelRequest>,
        protocol: Protocol,
    ) -> Result<PreparedHttpRequest>;

    /// Encodes an outbound request with the upstream route's capabilities.
    ///
    /// # Errors
    /// Returns an error when the route cannot represent the request.
    fn encode_http_request_for_upstream(
        &self,
        request: &Request<ModelRequest>,
        scope: &UpstreamScope,
    ) -> Result<PreparedHttpRequest>;

    /// Translates a collected HTTP request for a selected upstream.
    ///
    /// # Errors
    /// Returns an error for invalid input or an unsupported translation.
    fn translate_http_request(
        &self,
        request: Request<Bytes>,
        protocol: Protocol,
    ) -> Result<PreparedHttpRequest>;

    /// Parses and decodes an upstream HTTP response.
    fn decode_response<B: UpstreamBody>(
        &self,
        response: Response<B>,
        endpoint: impl Into<Endpoint> + Send,
    ) -> impl Future<Output = Result<Response<ModelResponseBody>>> + Send;

    /// Encodes and frames a reply in the client's protocol.
    fn encode_response(
        &self,
        response: Response<ModelResponseBody>,
        client: &ClientContext,
    ) -> impl Future<Output = Result<Response<Body>>> + Send;

    /// Formats a gateway error for the client.
    fn encode_error(&self, protocol: Protocol, error: &ApiError) -> Response<Body>;
}

/// HTTP transport integration for a prepared request's paired reply transcoder.
pub trait HttpReply: Sync {
    /// Decoded response body type.
    type Decoded: Send;

    /// Parses and decodes the upstream HTTP response for this request.
    fn decode<B: UpstreamBody>(
        &self,
        response: Response<B>,
    ) -> impl Future<Output = Result<Response<Self::Decoded>>> + Send;

    /// Encodes and frames a reply for the original client.
    fn encode(
        &self,
        response: Response<Self::Decoded>,
    ) -> impl Future<Output = Result<Response<Body>>> + Send;

    /// Parses, translates, and frames the upstream reply for the client.
    fn translate<B: UpstreamBody>(
        &self,
        response: Response<B>,
    ) -> impl Future<Output = Result<Response<Body>>> + Send {
        async move { self.encode(self.decode(response).await?).await }
    }
}

#[derive(Clone)]
struct NativeRequest {
    route: NativeRoute,
    body: Bytes,
}

pub(crate) fn is_passthrough_request(request: &Request<ModelRequest>) -> bool {
    request.extensions().get::<NativeRequest>().is_some()
        || request
            .context()
            .and_then(RequestContext::endpoint)
            .is_some_and(Endpoint::is_passthrough)
}

pub(super) fn route_http_request(
    transcoder: &Transcoder,
    parts: &mut http::request::Parts,
) -> Result<Option<Endpoint>> {
    if parts.extensions.get::<Passthrough>().is_some() {
        return Ok(None);
    }
    if let Some(endpoint) = transcoder.detect(parts) {
        if endpoint.is_passthrough() && parts.extensions.get::<NativeRoute>().is_none() {
            parts
                .extensions
                .insert(passthrough::origin_route(&parts.method, &parts.uri)?);
        }
        return Ok(Some(endpoint));
    }
    if let Some((endpoint, route)) = passthrough::detect_resource(parts)? {
        parts.extensions.get_or_insert(route);
        return Ok(Some(endpoint));
    }
    Ok(None)
}

pub(crate) fn decode_request(
    transcoder: &Transcoder,
    mut parts: http::request::Parts,
    bytes: Bytes,
    endpoint: Option<Endpoint>,
) -> Result<Request<ModelRequest>> {
    match endpoint {
        Some(endpoint) if endpoint.is_local() => {
            parts.extensions.insert(endpoint);
            transcoder.decode_request_head(parts)
        }
        Some(endpoint) if !endpoint.is_passthrough() => {
            transcoder.decode_request(parse_request(parts, &bytes, endpoint)?)
        }
        endpoint => decode_native_request(transcoder, parts, bytes, endpoint),
    }
}

fn decode_native_request(
    transcoder: &Transcoder,
    mut parts: http::request::Parts,
    bytes: Bytes,
    endpoint: Option<Endpoint>,
) -> Result<Request<ModelRequest>> {
    let route = parts
        .extensions
        .remove::<NativeRoute>()
        .map_or_else(|| passthrough::origin_route(&parts.method, &parts.uri), Ok)?;
    let client = if let Some(endpoint) = endpoint {
        passthrough::validate_resource_body(&endpoint, &route, !bytes.is_empty())?;
        Some(ClientContext::from_headers(endpoint, &parts.headers))
    } else {
        None
    };
    let session = transcoder.session_id_from_headers(None, &parts.headers)?;
    parts.extensions.remove::<Endpoint>();
    parts
        .extensions
        .insert(NativeRequest { route, body: bytes });
    let model = ModelRequest::builder()
        .model(String::new())
        .maybe_session_id(session)
        .build();
    let mut request = Request::from_parts(parts, model);
    if let Some(client) = client {
        request.context_mut().set_client_context(client);
    }
    Ok(request)
}

impl HttpTranscoder for Transcoder {
    fn decode_http_request(&self, request: Request<Bytes>) -> Result<Request<ModelRequest>> {
        let (mut parts, bytes) = request.into_parts();
        let endpoint = route_http_request(self, &mut parts)?;
        decode_request(self, parts, bytes, endpoint)
    }

    fn encode_http_request(
        &self,
        request: &Request<ModelRequest>,
        protocol: Protocol,
    ) -> Result<PreparedHttpRequest> {
        if is_passthrough_request(request) {
            return encode_native_request(self, request, Some(protocol));
        }
        Ok(render_request(self.encode_request(request, protocol)?))
    }

    fn encode_http_request_for_upstream(
        &self,
        request: &Request<ModelRequest>,
        scope: &UpstreamScope,
    ) -> Result<PreparedHttpRequest> {
        if is_passthrough_request(request) {
            return encode_native_request(self, request, Some(scope.protocol));
        }
        Ok(render_request(
            self.encode_request_for_upstream(request, scope)?,
        ))
    }

    fn translate_http_request(
        &self,
        request: Request<Bytes>,
        protocol: Protocol,
    ) -> Result<PreparedHttpRequest> {
        let (mut parts, bytes) = request.into_parts();
        let endpoint = route_http_request(self, &mut parts)?;
        let Some(endpoint) = endpoint else {
            let request = decode_native_request(self, parts, bytes, None)?;
            return self.encode_http_request(&request, protocol);
        };
        if endpoint.is_passthrough() || endpoint.is_local() {
            let request = decode_request(self, parts, bytes, Some(endpoint))?;
            return self.encode_http_request(&request, protocol);
        }
        let request = parse_request(parts, &bytes, endpoint)?;
        let decoded = self.decode_request(request)?;
        Ok(render_request(self.encode_request(&decoded, protocol)?))
    }

    async fn decode_response<B: UpstreamBody>(
        &self,
        response: Response<B>,
        endpoint: impl Into<Endpoint> + Send,
    ) -> Result<Response<ModelResponseBody>> {
        let endpoint = endpoint.into();
        decode_http_response(response, &endpoint, self.codec_options(), |response| {
            self.decode_reply(response, endpoint.clone())
        })
        .await
    }

    async fn encode_response(
        &self,
        response: Response<ModelResponseBody>,
        client: &ClientContext,
    ) -> Result<Response<Body>> {
        encode_http_response(self, response, client).await
    }

    fn encode_error(&self, protocol: Protocol, error: &ApiError) -> Response<Body> {
        encode_http_error(self, Some(protocol), error)
    }
}

impl HttpReply for ReplyTranscoder {
    type Decoded = ModelResponseBody;

    async fn decode<B: UpstreamBody>(
        &self,
        response: Response<B>,
    ) -> Result<Response<ModelResponseBody>> {
        decode_http_response(
            response,
            self.upstream_endpoint(),
            self.codec_options(),
            |response| self.decode_reply(response),
        )
        .await
    }

    async fn encode(&self, response: Response<ModelResponseBody>) -> Result<Response<Body>> {
        let response = self.buffer_stream(response).await?;
        let encoded = self.encode_reply(response)?;
        Ok(render(encoded))
    }
}

impl HttpReply for HttpReplyTranscoder {
    type Decoded = ResponseBody;

    async fn decode<B: UpstreamBody>(
        &self,
        response: Response<B>,
    ) -> Result<Response<ResponseBody>> {
        match &self.0 {
            Reply::Model(reply) => Ok(reply.decode(response).await?.map(ResponseBody::Model)),
            Reply::Native { .. } => Ok(native_response(response)),
        }
    }

    async fn encode(&self, mut response: Response<ResponseBody>) -> Result<Response<Body>> {
        match &self.0 {
            Reply::Model(reply) => {
                let (parts, body) = response.into_parts();
                let ResponseBody::Model(body) = body else {
                    return Err(Error::InvalidRequest {
                        protocol: Some(reply.client_context().endpoint().protocol()),
                        message: "the caller handles passthrough responses".to_owned(),
                    });
                };
                reply.encode(Response::from_parts(parts, body)).await
            }
            Reply::Native {
                transcoder,
                client,
                diagnostics,
            } => {
                response.extensions_mut().insert(diagnostics.clone());
                match client {
                    Some(client) => encode_gateway_response(transcoder, response, client).await,
                    None => encode_native_response(transcoder, response, None),
                }
            }
        }
    }
}

fn parse_request(
    mut parts: http::request::Parts,
    bytes: &Bytes,
    endpoint: Endpoint,
) -> Result<Request<Box<RawValue>>> {
    let json: Box<RawValue> = from_slice(endpoint.protocol(), bytes)?;
    parts.extensions.insert(endpoint);
    Ok(Request::from_parts(parts, json))
}

pub(crate) fn encode_native_request(
    transcoder: &Transcoder,
    request: &Request<ModelRequest>,
    protocol: Option<Protocol>,
) -> Result<PreparedHttpRequest> {
    let context = request.context();
    let client = context
        .and_then(RequestContext::client_context)
        .filter(|client| client.endpoint().is_passthrough());
    let native = request.extensions().get::<NativeRequest>();
    let endpoint = client.map(ClientContext::endpoint);
    if let Some(endpoint) = endpoint
        && Some(endpoint.protocol()) != protocol
    {
        return Err(Error::InvalidRequest {
            protocol: Some(protocol.unwrap_or_else(|| endpoint.protocol())),
            message: "a passthrough route requires an upstream of its own protocol".to_owned(),
        });
    }
    let native_client = endpoint
        .cloned()
        .map(|endpoint| ClientContext::from_headers(endpoint, request.headers()));
    let route = request
        .extensions()
        .get::<NativeRoute>()
        .or_else(|| native.map(|native| &native.route))
        .cloned()
        .map_or_else(
            || passthrough::origin_route(request.method(), request.uri()),
            Ok,
        )?;
    let mut wire = passthrough::encode_request(
        &route,
        native_client
            .as_ref()
            .map(|client| client.endpoint().stream()),
        native.map_or_else(Bytes::new, |native| native.body.clone()),
        native_client
            .as_ref()
            .map_or_else(|| request.headers(), ClientContext::headers),
    )?;
    if let Some(native_client) = &native_client {
        let protocol = native_client.endpoint().protocol();
        transcoder.forward_request_headers(
            protocol,
            protocol,
            client,
            request.body().session_id.as_deref(),
            wire.headers_mut(),
        )?;
    }
    let diagnostics = context
        .map(|context| context.diagnostics().clone())
        .unwrap_or_default();
    let reply = HttpReplyTranscoder(Reply::Native {
        transcoder: transcoder.clone(),
        client: native_client,
        diagnostics,
    });
    Ok(PreparedHttpRequest { wire, reply })
}

fn render_request(prepared: PreparedRequest) -> PreparedHttpRequest {
    let PreparedRequest { wire, reply } = prepared;
    let wire = wire.map(json_bytes);
    PreparedHttpRequest {
        wire,
        reply: HttpReplyTranscoder(Reply::Model(reply)),
    }
}

fn native_response<B: UpstreamBody>(response: Response<B>) -> Response<ResponseBody> {
    response.map(|body| ResponseBody::Passthrough(forward_body(body)))
}

async fn decode_http_response<B: UpstreamBody>(
    response: Response<B>,
    endpoint: &Endpoint,
    options: &CodecOptions,
    decode: impl FnOnce(Response<WireResponseBody>) -> Result<Response<ModelResponseBody>>,
) -> Result<Response<ModelResponseBody>> {
    if endpoint.is_passthrough() {
        return Err(Error::InvalidRequest {
            protocol: Some(endpoint.protocol()),
            message: "expected a generation or token-count endpoint".to_owned(),
        });
    }
    let (parts, body) = response.into_parts();
    let protocol = endpoint.protocol();
    let limit = options.max_response_bytes;
    let bytes = if !parts.status.is_success() || endpoint.is_count_tokens() {
        collect_upstream(body, limit).await?
    } else {
        let data = BodyDataStream::new(body).map_err(box_body_error);
        if is_event_stream(&parts.headers) {
            return decode_sse_response(parts, data, options, decode);
        }
        let mut data = Box::pin(data);
        let mut buffer = ResponseBuffer::new(true);
        while let Some(chunk) = data.try_next().await? {
            if let Some(tail) = buffer.push(chunk, limit).map_err(|error| match error {
                Error::BodyTooLarge { limit } => upstream_body_limit(limit),
                error => error,
            })? {
                let prefix = buffer.into_bytes();
                let data = stream::iter([Ok(prefix), Ok(tail)]).chain(data);
                return decode_sse_response(parts, data, options, decode);
            }
        }
        buffer.into_bytes()
    };
    let raw: Box<RawValue> = match from_slice(protocol, &bytes) {
        Ok(raw) => raw,
        Err(error) if parts.status.is_success() => return Err(error),
        Err(_) => {
            serde_json::value::to_raw_value(&String::from_utf8_lossy(&bytes)).expect("JSON string")
        }
    };
    decode(Response::from_parts(parts, WireResponseBody::Json(raw)))
}

fn decode_sse_response(
    parts: http::response::Parts,
    data: impl Stream<Item = Result<Bytes>> + Send + 'static,
    options: &CodecOptions,
    decode: impl FnOnce(Response<WireResponseBody>) -> Result<Response<ModelResponseBody>>,
) -> Result<Response<ModelResponseBody>> {
    let framer = SseFramer::new(options.max_sse_event_bytes);
    let events = sse::frame_stream(data, framer).map_err(Error::from);
    decode(Response::from_parts(parts, WireResponseBody::sse(events)))
}

async fn encode_http_response(
    transcoder: &Transcoder,
    response: Response<ModelResponseBody>,
    client: &ClientContext,
) -> Result<Response<Body>> {
    let response = transcoder.buffer_stream(response, client).await?;
    let encoded = transcoder.encode_reply(response, client)?;
    Ok(render(encoded))
}

pub(crate) async fn encode_gateway_response(
    transcoder: &Transcoder,
    response: Response<ResponseBody>,
    client: &ClientContext,
) -> Result<Response<Body>> {
    if client.endpoint().is_passthrough()
        && matches!(
            response.body(),
            ResponseBody::Passthrough(_) | ResponseBody::Model(ModelResponseBody::Error(_))
        )
    {
        return encode_native_response(transcoder, response, Some(client.endpoint().protocol()));
    }
    let (parts, body) = response.into_parts();
    let ResponseBody::Model(body) = body else {
        return Err(Error::InvalidRequest {
            protocol: Some(client.endpoint().protocol()),
            message: "the caller handles passthrough responses".to_owned(),
        });
    };
    encode_http_response(transcoder, Response::from_parts(parts, body), client).await
}

pub(crate) fn encode_native_response(
    transcoder: &Transcoder,
    response: Response<ResponseBody>,
    protocol: Option<Protocol>,
) -> Result<Response<Body>> {
    let (mut parts, body) = response.into_parts();
    match body {
        ResponseBody::Passthrough(body) => {
            passthrough_response_headers(&mut parts.headers);
            Ok(Response::from_parts(parts, body))
        }
        ResponseBody::Model(ModelResponseBody::Error(error)) => {
            let (mut encoded, body) = encode_http_error(transcoder, protocol, &error).into_parts();
            if !parts.status.is_success() {
                encoded.status = parts.status;
            }
            encoded.extensions.extend(parts.extensions);
            Ok(Response::from_parts(encoded, body))
        }
        ResponseBody::Model(_) => Err(Error::Internal {
            message: "passthrough response requires a native reply".to_owned(),
        }),
    }
}

pub(crate) fn encode_http_error(
    transcoder: &Transcoder,
    protocol: Option<Protocol>,
    error: &ApiError,
) -> Response<Body> {
    if let Some(protocol) = protocol
        && let Ok(response) = transcoder.encode_api_error(protocol, error)
    {
        return response.map(|json| bytes_body(json_bytes(json)));
    }
    let mut response = Response::new(bytes_body(Bytes::copy_from_slice(error.message.as_bytes())));
    *response.status_mut() = error.http_status();
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        http::HeaderValue::from_static("text/plain; charset=utf-8"),
    );
    response
}

fn render(response: Response<WireResponseBody>) -> Response<Body> {
    response.map(|body| match body {
        WireResponseBody::Json(raw) => bytes_body(json_bytes(raw)),
        WireResponseBody::Sse(events) => sse::encode_sse(events),
    })
}

pub(super) fn bytes_body(bytes: Bytes) -> Body {
    Full::new(bytes).map_err(|never| match never {}).boxed()
}

pub(super) fn json_bytes(raw: Box<RawValue>) -> Bytes {
    Bytes::from(String::from(Box::<str>::from(raw)))
}

fn from_slice<T: serde::de::DeserializeOwned>(protocol: Protocol, bytes: &[u8]) -> Result<T> {
    serde_json::from_slice(bytes).map_err(|error| Error::Protocol {
        protocol,
        message: error.to_string(),
    })
}

async fn collect_upstream<B: HttpBody<Data = Bytes>>(body: B, limit: usize) -> Result<Bytes>
where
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

fn upstream_body_limit(limit: usize) -> Error {
    Error::Body {
        message: format!("upstream response exceeds the {limit}-byte limit"),
    }
}

fn box_body_error(error: impl Into<BoxError>) -> Error {
    Error::Interrupted {
        message: error.into().to_string(),
    }
}
