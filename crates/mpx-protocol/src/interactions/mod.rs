//! Gemini Interactions model generation.

mod content;
mod request;
mod response;
mod stream;

use bytes::Bytes;
use http::{Method, StatusCode, request::Parts, uri::PathAndQuery};
use percent_encoding::{AsciiSet, NON_ALPHANUMERIC, percent_decode_str, utf8_percent_encode};

pub(crate) use request::prepare_continuation;
use serde_json::Value;

use crate::{
    AdapterContext, ApiError, ClientContext, Endpoint, Error, ModelRequest, ModelResponse,
    Protocol, ProtocolAdapter, Result, StreamDecoder, StreamEncoder,
    gemini::GenerateContentAdapter, json,
};

const PROTOCOL: Protocol = Protocol::Interactions;
pub(crate) const CONTINUATION_TOKEN_FIELD: &str = "continuation_token";

const RESOURCE_ID_ESCAPES: &AsciiSet = &NON_ALPHANUMERIC
    .remove(b'-')
    .remove(b'.')
    .remove(b'_')
    .remove(b'~');

fn resource_id<'a>(method: &Method, path: &'a str) -> Option<(&'a str, bool)> {
    let (_, suffix) = path.rsplit_once("/interactions/")?;
    let (id, cancel) = suffix
        .strip_suffix("/cancel")
        .map_or((suffix, false), |id| (id, true));
    (!id.is_empty()
        && !id.contains('/')
        && matches!(
            (method, cancel),
            (&Method::GET | &Method::DELETE, false) | (&Method::POST, true)
        ))
    .then_some((id, cancel))
}

pub(crate) fn detect_resource(parts: &Parts) -> Result<Option<Endpoint>> {
    let Some((id, cancel)) = resource_id(&parts.method, parts.uri.path()) else {
        return Ok(None);
    };
    let id = crate::operation::decode_id(id)
        .ok_or_else(|| invalid_resource("expected a UTF-8 interaction id"))?;
    if matches!(id.as_str(), "." | "..") {
        return Err(invalid_resource("expected an interaction id"));
    }
    let query = parts.uri.query();
    let mut stream = false;
    if parts.method == Method::GET {
        let mut has_cursor = false;
        for pair in query.unwrap_or_default().split('&') {
            let (name, value) = pair.split_once('=').unwrap_or((pair, ""));
            match percent_decode_str(name).decode_utf8_lossy().as_ref() {
                "stream" => stream |= percent_decode_str(value).decode_utf8_lossy() == "true",
                "last_event_id" => has_cursor = true,
                _ => {}
            }
        }
        if has_cursor && !stream {
            return Err(invalid_resource(
                "last_event_id requires streaming retrieval",
            ));
        }
    }
    let mut path = format!(
        "/v1/interactions/{}",
        utf8_percent_encode(&id, RESOURCE_ID_ESCAPES)
    );
    if cancel {
        path.push_str("/cancel");
    }
    if let Some(query) = query {
        path.push('?');
        path.push_str(query);
    }
    let target = PathAndQuery::try_from(path)
        .map_err(|_| invalid_resource("invalid interaction resource path"))?;
    Endpoint::passthrough(PROTOCOL, parts.method.clone(), target)
        .map(|endpoint| Some(endpoint.with_stream(stream)))
}

pub(crate) fn validate_resource_body(endpoint: &Endpoint, body: &[u8]) -> Result<()> {
    if !body.is_empty()
        && endpoint.protocol() == PROTOCOL
        && endpoint
            .native_target()
            .is_some_and(|route| resource_id(&route.method, route.path.path()).is_some())
    {
        return Err(invalid_resource(
            "interaction resource requests do not accept a body",
        ));
    }
    Ok(())
}

fn invalid_resource(message: &str) -> Error {
    Error::InvalidRequest {
        protocol: PROTOCOL,
        message: message.to_owned(),
    }
}

/// A synchronous adapter for creating Gemini Interactions and streaming their steps.
///
/// Detects the v1 and v1beta creation routes and uses stable v1 upstream.
#[derive(Debug, Clone)]
pub(crate) struct InteractionsAdapter;

impl ProtocolAdapter for InteractionsAdapter {
    fn protocol(&self) -> Protocol {
        PROTOCOL
    }

    fn decode_request(
        &self,
        endpoint: &Endpoint,
        _parts: &Parts,
        body: &[u8],
        _cx: &AdapterContext,
    ) -> Result<ModelRequest> {
        request::decode(endpoint, body)
    }

    fn replay_request(
        &self,
        req: &ModelRequest,
        body: Bytes,
    ) -> Option<Result<http::Request<Bytes>>> {
        Some(crate::translator::json_request(
            "/v1/interactions",
            req.stream,
            body,
        ))
    }

    fn encode_request(
        &self,
        req: &ModelRequest,
        _client: Option<&ClientContext>,
        cx: &AdapterContext,
    ) -> Result<http::Request<Bytes>> {
        let portable = crate::media::portable_files(req, Protocol::Interactions, cx)?;
        let req = portable.as_ref().unwrap_or(req);
        crate::translator::json_request(
            "/v1/interactions",
            req.stream,
            json::to_bytes(PROTOCOL, &request::encode(req, cx)?)?,
        )
    }

    fn decode_response(
        &self,
        _parts: &http::response::Parts,
        body: &[u8],
        _cx: &AdapterContext,
    ) -> Result<ModelResponse> {
        response::decode(json::from_slice(PROTOCOL, body)?)
    }

    fn decode_error(&self, parts: &http::response::Parts, body: &[u8]) -> ApiError {
        if let Ok(value) = serde_json::from_slice::<Value>(body)
            && value["error"]["code"].is_string()
        {
            return response::api_error(&value["error"], parts.status);
        }
        GenerateContentAdapter.decode_error(parts, body)
    }

    fn encode_response(
        &self,
        response: &ModelResponse,
        client: &ClientContext,
        cx: &AdapterContext,
    ) -> Result<http::Response<Bytes>> {
        let body = json::to_bytes(
            PROTOCOL,
            &response::encode(response, client.request_model(), cx)?,
        )?;
        Ok(crate::translator::json_response(StatusCode::OK, body))
    }

    fn encode_error(&self, error: &ApiError) -> http::Response<Bytes> {
        GenerateContentAdapter.encode_error(error)
    }

    fn stream_decoder(&self) -> Box<dyn StreamDecoder> {
        Box::new(stream::Decoder::default())
    }

    fn stream_encoder(&self, client: &ClientContext) -> Box<dyn StreamEncoder> {
        Box::new(stream::Encoder::new(client.request_model().to_owned()))
    }
}

fn invalid(message: impl Into<String>) -> Error {
    Error::Protocol {
        protocol: PROTOCOL,
        message: message.into(),
    }
}

#[cfg(all(test, feature = "http-body"))]
mod tests;
