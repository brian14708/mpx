//! Gemini Interactions model generation.

mod content;
mod request;
mod response;
mod stream;

use bytes::Bytes;
use http::StatusCode;

pub(crate) use request::prepare_continuation;
use serde_json::Value;

use crate::{
    AdapterContext, ApiError, ClientContext, Endpoint, Error, ModelRequest, ModelResponse,
    Protocol, ProtocolAdapter, Result, StreamDecoder, StreamEncoder,
    gemini::GenerateContentAdapter, json,
};

const PROTOCOL: Protocol = Protocol::Interactions;
pub(crate) const CONTINUATION_TOKEN_FIELD: &str = "continuation_token";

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
        _parts: &http::request::Parts,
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

#[cfg(test)]
mod tests;
