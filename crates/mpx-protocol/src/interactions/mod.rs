//! Gemini Interactions model generation.

mod content;
mod request;
mod response;
mod stream;

use http::{StatusCode, request::Parts};

pub(crate) use request::prepare_continuation;
use serde_json::Value;
use serde_json::value::RawValue;

use crate::{
    ApiError, ClientContext, Codec, CodecContext, Endpoint, Error, ModelRequest, ModelResponse,
    Protocol, Result, StreamDecoder, StreamEncoder, gemini::GenerateContentCodec, json,
};

const PROTOCOL: Protocol = Protocol::Interactions;
pub(crate) const CONTINUATION_TOKEN_FIELD: &str = "continuation_token";

/// A synchronous codec for creating Gemini Interactions and streaming their steps.
///
/// Detects the v1 and v1beta creation routes and uses stable v1 upstream.
#[derive(Debug, Clone)]
pub(crate) struct InteractionsCodec;

impl Codec for InteractionsCodec {
    fn protocol(&self) -> Protocol {
        PROTOCOL
    }

    fn decode_request(
        &self,
        endpoint: &Endpoint,
        _parts: &Parts,
        body: &RawValue,
        _cx: &CodecContext,
    ) -> Result<ModelRequest> {
        request::decode(endpoint, body)
    }

    fn encode_request(
        &self,
        req: &ModelRequest,
        client: Option<&ClientContext>,
        cx: &CodecContext,
    ) -> Result<http::Request<Box<RawValue>>> {
        let portable = crate::media::portable_files(req, Protocol::Interactions, cx)?;
        let req = portable.as_ref().unwrap_or(req);
        crate::transcoder::json_request(
            "/v1/interactions",
            req.stream,
            json::to_raw(
                PROTOCOL,
                &request::encode(req, client.map(|client| client.endpoint().protocol()), cx)?,
            )?,
        )
    }

    fn decode_response(
        &self,
        _parts: &http::response::Parts,
        body: &RawValue,
        _cx: &CodecContext,
    ) -> Result<ModelResponse> {
        response::decode(json::from_raw(PROTOCOL, body)?)
    }

    fn decode_error(&self, parts: &http::response::Parts, body: &RawValue) -> ApiError {
        if let Ok(value) = serde_json::from_str::<Value>(body.get())
            && value["error"]["code"].is_string()
        {
            return response::api_error(&value["error"], parts.status);
        }
        GenerateContentCodec.decode_error(parts, body)
    }

    fn encode_response(
        &self,
        response: &ModelResponse,
        client: &ClientContext,
        cx: &CodecContext,
    ) -> Result<http::Response<Box<RawValue>>> {
        let body = json::to_raw(
            PROTOCOL,
            &response::encode(response, client.request_model(), cx)?,
        )?;
        Ok(crate::transcoder::json_response(StatusCode::OK, body))
    }

    fn encode_error(&self, error: &ApiError) -> http::Response<Box<RawValue>> {
        GenerateContentCodec.encode_error(error)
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
