//! Gemini Interactions model generation.

mod content;
mod request;
mod response;
mod stream;

use http::StatusCode;

pub(crate) use request::{prepare_continuation, recognizes_choice};
use serde_json::Value;
use serde_json::value::RawValue;

use crate::{
    ClientContext, Codec, CodecContext, Endpoint, Error, Result, StreamDecoder, StreamEncoder,
    gemini::GenerateContentCodec, json,
};
use mpx_model::{ApiError, ModelRequest, ModelResponse, Protocol};

const PROTOCOL: Protocol = Protocol::Interactions;
pub(crate) const CONTINUATION_TOKEN_FIELD: &str = "continuation_token";

/// A synchronous codec for creating Gemini Interactions and streaming their steps.
///
/// Detects the v1 and v1beta creation routes and uses stable v1 upstream.
#[derive(Debug, Clone)]
pub(crate) struct InteractionsCodec;

impl Codec for InteractionsCodec {
    fn decode_request(
        &self,
        endpoint: &Endpoint,
        body: &RawValue,
        _cx: &CodecContext,
    ) -> Result<ModelRequest> {
        request::decode(endpoint, body)
    }

    fn encode_request(
        &self,
        endpoint: &Endpoint,
        req: &ModelRequest,
        cx: &CodecContext,
    ) -> Result<http::Request<Box<RawValue>>> {
        crate::transcoder::json_request(
            "/v1/interactions",
            req.stream,
            json::to_raw(PROTOCOL, &request::encode(endpoint, req, cx)?)?,
        )
    }

    fn decode_response(&self, body: &RawValue, _cx: &CodecContext) -> Result<ModelResponse> {
        response::decode(json::from_raw(PROTOCOL, body)?)
    }

    fn decode_error(&self, status: StatusCode, body: &RawValue) -> ApiError {
        if let Ok(value) = serde_json::from_str::<Value>(body.get())
            && value["error"]["code"].is_string()
        {
            return response::api_error(&value["error"], status);
        }
        GenerateContentCodec.decode_error(status, body)
    }

    fn encode_response(
        &self,
        response: &ModelResponse,
        client: &ClientContext,
        cx: &CodecContext,
    ) -> Result<Box<RawValue>> {
        json::to_raw(
            PROTOCOL,
            &response::encode(response, client.request_model(), cx)?,
        )
    }

    fn encode_error(&self, error: &ApiError) -> Box<RawValue> {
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
