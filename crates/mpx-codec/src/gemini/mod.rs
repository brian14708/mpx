//! Gemini `generateContent` and `streamGenerateContent` protocol support.

mod compat;
pub(crate) use compat::{
    bare_function_name, mark_validated, restore_function_name, validated_mode, wire_function_name,
};
mod conversion;
mod stream;
mod wire;

pub(crate) use conversion::{CONTINUATION_TOKEN_FIELD, prepare_continuation};
use http::StatusCode;
use percent_encoding::{AsciiSet, CONTROLS, percent_decode_str, utf8_percent_encode};
use serde_json::Value;
use serde_json::value::RawValue;

use crate::{
    ClientContext, Codec, CodecContext, Endpoint, Error, Result, StreamDecoder, StreamEncoder,
};
use mpx_model::{ApiError, ModelRequest, ModelResponse, Protocol};

pub(crate) fn body_session_hint(body: &RawValue) -> Option<String> {
    #[derive(serde::Deserialize)]
    struct SessionLabels {
        labels: serde_json::Map<String, Value>,
    }
    let metadata: SessionLabels = serde_json::from_str(body.get()).ok()?;
    crate::session::session_id_field(&metadata.labels)
}

/// Configs with extra fields can still have a recognized calling mode.
pub(crate) fn recognizes_choice(config: &Value) -> bool {
    config
        .pointer("/functionCallingConfig/mode")
        .and_then(Value::as_str)
        .and_then(|mode| mode.parse::<wire::FunctionCallingMode>().ok())
        .is_some_and(|mode| !matches!(mode, wire::FunctionCallingMode::Unknown(_)))
}

pub(crate) fn has_cached_content(request: &ModelRequest) -> bool {
    ["cachedContent", "cached_content"].iter().any(|key| {
        request
            .extensions
            .wire_field(Protocol::GenerateContent, key)
            .is_some_and(|value| !value.is_null())
    })
}

const PATH_SEGMENT: &AsciiSet = &CONTROLS
    .add(b' ')
    .add(b'"')
    .add(b'#')
    .add(b'%')
    .add(b'/')
    .add(b':')
    .add(b'<')
    .add(b'>')
    .add(b'?')
    .add(b'[')
    .add(b'\\')
    .add(b']')
    .add(b'^')
    .add(b'`')
    .add(b'{')
    .add(b'|')
    .add(b'}');

/// A synchronous, sans-IO codec for Gemini's `generateContent` API.
///
/// The codec recognizes both the standard `/models/{model}` routes and Vertex
/// AI's longer publisher-model routes. It translates requests, complete
/// responses, errors, and Gemini JSON SSE chunks to and from the model types.
#[derive(Debug, Clone)]
pub(crate) struct GenerateContentCodec;

impl Codec for GenerateContentCodec {
    fn decode_request(
        &self,
        endpoint: &Endpoint,
        body: &RawValue,
        cx: &CodecContext,
    ) -> Result<ModelRequest> {
        conversion::decode_request(endpoint, body, cx)
    }

    fn encode_request(
        &self,
        endpoint: &Endpoint,
        req: &ModelRequest,
        cx: &CodecContext,
    ) -> Result<http::Request<Box<RawValue>>> {
        let model = req.model.strip_prefix("models/").unwrap_or(&req.model);
        let request = generate_content_request(endpoint, model)?;
        let mut body = conversion::encode_request(endpoint, req, cx)?;
        let body = if endpoint.is_count_tokens() {
            #[derive(serde::Serialize)]
            #[serde(rename_all = "camelCase")]
            struct CountTokensRequest {
                generate_content_request: wire::GenerateContentRequest,
            }
            body.model = Some(format!("models/{model}"));
            crate::json::to_raw(
                Protocol::GenerateContent,
                &CountTokensRequest {
                    generate_content_request: body,
                },
            )?
        } else {
            crate::json::to_raw(Protocol::GenerateContent, &body)?
        };
        Ok(request.map(|()| body))
    }

    fn decode_response(&self, body: &RawValue, cx: &CodecContext) -> Result<ModelResponse> {
        conversion::decode_response(body, cx)
    }

    fn decode_error(&self, status: StatusCode, body: &RawValue) -> ApiError {
        conversion::decode_error(status, body)
    }

    fn encode_response(
        &self,
        response: &ModelResponse,
        _client: &ClientContext,
        cx: &CodecContext,
    ) -> Result<Box<RawValue>> {
        let body = conversion::encode_response(response, cx)?;
        crate::json::to_raw(Protocol::GenerateContent, &body)
    }

    fn encode_error(&self, error: &ApiError) -> Box<RawValue> {
        serde_json::value::to_raw_value(&conversion::encode_error_value(error)).unwrap_or_else(
            |_| {
                RawValue::from_string(
                    r#"{"error":{"code":500,"message":"internal error","status":"INTERNAL"}}"#
                        .to_owned(),
                )
                .expect("static JSON")
            },
        )
    }

    fn stream_decoder(&self) -> Box<dyn StreamDecoder> {
        Box::new(stream::GeminiStreamDecoder::default())
    }

    fn stream_encoder(&self, _client: &ClientContext) -> Box<dyn StreamEncoder> {
        Box::new(stream::GeminiStreamEncoder::default())
    }
}

pub(crate) fn detect(path: &str) -> Option<Endpoint> {
    let (stream, operation) = if path.ends_with(":streamGenerateContent") {
        (true, ":streamGenerateContent")
    } else if path.ends_with(":generateContent") {
        (false, ":generateContent")
    } else {
        return None;
    };
    let model = model_from_path(path, operation)?;
    Some(Endpoint::Generate {
        protocol: Protocol::GenerateContent,
        model_from_path: Some(model),
        stream,
    })
}

/// Returns the percent-decoded model of a `.../models/{model}{operation}` path.
pub(crate) fn model_from_path(path: &str, operation: &str) -> Option<String> {
    let prefix = path.strip_suffix(operation)?;
    let (_, encoded_model) = prefix.rsplit_once("/models/")?;
    if encoded_model.is_empty() || encoded_model.split('/').any(str::is_empty) {
        return None;
    }
    percent_decode_str(encoded_model)
        .decode_utf8()
        .ok()
        .map(std::borrow::Cow::into_owned)
}

/// Names the count field of a `countTokens` reply.
pub(crate) const COUNT_TOKENS_FIELD: &str = "totalTokens";

/// Unwraps a `countTokens` body's `generateContentRequest`, when present.
pub(crate) fn count_tokens_generation_body(body: &RawValue) -> Option<&RawValue> {
    let body =
        serde_json::from_str::<std::collections::BTreeMap<&str, &RawValue>>(body.get()).ok()?;
    body.get("generateContentRequest")
        .copied()
        .filter(|value| value.get().starts_with('{'))
}

/// Validate the model-specific path before encoding the request body.
fn generate_content_request(endpoint: &Endpoint, model: &str) -> Result<http::Request<()>> {
    if model.is_empty() {
        return Err(Error::InvalidRequest {
            protocol: Some(Protocol::GenerateContent),
            message: "a model is required to construct the Gemini request path".to_owned(),
        });
    }
    let model = utf8_percent_encode(model, PATH_SEGMENT);
    let operation = if endpoint.is_count_tokens() {
        "countTokens"
    } else if endpoint.stream() {
        "streamGenerateContent?alt=sse"
    } else {
        "generateContent"
    };
    let uri = format!("/v1beta/models/{model}:{operation}");
    crate::transcoder::json_request(&uri, endpoint.stream(), ()).map_err(|_| {
        Error::invalid_request(
            Protocol::GenerateContent,
            "the encoded model ID cannot fit in the Gemini request path",
        )
    })
}

#[cfg(test)]
mod tests;
