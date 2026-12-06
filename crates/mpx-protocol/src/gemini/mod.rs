//! Gemini `generateContent` and `streamGenerateContent` protocol support.

mod compat;
pub(crate) use compat::{
    bare_function_name, model_reasoning_levels, restore_function_name, wire_function_name,
};
mod conversion;
mod stream;
mod wire;

use bytes::Bytes;
pub(crate) use conversion::{CONTINUATION_TOKEN_FIELD, prepare_continuation};
use http::{Method, StatusCode};
use percent_encoding::{AsciiSet, CONTROLS, percent_decode_str, utf8_percent_encode};
use serde_json::Value;

use crate::{
    AdapterContext, ApiError, ClientContext, Endpoint, Error, ModelRequest, ModelResponse,
    Protocol, ProtocolAdapter, Result, StreamDecoder, StreamEncoder,
    protocol_adapter::ReplayPolicy,
};

pub(crate) fn has_cached_content(request: &ModelRequest) -> bool {
    ["cachedContent", "cached_content"].iter().any(|key| {
        crate::Extra::field_for(request.extra.as_ref(), Protocol::GenerateContent, key)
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

/// A synchronous, sans-IO adapter for Gemini's `generateContent` API.
///
/// The adapter recognizes both the standard `/models/{model}` routes and Vertex
/// AI's longer publisher-model routes. It translates requests, complete
/// responses, errors, and Gemini JSON SSE chunks to and from the model types.
#[derive(Debug, Clone)]
pub(crate) struct GenerateContentAdapter;

impl ProtocolAdapter for GenerateContentAdapter {
    fn protocol(&self) -> Protocol {
        Protocol::GenerateContent
    }

    fn body_session_hint(&self, bytes: &[u8]) -> Option<String> {
        #[derive(serde::Deserialize)]
        struct SessionLabels {
            labels: serde_json::Map<String, Value>,
        }
        let metadata: SessionLabels = serde_json::from_slice(bytes).ok()?;
        crate::request::session_id_field(&metadata.labels)
    }

    fn decode_request(
        &self,
        endpoint: &Endpoint,
        _parts: &http::request::Parts,
        body: &[u8],
        cx: &AdapterContext,
    ) -> Result<ModelRequest> {
        conversion::decode_request(endpoint, body, cx).map(|(request, _)| request)
    }

    fn decode_request_with_replay(
        &self,
        endpoint: &Endpoint,
        _parts: &http::request::Parts,
        body: &[u8],
        cx: &AdapterContext,
    ) -> Result<(ModelRequest, ReplayPolicy)> {
        conversion::decode_request(endpoint, body, cx)
    }

    fn replay_request(
        &self,
        req: &ModelRequest,
        body: Bytes,
    ) -> Option<Result<http::Request<Bytes>>> {
        Some(generate_content_request(req, body))
    }

    fn encode_request(
        &self,
        req: &ModelRequest,
        client: Option<&ClientContext>,
        cx: &AdapterContext,
    ) -> Result<http::Request<Bytes>> {
        require_model(req)?;
        let portable = crate::media::portable_files(req, Protocol::GenerateContent, cx)?;
        let body = conversion::encode_request(
            portable.as_ref().unwrap_or(req),
            client.is_some_and(|client| client.endpoint().protocol() != Protocol::GenerateContent),
            cx,
        )?;
        let body = crate::json::to_bytes(Protocol::GenerateContent, &body)?;
        generate_content_request(req, body)
    }

    fn decode_response(
        &self,
        _parts: &http::response::Parts,
        body: &[u8],
        cx: &AdapterContext,
    ) -> Result<ModelResponse> {
        conversion::decode_response(body, cx)
    }

    fn decode_error(&self, parts: &http::response::Parts, body: &[u8]) -> ApiError {
        conversion::decode_error(parts, body)
    }

    fn encode_response(
        &self,
        response: &ModelResponse,
        _client: &ClientContext,
        cx: &AdapterContext,
    ) -> Result<http::Response<Bytes>> {
        let body = conversion::encode_response(response, cx)?;
        let body = crate::json::to_bytes(Protocol::GenerateContent, &body)?;
        Ok(crate::translator::json_response(StatusCode::OK, body))
    }

    fn encode_error(&self, error: &ApiError) -> http::Response<Bytes> {
        let body = conversion::encode_error_value(error);
        let body = serde_json::to_string(&body).unwrap_or_else(|_| {
            "{\"error\":{\"code\":500,\"message\":\"internal error\",\"status\":\"INTERNAL\"}}"
                .to_owned()
        });
        crate::translator::json_response(error.status(), Bytes::from(body))
    }

    fn stream_decoder(&self) -> Box<dyn StreamDecoder> {
        Box::new(stream::GeminiStreamDecoder::default())
    }

    fn stream_encoder(&self, _client: &ClientContext) -> Box<dyn StreamEncoder> {
        Box::new(stream::GeminiStreamEncoder::default())
    }
}

pub(crate) fn detect(parts: &http::request::Parts) -> Option<Endpoint> {
    if parts.method != Method::POST {
        return None;
    }
    let path = parts.uri.path();
    let (stream, operation) = if path.ends_with(":streamGenerateContent") {
        (true, ":streamGenerateContent")
    } else if path.ends_with(":generateContent") {
        (false, ":generateContent")
    } else {
        return None;
    };
    let model = model_from_path(path, operation)?;
    Some(
        Endpoint::from(Protocol::GenerateContent)
            .with_model_from_path(model)
            .with_stream(stream),
    )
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
pub(crate) fn count_tokens_generation_body(body: &[u8]) -> Option<Bytes> {
    let mut body = serde_json::from_slice::<serde_json::Map<String, Value>>(body).ok()?;
    match body.remove("generateContentRequest") {
        Some(Value::Object(request)) => Some(Bytes::from(Value::Object(request).to_string())),
        _ => None,
    }
}

/// Rewrites an encoded generation request as a `countTokens` request for `model`.
pub(crate) fn count_tokens_request(
    generation: http::Request<Bytes>,
    model: &str,
) -> Result<http::Request<Bytes>> {
    let (mut parts, body) = generation.into_parts();
    let mut body: serde_json::Map<String, Value> =
        crate::json::from_slice(Protocol::GenerateContent, &body)?;
    let path = parts.uri.path();
    let path = path
        .strip_suffix(":generateContent")
        .or_else(|| path.strip_suffix(":streamGenerateContent"))
        .unwrap_or(path);
    parts.uri = format!("{path}:countTokens")
        .parse()
        .map_err(|error: http::uri::InvalidUri| Error::Http {
            message: error.to_string(),
        })?;
    let model = model.strip_prefix("models/").unwrap_or(model);
    body.insert("model".to_owned(), Value::String(format!("models/{model}")));
    let wrapped = serde_json::json!({"generateContentRequest": body});
    Ok(http::Request::from_parts(
        parts,
        Bytes::from(wrapped.to_string()),
    ))
}

#[cfg(all(test, feature = "http-body"))]
mod tests;

/// Rejects a request whose model cannot form the Gemini request path.
fn require_model(req: &ModelRequest) -> Result<()> {
    if req.model.is_empty() {
        return Err(Error::InvalidRequest {
            protocol: Protocol::GenerateContent,
            message: "a model is required to construct the Gemini request path".to_owned(),
        });
    }
    Ok(())
}

/// Wraps a `generateContent` body in its model-specific request head.
fn generate_content_request(req: &ModelRequest, body: Bytes) -> Result<http::Request<Bytes>> {
    require_model(req)?;
    let model = utf8_percent_encode(&req.model, PATH_SEGMENT);
    let operation = if req.stream {
        "streamGenerateContent?alt=sse"
    } else {
        "generateContent"
    };
    let uri = format!("/v1beta/models/{model}:{operation}");
    crate::translator::json_request(&uri, req.stream, body)
}

#[cfg(all(test, feature = "http-body"))]
mod regression_tests {
    use bytes::Bytes;
    use serde_json::{Value, json};

    use crate::{Protocol, Translator};

    #[test]
    fn responses_history_omits_empty_gemini_text_parts() {
        let request = http::Request::post("/v1/responses")
            .body(Bytes::from_static(
                br#"{
                    "model": "gemini-3-pro-preview",
                    "stream": true,
                    "input": [
                        {"role":"user","content":"First question"},
                        {"type":"reasoning","id":"rs_1","summary":[
                            {"type":"summary_text","text":"Considered the question."}
                        ]},
                        {"role":"assistant","content":[
                            {"type":"output_text","text":"First answer","annotations":[]},
                            {"type":"output_text","text":"","annotations":[],"logprobs":[]}
                        ]},
                        {"role":"user","content":"Follow-up"}
                    ]
                }"#,
            ))
            .unwrap();
        let prepared = Translator::default()
            .translate_request(request, Protocol::GenerateContent)
            .unwrap();
        let body: Value = serde_json::from_slice(prepared.wire.body()).unwrap();
        assert_eq!(
            body["contents"],
            json!([
                {"role":"user","parts":[{"text":"First question"}]},
                {"role":"model","parts":[
                    {"text":"Considered the question.","thought":true},
                    {"text":"First answer"}
                ]},
                {"role":"user","parts":[{"text":"Follow-up"}]}
            ])
        );
    }
}
