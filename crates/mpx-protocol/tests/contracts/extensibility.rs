//! Contracts for native token counting, session IDs, and codec hooks.

use crate::test_support::wire_json;
use mpx_tower::transport::{HttpReply as _, HttpTranscoder as _, PreparedHttpRequest};
use serde_json::value::RawValue;

use std::sync::Arc;

use ::http::{Request, Response, StatusCode, header};
use bytes::Bytes;
use http_body_util::Full;
use mpx_protocol::codec::{Codec, CodecCapabilities, CodecContext, StreamDecoder, StreamEncoder};
use mpx_protocol::{
    ApiError, ClientContext, ContentBlock, Diagnostic, DiagnosticKind, DiagnosticStage, Endpoint,
    Error, LossPolicy, ModelCatalog, ModelRequest, ModelResponse, ModelResponseBody, Operation,
    Protocol, RequestExt as _, Result, RouteMatcher, TokenCount, TokenCountPolicy, Transcoder,
    capability::{RouteCapabilities, TokenCountMode},
};
use serde_json::{Value, json};

use super::{collect_body, collect_json, request};

const MESSAGES_COUNT: &str = "/v1/messages/count_tokens";
const GEMINI_COUNT: &str = "/v1beta/models/gemini-3-pro-preview:countTokens";

#[tokio::test]
async fn responses_count_uses_the_native_endpoint_and_reply_shape() {
    let transcoder = Transcoder::builder()
        .loss_policy(LossPolicy::Reject)
        .build();
    let path = "/v1/responses/input_tokens";
    let input =
        json!([{"type":"message","role":"user","content":[{"type":"input_text","text":"hello"}]}]);
    let decoded = transcoder
        .decode_http_request(request(
            path,
            &json!({
                "model":"gpt-6.2-sol", "input":input, "instructions":"for this count",
                "reasoning":{"effort":"low"}, "text":{"verbosity":"low"},
                "max_output_tokens":64, "stream":true, "store":false, "temperature":0.4
            }),
        ))
        .unwrap();
    assert_eq!(
        decoded.context().unwrap().endpoint().unwrap().operation(),
        Some(&Operation::CountTokens)
    );
    let prepared = transcoder
        .encode_http_request(&decoded, Protocol::Responses)
        .unwrap();
    assert_eq!(prepared.wire.uri().path(), path);
    assert_eq!(
        wire_json(&prepared),
        json!({
            "model":"gpt-6.2-sol", "input":input, "instructions":"for this count",
            "reasoning":{"effort":"low"}, "text":{"verbosity":"low"}
        })
    );
    let reply = prepared
        .reply
        .translate(Response::new(Full::new(Bytes::from_static(
            br#"{"input_tokens":9,"object":"response.input_tokens"}"#,
        ))))
        .await
        .unwrap();
    assert_eq!(
        collect_json(reply.into_body()).await,
        json!({"input_tokens":9,"object":"response.input_tokens"})
    );

    let messages = transcoder
        .decode_http_request(request(
            MESSAGES_COUNT,
            &json!({
                "model":"m", "messages":[{"role":"user","content":"one"}]
            }),
        ))
        .unwrap();
    let prepared = transcoder
        .encode_http_request(&messages, Protocol::Responses)
        .unwrap();
    assert_eq!(prepared.wire.uri().path(), path);
    let reply = prepared
        .reply
        .translate(Response::new(Full::new(Bytes::from_static(
            br#"{"input_tokens":5,"object":"response.input_tokens"}"#,
        ))))
        .await
        .unwrap();
    assert_eq!(
        collect_json(reply.into_body()).await,
        json!({"input_tokens":5})
    );
}

#[test]
fn messages_count_strips_generation_fields_and_keeps_prompt_and_counting_beta() {
    let transcoder = Transcoder::default();
    let messages = json!([{"role": "user", "content": "hello"}]);
    let tools = json!([{"name": "t", "input_schema": {"type": "object"}}]);
    let mut raw = request(
        MESSAGES_COUNT,
        &json!({
            "model": "m", "messages": messages, "system": "be brief", "tools": tools,
            "max_tokens": 100, "stream": true, "temperature": 0.5,
            "top_p": 0.9, "top_k": 3, "stop_sequences": ["x"],
        }),
    );
    raw.headers_mut().insert(
        "anthropic-beta",
        header::HeaderValue::from_static("token-counting-2024-11-01,oauth-2025"),
    );
    let decoded = transcoder.decode_http_request(raw).unwrap();
    assert!(!decoded.body().stream);
    let prepared = transcoder
        .encode_http_request(&decoded, Protocol::Messages)
        .unwrap();
    assert_eq!(prepared.wire.uri().path(), MESSAGES_COUNT);
    assert_eq!(
        prepared.wire.headers()["anthropic-beta"],
        "token-counting-2024-11-01"
    );
    let wire = wire_json(&prepared);
    assert_eq!(
        wire,
        json!({"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"hello"}]}],
            "system":[{"type":"text","text":"be brief"}],"tools":tools})
    );
}

#[test]
fn gemini_count_accepts_flat_and_wrapped_bodies_and_uses_route_model() {
    let transcoder = Transcoder::default();
    let contents = json!([{"role": "user", "parts": [{"text": "hello"}]}]);
    let generation_config =
        json!({"maxOutputTokens": 50, "thinkingConfig": {"thinkingLevel": "low"}});
    let instructions = json!({"parts": [{"text": "be brief"}]});
    for (input, expected) in [
        (
            json!({"contents": contents}),
            json!({"model": "models/gemini-3-pro-preview", "contents": contents}),
        ),
        (
            json!({"generateContentRequest": {
                "model": "models/other", "contents": contents,
                "generationConfig": generation_config, "systemInstruction": instructions,
            }}),
            json!({"model": "models/gemini-3-pro-preview", "contents": contents,
                "generationConfig": generation_config, "systemInstruction": instructions}),
        ),
        (
            json!({"generateContentRequest": "not an object"}),
            json!({"model": "models/gemini-3-pro-preview", "generateContentRequest": "not an object"}),
        ),
    ] {
        let decoded = transcoder
            .decode_http_request(request(GEMINI_COUNT, &input))
            .unwrap();
        assert_eq!(decoded.body().model, "gemini-3-pro-preview");
        let prepared = transcoder
            .encode_http_request(&decoded, Protocol::GenerateContent)
            .unwrap();
        assert_eq!(prepared.wire.uri().path(), GEMINI_COUNT);
        let wire = wire_json(&prepared);
        assert_eq!(wire, json!({"generateContentRequest": expected}), "{input}");
    }
}

#[tokio::test]
async fn count_replies_translate_between_provider_fields() {
    let transcoder = Transcoder::default();
    let messages = json!({"model": "m", "messages": [{"role": "user", "content": "hello"}]});
    let gemini = json!({"contents": [{"role": "user", "parts": [{"text": "hello"}]}],
        "generationConfig": {"thinkingConfig": {"thinkingLevel": "low"}}});
    for (path, input, upstream, field, expected) in [
        (
            MESSAGES_COUNT,
            messages,
            Protocol::GenerateContent,
            "totalTokens",
            json!({"input_tokens": 6}),
        ),
        (
            GEMINI_COUNT,
            gemini,
            Protocol::Messages,
            "input_tokens",
            json!({"totalTokens": 5}),
        ),
    ] {
        let decoded = transcoder
            .decode_http_request(request(path, &input))
            .unwrap();
        let prepared = transcoder.encode_http_request(&decoded, upstream).unwrap();
        let wire = wire_json(&prepared);
        match upstream {
            Protocol::GenerateContent => {
                assert_eq!(prepared.wire.uri().path(), "/v1beta/models/m:countTokens");
                assert_eq!(
                    wire["generateContentRequest"],
                    json!({"model": "models/m", "contents": [{"role": "user", "parts": [{"text": "hello"}]}]})
                );
            }
            Protocol::Messages => {
                assert_eq!(prepared.wire.uri().path(), MESSAGES_COUNT);
                assert_eq!(wire["model"], "gemini-3-pro-preview");
                assert_eq!(wire["messages"][0]["content"][0]["text"], "hello");
                assert_eq!(wire["thinking"], json!({"type":"adaptive"}));
            }
            _ => unreachable!("test covers the two native count protocols"),
        }

        let reply = prepared.reply;
        let count = reply
            .translate(Response::new(Full::new(Bytes::from_static(
                br#"{"input_tokens":5,"totalTokens":6}"#,
            ))))
            .await
            .unwrap();
        assert_eq!(collect_json(count.into_body()).await, expected);

        let missing = reply
            .decode(Response::new(Full::new(Bytes::from_static(
                br#"{"tokens":5}"#,
            ))))
            .await
            .unwrap_err();
        assert!(matches!(missing, Error::Body { message } if message.contains(field)));
    }
}

/// A codec override counts tokens natively by implementing the count hooks.
#[derive(Debug)]
struct CountingChat {
    chat: Arc<dyn Codec>,
    wrapped: bool,
}

impl Codec for CountingChat {
    fn protocol(&self) -> Protocol {
        Protocol::ChatCompletions
    }

    fn capabilities(&self) -> CodecCapabilities {
        let mut capabilities = self.chat.capabilities();
        capabilities.count_tokens = true;
        capabilities
    }

    fn decode_count_tokens_request(
        &self,
        endpoint: &Endpoint,
        parts: &::http::request::Parts,
        body: &RawValue,
        cx: &CodecContext,
    ) -> Result<ModelRequest> {
        let mut body: Value = serde_json::from_str(body.get()).unwrap();
        let request = if self.wrapped {
            body["request"].take()
        } else {
            body.as_object_mut().unwrap().remove("count_variant");
            body
        };
        self.decode_request(
            endpoint,
            parts,
            &serde_json::value::to_raw_value(&request).unwrap(),
            cx,
        )
    }

    fn encode_count_tokens_request(
        &self,
        generation: Request<Box<RawValue>>,
        request: &ModelRequest,
        _cx: &CodecContext,
    ) -> Result<Request<Box<RawValue>>> {
        let (mut parts, mut body) = generation.into_parts();
        parts.uri = ::http::Uri::from_static("/v1/count");
        if self.wrapped {
            let request_body: Value = serde_json::from_str(body.get()).unwrap();
            body = serde_json::value::to_raw_value(
                &json!({"for": request.model, "request": request_body}),
            )
            .unwrap();
        }
        Ok(Request::from_parts(parts, body))
    }

    fn count_tokens_field(&self) -> &'static str {
        "tokens"
    }

    fn decode_request(
        &self,
        endpoint: &Endpoint,
        parts: &http::request::Parts,
        body: &RawValue,
        cx: &CodecContext,
    ) -> Result<ModelRequest> {
        self.chat.decode_request(endpoint, parts, body, cx)
    }

    fn encode_request(
        &self,
        request: &ModelRequest,
        _client: Option<&ClientContext>,
        cx: &CodecContext,
    ) -> Result<Request<Box<RawValue>>> {
        let mut encoded = self.chat.encode_request(request, None, cx)?;
        if cx.counts_tokens() && !self.wrapped {
            let mut body: Value = serde_json::from_str(encoded.body().get()).unwrap();
            body["count_variant"] = json!("canonical");
            *encoded.body_mut() = serde_json::value::to_raw_value(&body).unwrap();
        } else if !cx.counts_tokens() && self.wrapped {
            let mut body: Value = serde_json::from_str(encoded.body().get()).unwrap();
            body["model"] = json!("rewritten-chat");
            body["prompt_cache_options"] = json!({"mode": "explicit"});
            *encoded.body_mut() = serde_json::value::to_raw_value(&body).unwrap();
        }
        Ok(encoded)
    }

    fn decode_response(
        &self,
        parts: &::http::response::Parts,
        body: &RawValue,
        cx: &CodecContext,
    ) -> Result<ModelResponse> {
        self.chat.decode_response(parts, body, cx)
    }

    fn decode_error(&self, parts: &::http::response::Parts, body: &RawValue) -> ApiError {
        self.chat.decode_error(parts, body)
    }

    fn encode_response(
        &self,
        response: &ModelResponse,
        client: &ClientContext,
        cx: &CodecContext,
    ) -> Result<Response<Box<RawValue>>> {
        let mut encoded = self.chat.encode_response(response, client, cx)?;
        encoded.extensions_mut().insert(CodecResponse);
        Ok(encoded)
    }

    fn encode_error(&self, error: &ApiError) -> Response<Box<RawValue>> {
        self.chat.encode_error(error)
    }

    fn stream_decoder(&self) -> Box<dyn StreamDecoder> {
        self.chat.stream_decoder()
    }

    fn stream_encoder(&self, client: &ClientContext) -> Box<dyn StreamEncoder> {
        self.chat.stream_encoder(client)
    }
}

fn counting_chat(wrapped: bool) -> Transcoder {
    let chat = Transcoder::default()
        .codec(Protocol::ChatCompletions)
        .unwrap();
    Transcoder::builder()
        .codecs(vec![Arc::new(CountingChat { chat, wrapped })])
        .routes(vec![RouteMatcher::new(|parts| {
            (parts.uri.path() == "/v1/chat/count_tokens").then(|| {
                Endpoint::from(Protocol::ChatCompletions).with_operation(Operation::CountTokens)
            })
        })])
        .build()
}

#[tokio::test]
async fn a_codec_override_can_count_tokens_natively() {
    let transcoder = counting_chat(true);
    let decoded = transcoder
        .decode_http_request(request(
            "/v1/chat/count_tokens",
            &json!({"request":{"model":"p","messages":[{"role":"user","content":"hi"}]}}),
        ))
        .unwrap();
    assert_eq!(decoded.body().model, "p");
    let PreparedHttpRequest { wire, reply } = transcoder
        .encode_http_request(&decoded, Protocol::ChatCompletions)
        .unwrap();
    assert_eq!(wire.uri(), "/v1/count");
    let body: Value = serde_json::from_slice(wire.body()).unwrap();
    assert_eq!(body["for"], "p");
    assert_eq!(body["request"]["messages"][0]["content"], "hi", "{body}");
    let response = reply
        .decode(Response::new(Full::new(Bytes::from_static(
            br#"{"tokens":4}"#,
        ))))
        .await
        .unwrap();
    assert!(matches!(
        response.body(),
        mpx_tower::ResponseBody::Model(ModelResponseBody::TokenCount(TokenCount::Upstream(4)))
    ));
    let encoded = reply.encode(response).await.unwrap();
    assert_eq!(
        collect_body(encoded.into_body()).await,
        Bytes::from_static(br#"{"tokens":4}"#)
    );
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CodecResponse;

#[derive(Clone, Debug, PartialEq, Eq)]
struct MiddlewareResponse;

#[tokio::test]
async fn preserves_extensions_from_response_middleware_and_codec() {
    let transcoder = counting_chat(false);
    let client = ClientContext::new(Protocol::ChatCompletions);
    let mut response = Response::new(ModelResponseBody::Complete(ModelResponse::default()));
    response.extensions_mut().insert(MiddlewareResponse);
    let encoded = transcoder.encode_response(response, &client).await.unwrap();
    assert_eq!(
        encoded.extensions().get::<CodecResponse>(),
        Some(&CodecResponse)
    );
    assert_eq!(
        encoded.extensions().get::<MiddlewareResponse>(),
        Some(&MiddlewareResponse)
    );
}

/// Wraps the Chat codec and repairs every request while decoding it.
#[derive(Debug)]
struct RepairingChat(Arc<dyn Codec>);

impl RepairingChat {
    fn warning() -> Diagnostic {
        Diagnostic::builder()
            .stage(DiagnosticStage::ClientRequestDecode)
            .kind(DiagnosticKind::Synthesized)
            .protocol(Protocol::ChatCompletions)
            .path("model")
            .message("decoding repaired the request")
            .build()
    }
}

impl Codec for RepairingChat {
    fn protocol(&self) -> Protocol {
        Protocol::ChatCompletions
    }

    fn decode_request(
        &self,
        endpoint: &Endpoint,
        parts: &http::request::Parts,
        body: &RawValue,
        cx: &CodecContext,
    ) -> Result<ModelRequest> {
        let mut request = self.0.decode_request(endpoint, parts, body, cx)?;
        "repaired-model".clone_into(&mut request.model);
        cx.diagnostics.push(Self::warning());
        Ok(request)
    }

    fn encode_request(
        &self,
        request: &ModelRequest,
        _client: Option<&ClientContext>,
        cx: &CodecContext,
    ) -> Result<Request<Box<RawValue>>> {
        self.0.encode_request(request, None, cx)
    }

    fn decode_response(
        &self,
        parts: &http::response::Parts,
        body: &RawValue,
        cx: &CodecContext,
    ) -> Result<ModelResponse> {
        self.0.decode_response(parts, body, cx)
    }

    fn decode_error(&self, parts: &http::response::Parts, body: &RawValue) -> ApiError {
        self.0.decode_error(parts, body)
    }

    fn encode_response(
        &self,
        response: &ModelResponse,
        client: &ClientContext,
        cx: &CodecContext,
    ) -> Result<Response<Box<RawValue>>> {
        self.0.encode_response(response, client, cx)
    }

    fn encode_error(&self, error: &ApiError) -> Response<Box<RawValue>> {
        self.0.encode_error(error)
    }

    fn stream_decoder(&self) -> Box<dyn StreamDecoder> {
        self.0.stream_decoder()
    }

    fn stream_encoder(&self, client: &ClientContext) -> Box<dyn StreamEncoder> {
        self.0.stream_encoder(client)
    }
}

#[test]
fn repeat_decode_warnings_are_reported_after_reencoding() {
    let chat = Transcoder::default()
        .codec(Protocol::ChatCompletions)
        .expect("Chat is built in");
    let transcoder = Transcoder::builder()
        .codecs(vec![Arc::new(RepairingChat(chat))])
        .build();
    let mut input = request(
        "/v1/chat/completions",
        &json!({"model":"original","messages":[{"role":"user","content":"hi"}]}),
    );
    input
        .context_mut()
        .diagnostics()
        .push(RepairingChat::warning());
    let decoded = transcoder.decode_http_request(input).unwrap();
    let encoded = transcoder
        .encode_http_request(&decoded, Protocol::ChatCompletions)
        .unwrap();
    let body = wire_json(&encoded);
    assert_eq!(body["model"], "repaired-model");
    assert_eq!(body["messages"][0]["content"], "hi");
    assert_eq!(
        encoded.reply.diagnostics().entries(),
        [RepairingChat::warning()]
    );
    // Untouched content blocks still decode as they came.
    assert!(matches!(
        decoded.body().messages[0].content[0],
        ContentBlock::Text { .. }
    ));
}

#[tokio::test]
async fn standalone_replies_use_the_context_of_each_attempt() {
    let transcoder = Transcoder::default();
    let raw = request(
        "/v1/responses",
        &json!({
            "model": "client-model", "input": "hi",
            "tools": [{"type":"namespace","name":"weather","tools":[
                {"type":"function","name":"lookup","parameters":{"type":"object"}}
            ]}]
        }),
    );
    let mut decoded = transcoder.decode_http_request(raw).unwrap();
    decoded.body_mut().model = "upstream-model".into();
    let PreparedHttpRequest { wire, reply: chat } = transcoder
        .encode_http_request(&decoded, Protocol::ChatCompletions)
        .unwrap();
    let outbound = wire.map(Full::new);
    assert_eq!(outbound.uri(), "/v1/chat/completions");
    let messages = transcoder
        .encode_http_request(&decoded, Protocol::Messages)
        .unwrap();
    assert_eq!(messages.wire.uri(), "/v1/messages");
    assert_eq!(
        chat.client_context().unwrap().request_model(),
        "client-model"
    );
    assert_eq!(
        chat.upstream_endpoint().unwrap().protocol(),
        Protocol::ChatCompletions
    );
    assert_eq!(
        messages.reply.upstream_endpoint().unwrap().protocol(),
        Protocol::Messages
    );

    let chat_response = || {
        Response::new(Full::new(Bytes::from_static(
            br#"{"id":"c","model":"upstream-model","choices":[{"index":0,"finish_reason":"tool_calls","message":{"role":"assistant","tool_calls":[{"id":"call_1","type":"function","function":{"name":"weather__lookup","arguments":"{}"}}]}}]}"#,
        )))
    };
    let response = chat.decode(chat_response()).await.unwrap();
    let staged = collect_json(chat.encode(response).await.unwrap().into_body()).await;
    let translated = collect_json(chat.translate(chat_response()).await.unwrap().into_body()).await;
    assert_eq!(staged, translated);
    assert_eq!(translated["output"][0]["name"], "lookup");
    assert_eq!(translated["output"][0]["namespace"], "weather");

    let mut response = messages
        .reply
        .decode(Response::new(Full::new(Bytes::from_static(
            br#"{"id":"msg_1","model":"upstream-model","content":[{"type":"text","text":"before"}],"stop_reason":"end_turn"}"#,
        ))))
        .await
        .unwrap();
    let mpx_tower::ResponseBody::Model(ModelResponseBody::Complete(body)) = response.body_mut()
    else {
        panic!("expected a complete response");
    };
    body.content = vec![ContentBlock::text("edited")];
    let outgoing = messages.reply.encode(response).await.unwrap();
    assert_eq!(
        collect_json(outgoing.into_body()).await["output"][0]["content"][0]["text"],
        "edited"
    );

    let error = Response::builder()
        .status(StatusCode::TOO_MANY_REQUESTS)
        .body(Full::new(Bytes::from_static(
            br#"{"error":{"type":"rate_limit_error","message":"wait"}}"#,
        )))
        .unwrap();
    let error = messages.reply.decode(error).await.unwrap();
    assert!(matches!(
        error.body(),
        mpx_tower::ResponseBody::Model(ModelResponseBody::Error(_))
    ));
    assert_eq!(
        messages.reply.encode(error).await.unwrap().status(),
        StatusCode::TOO_MANY_REQUESTS
    );
}

#[test]
fn endpoint_serde_and_validation() {
    let transcoder = Transcoder::default();
    let count = request(
        "/v1/messages/count_tokens",
        &json!({"model":"m","messages":[{"role":"user","content":"hi"}]}),
    );
    let (mut parts, body) = count.into_parts();
    let detected = transcoder.detect(&parts).unwrap();
    assert_eq!(detected.operation(), Some(&Operation::CountTokens));
    assert!(detected.is_count_tokens());
    assert!(!detected.is_passthrough());

    // Valid endpoints round-trip through serde; passthrough omits `operation`.
    for (endpoint, expects_operation) in [
        (detected.clone(), true),
        (Endpoint::from(Protocol::Messages), true),
        (Endpoint::passthrough(Protocol::Messages), false),
    ] {
        let value = serde_json::to_value(&endpoint).unwrap();
        assert_eq!(value.get("operation").is_some(), expects_operation);
        assert_eq!(serde_json::from_value::<Endpoint>(value).unwrap(), endpoint);
    }

    parts.extensions.insert(detected);
    let count = transcoder
        .decode_http_request(Request::from_parts(parts, body))
        .unwrap();
    let prepared = transcoder
        .encode_http_request(&count, Protocol::Messages)
        .unwrap();
    assert_eq!(prepared.wire.uri(), "/v1/messages/count_tokens");

    // Local operations cannot be encoded as upstream requests.
    let local = transcoder
        .decode_http_request(Request::get("/v1/models").body(Bytes::new()).unwrap())
        .unwrap();
    let local_endpoint = local.context().unwrap().endpoint().unwrap();
    assert_eq!(local_endpoint.operation(), Some(&Operation::ListModels));
    assert!(local_endpoint.is_local());
    assert!(matches!(
        transcoder.encode_http_request(&local, Protocol::Messages),
        Err(Error::InvalidRequest { .. })
    ));

    // Invalid passthrough operation shapes are rejected.
    let mut serialized = serde_json::to_value(Endpoint::from(Protocol::Messages)).unwrap();
    serialized["operation"] = json!({
        "type": "passthrough",
        "target": {"method": "PUT", "path": "/files/one?x=y"}
    });
    assert!(serde_json::from_value::<Endpoint>(serialized).is_err());
}

#[tokio::test]
async fn token_counting_respects_route_policy_and_preserves_numeric_wire_shape() {
    let exact_only = Transcoder::default();
    let estimator = Transcoder::builder()
        .token_count_policy(TokenCountPolicy::AllowEstimate)
        .build();
    let decoded = exact_only
        .decode_http_request(request(
            "/v1/messages/count_tokens",
            &json!({"model":"m","messages":[{"role":"user","content":"hi"}]}),
        ))
        .unwrap();
    assert!(
        exact_only
            .local_token_count(&decoded, Protocol::ChatCompletions)
            .is_err()
    );
    assert!(
        exact_only
            .encode_http_request(&decoded, Protocol::ChatCompletions)
            .is_err()
    );
    let exact = exact_only
        .encode_http_request(&decoded, Protocol::Messages)
        .unwrap()
        .reply;
    let response = exact
        .decode(Response::new(Full::new(Bytes::from_static(
            br#"{"input_tokens":7}"#,
        ))))
        .await
        .unwrap();
    assert!(matches!(
        response.body(),
        mpx_tower::ResponseBody::Model(ModelResponseBody::TokenCount(TokenCount::Upstream(7)))
    ));
    assert_eq!(
        collect_json(exact.encode(response).await.unwrap().into_body()).await,
        json!({"input_tokens":7})
    );

    let response = estimator
        .local_token_count(&decoded, Protocol::ChatCompletions)
        .unwrap()
        .unwrap();
    let ModelResponseBody::TokenCount(TokenCount::Estimated(count)) = response.body() else {
        panic!("expected an estimated token count");
    };
    let count = *count;
    assert!(
        decoded
            .context()
            .unwrap()
            .diagnostics()
            .entries()
            .iter()
            .any(|entry| entry.kind == DiagnosticKind::Approximated)
    );
    let encoded = estimator
        .encode_response(
            response,
            decoded.context().unwrap().client_context().unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        collect_json(encoded.into_body()).await,
        json!({"input_tokens": count})
    );
}

#[test]
fn route_manifest_selects_or_disables_token_counting() {
    let estimator = Transcoder::builder()
        .token_count_policy(TokenCountPolicy::AllowEstimate)
        .build();
    let mut decoded = estimator
        .decode_http_request(request(
            "/v1/messages/count_tokens",
            &json!({"model":"m","messages":[{"role":"user","content":"hi"}]}),
        ))
        .unwrap();
    decoded
        .context_mut()
        .set_route_capabilities(Some(RouteCapabilities::default()));
    assert!(
        estimator
            .local_token_count(&decoded, Protocol::ChatCompletions)
            .is_err()
    );
    assert!(
        estimator
            .encode_http_request(&decoded, Protocol::Messages)
            .is_err()
    );
    decoded.context_mut().set_route_capabilities(Some(
        RouteCapabilities::builder()
            .token_count(TokenCountMode::Native)
            .build(),
    ));
    assert!(
        estimator
            .local_token_count(&decoded, Protocol::ChatCompletions)
            .is_err()
    );
    assert!(
        estimator
            .encode_http_request(&decoded, Protocol::Messages)
            .is_ok()
    );
    decoded.context_mut().set_route_capabilities(Some(
        RouteCapabilities::builder()
            .token_count(TokenCountMode::Estimate)
            .build(),
    ));
    assert!(
        estimator
            .encode_http_request(&decoded, Protocol::Messages)
            .is_err()
    );
    assert!(
        estimator
            .local_token_count(&decoded, Protocol::Messages)
            .unwrap()
            .is_some()
    );
}

fn catalog_request(path: &str, headers: &[(&str, &str)]) -> Request<()> {
    let mut builder = Request::get(path);
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    let mut request = builder.body(()).unwrap();
    request.extensions_mut().insert(ModelCatalog(vec![
        json!({"id":"alpha","object":"model","created":1_700_000_000,"owned_by":"x"}),
        json!({"id":"beta","object":"model","created":0,"owned_by":"x"}),
    ]));
    request
}

#[test]
fn model_discovery_uses_the_client_protocol_shape() {
    let transcoder = Transcoder::default();
    let catalog = |path, headers: &[(&str, &str)]| {
        let (parts, ()) = catalog_request(path, headers).into_parts();
        let endpoint = transcoder.detect(&parts).unwrap();
        transcoder
            .local_response(&endpoint, &parts)
            .unwrap()
            .unwrap()
            .into_body()
    };
    let parse = |raw: Box<RawValue>| -> Value { serde_json::from_str(raw.get()).unwrap() };
    let anthropic = parse(catalog(
        "/v1/models",
        &[("anthropic-version", "2023-06-01")],
    ));
    assert_eq!(
        anthropic,
        json!({"data":[
            {"type":"model","id":"alpha","display_name":"alpha","created_at":"2023-11-14T22:13:20Z"},
            {"type":"model","id":"beta","display_name":"beta","created_at":"1970-01-01T00:00:00Z"}],
            "has_more":false,"first_id":"alpha","last_id":"beta"})
    );
    let single = parse(catalog("/v1/models/beta", &[("x-api-key", "k")]));
    assert_eq!(single["type"], "model");
    assert_eq!(single["id"], "beta");

    let gemini = parse(catalog("/v1beta/models", &[]));
    assert_eq!(gemini["models"][0]["name"], "models/alpha");
    assert_eq!(gemini["models"][1]["name"], "models/beta");
    let model = parse(catalog("/v1beta/models/alpha", &[]));
    assert_eq!(model["name"], "models/alpha");

    let openai = parse(catalog("/v1/models", &[]));
    assert_eq!(openai["object"], "list");
    assert_eq!(openai["data"][0]["id"], "alpha");
}
