//! Contracts for native token counting, session IDs, and adapter hooks.

use mpx_tower::transport::{HttpReply as _, HttpTranslator as _, PreparedHttpRequest};
use serde_json::value::RawValue;

use std::sync::Arc;

use ::http::{Request, Response, StatusCode, header};
use bytes::Bytes;
use http_body_util::Full;
use mpx_protocol::adapter::{
    AdapterCapabilities, AdapterContext, ProtocolAdapter, StreamDecoder, StreamEncoder,
};
use mpx_protocol::{
    ApiError, ClientContext, ContentBlock, Diagnostic, DiagnosticKind, DiagnosticStage,
    Diagnostics, Endpoint, Error, ModelCatalog, ModelRequest, ModelResponse, ModelResponseBody,
    Operation, Protocol, Result, Route, TokenCount, TokenCountPolicy, Translator,
    capability::{RouteCapabilities, Support},
    prelude::*,
};
use serde_json::{Value, json};

use super::{body, collect_body, collect_json, request};

const MESSAGES_COUNT: &str = "/v1/messages/count_tokens";
const GEMINI_COUNT: &str = "/v1beta/models/gemini-3-pro-preview:countTokens";

#[test]
fn messages_count_strips_generation_fields_and_keeps_prompt_and_counting_beta() {
    let translator = Translator::default();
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
    let decoded = translator.decode_http_request(raw).unwrap();
    assert!(!decoded.body().stream);
    let prepared = translator
        .encode_http_request(&decoded, Protocol::Messages)
        .unwrap();
    assert_eq!(prepared.wire.uri().path(), MESSAGES_COUNT);
    assert_eq!(
        prepared.wire.headers()["anthropic-beta"],
        "token-counting-2024-11-01"
    );
    let wire: Value = serde_json::from_slice(prepared.wire.body()).unwrap();
    assert_eq!(
        wire,
        json!({"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"hello"}]}],
            "system":[{"type":"text","text":"be brief"}],"tools":tools})
    );
}

#[test]
fn messages_count_preserves_current_thinking_modes_during_replay() {
    let translator = Translator::default();
    for (thinking, output_config) in [
        ("adaptive", json!({"effort":"xhigh"})),
        ("disabled", Value::Null),
    ] {
        let mut input = json!({
            "model":"claude-opus-4-8", "max_tokens":1500,
            "messages":[{"role":"user","content":"hello"}],
            "thinking":{"type":thinking}
        });
        if !output_config.is_null() {
            input["output_config"] = output_config;
        }
        let decoded = translator
            .decode_http_request(request(MESSAGES_COUNT, &input))
            .unwrap();
        let prepared = translator
            .encode_http_request(&decoded, Protocol::Messages)
            .unwrap();
        let wire: Value = serde_json::from_slice(prepared.wire.body()).unwrap();
        assert!(wire.get("max_tokens").is_none());
        assert_eq!(wire["thinking"], input["thinking"]);
        assert_eq!(wire["output_config"], input["output_config"]);
    }
}

#[test]
fn gemini_count_accepts_flat_and_wrapped_bodies_and_uses_route_model() {
    let translator = Translator::default();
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
        let decoded = translator
            .decode_http_request(request(GEMINI_COUNT, &input))
            .unwrap();
        assert_eq!(decoded.body().model, "gemini-3-pro-preview");
        let prepared = translator
            .encode_http_request(&decoded, Protocol::GenerateContent)
            .unwrap();
        assert_eq!(prepared.wire.uri().path(), GEMINI_COUNT);
        let wire: Value = serde_json::from_slice(prepared.wire.body()).unwrap();
        assert_eq!(wire, json!({"generateContentRequest": expected}), "{input}");
    }
}

#[tokio::test]
async fn count_replies_translate_between_provider_fields() {
    let translator = Translator::default();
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
        let decoded = translator
            .decode_http_request(request(path, &input))
            .unwrap();
        let prepared = translator.encode_http_request(&decoded, upstream).unwrap();
        let wire: Value = serde_json::from_slice(prepared.wire.body()).unwrap();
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
                assert_eq!(
                    wire["thinking"],
                    json!({"type":"adaptive","display":"summarized"})
                );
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

#[test]
fn messages_count_rejects_fixed_thinking_budgets() {
    let translator = Translator::default();
    let input = json!({
        "model":"claude-opus-4-8", "messages":[{"role":"user","content":"hello"}],
        "thinking":{"type":"enabled","budget_tokens":500}
    });
    assert!(matches!(
        translator.decode_http_request(request(MESSAGES_COUNT, &input)),
        Err(Error::InvalidRequest {
            protocol: Some(Protocol::Messages),
            ..
        })
    ));
}

#[test]
fn count_requests_keep_session_context_across_protocols() {
    let translator = Translator::default();
    let input = json!({
        "model": "m", "messages": [{"role": "user", "content": "hello"}],
        "metadata": {"user_id": {"session_id": "s1"}},
    });
    let mut raw = request(MESSAGES_COUNT, &input);
    raw.headers_mut()
        .insert("x-session-id", header::HeaderValue::from_static("s1"));
    let decoded = translator.decode_http_request(raw).unwrap();
    assert_eq!(decoded.body().session_id.as_deref(), Some("s1"));
    let prepared = translator
        .encode_http_request(&decoded, Protocol::GenerateContent)
        .unwrap();
    let wire: Value = serde_json::from_slice(prepared.wire.body()).unwrap();
    assert_eq!(
        wire["generateContentRequest"]["labels"],
        json!({"session_id": "s1"})
    );
}

/// Built-in adapters, and replacements that keep their family, share family defaults.
#[test]
fn built_in_families_supply_hook_defaults() {
    const NONE: [&str; 0] = [];
    let defaults = AdapterCapabilities::default();
    assert_eq!(defaults, AdapterCapabilities::builder().build());
    assert!(defaults.streaming && defaults.tool_calls);
    let translator = Translator::default();
    let adapter = |protocol: Protocol| translator.adapter(protocol).unwrap();
    let responses = adapter(Protocol::Responses);
    assert_eq!(responses.session_headers(), ["session_id", "session-id"]);
    assert_eq!(responses.fallback_session_headers(), ["thread-id"]);
    assert_eq!(responses.continuation_token_field(), None);
    assert!(!responses.continuation_uses_final_id());
    assert!(!responses.capabilities().count_tokens);
    let chat = adapter(Protocol::ChatCompletions);
    assert_eq!(chat.session_headers(), ["session_id", "session-id"]);
    assert_eq!(chat.fallback_session_headers(), NONE);
    assert!(!chat.capabilities().count_tokens);
    let messages = adapter(Protocol::Messages);
    assert_eq!(
        messages.session_headers(),
        ["x-claude-code-session-id", "claude-code-session-id"]
    );
    assert_eq!(messages.fallback_session_headers(), NONE);
    assert_eq!(messages.continuation_token_field(), None);
    assert!(messages.capabilities().count_tokens);
    assert_eq!(messages.count_tokens_field(), "input_tokens");
    let gemini = adapter(Protocol::GenerateContent);
    assert_eq!(gemini.session_headers(), NONE);
    assert_eq!(gemini.continuation_token_field(), Some("continuationToken"));
    assert!(!gemini.continuation_uses_final_id());
    assert!(gemini.capabilities().count_tokens);
    assert_eq!(gemini.count_tokens_field(), "totalTokens");
    let interactions = adapter(Protocol::Interactions);
    assert_eq!(interactions.session_headers(), NONE);
    assert!(interactions.continuation_token_field().is_some());
    assert!(interactions.continuation_uses_final_id());
    assert!(!interactions.capabilities().count_tokens);
    assert_eq!(chat.count_tokens_field(), "input_tokens");
}

/// An adapter override counts tokens natively by implementing the count hooks.
#[derive(Debug)]
struct CountingChat {
    chat: Arc<dyn ProtocolAdapter>,
    wrapped: bool,
}

#[test]
fn wrapping_chat_adapter_can_edit_the_generation_body() {
    let builtin = Translator::default();
    let translator = Translator::builder()
        .adapters(vec![Arc::new(CountingChat {
            chat: builtin.adapter(Protocol::ChatCompletions).unwrap(),
            wrapped: true,
        })])
        .build();
    let request = Request::new(
        ModelRequest::builder()
            .model("gpt-5.6-sol".to_owned())
            .build(),
    );
    let prepared = translator
        .encode_http_request(&request, Protocol::ChatCompletions)
        .unwrap();
    let body: Value = serde_json::from_slice(prepared.wire.body()).unwrap();
    assert_eq!(body["model"], "rewritten-chat");
    assert!(body.get("prompt_cache_options").is_none());
    let hints = prepared
        .wire
        .extensions()
        .get::<mpx_protocol::RequestUsageHints>()
        .unwrap();
    assert_eq!(hints.model.as_deref(), Some("rewritten-chat"));
}

impl ProtocolAdapter for CountingChat {
    fn protocol(&self) -> Protocol {
        Protocol::ChatCompletions
    }

    fn capabilities(&self) -> AdapterCapabilities {
        let mut capabilities = self.chat.capabilities();
        capabilities.count_tokens = true;
        capabilities
    }

    fn decode_count_tokens_request(
        &self,
        endpoint: &Endpoint,
        parts: &::http::request::Parts,
        body: &RawValue,
        cx: &AdapterContext,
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
        _cx: &AdapterContext,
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
        cx: &AdapterContext,
    ) -> Result<ModelRequest> {
        self.chat.decode_request(endpoint, parts, body, cx)
    }

    fn encode_request(
        &self,
        request: &ModelRequest,
        _client: Option<&ClientContext>,
        cx: &AdapterContext,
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
        cx: &AdapterContext,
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
        cx: &AdapterContext,
    ) -> Result<Response<Box<RawValue>>> {
        let mut encoded = self.chat.encode_response(response, client, cx)?;
        encoded.extensions_mut().insert(AdapterResponse);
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

fn counting_chat(wrapped: bool) -> Translator {
    let chat = Translator::default()
        .adapter(Protocol::ChatCompletions)
        .unwrap();
    Translator::builder()
        .adapters(vec![Arc::new(CountingChat { chat, wrapped })])
        .routes(vec![Route::new(|parts| {
            (parts.uri.path() == "/v1/chat/count_tokens").then(|| {
                Endpoint::from(Protocol::ChatCompletions)
                    .with_operation(Operation::CountTokens)
                    .unwrap()
            })
        })])
        .build()
}

#[test]
fn custom_count_is_encoded_from_current_model() {
    let translator = counting_chat(false);
    let mut decoded = translator
        .decode_http_request(request(
            "/v1/chat/count_tokens",
            &json!({
                "model": "p",
                "messages": [{"role": "user", "content": "hi"}],
                "count_variant": "client spelling",
            }),
        ))
        .unwrap();
    let original = translator
        .encode_http_request(&decoded, Protocol::ChatCompletions)
        .unwrap();
    let body: Value = serde_json::from_slice(original.wire.body()).unwrap();
    assert_eq!(body["count_variant"], "canonical");

    decoded.body_mut().model = "routed".to_owned();
    let rerouted = translator
        .encode_http_request(&decoded, Protocol::ChatCompletions)
        .unwrap();
    let body: Value = serde_json::from_slice(rerouted.wire.body()).unwrap();
    assert_eq!(body["count_variant"], "canonical");
    assert_eq!(body["model"], "routed");
}

#[tokio::test]
async fn an_adapter_override_can_count_tokens_natively() {
    let translator = counting_chat(true);
    let decoded = translator
        .decode_http_request(request(
            "/v1/chat/count_tokens",
            &json!({"request":{"model":"p","messages":[{"role":"user","content":"hi"}]}}),
        ))
        .unwrap();
    assert_eq!(decoded.body().model, "p");
    let PreparedHttpRequest { wire, reply } = translator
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
        mpx_tower::ResponseBody::Model(ModelResponseBody::TokenCount(TokenCount::Exact(4)))
    ));
    let encoded = reply.encode(response).await.unwrap();
    assert_eq!(
        collect_body(encoded.into_body()).await,
        Bytes::from_static(br#"{"tokens":4}"#)
    );
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct AdapterResponse;

#[derive(Clone, Debug, PartialEq, Eq)]
struct MiddlewareResponse;

#[tokio::test]
async fn preserves_extensions_from_response_middleware_and_adapter() {
    let translator = counting_chat(false);
    let client = ClientContext::new(Protocol::ChatCompletions);
    let mut response = Response::new(ModelResponseBody::Complete(ModelResponse::default()));
    response.extensions_mut().insert(MiddlewareResponse);
    let encoded = translator.encode_response(response, &client).await.unwrap();
    assert_eq!(
        encoded.extensions().get::<AdapterResponse>(),
        Some(&AdapterResponse)
    );
    assert_eq!(
        encoded.extensions().get::<MiddlewareResponse>(),
        Some(&MiddlewareResponse)
    );
}

/// Wraps the Chat adapter and repairs every request while decoding it.
#[derive(Debug)]
struct RepairingChat(Arc<dyn ProtocolAdapter>);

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

impl ProtocolAdapter for RepairingChat {
    fn protocol(&self) -> Protocol {
        Protocol::ChatCompletions
    }

    fn decode_request(
        &self,
        endpoint: &Endpoint,
        parts: &http::request::Parts,
        body: &RawValue,
        cx: &AdapterContext,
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
        cx: &AdapterContext,
    ) -> Result<Request<Box<RawValue>>> {
        self.0.encode_request(request, None, cx)
    }

    fn decode_response(
        &self,
        parts: &http::response::Parts,
        body: &RawValue,
        cx: &AdapterContext,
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
        cx: &AdapterContext,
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
    let chat = Translator::default()
        .adapter(Protocol::ChatCompletions)
        .expect("Chat is built in");
    let translator = Translator::builder()
        .adapters(vec![Arc::new(RepairingChat(chat))])
        .build();
    let mut input = request(
        "/v1/chat/completions",
        &json!({"model":"original","messages":[{"role":"user","content":"hi"}]}),
    );
    input
        .context_mut()
        .diagnostics()
        .push(RepairingChat::warning());
    let decoded = translator.decode_http_request(input).unwrap();
    let encoded = translator
        .encode_http_request(&decoded, Protocol::ChatCompletions)
        .unwrap();
    let body: Value = serde_json::from_slice(&encoded.wire.into_body()).unwrap();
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

#[test]
fn client_request_decode_diagnostics_record_the_decode_stage() {
    let decoded = Translator::default()
        .decode_http_request(request(
            "/v1/chat/completions",
            &json!({
                "model":"m",
                "messages":[{"role":"user","content":"hi"}],
                "tools":[{"type":"vendor_tool","vendor":true}]
            }),
        ))
        .unwrap();
    assert!(
        decoded
            .context()
            .unwrap()
            .diagnostics()
            .entries()
            .iter()
            .any(
                |diagnostic| diagnostic.stage == DiagnosticStage::ClientRequestDecode
                    && diagnostic.path == "tools[0]"
            )
    );
}

#[test]
fn upstream_request_encode_diagnostics_record_the_encode_stage() {
    let translator = Translator::default();
    let decoded = translator
        .decode_http_request(request(
            "/v1beta/models/gemini:generateContent",
            &json!({
                "contents":[{"role":"user","parts":[{
                    "inlineData":{"mimeType":"video/mp4","data":"AAAA"}
                }]}]
            }),
        ))
        .unwrap();
    let encoded = translator
        .encode_http_request(&decoded, Protocol::ChatCompletions)
        .unwrap();
    assert!(
        encoded
            .reply
            .diagnostics()
            .entries()
            .iter()
            .any(
                |diagnostic| diagnostic.stage == DiagnosticStage::UpstreamRequestEncode
                    && diagnostic.message.contains("video/mp4")
            )
    );
}

#[tokio::test]
async fn upstream_response_decode_diagnostics_record_the_decode_stage() {
    let response = translator_response().await;
    let diagnostics = response
        .extensions()
        .get::<Diagnostics>()
        .expect("decode diagnostics");
    assert!(diagnostics.entries().iter().any(|diagnostic| {
        diagnostic.stage == DiagnosticStage::UpstreamResponseDecode
            && diagnostic.path == "candidates"
    }));
}

#[tokio::test]
async fn client_response_encode_diagnostics_record_the_encode_stage() {
    let response = translator_response().await;
    let diagnostics = response
        .extensions()
        .get::<Diagnostics>()
        .expect("decode diagnostics")
        .clone();
    Translator::default()
        .encode_response(response, &ClientContext::new(Protocol::Messages))
        .await
        .unwrap();
    assert!(diagnostics.entries().iter().any(|diagnostic| {
        diagnostic.stage == DiagnosticStage::ClientResponseEncode
            && diagnostic.path == "response.extra"
    }));
}

async fn translator_response() -> Response<ModelResponseBody> {
    Translator::default()
        .decode_response(
            Response::new(body(
                json!({
                    "vendor":true,
                    "candidates":[
                        {"content":{"role":"model","parts":[{"text":"first"}]}},
                        {"content":{"role":"model","parts":[{"text":"second"}]}}
                    ]
                })
                .to_string(),
            )),
            Protocol::GenerateContent,
        )
        .await
        .unwrap()
}

#[tokio::test]
async fn standalone_replies_use_the_context_of_each_attempt() {
    let translator = Translator::default();
    let raw = request(
        "/v1/responses",
        &json!({
            "model": "client-model", "input": "hi",
            "tools": [{"type":"namespace","name":"weather","tools":[
                {"type":"function","name":"lookup","parameters":{"type":"object"}}
            ]}]
        }),
    );
    let mut decoded = translator.decode_http_request(raw).unwrap();
    decoded.body_mut().model = "upstream-model".into();
    let PreparedHttpRequest { wire, reply: chat } = translator
        .encode_http_request(&decoded, Protocol::ChatCompletions)
        .unwrap();
    let outbound = wire.map(Full::new);
    assert_eq!(outbound.uri(), "/v1/chat/completions");
    let messages = translator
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
    let translator = Translator::default();
    let count = request(
        "/v1/messages/count_tokens",
        &json!({"model":"m","messages":[{"role":"user","content":"hi"}]}),
    );
    let (mut parts, body) = count.into_parts();
    let detected = translator.detect(&parts).unwrap();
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
    let count = translator
        .decode_http_request(Request::from_parts(parts, body))
        .unwrap();
    let prepared = translator
        .encode_http_request(&count, Protocol::Messages)
        .unwrap();
    assert_eq!(prepared.wire.uri(), "/v1/messages/count_tokens");

    // Local operations cannot be encoded as upstream requests.
    let local = translator
        .decode_http_request(Request::get("/v1/models").body(Bytes::new()).unwrap())
        .unwrap();
    let local_endpoint = local.context().unwrap().endpoint().unwrap();
    assert_eq!(local_endpoint.operation(), Some(&Operation::ListModels));
    assert!(local_endpoint.is_local());
    assert!(matches!(
        translator.encode_http_request(&local, Protocol::Messages),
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

#[test]
fn interaction_resource_validation_yields_to_configured_routes() {
    let translator = Translator::default();
    let cursor_path = "/v1beta/interactions/int1?last_event_id=e%2F1";
    for request in [
        Request::get(cursor_path).body(Bytes::new()).unwrap(),
        Request::get("/v1beta/interactions/%2E%2E")
            .body(Bytes::new())
            .unwrap(),
        Request::post("/v1/interactions/int1/cancel")
            .body(Bytes::from_static(b"{}"))
            .unwrap(),
    ] {
        assert!(matches!(
            translator.decode_http_request(request),
            Err(Error::InvalidRequest {
                protocol: Some(Protocol::Interactions),
                ..
            })
        ));
    }

    let translator = Translator::builder()
        .routes(vec![Route::new(move |parts| {
            (parts.uri.path_and_query()?.as_str() == cursor_path)
                .then(|| Endpoint::passthrough(Protocol::Messages))
        })])
        .build();
    let decoded = translator
        .decode_http_request(
            Request::get(cursor_path)
                .body(Bytes::from_static(b"blob"))
                .unwrap(),
        )
        .unwrap();
    let encoded = translator
        .encode_http_request(&decoded, Protocol::Messages)
        .unwrap();
    assert_eq!(encoded.wire.uri(), cursor_path);
    assert_eq!(*encoded.wire.body(), "blob");
}

#[tokio::test]
async fn token_counting_respects_route_policy_and_preserves_numeric_wire_shape() {
    let exact_only = Translator::default();
    let estimator = Translator::builder()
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
        mpx_tower::ResponseBody::Model(ModelResponseBody::TokenCount(TokenCount::Exact(7)))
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
    let estimator = Translator::builder()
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
            .token_count(Support::Native)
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
            .token_count(Support::Translated)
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
    let translator = Translator::default();
    let catalog = |path, headers: &[(&str, &str)]| {
        let (parts, ()) = catalog_request(path, headers).into_parts();
        let endpoint = translator.detect(&parts).unwrap();
        translator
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
