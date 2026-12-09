//! Contracts for native token counting, session IDs, and adapter hooks.

use mpx_tower::transport::{HttpReply as _, HttpTranslator as _, PreparedHttpRequest};
use serde_json::value::RawValue;

use std::sync::Arc;

use ::http::{Request, Response, header};
use bytes::Bytes;
use http_body_util::Full;
use mpx_protocol::adapter::{
    AdapterContext, Capabilities, ProtocolAdapter, StreamDecoder, StreamEncoder,
};
use mpx_protocol::{
    ApiError, ClientContext, Endpoint, Error, ModelResponseBody, Protocol, Result, Route,
    TokenCount, Translator,
};
use serde_json::{Value, json};

use super::{collect_body, collect_json, request};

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
            protocol: Protocol::Messages,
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
    let defaults = Capabilities::default();
    assert_eq!(defaults, Capabilities::builder().build());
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
        mpx_protocol::ModelRequest::builder()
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

    fn capabilities(&self) -> Capabilities {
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
    ) -> Result<mpx_protocol::ModelRequest> {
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
        request: &mpx_protocol::ModelRequest,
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
    ) -> Result<mpx_protocol::ModelRequest> {
        self.chat.decode_request(endpoint, parts, body, cx)
    }

    fn encode_request(
        &self,
        request: &mpx_protocol::ModelRequest,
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
    ) -> Result<mpx_protocol::ModelResponse> {
        self.chat.decode_response(parts, body, cx)
    }

    fn decode_error(&self, parts: &::http::response::Parts, body: &RawValue) -> ApiError {
        self.chat.decode_error(parts, body)
    }

    fn encode_response(
        &self,
        response: &mpx_protocol::ModelResponse,
        client: &ClientContext,
        cx: &AdapterContext,
    ) -> Result<::http::Response<Box<RawValue>>> {
        let mut encoded = self.chat.encode_response(response, client, cx)?;
        encoded.extensions_mut().insert(AdapterResponse);
        Ok(encoded)
    }

    fn encode_error(&self, error: &ApiError) -> ::http::Response<Box<RawValue>> {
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
                    .with_operation(mpx_protocol::Operation::CountTokens)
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
        ModelResponseBody::TokenCount(TokenCount::Exact(4))
    ));
    let encoded = reply.encode(response).await.unwrap();
    assert_eq!(
        collect_body(encoded.into_body()).await,
        Bytes::from_static(br#"{"tokens":4}"#)
    );
}

#[test]
fn protocol_names_only_parse_supported_families() {
    assert_eq!("messages".parse::<Protocol>().unwrap(), Protocol::Messages);
    assert!("unknown_protocol".parse::<Protocol>().is_err());
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct AdapterResponse;

#[derive(Clone, Debug, PartialEq, Eq)]
struct MiddlewareResponse;

#[tokio::test]
async fn preserves_extensions_from_response_middleware_and_adapter() {
    let translator = counting_chat(false);
    let client = ClientContext::new(Protocol::ChatCompletions);
    let mut response = Response::new(ModelResponseBody::Complete(
        mpx_protocol::ModelResponse::default(),
    ));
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
