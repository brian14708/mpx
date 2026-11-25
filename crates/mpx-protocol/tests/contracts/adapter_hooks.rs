//! Contracts for native token counting, session IDs, and adapter hooks.

use std::sync::Arc;

use ::http::{Request, Response, header};
use bytes::Bytes;
use http_body_util::Full;
use mpx_protocol::adapter::{
    AdapterContext, Capabilities, ProtocolAdapter, StreamDecoder, StreamEncoder,
};
use mpx_protocol::{
    ApiError, ClientContext, Endpoint, Error, LossPolicy, ModelResponseBody, PreparedRequest,
    Protocol, Result, Route, TokenCount, Translator,
};
use serde_json::{Value, json};

use super::{collect_body, collect_json, request};

const MESSAGES_COUNT: &str = "/v1/messages/count_tokens";
const GEMINI_COUNT: &str = "/v1beta/models/gemini-pro:countTokens";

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
    let decoded = translator.decode_request(raw).unwrap();
    assert!(!decoded.body().stream);
    let prepared = translator
        .encode_request(&decoded, Protocol::Messages)
        .unwrap();
    assert_eq!(prepared.wire.uri().path(), MESSAGES_COUNT);
    assert_eq!(
        prepared.wire.headers()["anthropic-beta"],
        "token-counting-2024-11-01"
    );
    let wire: Value = serde_json::from_slice(prepared.wire.body()).unwrap();
    assert_eq!(
        wire,
        json!({"model": "m", "messages": messages, "system": "be brief", "tools": tools})
    );
}

#[test]
fn messages_count_does_not_cap_thinking_to_generation_limits() {
    let translator = Translator::default();
    for (limit, original, expected) in [
        (None, Some(2048), 2048),
        (None, Some(500), 1024),
        (None, None, 10_000),
        (Some(1500), Some(2000), 2000),
        (Some(4000), Some(30_000), 30_000),
        (Some(32_000), Some(2048), 2048),
    ] {
        let mut input = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hello"}],
            "thinking": {"type": "enabled", "note": "kept"},
        });
        if let Some(limit) = limit {
            input["max_tokens"] = json!(limit);
        }
        if let Some(budget) = original {
            input["thinking"]["budget_tokens"] = json!(budget);
        }
        let decoded = translator
            .decode_request(request(MESSAGES_COUNT, &input))
            .unwrap();
        let prepared = translator
            .encode_request(&decoded, Protocol::Messages)
            .unwrap();
        let wire: Value = serde_json::from_slice(prepared.wire.body()).unwrap();
        assert_eq!(
            wire["thinking"],
            json!({"type": "enabled", "budget_tokens": expected, "note": "kept"}),
            "{input}"
        );
    }
}

#[test]
fn messages_count_updates_reasoning_fields_during_same_protocol_replay() {
    let translator = Translator::default();
    let low = json!({"effort": "low"});
    let minimal = json!({"effort": "minimal"});
    let structured = json!({
        "effort": "minimal",
        "format": {"type": "json_schema", "schema": {"type": "object"}},
    });
    for (limit, budget, output_config, expected) in [
        (1500, 2000, &minimal, &low),
        (32_000, 2000, &minimal, &minimal),
        (3000, 2500, &structured, &structured),
    ] {
        let input = json!({
            "model": "glm-5.2", "max_tokens": limit,
            "messages": [{"role": "user", "content": "hello"}],
            "thinking": {"type": "enabled", "budget_tokens": budget},
            "output_config": output_config,
        });
        let decoded = translator
            .decode_request(request(MESSAGES_COUNT, &input))
            .unwrap();
        let prepared = translator
            .encode_request(&decoded, Protocol::Messages)
            .unwrap();
        let wire: Value = serde_json::from_slice(prepared.wire.body()).unwrap();
        assert_eq!(wire["thinking"], input["thinking"]);
        assert_eq!(&wire["output_config"], expected, "{input}");
    }
}

#[test]
fn messages_count_preserves_thinking_modes_and_resolves_effort_budgets() {
    let translator = Translator::default();
    for (model, thinking, effort, expected) in [
        (
            "m",
            "enabled",
            Some("max"),
            json!({"type": "enabled", "budget_tokens": 30_976}),
        ),
        (
            "m",
            "enabled",
            Some("high"),
            json!({"type": "enabled", "budget_tokens": 24_000}),
        ),
        (
            "claude-opus-4-7",
            "adaptive",
            Some("xhigh"),
            json!({"type": "adaptive"}),
        ),
        ("m", "disabled", None, json!({"type": "disabled"})),
    ] {
        let mut input = json!({
            "model": model, "thinking": {"type": thinking},
            "messages": [{"role": "user", "content": "hello"}],
        });
        if let Some(effort) = effort {
            input["output_config"] = json!({"effort": effort});
        }
        let decoded = translator
            .decode_request(request(MESSAGES_COUNT, &input))
            .unwrap();
        let prepared = translator
            .encode_request(&decoded, Protocol::Messages)
            .unwrap();
        let wire: Value = serde_json::from_slice(prepared.wire.body()).unwrap();
        assert_eq!(wire["thinking"], expected, "{input}");
        if thinking == "adaptive" {
            assert_eq!(wire["output_config"], input["output_config"]);
        }
    }
}

#[test]
fn gemini_count_accepts_flat_and_wrapped_bodies_and_uses_route_model() {
    let translator = Translator::default();
    let contents = json!([{"role": "user", "parts": [{"text": "hello"}]}]);
    let generation_config =
        json!({"maxOutputTokens": 50, "thinkingConfig": {"thinkingBudget": 700}});
    let instructions = json!({"parts": [{"text": "be brief"}]});
    for (input, expected) in [
        (
            json!({"contents": contents}),
            json!({"model": "models/gemini-pro", "contents": contents}),
        ),
        (
            json!({"generateContentRequest": {
                "model": "models/other", "contents": contents,
                "generationConfig": generation_config, "systemInstruction": instructions,
            }}),
            json!({"model": "models/gemini-pro", "contents": contents,
                "generationConfig": generation_config, "systemInstruction": instructions}),
        ),
        (
            json!({"generateContentRequest": "not an object"}),
            json!({"model": "models/gemini-pro", "generateContentRequest": "not an object"}),
        ),
    ] {
        let decoded = translator
            .decode_request(request(GEMINI_COUNT, &input))
            .unwrap();
        assert_eq!(decoded.body().model, "gemini-pro");
        let prepared = translator
            .encode_request(&decoded, Protocol::GenerateContent)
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
        "generationConfig": {"thinkingConfig": {"thinkingBudget": 4096}}});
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
        let decoded = translator.decode_request(request(path, &input)).unwrap();
        let prepared = translator.encode_request(&decoded, upstream).unwrap();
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
                assert_eq!(wire["model"], "gemini-pro");
                assert_eq!(wire["messages"][0]["content"][0]["text"], "hello");
                assert_eq!(
                    wire["thinking"],
                    json!({"type": "enabled", "budget_tokens": 4096})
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
fn count_encoding_respects_strict_loss_policy() {
    let strict = Translator::builder()
        .loss_policy(LossPolicy::Reject)
        .build();
    let input = json!({
        "model": "m", "messages": [{"role": "user", "content": "hello"}],
        "thinking": {"type": "enabled", "budget_tokens": 500},
    });
    let decoded = strict
        .decode_request(request(MESSAGES_COUNT, &input))
        .unwrap();
    for (upstream, field) in [
        (Protocol::Messages, "thinking.budget_tokens"),
        (Protocol::GenerateContent, "reasoning.extra"),
    ] {
        assert!(matches!(
            strict.encode_request(&decoded, upstream),
            Err(Error::LossPolicy { message }) if message.starts_with(field)
        ));
    }
}

#[test]
fn count_requests_keep_session_context_across_protocols() {
    let translator = Translator::default();
    let input = json!({
        "model": "m", "messages": [{"role": "user", "content": "hello"}],
        "metadata": {"user_id": "user_u_session_s1"},
    });
    let mut raw = request(MESSAGES_COUNT, &input);
    raw.headers_mut()
        .insert("x-session-id", header::HeaderValue::from_static("s1"));
    let decoded = translator.decode_request(raw).unwrap();
    assert_eq!(decoded.body().session_id.as_deref(), Some("s1"));
    let prepared = translator
        .encode_request(&decoded, Protocol::GenerateContent)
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
        body: &[u8],
        cx: &AdapterContext,
    ) -> Result<mpx_protocol::ModelRequest> {
        let mut body: Value = serde_json::from_slice(body).unwrap();
        let request = if self.wrapped {
            body["request"].take()
        } else {
            body.as_object_mut().unwrap().remove("count_variant");
            body
        };
        self.decode_request(endpoint, parts, request.to_string().as_bytes(), cx)
    }

    // The count body wraps the generation request, so it is not replayed as one.
    fn can_replay_count_tokens_request(&self, _request: &mpx_protocol::ModelRequest) -> bool {
        !self.wrapped
    }

    fn encode_count_tokens_request(
        &self,
        generation: Request<Bytes>,
        request: &mpx_protocol::ModelRequest,
        _cx: &AdapterContext,
    ) -> Result<Request<Bytes>> {
        let (mut parts, mut body) = generation.into_parts();
        parts.uri = ::http::Uri::from_static("/v1/count");
        if self.wrapped {
            let request_body: Value = serde_json::from_slice(&body).unwrap();
            body = Bytes::from(json!({"for": request.model, "request": request_body}).to_string());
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
        body: &[u8],
        cx: &AdapterContext,
    ) -> Result<mpx_protocol::ModelRequest> {
        self.chat.decode_request(endpoint, parts, body, cx)
    }

    fn encode_request(
        &self,
        request: &mpx_protocol::ModelRequest,
        _client: Option<&ClientContext>,
        cx: &AdapterContext,
    ) -> Result<Request<Bytes>> {
        let mut encoded = self.chat.encode_request(request, None, cx)?;
        if cx.counts_tokens() && !self.wrapped {
            let mut body: Value = serde_json::from_slice(encoded.body()).unwrap();
            body["count_variant"] = json!("canonical");
            *encoded.body_mut() = Bytes::from(body.to_string());
        }
        Ok(encoded)
    }

    fn decode_response(
        &self,
        parts: &::http::response::Parts,
        body: &[u8],
        cx: &AdapterContext,
    ) -> Result<mpx_protocol::ModelResponse> {
        self.chat.decode_response(parts, body, cx)
    }

    fn decode_error(&self, parts: &::http::response::Parts, body: &[u8]) -> ApiError {
        self.chat.decode_error(parts, body)
    }

    fn encode_response(
        &self,
        response: &mpx_protocol::ModelResponse,
        client: &ClientContext,
        cx: &AdapterContext,
    ) -> Result<::http::Response<Bytes>> {
        let mut encoded = self.chat.encode_response(response, client, cx)?;
        encoded.extensions_mut().insert(AdapterResponse);
        Ok(encoded)
    }

    fn encode_error(&self, error: &ApiError) -> ::http::Response<Bytes> {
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
fn custom_count_replay_compares_count_encodings() {
    let translator = counting_chat(false);
    let mut decoded = translator
        .decode_request(request(
            "/v1/chat/count_tokens",
            &json!({
                "model": "p",
                "messages": [{"role": "user", "content": "hi"}],
                "count_variant": "client spelling",
            }),
        ))
        .unwrap();
    let original = translator
        .encode_request(&decoded, Protocol::ChatCompletions)
        .unwrap();
    let body: Value = serde_json::from_slice(original.wire.body()).unwrap();
    assert_eq!(body["count_variant"], "client spelling");

    decoded.body_mut().model = "routed".to_owned();
    let rerouted = translator
        .encode_request(&decoded, Protocol::ChatCompletions)
        .unwrap();
    let body: Value = serde_json::from_slice(rerouted.wire.body()).unwrap();
    assert_eq!(body["count_variant"], "client spelling");
    assert_eq!(body["model"], "routed");
}

#[tokio::test]
async fn an_adapter_override_can_count_tokens_natively() {
    let translator = counting_chat(true);
    let decoded = translator
        .decode_request(request(
            "/v1/chat/count_tokens",
            &json!({"request":{"model":"p","messages":[{"role":"user","content":"hi"}]}}),
        ))
        .unwrap();
    assert_eq!(decoded.body().model, "p");
    let PreparedRequest { wire, reply } = translator
        .encode_request(&decoded, Protocol::ChatCompletions)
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
