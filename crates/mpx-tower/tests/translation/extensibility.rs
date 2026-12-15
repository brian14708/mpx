//! Contracts for custom routes, token counting, and per-attempt context.

use crate::test_support::wire_json;
use mpx_tower::transport::{HttpReply as _, HttpTranscoder as _, PreparedHttpRequest};
use serde_json::value::RawValue;

use ::http::{Request, Response, StatusCode, header};
use bytes::Bytes;
use http_body_util::Full;
use mpx_codec::{
    ClientContext, Diagnostics, Endpoint, Error, ModelCatalog, ModelResponseBody, Operation,
    RequestExt as _, RouteMatcher, TokenCountPolicy, Transcoder,
};
use mpx_model::{
    Block, DiagnosticKind, DiagnosticStage, ModelResponse, Protocol, TokenCount,
    capability::{ModelCapabilities, RouteCapabilities, TokenCountMode},
};
use serde_json::{Value, json};

use super::{collect_json, request, strict_transcoder};

const MESSAGES_COUNT: &str = "/v1/messages/count_tokens";
const GEMINI_COUNT: &str = "/v1beta/models/gemini-3-pro-preview:countTokens";

#[tokio::test]
async fn responses_count_uses_the_native_endpoint_and_reply_shape() {
    let transcoder = strict_transcoder();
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
        Operation::CountTokens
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
fn count_ignores_generation_limits_even_after_a_middleware_edit() {
    let transcoder = strict_transcoder();
    for (target, path, input) in [
        (
            Protocol::Messages,
            MESSAGES_COUNT,
            json!({"model":"client-model", "messages":[{"role":"user","content":"hi"}]}),
        ),
        (
            Protocol::Responses,
            "/v1/responses/input_tokens",
            json!({"model":"client-model", "input":"hi"}),
        ),
    ] {
        let mut decoded = transcoder
            .decode_http_request(request(path, &input))
            .unwrap();
        let mut model = ModelCapabilities::for_protocol(target);
        model.sampling = false;
        model.max_output_tokens = Some(1);
        decoded.context_mut().set_model_capabilities(model);
        decoded.context_mut().set_route_capabilities(
            RouteCapabilities::builder()
                .token_count(TokenCountMode::Native)
                .build(),
        );
        let body = decoded.body_mut();
        body.stream = true;
        body.sampling.max_output_tokens = Some(100);
        body.sampling.temperature = Some(0.5);
        "upstream-model".clone_into(&mut body.model);
        let prepared = transcoder.encode_http_request(&decoded, target).unwrap();
        assert_eq!(prepared.wire.uri().path(), path);
        assert_eq!(prepared.wire.headers()[header::ACCEPT], "application/json");
        if target == Protocol::Messages {
            assert_eq!(prepared.wire.headers()["anthropic-version"], "2023-06-01");
        }
        let wire = wire_json(&prepared);
        assert_eq!(wire["model"], "upstream-model");
        for field in ["max_output_tokens", "max_tokens", "temperature", "stream"] {
            assert!(wire.get(field).is_none(), "{field}");
        }
        assert!(prepared.reply.diagnostics().is_empty());
        assert!(decoded.body().stream);
        assert_eq!(decoded.body().sampling.max_output_tokens, Some(100));
    }
}

#[test]
fn gemini_model_resources_are_prefixed_and_escaped_once() {
    let transcoder = strict_transcoder();
    let contents = json!([{"role":"user","parts":[{"text":"hi"}]}]);
    for operation in ["generateContent", "countTokens"] {
        let path = format!("/v1beta/models/client-model:{operation}");
        let mut decoded = transcoder
            .decode_http_request(request(&path, &json!({"contents":contents})))
            .unwrap();
        let model = "models/upstream-model/with space%";
        model.clone_into(&mut decoded.body_mut().model);
        let prepared = transcoder
            .encode_http_request(&decoded, Protocol::GenerateContent)
            .unwrap();
        assert_eq!(
            prepared.wire.uri().path(),
            format!("/v1beta/models/upstream-model%2Fwith%20space%25:{operation}")
        );
        let wire = wire_json(&prepared);
        let expected = if operation == "countTokens" {
            json!({"generateContentRequest":{"model":model,"contents":contents}})
        } else {
            json!({"contents":contents})
        };
        assert_eq!(wire, expected);
        assert!(prepared.reply.diagnostics().is_empty());
    }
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

#[tokio::test]
async fn custom_routes_select_a_count_operation_without_changing_provider_capabilities() {
    let transcoder = Transcoder::builder()
        .routes(vec![RouteMatcher::new(|parts| {
            (parts.uri.path() == "/gateway/count")
                .then_some(Endpoint::count_tokens(Protocol::ChatCompletions))
        })])
        .build();
    let decoded = transcoder
        .decode_http_request(request(
            "/gateway/count",
            &json!({"model":"p", "messages":[{"role":"user","content":"hi"}], "stream":true}),
        ))
        .unwrap();
    assert_eq!(decoded.body().model, "p");
    assert!(!decoded.body().stream);
    assert!(matches!(
        transcoder.encode_http_request(&decoded, Protocol::ChatCompletions),
        Err(Error::LossPolicy { .. })
    ));

    let prepared = transcoder
        .encode_http_request(&decoded, Protocol::Messages)
        .unwrap();
    assert_eq!(prepared.wire.uri(), MESSAGES_COUNT);
    assert_eq!(
        wire_json(&prepared)["messages"][0]["content"][0]["text"],
        "hi"
    );
    let response = prepared
        .reply
        .translate(Response::new(Full::new(Bytes::from_static(
            br#"{"input_tokens":4}"#,
        ))))
        .await
        .unwrap();
    assert_eq!(
        collect_json(response.into_body()).await,
        json!({"input_tokens":4})
    );
}

#[test]
fn usage_hints_follow_the_routed_model_and_ignore_untyped_cache_controls() {
    let transcoder = Transcoder::default();
    let mut decoded = transcoder
        .decode_http_request(request(
            "/v1/chat/completions",
            &json!({"model":"original","messages":[{"role":"user","content":"hi"}]}),
        ))
        .unwrap();
    "rewritten-chat".clone_into(&mut decoded.body_mut().model);
    decoded.body_mut().extensions.insert_wire_field(
        Protocol::ChatCompletions,
        "prompt_cache_options",
        json!({"mode":"explicit"}),
    );
    let prepared = transcoder
        .encode_http_request(&decoded, Protocol::ChatCompletions)
        .unwrap();
    let body = wire_json(&prepared);
    assert_eq!(body["model"], "rewritten-chat");
    assert!(body.get("prompt_cache_options").is_none());
    let hints = prepared
        .wire
        .extensions()
        .get::<mpx_model::RequestUsageHints>()
        .unwrap();
    assert_eq!(hints.model.as_deref(), Some("rewritten-chat"));
    assert_eq!(
        hints,
        &mpx_codec::request_usage_hints(
            Protocol::ChatCompletions,
            serde_json::from_slice(prepared.wire.body()).unwrap()
        )
    );
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct MiddlewareResponse;

#[tokio::test]
async fn preserves_response_middleware_extensions_and_translation_diagnostics() {
    let transcoder = Transcoder::default();
    let client = ClientContext::new(Protocol::ChatCompletions);
    let mut response = Response::new(ModelResponseBody::Complete(ModelResponse::text("hi")));
    response.extensions_mut().insert(MiddlewareResponse);
    let encoded = transcoder.encode_response(response, &client).await.unwrap();
    assert!(encoded.extensions().get::<Diagnostics>().is_some());
    assert_eq!(
        encoded.extensions().get::<MiddlewareResponse>(),
        Some(&MiddlewareResponse)
    );
}

#[test]
fn repeated_decode_warnings_are_preserved_once_across_attempts() {
    let transcoder = Transcoder::default();
    let input = || {
        request(
            "/v1/chat/completions",
            &json!({
                "model": "original", "messages": [
                    {"role":"assistant","content":null}, {"role":"user","content":"hi"}
                ]
            }),
        )
    };
    let first = transcoder.decode_http_request(input()).unwrap();
    let log = first.context().unwrap().diagnostics();
    let warnings = log.entries();
    assert_eq!(warnings.len(), 1);
    assert_eq!(warnings[0].stage, DiagnosticStage::ClientRequestDecode);
    assert_eq!(warnings[0].kind, DiagnosticKind::Dropped);

    let mut repeated = input();
    repeated
        .context_mut()
        .diagnostics()
        .push(warnings[0].clone());
    let decoded = transcoder.decode_http_request(repeated).unwrap();
    let encoded = transcoder
        .encode_http_request(&decoded, Protocol::ChatCompletions)
        .unwrap();
    assert_eq!(wire_json(&encoded)["messages"][0]["content"], "hi");
    assert_eq!(encoded.reply.diagnostics().entries(), warnings);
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
    body.content = vec![Block::text("edited")];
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
fn count_requests_can_be_forwarded_and_discovery_is_local() {
    let transcoder = Transcoder::default();
    let count = request(
        "/v1/messages/count_tokens",
        &json!({"model":"m","messages":[{"role":"user","content":"hi"}]}),
    );
    let (mut parts, body) = count.into_parts();
    let detected = transcoder.detect(&parts).unwrap();
    assert_eq!(detected.operation(), Operation::CountTokens);
    assert!(detected.is_count_tokens());
    assert!(!detected.is_passthrough());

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
    assert_eq!(local_endpoint.operation(), Operation::ListModels);
    assert!(local_endpoint.is_local());
    assert!(matches!(
        transcoder.encode_http_request(&local, Protocol::Messages),
        Err(Error::InvalidRequest { .. })
    ));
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
        .set_route_capabilities(RouteCapabilities::default());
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
    decoded.context_mut().set_route_capabilities(
        RouteCapabilities::builder()
            .token_count(TokenCountMode::Native)
            .build(),
    );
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
    decoded.context_mut().set_route_capabilities(
        RouteCapabilities::builder()
            .token_count(TokenCountMode::Estimate)
            .build(),
    );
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
        endpoint
            .local_response(&parts)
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
