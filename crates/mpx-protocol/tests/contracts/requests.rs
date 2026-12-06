use bytes::Bytes;
use http::header;
use mpx_protocol::{
    ContentBlock, DiagnosticKind, Endpoint, Error, LossPolicy, Message, Protocol, Role, Route,
    RouteCapabilities, Translator, prelude::*,
};
use serde_json::{Value, json};

use super::request;

#[test]
fn detects_all_builtin_endpoints_and_configured_routes() {
    let translator = Translator::default();
    let cases = [
        ("/v1/chat/completions", Protocol::ChatCompletions),
        ("/proxy/v1/responses", Protocol::Responses),
        ("/v1/messages", Protocol::Messages),
        ("/v1/interactions", Protocol::Interactions),
        ("/proxy/v1beta/interactions", Protocol::Interactions),
        (
            "/v1beta/models/gemini-2:generateContent",
            Protocol::GenerateContent,
        ),
        (
            "/v1/projects/p/locations/l/publishers/google/models/gemini-2:streamGenerateContent",
            Protocol::GenerateContent,
        ),
    ];
    for (path, protocol) in cases {
        let parts = request(path, &json!({})).into_parts().0;
        let endpoint = translator.detect(&parts).expect("endpoint is detected");
        assert_eq!(endpoint.protocol(), protocol);
    }

    let translator = Translator::builder()
        .routes(vec![
            Route::method_alias(
                http::Method::PUT,
                "/gateway/{*rest}/chat",
                Protocol::Messages,
            ),
            Route::alias("/gateway/{*rest}/chat", Protocol::ChatCompletions),
        ])
        .build();
    for (method, protocol) in [
        (http::Method::PUT, Protocol::Messages),
        (http::Method::GET, Protocol::ChatCompletions),
    ] {
        let (parts, ()) = http::Request::builder()
            .method(method)
            .uri("/gateway/a/b/chat?version=2")
            .body(())
            .unwrap()
            .into_parts();
        assert_eq!(translator.detect(&parts).unwrap().protocol(), protocol);
    }
}

#[test]
fn explicit_endpoints_override_detection_and_routes_do_not_depend_on_headers() {
    let translator = Translator::default();
    let mut request = request("/unknown", &json!({}));
    request
        .extensions_mut()
        .insert(Endpoint::from(Protocol::GenerateContent));
    let endpoint = translator
        .detect(&request.into_parts().0)
        .expect("override wins");
    assert_eq!(endpoint.protocol(), Protocol::GenerateContent);

    let request = http::Request::post("/ambiguous")
        .header("anthropic-version", "2023-06-01")
        .body(())
        .expect("test request is valid");
    let endpoint = translator
        .detect(&request.into_parts().0)
        .expect("raw HTTP fallback");
    assert_eq!(endpoint.protocol(), Protocol::Passthrough);

    let request = http::Request::post("/v1/messages")
        .header("anthropic-version", "2023-06-01")
        .body(())
        .expect("test request is valid");
    let endpoint = translator
        .detect(&request.into_parts().0)
        .expect("path wins");
    assert_eq!(endpoint.protocol(), Protocol::Messages);
}

#[tokio::test]
async fn diagnostics_reject_loss_and_preserve_warnings() {
    let mut request = http::Request::builder()
        .method("POST")
        .uri("/v1/messages")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Bytes::from(
            json!({"model":"claude","messages":[{"role":"user","content":"hello"}]}).to_string(),
        ))
        .expect("request is valid");
    let translator = Translator::builder()
        .default_max_tokens(64)
        .forward_headers(vec![header::AUTHORIZATION, header::USER_AGENT])
        .build();
    request.headers_mut().insert(
        header::AUTHORIZATION,
        header::HeaderValue::from_static("Bearer inbound"),
    );
    request.headers_mut().insert(
        header::USER_AGENT,
        header::HeaderValue::from_static("test-agent"),
    );
    let diagnostics = request.context_mut().diagnostics().clone();
    let request = translator.decode_request(request).expect("request decodes");
    let encoded = translator
        .encode_request(&request, Protocol::Messages)
        .expect("missing max_tokens is synthesized");
    assert!(!diagnostics.is_empty());
    assert_eq!(encoded.wire.headers()[header::USER_AGENT], "test-agent");
    assert!(!encoded.wire.headers().contains_key(header::AUTHORIZATION));
    let bytes = encoded.wire.into_body();
    let value: Value = serde_json::from_slice(&bytes).expect("body is JSON");
    assert_eq!(value["max_tokens"], 64);

    let translator = Translator::builder()
        .loss_policy(LossPolicy::Reject)
        .build();
    let request = translator
        .decode_request(
            http::Request::post("/v1/chat/completions")
                .body(Bytes::from_static(br#"{"model":"gpt","messages":[]}"#))
                .expect("request is valid"),
        )
        .expect("request decodes");
    let error = translator
        .encode_request(&request, Protocol::Messages)
        .expect_err("loss is rejected");
    assert!(matches!(error, Error::LossPolicy { .. }));
}

fn request_fixtures() -> [(Protocol, &'static str, Value); 5] {
    [
        (
            Protocol::ChatCompletions,
            "/v1/chat/completions",
            json!({
                "model":"m","stream":true,"max_completion_tokens":128,"temperature":0.25,
                "messages":[{"role":"system","content":"Be concise"},
                            {"role":"user","content":"First question"},
                            {"role":"assistant","content":"First answer"},
                            {"role":"user","content":"Second question"}]
            }),
        ),
        (
            Protocol::Responses,
            "/v1/responses",
            json!({
                "model":"m","stream":true,"max_output_tokens":128,"temperature":0.25,
                "instructions":"Be concise",
                "input":[{"role":"user","content":"First question"},
                         {"role":"assistant","content":"First answer"},
                         {"role":"user","content":"Second question"}]
            }),
        ),
        (
            Protocol::Messages,
            "/v1/messages",
            json!({
                "model":"m","stream":true,"max_tokens":128,"temperature":0.25,
                "system":"Be concise",
                "messages":[{"role":"user","content":"First question"},
                            {"role":"assistant","content":"First answer"},
                            {"role":"user","content":"Second question"}]
            }),
        ),
        (
            Protocol::GenerateContent,
            "/v1beta/models/m:streamGenerateContent",
            json!({
                "systemInstruction":{"parts":[{"text":"Be concise"}]},
                "generationConfig":{"maxOutputTokens":128,"temperature":0.25},
                "contents":[{"role":"user","parts":[{"text":"First question"}]},
                            {"role":"model","parts":[{"text":"First answer"}]},
                            {"role":"user","parts":[{"text":"Second question"}]}]
            }),
        ),
        (
            Protocol::Interactions,
            "/v1/interactions",
            json!({
                "model":"m","stream":true,"system_instruction":"Be concise",
                "generation_config":{"max_output_tokens":128,"temperature":0.25},
                "input":[{"type":"user_input","content":"First question"},
                         {"type":"model_output","content":[{"type":"text","text":"First answer"}]},
                         {"type":"user_input","content":"Second question"}]
            }),
        ),
    ]
}

#[tokio::test]
async fn supported_request_fields_survive_every_protocol_pair() {
    let fixtures = request_fixtures();
    let translator = Translator::builder()
        .loss_policy(LossPolicy::Reject)
        .build();
    for (origin, path, fixture) in &fixtures {
        let decoded = translator
            .decode_request(request(path, fixture))
            .expect("fixture decodes");
        let canonical = decoded.body();
        assert_eq!(canonical.model, "m");
        assert_eq!(canonical.instructions, [ContentBlock::text("Be concise")]);
        assert_eq!(
            canonical.messages,
            [
                Message::text(Role::User, "First question"),
                Message::text(Role::Assistant, "First answer"),
                Message::text(Role::User, "Second question"),
            ]
        );
        assert!(canonical.stream);
        assert_eq!(canonical.sampling.max_output_tokens, Some(128));

        for (target, _, _) in &fixtures {
            let encoded = translator
                .encode_request(&decoded, *target)
                .unwrap_or_else(|error| panic!("{origin} to {target}: {error}"));
            let (parts, body) = encoded.wire.into_parts();
            let wire: Value = serde_json::from_slice(&body).expect("translated body is JSON");
            if origin == target {
                assert_eq!(&wire, fixture);
                continue;
            }
            let (messages, instruction, budget, temperature) = match target {
                Protocol::ChatCompletions => (
                    &wire["messages"],
                    &wire["messages"][0]["content"],
                    &wire["max_completion_tokens"],
                    &wire["temperature"],
                ),
                Protocol::Responses => (
                    &wire["input"],
                    &wire["instructions"],
                    &wire["max_output_tokens"],
                    &wire["temperature"],
                ),
                Protocol::Messages => (
                    &wire["messages"],
                    &wire["system"][0]["text"],
                    &wire["max_tokens"],
                    &wire["temperature"],
                ),
                Protocol::GenerateContent => (
                    &wire["contents"],
                    &wire["systemInstruction"]["parts"][0]["text"],
                    &wire["generationConfig"]["maxOutputTokens"],
                    &wire["generationConfig"]["temperature"],
                ),
                Protocol::Interactions => (
                    &wire["input"],
                    &wire["system_instruction"],
                    &wire["generation_config"]["max_output_tokens"],
                    &wire["generation_config"]["temperature"],
                ),
                _ => unreachable!("matrix enumerates the built-in adapters"),
            };
            assert_eq!(instruction, "Be concise", "{origin} to {target}");
            assert_eq!(budget, 128, "{origin} to {target}");
            assert_eq!(temperature, 0.25, "{origin} to {target}");
            if *target == Protocol::GenerateContent {
                assert!(
                    parts
                        .uri
                        .path()
                        .ends_with("/models/m:streamGenerateContent")
                );
            } else {
                assert_eq!(wire["model"], "m", "{origin} to {target}");
                assert_eq!(wire["stream"], true, "{origin} to {target}");
            }

            assert_dialogue(*origin, *target, messages);
        }
    }
}

fn assert_dialogue(origin: Protocol, target: Protocol, messages: &Value) {
    let messages = messages.as_array().expect("messages are an array");
    let dialogue = &messages[usize::from(target == Protocol::ChatCompletions)..];
    assert_eq!(dialogue.len(), 3, "{origin} to {target}");
    for (index, (message, expected)) in dialogue
        .iter()
        .zip(["First question", "First answer", "Second question"])
        .enumerate()
    {
        if target == Protocol::Interactions {
            assert_eq!(
                message["type"],
                if index == 1 {
                    "model_output"
                } else {
                    "user_input"
                }
            );
            assert_eq!(message["content"][0]["text"], expected);
            continue;
        }
        let role = match (target, index) {
            (Protocol::GenerateContent, 1) => "model",
            (_, 1) => "assistant",
            _ => "user",
        };
        let text = match target {
            Protocol::ChatCompletions => &message["content"],
            Protocol::Messages | Protocol::Responses => &message["content"][0]["text"],
            Protocol::GenerateContent => &message["parts"][0]["text"],
            _ => unreachable!("matrix enumerates the built-in adapters"),
        };
        assert_eq!(message["role"], role, "{origin} to {target}");
        assert_eq!(text, expected, "{origin} to {target}");
    }
}

// Magpie's native replay scenarios exercise opaque provider-issued state through request history.
#[tokio::test]
async fn native_reasoning_state_survives_request_replay() {
    let translator = Translator::default();
    for (protocol, path, fixture, pointer) in [
        (
            Protocol::Messages,
            "/v1/messages",
            json!({"model":"m","max_tokens":128,"messages":[{"role":"assistant","content":[
             {"type":"thinking","thinking":"earlier thought","signature":"opaque-claude-state"},
             {"type":"text","text":"answer"}]},{"role":"user","content":"Continue"}]}),
            "/messages/0/content/0/signature",
        ),
        (
            Protocol::Responses,
            "/v1/responses",
            json!({"model":"m","store":false,"input":[{"type":"reasoning","id":"rs_original",
             "summary":[],"encrypted_content":"opaque-openai-state"},
             {"role":"user","content":"Continue"}]}),
            "/input/0/encrypted_content",
        ),
        (
            Protocol::GenerateContent,
            "/v1beta/models/m:generateContent",
            json!({"contents":[{"role":"model","parts":[{"functionCall":{"name":"lookup","id":"call_1","args":{}},
             "thoughtSignature":"opaque-gemini-state"}]},{"role":"user","parts":[{"functionResponse":{
             "name":"lookup","id":"call_1","response":{"output":"found"}}}]}]}),
            "/contents/0/parts/0/thoughtSignature",
        ),
    ] {
        let expected = fixture.pointer(pointer).expect("fixture contains a seal");
        let decoded = translator
            .decode_request(request(path, &fixture))
            .expect("history decodes");
        let encoded = translator
            .encode_request(&decoded, protocol)
            .expect("history replays");
        let wire: Value =
            serde_json::from_slice(&encoded.wire.into_body()).expect("replayed request is JSON");
        assert_eq!(wire.pointer(pointer), Some(expected), "{protocol}");
    }
}

#[test]
fn strict_translation_rejects_an_orphan_tool_result() {
    let translator = Translator::builder()
        .loss_policy(LossPolicy::Reject)
        .build();
    let request = translator
        .decode_request(request(
            "/v1/chat/completions",
            &json!({
                "model":"m","max_completion_tokens":100,"messages":[{"role":"user","content":"hi"},
                {"role":"tool","tool_call_id":"missing","content":"orphan"}]
            }),
        ))
        .unwrap();
    let error = translator
        .encode_request(&request, Protocol::Messages)
        .unwrap_err();
    assert!(error.to_string().contains("orphan tool result"));
    let diagnostics = request.context().unwrap().diagnostics();
    assert!(!diagnostics.is_empty());
}

#[tokio::test]
async fn responses_developer_role_merges_into_chat_system() {
    let translator = Translator::builder()
        .loss_policy(LossPolicy::Reject)
        .build();
    let request = translator.decode_request(request("/v1/responses", &json!({
        "model":"m","input":[{"role":"developer","content":"instruction"},{"role":"user","content":"hi"}]
    }))).unwrap();
    let encoded = translator
        .encode_request(&request, Protocol::ChatCompletions)
        .unwrap();
    // Many Chat-compatible upstreams reject `developer` from a translated client.
    let wire = serde_json::from_slice::<Value>(encoded.wire.body()).unwrap();
    assert_eq!(wire["messages"][0]["role"], "system");
    assert_eq!(wire["messages"][0]["content"], "instruction");
}

#[test]
fn chat_translation_reports_relocated_instructions() {
    let payload = json!({
        "model":"m", "max_tokens":64, "messages":[
            {"role":"user", "content":"First"},
            {"role":"assistant", "content":"Answer"},
            {"role":"system", "content":"Use different instructions now"},
            {"role":"user", "content":"Second"}
        ]
    });
    let translate = |policy| {
        let translator = Translator::builder().loss_policy(policy).build();
        let decoded = translator.decode_request(request("/v1/messages", &payload))?;
        translator.encode_request(&decoded, Protocol::ChatCompletions)
    };

    let encoded = translate(LossPolicy::Warn).expect("warn allows relocation");
    let wire: Value = serde_json::from_slice(encoded.wire.body()).unwrap();
    assert_eq!(wire["messages"][0]["role"], "system");
    assert_eq!(
        wire["messages"][0]["content"],
        "Use different instructions now"
    );
    let diagnostics = encoded.reply.diagnostics();
    assert!(
        diagnostics.entries().iter().any(|diagnostic| {
            diagnostic.kind == DiagnosticKind::Approximated && diagnostic.path == "messages[2].role"
        }),
        "{diagnostics:?}"
    );

    let error = translate(LossPolicy::Reject).unwrap_err();
    assert!(
        matches!(&error, Error::LossPolicy { message } if message.contains("messages[2].role")),
        "{error}"
    );
}

#[test]
fn route_manifest_rejects_unsupported_strict_structured_output() {
    let translator = Translator::default();
    let mut request = translator.decode_request(request("/v1/responses", &json!({
        "model":"m","input":"hello","text":{"format":{"type":"json_schema","name":"test","schema":{},"strict":true}}
    }))).unwrap();
    request
        .context_mut()
        .set_route_capabilities(Some(RouteCapabilities::default()));
    assert!(
        translator
            .encode_request(&request, Protocol::Responses)
            .unwrap_err()
            .to_string()
            .contains("output_format.strict")
    );
}
