use crate::test_support::wire_json;
use bytes::Bytes;
use http::header;
use mpx_protocol::{
    ContentBlock, DiagnosticKind, Endpoint, Error, LossPolicy, Message, Operation, Protocol,
    ReasoningEffort, ReasoningParams, RequestExt as _, Role, RouteMatcher, Transcoder,
    UpstreamScope,
    capability::{ModelCapabilities, RouteCapabilities},
};
use mpx_tower::transport::HttpTranscoder as _;
use serde_json::{Value, json};

use super::{encode_request_json, request};

#[test]
fn detects_all_builtin_endpoints_and_configured_routes() {
    let transcoder = Transcoder::default();
    let cases = [
        ("/v1/chat/completions", Protocol::ChatCompletions),
        ("/proxy/v1/responses", Protocol::Responses),
        ("/v1/messages", Protocol::Messages),
        ("/v1/interactions", Protocol::Interactions),
        ("/proxy/v1beta/interactions", Protocol::Interactions),
        (
            "/v1beta/models/gemini-3-flash-preview:generateContent",
            Protocol::GenerateContent,
        ),
        (
            "/v1/projects/p/locations/l/publishers/google/models/gemini-3-flash-preview:streamGenerateContent",
            Protocol::GenerateContent,
        ),
    ];
    for (path, protocol) in cases {
        let parts = request(path, &json!({})).into_parts().0;
        let endpoint = transcoder.detect(&parts).expect("endpoint is detected");
        assert_eq!(endpoint.protocol(), protocol);
        assert_eq!(endpoint.operation(), Some(&Operation::Generate));
        assert_eq!(transcoder.classify(&parts), Some(endpoint));
    }

    let transcoder = Transcoder::builder()
        .routes(vec![
            RouteMatcher::method_alias(
                http::Method::PUT,
                "/gateway/{*rest}/chat",
                Protocol::Messages,
            ),
            RouteMatcher::alias("/gateway/{*rest}/chat", Protocol::ChatCompletions),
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
        assert_eq!(transcoder.detect(&parts).unwrap().protocol(), protocol);
    }
}

#[test]
fn responses_compaction_is_buffered_generation_with_optional_input() {
    let transcoder = Transcoder::builder()
        .loss_policy(LossPolicy::Reject)
        .build();
    let path = "/proxy/v1/responses/compact";
    let input = json!({"model":null,"previous_response_id":"resp_prior"});
    let decoded = transcoder
        .decode_http_request(request(path, &input))
        .unwrap();
    let endpoint = decoded.context().unwrap().endpoint().unwrap();
    assert_eq!(endpoint.operation(), Some(&Operation::Generate));
    assert!(endpoint.is_compaction());
    assert!(!endpoint.stream());
    assert_eq!(decoded.body().messages, Vec::<Message>::new());
    let prepared = transcoder
        .encode_request(&decoded, Protocol::Responses)
        .unwrap();
    assert!(prepared.reply.upstream_endpoint().is_compaction());
    assert_eq!(prepared.wire.uri().path(), "/v1/responses/compact");
    assert_eq!(
        serde_json::from_str::<Value>(prepared.wire.body().get()).unwrap(),
        input
    );
    assert!(prepared.reply.response_stream_decoder().is_err());
    assert!(matches!(
        transcoder.decode_http_request(request(path, &json!({"model":"m","stream":true}))),
        Err(Error::InvalidRequest { .. })
    ));
}

#[test]
fn explicit_endpoints_override_detection_and_routes_do_not_depend_on_headers() {
    let transcoder = Transcoder::default();
    let mut request = request("/unknown", &json!({}));
    request
        .extensions_mut()
        .insert(Endpoint::from(Protocol::GenerateContent));
    let endpoint = transcoder
        .detect(&request.into_parts().0)
        .expect("override wins");
    assert_eq!(endpoint.protocol(), Protocol::GenerateContent);

    let request = http::Request::post("/ambiguous")
        .header("anthropic-version", "2023-06-01")
        .body(())
        .expect("test request is valid");
    let (parts, ()) = request.into_parts();
    assert_eq!(transcoder.classify(&parts), None);
    assert!(transcoder.detect(&parts).is_none());

    let request = http::Request::post("/v1/messages")
        .header("anthropic-version", "2023-06-01")
        .body(())
        .expect("test request is valid");
    let endpoint = transcoder
        .detect(&request.into_parts().0)
        .expect("path wins");
    assert_eq!(endpoint.protocol(), Protocol::Messages);
}

#[test]
fn requests_without_an_action_are_left_to_the_caller() {
    let transcoder = Transcoder::default();
    for (path, classification) in [
        (
            "/v1/messages",
            Some(Endpoint::passthrough(Protocol::Messages)),
        ),
        (
            "/v1beta/interactions/int1?stream=true",
            Some(Endpoint::passthrough(Protocol::Interactions)),
        ),
        ("/v1/files", None),
    ] {
        let json = serde_json::value::to_raw_value(&json!({})).unwrap();
        let request = http::Request::get(path).body(json).unwrap();
        let (parts, json) = request.into_parts();
        assert_eq!(transcoder.classify(&parts), classification);
        assert!(matches!(
            transcoder.decode_request(http::Request::from_parts(parts, json)),
            Err(Error::NotFound { .. })
        ));
    }

    let request = http::Request::post("/v1/messages")
        .extension(Endpoint::passthrough(Protocol::Messages))
        .body(())
        .unwrap();
    let (parts, ()) = request.into_parts();
    assert_eq!(
        transcoder.classify(&parts),
        Some(Endpoint::passthrough(Protocol::Messages))
    );
    assert!(matches!(
        transcoder.decode_request_head(parts),
        Err(Error::NotFound { .. })
    ));
}

#[test]
fn diagnostics_reject_loss_and_preserve_warnings() {
    let mut request = http::Request::builder()
        .method("POST")
        .uri("/v1/messages")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Bytes::from(
            json!({"model":"claude","messages":[{"role":"user","content":"hello"}]}).to_string(),
        ))
        .expect("request is valid");
    let transcoder = Transcoder::builder()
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
    let request = transcoder
        .decode_http_request(request)
        .expect("request decodes");
    let encoded = transcoder
        .encode_http_request(&request, Protocol::Messages)
        .expect("missing max_tokens is synthesized");
    assert!(!diagnostics.is_empty());
    assert_eq!(encoded.wire.headers()[header::USER_AGENT], "test-agent");
    assert!(!encoded.wire.headers().contains_key(header::AUTHORIZATION));
    let bytes = encoded.wire.into_body();
    let value: Value = serde_json::from_slice(&bytes).expect("body is JSON");
    assert_eq!(value["max_tokens"], 64);

    let transcoder = Transcoder::builder()
        .loss_policy(LossPolicy::Reject)
        .build();
    let request = transcoder
        .decode_http_request(
            http::Request::post("/v1/chat/completions")
                .body(Bytes::from_static(br#"{"model":"gpt","messages":[]}"#))
                .expect("request is valid"),
        )
        .expect("request decodes");
    let error = transcoder
        .encode_http_request(&request, Protocol::Messages)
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

#[test]
fn supported_request_fields_survive_every_protocol_pair() {
    let fixtures = request_fixtures();
    let transcoder = Transcoder::builder()
        .loss_policy(LossPolicy::Reject)
        .build();
    for (origin, path, fixture) in &fixtures {
        let decoded = transcoder
            .decode_http_request(request(path, fixture))
            .expect("fixture decodes");
        let canonical = decoded.body();
        assert_eq!(canonical.model, "m");
        assert!(canonical.messages[0].role.is(Role::System));
        assert_eq!(
            canonical.messages[0].content,
            [ContentBlock::text("Be concise")]
        );
        assert_eq!(
            canonical.messages[1..],
            [
                Message::text(Role::User, "First question"),
                Message::text(
                    if *origin == Protocol::GenerateContent {
                        mpx_protocol::EnumToken::with_text(Role::Assistant, "model")
                    } else {
                        Role::Assistant.into()
                    },
                    "First answer",
                ),
                Message::text(Role::User, "Second question"),
            ]
        );
        assert!(canonical.stream);
        assert_eq!(canonical.sampling.max_output_tokens, Some(128));

        for (target, target_path, _) in &fixtures {
            let encoded = transcoder
                .encode_http_request(&decoded, *target)
                .unwrap_or_else(|error| panic!("{origin} to {target}: {error}"));
            let (parts, body) = encoded.wire.into_parts();
            let wire: Value = serde_json::from_slice(&body).expect("translated body is JSON");
            if origin == target {
                let actual = transcoder
                    .decode_http_request(request(target_path, &wire))
                    .expect("translated request decodes");
                assert_eq!(
                    super::semantic_model(actual.body()),
                    super::semantic_model(canonical)
                );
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
                    &wire["input"][0]["content"][0]["text"],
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
                _ => unreachable!("matrix enumerates the built-in codecs"),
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
    let dialogue = &messages[usize::from(matches!(
        target,
        Protocol::ChatCompletions | Protocol::Responses
    ))..];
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
            _ => unreachable!("matrix enumerates the built-in codecs"),
        };
        assert_eq!(message["role"], role, "{origin} to {target}");
        assert_eq!(text, expected, "{origin} to {target}");
    }
}

// Opaque provider-issued state must survive history re-encoding.
#[test]
fn native_reasoning_state_survives_request_reencoding() {
    let transcoder = Transcoder::default();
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
        let expected = expected.as_str().expect("seal is a string");
        let decoded = transcoder
            .decode_http_request(request(path, &fixture))
            .expect("history decodes");
        let encoded = transcoder
            .encode_http_request(&decoded, protocol)
            .expect("history replays");
        let wire: Value =
            serde_json::from_slice(&encoded.wire.into_body()).expect("re-encoded request is JSON");
        assert!(json_contains_string(&wire, expected), "{protocol}");
    }
}

fn json_contains_string(value: &Value, expected: &str) -> bool {
    match value {
        Value::String(value) => value == expected,
        Value::Array(values) => values
            .iter()
            .any(|value| json_contains_string(value, expected)),
        Value::Object(values) => values
            .values()
            .any(|value| json_contains_string(value, expected)),
        Value::Null | Value::Bool(_) | Value::Number(_) => false,
    }
}

#[test]
fn strict_translation_rejects_an_orphan_tool_result() {
    let transcoder = Transcoder::builder()
        .loss_policy(LossPolicy::Reject)
        .build();
    let request = transcoder
        .decode_http_request(request(
            "/v1/chat/completions",
            &json!({
                "model":"m","max_completion_tokens":100,"messages":[{"role":"user","content":"hi"},
                {"role":"tool","tool_call_id":"missing","content":"orphan"}]
            }),
        ))
        .unwrap();
    let error = transcoder
        .encode_http_request(&request, Protocol::Messages)
        .unwrap_err();
    assert!(error.to_string().contains("orphan tool result"));
    let diagnostics = request.context().unwrap().diagnostics();
    assert!(!diagnostics.is_empty());
}

#[test]
fn chat_translation_preserves_leading_developer_turns() {
    let transcoder = Transcoder::builder()
        .loss_policy(LossPolicy::Reject)
        .build();
    let req = transcoder.decode_http_request(request("/v1/responses", &json!({
        "model":"gpt-5.6-sol","instructions":"base",
        "input":[{"role":"developer","content":"instruction"},{"role":"user","content":"hi"}]
    }))).unwrap();
    let public = UpstreamScope {
        protocol: Protocol::ChatCompletions,
        base_uri: "https://api.openai.com".parse().unwrap(),
        account_id: None,
    };
    let relay = UpstreamScope {
        base_uri: "https://relay.example".parse().unwrap(),
        ..public.clone()
    };
    let unscoped = transcoder
        .encode_http_request(&req, Protocol::ChatCompletions)
        .unwrap();
    let openai = transcoder
        .encode_http_request_for_upstream(&req, &public)
        .unwrap();
    let relayed = transcoder
        .encode_http_request_for_upstream(&req, &relay)
        .unwrap();
    for encoded in [unscoped, openai, relayed] {
        let wire = wire_json(&encoded);
        assert_eq!(
            wire["messages"],
            json!([
                {"role":"developer","content":"base"},
                {"role":"developer","content":"instruction"},
                {"role":"user","content":"hi"}
            ])
        );
    }
}

#[test]
fn chat_translation_keeps_late_instructions_in_place() {
    let literal = "<system-reminder>\nThis came from the user.\n</system-reminder>";
    let payload = json!({
        "model":"gpt-5.6-sol", "max_tokens":64, "messages":[
            {"role":"user", "content":"First"},
            {"role":"assistant", "content":"Answer"},
            {"role":"system", "content":"Use different instructions now"},
            {"role":"user", "content":literal}
        ]
    });
    let transcoder = Transcoder::builder()
        .loss_policy(LossPolicy::Reject)
        .build();
    let encoded = transcoder
        .translate_http_request(request("/v1/messages", &payload), Protocol::ChatCompletions)
        .unwrap();
    let wire = wire_json(&encoded);
    assert_eq!(wire["messages"][0]["role"], "user");
    assert_eq!(wire["messages"][2]["role"], "developer");
    assert_eq!(
        wire["messages"][2]["content"],
        "Use different instructions now"
    );
    assert_eq!(
        wire["messages"][3],
        json!({"role":"user","content":literal})
    );
    assert!(encoded.reply.diagnostics().is_empty());

    let relay_inputs = json!({
        "model":"gpt-5.6-sol", "max_tokens":64, "system":"Initial rules",
        "messages":[
            {"role":"user","content":"First"},
            {"role":"assistant","content":"Answer"},
            {"role":"system","content":"New rules"},
            {"role":"user","content":"Second"}
        ]
    });
    let relay = UpstreamScope {
        protocol: Protocol::ChatCompletions,
        base_uri: "https://relay.example".parse().unwrap(),
        account_id: None,
    };
    let req = transcoder
        .decode_http_request(request("/v1/messages", &relay_inputs))
        .unwrap();
    let encoded = transcoder
        .encode_http_request_for_upstream(&req, &relay)
        .unwrap();
    let wire = wire_json(&encoded);
    assert_eq!(
        wire["messages"],
        json!([
            {"role":"developer","content":"Initial rules"},
            {"role":"user","content":"First"},
            {"role":"assistant","content":"Answer"},
            {"role":"developer","content":"New rules"},
            {"role":"user","content":"Second"}
        ])
    );
    assert!(encoded.reply.diagnostics().is_empty());
}

#[test]
fn late_instructions_keep_the_prefix_stable_across_targets() {
    let payload = json!({
        "model":"gemini-3-flash-preview","max_completion_tokens":64,"messages":[
            {"role":"system","content":"Initial rules"},
            {"role":"user","content":"First"},
            {"role":"assistant","content":"Answer"},
            {"role":"developer","content":"New rules"},
            {"role":"user","content":"Second"}
        ]
    });
    let reminder = "<system-reminder>\nNew rules\n</system-reminder>";
    for target in [Protocol::GenerateContent, Protocol::Interactions] {
        let translate = |policy| {
            Transcoder::builder()
                .loss_policy(policy)
                .build()
                .translate_http_request(request("/v1/chat/completions", &payload), target)
        };
        let encoded = translate(LossPolicy::Warn).unwrap();
        let wire = wire_json(&encoded);
        let (prefix, before, fallback) = match target {
            Protocol::GenerateContent => (
                &wire["systemInstruction"]["parts"][0]["text"],
                &wire["contents"][1]["parts"][0]["text"],
                &wire["contents"][2]["parts"][0]["text"],
            ),
            Protocol::Interactions => (
                &wire["system_instruction"],
                &wire["input"][1]["content"][0]["text"],
                &wire["input"][2]["content"][0]["text"],
            ),
            _ => unreachable!(),
        };
        assert_eq!(prefix, "Initial rules", "{target}: {wire}");
        assert_eq!(before, "Answer", "{target}: {wire}");
        assert_eq!(fallback, reminder, "{target}: {wire}");
        assert!(
            encoded
                .reply
                .diagnostics()
                .entries()
                .iter()
                .any(|diagnostic| {
                    diagnostic.kind == DiagnosticKind::Approximated
                        && diagnostic.path == "messages[3].role"
                })
        );
        let err = translate(LossPolicy::Reject).unwrap_err();
        assert!(
            matches!(err, Error::LossPolicy { message } if message.contains("messages[3].role"))
        );
    }

    let mut claude = payload;
    claude["model"] = json!("claude-sonnet-4-8");
    let encoded = Transcoder::default()
        .translate_http_request(request("/v1/chat/completions", &claude), Protocol::Messages)
        .unwrap();
    let wire = wire_json(&encoded);
    assert_eq!(wire["system"][0]["text"], "Initial rules");
    let update = wire["messages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|message| message["role"] == "system")
        .unwrap();
    assert_eq!(update["content"][0]["text"], "New rules");
}

#[test]
fn interactions_allowlist_reaches_each_other_protocol() {
    let tools = ["a", "b", "c"]
        .map(|name| json!({"type":"function","name":name,"parameters":{"type":"object"}}));
    let payload = json!({
        "model":"gemini-3-flash","input":"hello",
        "tools":tools,
        "generation_config":{
            "max_output_tokens":64,
            "tool_choice":{"allowed_tools":{"mode":"any","tools":["a","c"]}}
        }
    });
    let transcoder = Transcoder::builder()
        .loss_policy(LossPolicy::Reject)
        .build();
    let translated = |target| {
        let request = transcoder
            .translate_http_request(request("/v1/interactions", &payload), target)
            .unwrap_or_else(|error| panic!("{target}: {error}"));
        serde_json::from_slice::<Value>(request.wire.body()).unwrap()
    };

    let chat = translated(Protocol::ChatCompletions);
    assert_eq!(chat["tool_choice"], "required");
    let names: Vec<_> = chat["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|tool| tool["function"]["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["a", "c"]);

    let messages = translated(Protocol::Messages);
    assert_eq!(messages["tool_choice"]["type"], "any");
    let names: Vec<_> = messages["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|tool| tool["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["a", "c"]);

    let gemini = translated(Protocol::GenerateContent);
    assert_eq!(
        gemini["toolConfig"]["functionCallingConfig"],
        json!({"mode":"ANY","allowedFunctionNames":["a","c"]}),
    );
    let responses = translated(Protocol::Responses);
    assert_eq!(
        responses["tool_choice"],
        json!({
            "type":"allowed_tools","mode":"required",
            "tools":[{"type":"function","name":"a"},{"type":"function","name":"c"}]
        })
    );

    let mut optional = payload;
    optional["generation_config"]["tool_choice"]["allowed_tools"]["mode"] = json!("auto");
    let prepared = transcoder
        .translate_http_request(
            request("/v1/interactions", &optional),
            Protocol::GenerateContent,
        )
        .unwrap();
    let wire = wire_json(&prepared);
    assert_eq!(
        wire["toolConfig"]["functionCallingConfig"],
        json!({"mode":"VALIDATED","allowedFunctionNames":["a","c"]})
    );
    let declarations = wire["tools"][0]["functionDeclarations"].as_array().unwrap();
    let names: Vec<_> = declarations
        .iter()
        .map(|tool| tool["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["a", "b", "c"]);
}

#[test]
fn gemini_validated_mode_preserves_strict_optional_function_tools() {
    let transcoder = Transcoder::builder()
        .loss_policy(LossPolicy::Reject)
        .build();
    let input = json!({"model":"m", "max_completion_tokens":64,
        "messages":[{"role":"user","content":"hi"}],
        "tools":[{"type":"function","function":{"name":"lookup","strict":true,
            "parameters":{"type":"object","additionalProperties":false}}}]
    });
    let decoded = transcoder
        .decode_http_request(request("/v1/chat/completions", &input))
        .unwrap();
    let generate = encode_request_json(&transcoder, &decoded, Protocol::GenerateContent);
    let interactions = encode_request_json(&transcoder, &decoded, Protocol::Interactions);
    assert_eq!(
        generate["toolConfig"]["functionCallingConfig"]["mode"],
        "VALIDATED"
    );
    assert_eq!(
        interactions["generation_config"]["tool_choice"],
        "validated"
    );
    assert_eq!(interactions["store"], false);
}

#[test]
fn same_protocol_model_overrides_apply_destination_reasoning_efforts() {
    let transcoder = Transcoder::default();
    for (protocol, path, raw) in request_fixtures() {
        let effort_path = match protocol {
            Protocol::Responses => "/reasoning/effort",
            Protocol::ChatCompletions => "/reasoning_effort",
            Protocol::Messages => "/output_config/effort",
            Protocol::GenerateContent => "/generationConfig/thinkingConfig/thinkingLevel",
            Protocol::Interactions => "/generation_config/thinking_level",
            _ => unreachable!("fixture uses a built-in protocol"),
        };
        let mut decoded = transcoder.decode_http_request(request(path, &raw)).unwrap();
        "target-model".clone_into(&mut decoded.body_mut().model);
        decoded.body_mut().reasoning = Some(
            ReasoningParams::builder()
                .effort(ReasoningEffort::High)
                .build(),
        );
        let wire = encode_request_json(&transcoder, &decoded, protocol);
        assert_eq!(
            wire.pointer(effort_path),
            Some(&json!("high")),
            "{protocol}"
        );

        let mut profile = ModelCapabilities::for_protocol(protocol);
        profile.reasoning_efforts = [ReasoningEffort::Low, ReasoningEffort::Medium]
            .into_iter()
            .collect();
        decoded.context_mut().set_model_capabilities(Some(profile));
        let wire = encode_request_json(&transcoder, &decoded, protocol);
        assert_eq!(
            wire.pointer(effort_path),
            Some(&json!("medium")),
            "{protocol}"
        );
        assert!(
            decoded
                .context()
                .unwrap()
                .diagnostics()
                .entries()
                .iter()
                .any(|entry| {
                    entry.path == "reasoning.effort" && entry.kind == DiagnosticKind::Approximated
                })
        );
    }
}

#[test]
fn strict_translation_rejects_turning_off_into_an_active_reasoning_effort() {
    let transcoder = Transcoder::builder()
        .loss_policy(LossPolicy::Reject)
        .build();
    let raw = json!({"model":"m","max_completion_tokens":64,"reasoning_effort":"none",
        "messages":[{"role":"user","content":"hello"}]
    });
    for target in [
        Protocol::Responses,
        Protocol::GenerateContent,
        Protocol::Interactions,
    ] {
        let mut decoded = transcoder
            .decode_http_request(request("/v1/chat/completions", &raw))
            .unwrap();
        let mut profile = ModelCapabilities::for_protocol(target);
        profile.reasoning_efforts.insert(ReasoningEffort::Low);
        decoded.context_mut().set_model_capabilities(Some(profile));
        assert!(
            matches!(transcoder.encode_request(&decoded, target), Err(Error::LossPolicy { message })
            if message.contains("reasoning.effort") && message.contains("none") && message.contains("low"))
        );
    }
}

#[test]
fn chat_reasoning_history_repair_is_a_backend_capability() {
    let transcoder = Transcoder::default();
    let decoded = transcoder.decode_http_request(request("/v1/chat/completions", &json!({
        "model":"m", "reasoning_effort":"high", "messages":[
            {"role":"user","content":"hi"},
            {"role":"assistant","tool_calls":[{"type":"function","id":"call_1",
                "function":{"name":"lookup","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"call_1","content":"done"}
        ], "tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}]
    }))).unwrap();
    let wire = encode_request_json(&transcoder, &decoded, Protocol::ChatCompletions);
    assert!(wire["messages"][1].get("reasoning_content").is_none());
    let backend = Transcoder::builder().chat_reasoning_history(true).build();
    let wire = encode_request_json(&backend, &decoded, Protocol::ChatCompletions);
    assert_eq!(wire["messages"][1]["reasoning_content"], " ");
}

#[test]
fn required_tool_choice_fails_after_filtering_unavailable_tools() {
    let responses = json!({
        "model":"m","input":"hi","max_output_tokens":64,
        "tools":[{"type":"function","name":"known","parameters":{"type":"object"}}],
        "tool_choice":{"type":"allowed_tools","mode":"required","tools":[{"type":"function","name":"unknown"}]}
    });
    let hosted = json!({
        "model":"m","input":"hi","max_output_tokens":64,
        "tools":[{"type":"web_search_preview"}],
        "tool_choice":{"type":"allowed_tools","mode":"required","tools":[{"type":"web_search_preview"}]}
    });
    let mut different_kind = responses.clone();
    different_kind["tool_choice"]["tools"] = json!([{"type":"mcp","name":"known"}]);
    let gemini = json!({
        "contents":[{"role":"user","parts":[{"text":"hi"}]}],
        "tools":[{"functionDeclarations":[{"name":"known","parametersJsonSchema":{"type":"object"}}]}],
        "toolConfig":{"functionCallingConfig":{"mode":"ANY","allowedFunctionNames":["unknown"]}},
        "generationConfig":{"maxOutputTokens":64}
    });
    let transcoder = Transcoder::default();
    for (path, payload, target) in [
        ("/v1/responses", &responses, Protocol::ChatCompletions),
        ("/v1/responses", &responses, Protocol::Messages),
        ("/v1/responses", &different_kind, Protocol::ChatCompletions),
        ("/v1/responses", &hosted, Protocol::ChatCompletions),
        (
            "/v1beta/models/m:generateContent",
            &gemini,
            Protocol::Messages,
        ),
    ] {
        let error = transcoder
            .translate_http_request(request(path, payload), target)
            .unwrap_err();
        assert!(
            matches!(error, Error::InvalidRequest { message, .. } if message.contains("no callable tools"))
        );
    }
    let native_search = transcoder
        .translate_http_request(request("/v1/responses", &hosted), Protocol::Messages)
        .unwrap();
    let wire = wire_json(&native_search);
    assert_eq!(wire["tool_choice"]["type"], "any");
    assert_eq!(wire["tools"][0]["name"], "web_search");
}

#[test]
fn route_manifest_allows_disabling_tools_on_a_toolless_route() {
    let transcoder = Transcoder::default();
    let mut decoded = transcoder
        .decode_http_request(request(
            "/v1/chat/completions",
            &json!({
                "model":"gpt-5.6",
                "messages":[{"role":"user","content":"hi"}],
                "tool_choice":"none"
            }),
        ))
        .unwrap();
    decoded
        .context_mut()
        .set_route_capabilities(Some(RouteCapabilities::default()));
    let wire = encode_request_json(&transcoder, &decoded, Protocol::ChatCompletions);
    assert_eq!(wire["tool_choice"], "none");
}

#[test]
fn route_manifest_controls_strict_structured_output() {
    let transcoder = Transcoder::default();
    let mut request = transcoder.decode_http_request(request("/v1/responses", &json!({
        "model":"m","input":"hello","text":{"format":{"type":"json_schema","name":"test","schema":{},"strict":true}}
    }))).unwrap();
    request
        .context_mut()
        .set_route_capabilities(Some(RouteCapabilities::default()));
    assert!(
        transcoder
            .encode_http_request(&request, Protocol::Responses)
            .unwrap_err()
            .to_string()
            .contains("output_format.strict")
    );

    request.context_mut().set_route_capabilities(Some(
        RouteCapabilities::builder().strict_output(true).build(),
    ));
    let wire = encode_request_json(&transcoder, &request, Protocol::Responses);
    assert_eq!(wire["text"]["format"]["strict"], true);
}

#[test]
fn reencoding_never_keeps_edited_system_text_for_any_protocol() {
    let cases = [
        (
            "/v1/chat/completions",
            Protocol::ChatCompletions,
            json!({"model":"m","messages":[
                {"role":"system","content":"secret A"},
                {"role":"developer","content":"secret B"},
                {"role":"user","content":"hi"}]}),
        ),
        (
            "/v1/messages",
            Protocol::Messages,
            json!({"model":"m","max_tokens":8,"system":"secret A",
                "messages":[{"role":"user","content":"hi"}]}),
        ),
        (
            "/v1/responses",
            Protocol::Responses,
            json!({"model":"m","instructions":"secret A","input":[
                {"type":"message","role":"developer","content":"secret B"},
                {"type":"message","role":"user","content":"hi"}]}),
        ),
        (
            "/v1/responses",
            Protocol::Responses,
            json!({"model":"m","input":[
                {"type":"message","role":"system","content":"secret A"},
                {"type":"message","role":"user","content":"hi"}]}),
        ),
        (
            "/v1beta/models/m:generateContent",
            Protocol::GenerateContent,
            json!({"systemInstruction":{"parts":[{"text":"secret A"}]},
                "contents":[{"role":"user","parts":[{"text":"hi"}]}]}),
        ),
    ];
    let transcoder = Transcoder::default();
    for (path, protocol, input) in cases {
        let mut decoded = transcoder
            .decode_http_request(request(path, &input))
            .expect("request decodes");
        decoded.body_mut().visit_blocks_mut(|block| {
            if let ContentBlock::Text { text, .. } = block {
                *text = text.replace("secret", "masked");
            }
        });
        let encoded = transcoder
            .encode_http_request(&decoded, protocol)
            .expect("request encodes");
        let body = String::from_utf8(encoded.wire.into_body().to_vec()).expect("utf-8");
        assert!(
            !body.contains("secret"),
            "{protocol}: edited text leaked: {body}"
        );
    }
}
