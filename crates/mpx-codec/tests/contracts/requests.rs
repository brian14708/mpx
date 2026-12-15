use crate::test_support::wire_json;
use http::header;
use mpx_codec::{
    Endpoint, Error, LossPolicy, ModelResponseBody, Operation, RequestExt as _, ResponseLimits,
    RouteMatcher, Transcoder, UpstreamScope,
};
use mpx_model::{Block, DiagnosticKind, Message, Protocol, Role, capability::RouteCapabilities};
use serde_json::{Value, json};

use super::{encode_request_json, request, strict_transcoder};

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
        assert_eq!(endpoint.operation(), Operation::Generate);
        assert_eq!(transcoder.classify(&parts), Some(endpoint));
    }

    let deployment = "/openai/deployments/my-model/chat/completions?api-version=2024-10-21";
    assert_eq!(
        transcoder.classify(&request(deployment, &json!({})).into_parts().0),
        None
    );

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
fn endpoint_serialization_preserves_operation_specific_fields() {
    let count = Endpoint::CountTokens {
        protocol: Protocol::GenerateContent,
        model_from_path: Some("gemini".into()),
    };
    assert_eq!(
        json!(count),
        json!({
            "operation": "count_tokens",
            "parameters": {"protocol": "generate_content", "model_from_path": "gemini"}
        })
    );
    assert_eq!(
        json!(Endpoint::ResponsesCompaction),
        json!({"operation":"responses_compaction"})
    );
    for endpoint in [
        count.clone(),
        Endpoint::from(Protocol::Messages).with_stream(true),
        Endpoint::passthrough(Protocol::Messages).with_stream(true),
        Endpoint::ResponsesCompaction,
        Endpoint::ListModels {
            protocol: Protocol::GenerateContent,
        },
        Endpoint::GetModel {
            protocol: Protocol::Responses,
            id: "one".into(),
        },
    ] {
        let value = serde_json::to_value(&endpoint).unwrap();
        assert_eq!(serde_json::from_value::<Endpoint>(value).unwrap(), endpoint);
    }
    assert!(!count.with_stream(true).stream());
    assert!(!Endpoint::ResponsesCompaction.with_stream(true).stream());
}

#[test]
fn endpoint_deserialization_rejects_conflicting_or_incomplete_parameters() {
    for invalid in [
        json!({"operation":"passthrough","parameters":{"protocol":"messages","target":{"path":"/files"}}}),
        json!({"operation":"count_tokens","parameters":{"protocol":"messages","stream":true}}),
        json!({"operation":"responses_compaction","parameters":{"protocol":"messages"}}),
        json!({"operation":"responses_compaction","stream":true}),
        json!({"operation":"get_model","parameters":{"protocol":"responses"}}),
        json!({"protocol":"messages"}),
    ] {
        assert!(
            serde_json::from_value::<Endpoint>(invalid.clone()).is_err(),
            "{invalid}"
        );
    }
}

#[test]
fn a_configured_route_overrides_a_builtin_unless_an_endpoint_is_explicit() {
    let path = "/v1/messages";
    let (mut parts, _) = request(path, &json!({})).into_parts();
    let configured = Transcoder::builder()
        .routes(vec![RouteMatcher::alias(path, Protocol::Responses)])
        .build();
    assert_eq!(
        Transcoder::default().detect(&parts),
        Some(Protocol::Messages.into())
    );
    assert_eq!(configured.detect(&parts), Some(Protocol::Responses.into()));
    let selected = Endpoint::count_tokens(Protocol::GenerateContent);
    parts.extensions.insert(selected.clone());
    assert_eq!(configured.detect(&parts), Some(selected));
}

#[test]
fn local_discovery_only_reconciles_common_session_headers() {
    let transcoder = Transcoder::default();
    let (mut parts, ()) = http::Request::get("/v1/models")
        .header("session-id", "provider-only")
        .header("x-session-id", "shared")
        .body(())
        .unwrap()
        .into_parts();
    let request = transcoder.decode_request_head(parts.clone()).unwrap();
    assert_eq!(request.body().session_id.as_deref(), Some("shared"));
    parts
        .headers
        .insert("x-session-affinity", "other".parse().unwrap());
    assert!(matches!(
        transcoder.decode_request_head(parts),
        Err(Error::InvalidRequest {
            protocol: Some(Protocol::ChatCompletions),
            ..
        })
    ));
}

#[test]
fn count_replies_inherit_limits_and_only_accept_counts_or_errors() {
    let transcoder = Transcoder::builder()
        .max_response_bytes(8192)
        .max_sse_event_bytes(512)
        .build();
    let limits = ResponseLimits {
        max_response_bytes: 8192,
        max_sse_event_bytes: 512,
    };
    assert_eq!(transcoder.response_limits(), limits);
    let decoded = transcoder
        .decode_json_request(request(
            "/v1/responses/input_tokens",
            &json!({"model":"m", "input":"hi", "stream":true}),
        ))
        .unwrap();
    let attempt = transcoder
        .encode_request(&decoded, Protocol::Responses)
        .unwrap();
    assert_eq!(attempt.reply.response_limits(), limits);
    assert!(matches!(
        attempt.reply.response_stream_decoder(),
        Err(Error::InvalidRequest { .. })
    ));
    let reply = http::Response::new(ModelResponseBody::Complete(mpx_model::ModelResponse::text(
        "hi",
    )));
    assert!(matches!(
        attempt.reply.encode_reply(reply),
        Err(Error::InvalidRequest { .. })
    ));
    let error = mpx_model::ApiError::new(mpx_model::ApiErrorKind::RateLimit, "busy");
    let encoded = attempt
        .reply
        .encode_reply(http::Response::new(ModelResponseBody::Error(error)))
        .unwrap();
    assert_eq!(encoded.status(), http::StatusCode::TOO_MANY_REQUESTS);
}

#[test]
fn responses_compaction_is_buffered_generation_with_optional_input() {
    let transcoder = strict_transcoder();
    let path = "/proxy/v1/responses/compact";
    let input = json!({"model":null,"previous_response_id":"resp_prior"});
    let decoded = transcoder
        .decode_json_request(request(path, &input))
        .unwrap();
    let endpoint = decoded.context().unwrap().endpoint().unwrap();
    assert_eq!(endpoint.operation(), Operation::Generate);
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
        transcoder.decode_json_request(request(path, &json!({"model":"m","stream":true}))),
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
        .body(json!({"model":"claude","messages":[{"role":"user","content":"hello"}]}).to_string())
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
        .decode_json_request(request)
        .expect("request decodes");
    let encoded = transcoder
        .encode_request(&request, Protocol::Messages)
        .expect("missing max_tokens is synthesized");
    assert!(!diagnostics.is_empty());
    assert_eq!(encoded.wire.headers()[header::USER_AGENT], "test-agent");
    assert!(!encoded.wire.headers().contains_key(header::AUTHORIZATION));
    let value = wire_json(&encoded);
    assert_eq!(value["max_tokens"], 64);

    let transcoder = strict_transcoder();
    let request = transcoder
        .decode_json_request(
            http::Request::post("/v1/chat/completions")
                .body(br#"{"model":"gpt","messages":[]}"#)
                .expect("request is valid"),
        )
        .expect("request decodes");
    let error = transcoder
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

#[test]
fn supported_request_fields_survive_every_protocol_pair() {
    let fixtures = request_fixtures();
    let transcoder = strict_transcoder();
    for (origin, path, fixture) in &fixtures {
        let decoded = transcoder
            .decode_json_request(request(path, fixture))
            .expect("fixture decodes");
        let canonical = decoded.body();
        assert_eq!(canonical.model, "m");
        assert!(canonical.messages[0].role.is(Role::System));
        assert_eq!(canonical.messages[0].content, [Block::text("Be concise")]);
        assert_eq!(
            canonical.messages[1..],
            [
                Message::text(Role::User, "First question"),
                Message::text(
                    if *origin == Protocol::GenerateContent {
                        mpx_model::EnumToken::with_text(Role::Assistant, "model")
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
                .encode_request(&decoded, *target)
                .unwrap_or_else(|error| panic!("{origin} to {target}: {error}"));
            let (parts, body) = encoded.wire.into_parts();
            let wire: Value = serde_json::from_str(body.get()).expect("translated body is JSON");
            if origin == target {
                let actual = transcoder
                    .decode_json_request(request(target_path, &wire))
                    .expect("translated request decodes");
                assert_eq!(
                    super::semantic_model(actual.body()),
                    super::semantic_model(canonical)
                );
                continue;
            }
            let (messages, instruction, budget, temperature) = match target {
                Protocol::ChatCompletions => {
                    assert!(wire.get("max_tokens").is_none(), "{origin} to {target}");
                    (
                        &wire["messages"],
                        &wire["messages"][0]["content"],
                        &wire["max_completion_tokens"],
                        &wire["temperature"],
                    )
                }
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
            Protocol::Messages => &message["content"][0]["text"],
            Protocol::Responses => {
                let part = &message["content"][0];
                let kind = if index == 1 {
                    "output_text"
                } else {
                    "input_text"
                };
                assert_eq!(part["type"], kind, "{origin} to {target}");
                &part["text"]
            }
            Protocol::GenerateContent => &message["parts"][0]["text"],
            Protocol::Interactions => unreachable!("handled above"),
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
            .decode_json_request(request(path, &fixture))
            .expect("history decodes");
        let encoded = transcoder
            .encode_request(&decoded, protocol)
            .expect("history replays");
        let wire: Value =
            serde_json::from_str(encoded.wire.body().get()).expect("re-encoded request is JSON");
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
    let transcoder = strict_transcoder();
    let request = transcoder
        .decode_json_request(request(
            "/v1/chat/completions",
            &json!({
                "model":"m","max_completion_tokens":100,"messages":[{"role":"user","content":"hi"},
                {"role":"tool","tool_call_id":"missing","content":"orphan"}]
            }),
        ))
        .unwrap();
    let error = transcoder
        .encode_request(&request, Protocol::Messages)
        .unwrap_err();
    assert!(error.to_string().contains("orphan tool result"));
    let diagnostics = request.context().unwrap().diagnostics();
    assert!(!diagnostics.is_empty());
}

#[test]
fn chat_translation_preserves_leading_developer_turns() {
    let transcoder = strict_transcoder();
    let req = transcoder.decode_json_request(request("/v1/responses", &json!({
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
        .encode_request(&req, Protocol::ChatCompletions)
        .unwrap();
    let openai = transcoder
        .encode_request_for_upstream(&req, &public)
        .unwrap();
    let relayed = transcoder
        .encode_request_for_upstream(&req, &relay)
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
    let transcoder = strict_transcoder();
    let encoded = crate::test_support::prepare(
        &transcoder,
        request("/v1/messages", &payload),
        Protocol::ChatCompletions,
    )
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
        .decode_json_request(request("/v1/messages", &relay_inputs))
        .unwrap();
    let encoded = transcoder
        .encode_request_for_upstream(&req, &relay)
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
            crate::test_support::prepare(
                &Transcoder::builder().loss_policy(policy).build(),
                request("/v1/chat/completions", &payload),
                target,
            )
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
    let encoded = crate::test_support::prepare(
        &Transcoder::default(),
        request("/v1/chat/completions", &claude),
        Protocol::Messages,
    )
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
    let transcoder = strict_transcoder();
    let translated = |target| {
        let request = crate::test_support::prepare(
            &transcoder,
            request("/v1/interactions", &payload),
            target,
        )
        .unwrap_or_else(|error| panic!("{target}: {error}"));
        serde_json::from_str::<Value>(request.wire.body().get()).unwrap()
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
    let prepared = crate::test_support::prepare(
        &transcoder,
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
fn mixed_strict_functions_require_enforcement_only_for_eligible_tools() {
    let input = json!({"model":"m","max_completion_tokens":64,
    "messages":[{"role":"user","content":"hi"}],
    "tools":[
        {"type":"function","function":{"name":"a","strict":true,"parameters":{"type":"object","additionalProperties":false}}},
        {"type":"function","function":{"name":"b","strict":false,"parameters":{"type":"object"}}}
    ]});
    for target in [Protocol::GenerateContent, Protocol::Interactions] {
        for t in [Transcoder::default(), strict_transcoder()] {
            let mut req = t
                .decode_json_request(request("/v1/chat/completions", &input))
                .unwrap();
            assert!(matches!(t.encode_request(&req,target),
                Err(Error::InvalidRequest {message,..}) if message.contains("strict")));
            req.body_mut().tool_choice = Some(
                mpx_model::ToolChoice::AllowedFunctions {
                    names: vec!["a".to_owned()],
                    required: false,
                }
                .into(),
            );
            let wire = encode_request_json(&t, &req, target);
            if target == Protocol::GenerateContent {
                assert_eq!(
                    wire["toolConfig"]["functionCallingConfig"]["mode"],
                    "VALIDATED"
                );
            } else {
                assert_eq!(
                    wire["generation_config"]["tool_choice"]["allowed_tools"]["mode"],
                    "validated"
                );
            }
            req.body_mut().tool_choice = Some(mpx_model::ToolChoice::None.into());
            assert!(t.encode_request(&req, target).is_ok());

            req.body_mut().tool_choice = Some(mpx_model::ToolChoice::Named("a".into()).into());
            if target == Protocol::GenerateContent {
                let wire = encode_request_json(&t, &req, target);
                assert_eq!(wire["toolConfig"]["functionCallingConfig"]["mode"], "ANY");
            } else {
                assert!(matches!(t.encode_request(&req, target),
                    Err(Error::InvalidRequest {message, ..}) if message.contains("strict")));
            }
        }
    }
}

#[test]
fn gemini_validated_mode_preserves_strict_optional_function_tools() {
    let transcoder = strict_transcoder();
    let input = json!({"model":"m", "max_completion_tokens":64,
        "messages":[{"role":"user","content":"hi"}],
        "tools":[{"type":"function","function":{"name":"lookup","strict":true,
            "parameters":{"type":"object","additionalProperties":false}}}]
    });
    let decoded = transcoder
        .decode_json_request(request("/v1/chat/completions", &input))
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
fn chat_reasoning_history_repair_is_a_backend_capability() {
    let transcoder = Transcoder::default();
    let decoded = transcoder.decode_json_request(request("/v1/chat/completions", &json!({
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
fn chat_skips_reasoning_history_repair_when_no_supported_effort_exists() {
    use mpx_model::capability::{ModelCapabilities, ReasoningEfforts};

    let transcoder = Transcoder::builder().chat_reasoning_history(true).build();
    let input = json!({"model":"client-model", "reasoning":{"effort":"future_level"},
        "input":[
            {"role":"user","content":"hi"},
            {"type":"function_call","call_id":"a","name":"lookup","arguments":"{}"},
            {"type":"function_call_output","call_id":"a","output":"done"}
        ],"tools":[{"type":"function","name":"lookup","parameters":{"type":"object"}}]});
    let mut decoded = transcoder
        .decode_json_request(request("/v1/responses", &input))
        .unwrap();
    let target = Protocol::ChatCompletions;
    let mut capabilities = ModelCapabilities::for_protocol(target);
    capabilities.reasoning_efforts = ReasoningEfforts::EMPTY;
    decoded.context_mut().set_model_capabilities(capabilities);
    let wire = encode_request_json(&transcoder, &decoded, target);
    assert!(wire.get("reasoning_effort").is_none());
    assert!(wire["messages"][1].get("tool_calls").is_some());
    assert!(wire["messages"][1].get("reasoning_content").is_none());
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
        let error =
            crate::test_support::prepare(&transcoder, request(path, payload), target).unwrap_err();
        assert!(
            matches!(error, Error::InvalidRequest { message, .. } if message.contains("no callable tools"))
        );
    }
    let native_search = crate::test_support::prepare(
        &transcoder,
        request("/v1/responses", &hosted),
        Protocol::Messages,
    )
    .unwrap();
    let wire = wire_json(&native_search);
    assert_eq!(wire["tool_choice"]["type"], "any");
    assert_eq!(wire["tools"][0]["name"], "web_search");
}

#[test]
fn route_manifest_allows_disabling_tools_on_a_toolless_route() {
    let transcoder = Transcoder::default();
    let mut decoded = transcoder
        .decode_json_request(request(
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
        .set_route_capabilities(RouteCapabilities::default());
    let wire = encode_request_json(&transcoder, &decoded, Protocol::ChatCompletions);
    assert_eq!(wire["tool_choice"], "none");
}

#[test]
fn route_manifest_controls_strict_structured_output() {
    let transcoder = Transcoder::default();
    let mut request = transcoder.decode_json_request(request("/v1/responses", &json!({
        "model":"m","input":"hello","max_output_tokens":64,
        "text":{"format":{"type":"json_schema","name":"test","schema":{"type":"object"},"strict":true}}
    }))).unwrap();
    let implicit = [
        (
            Protocol::GenerateContent,
            "/generationConfig/responseJsonSchema",
        ),
        (Protocol::Interactions, "/response_format/schema"),
        (Protocol::Messages, "/output_config/format/schema"),
    ];
    let chat = encode_request_json(&transcoder, &request, Protocol::ChatCompletions);
    assert_eq!(chat["response_format"]["json_schema"]["strict"], true);
    for (target, _) in implicit {
        assert!(matches!(transcoder.encode_request(&request, target),
            Err(Error::InvalidRequest { message, .. }) if message.contains("output_format.strict")));
    }
    request
        .context_mut()
        .set_route_capabilities(RouteCapabilities::default());
    assert!(
        transcoder
            .encode_request(&request, Protocol::Responses)
            .unwrap_err()
            .to_string()
            .contains("output_format.strict")
    );

    request
        .context_mut()
        .set_route_capabilities(RouteCapabilities::builder().strict_output(true).build());
    let wire = encode_request_json(&transcoder, &request, Protocol::Responses);
    assert_eq!(wire["text"]["format"]["strict"], true);
    let strict = strict_transcoder();
    for (target, path) in implicit {
        let wire = encode_request_json(&strict, &request, target);
        assert_eq!(wire.pointer(path), Some(&json!({"type":"object"})));
    }
    request.body_mut().output_format.as_mut().unwrap().schema = Some(Value::Null);
    assert!(
        matches!(transcoder.encode_request(&request, Protocol::Responses),
        Err(Error::InvalidRequest { message, .. }) if message.contains("requires a JSON schema"))
    );

    request.context_mut().set_route_capabilities(None);
    let format = request.body_mut().output_format.as_mut().unwrap();
    format.schema = Some(json!({"type":"object"}));
    format.strict = Some(false);
    let target = Protocol::GenerateContent;
    let wire = encode_request_json(&transcoder, &request, target);
    assert_eq!(
        wire["generationConfig"]["responseJsonSchema"]["type"],
        "object"
    );
    assert!(matches!(strict.encode_request(&request, target),
        Err(Error::LossPolicy { message }) if message.contains("output_format.strict")));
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
            .decode_json_request(request(path, &input))
            .expect("request decodes");
        decoded.body_mut().visit_blocks_mut(|block| {
            if let mpx_model::BlockMut::Text(part) = block {
                part.edit_clearing_spans(|text| *text = text.replace("secret", "masked"));
            }
        });
        let encoded = transcoder
            .encode_request(&decoded, protocol)
            .expect("request encodes");
        let body = encoded.wire.body().get();
        assert!(
            !body.contains("secret"),
            "{protocol}: edited text leaked: {body}"
        );
    }
}

#[test]
fn restrict_functions_even_with_extra_tool_settings() {
    let t = Transcoder::default();
    let functions =
        ["one", "two"].map(|name| json!({"name":name,"parametersJsonSchema":{"type":"object"}}));
    let mut gemini = json!({
        "contents":[{"role":"user","parts":[{"text":"hi"}]}],
        "tools":[{"functionDeclarations":functions}],
        "toolConfig":{"includeServerSideToolInvocations":true,
            "functionCallingConfig":{"mode":"VALIDATED","allowedFunctionNames":["one"],"extra":true}}
    });
    let mut interactions = json!({
        "model":"m","input":"hi",
        "tools":[{"type":"function","name":"one"},{"type":"function","name":"two"}],
        "generation_config":{"tool_choice":{"allowed_tools":{"mode":"validated","tools":["one"],"extra":true}}}
    });
    for (mode, expected) in [("validated", "auto"), ("any", "required")] {
        gemini["toolConfig"]["functionCallingConfig"]["mode"] = json!(mode.to_uppercase());
        interactions["generation_config"]["tool_choice"]["allowed_tools"]["mode"] = json!(mode);
        for (path, protocol, input, pointer) in [
            (
                "/v1beta/models/m:generateContent",
                Protocol::GenerateContent,
                &gemini,
                "/toolConfig",
            ),
            (
                "/v1/interactions",
                Protocol::Interactions,
                &interactions,
                "/generation_config/tool_choice",
            ),
        ] {
            let req = super::decode_request_json(&t, path, input);
            let chat = encode_request_json(&t, &req, Protocol::ChatCompletions);
            assert_eq!(chat["tool_choice"], expected);
            assert_eq!(chat["tools"].as_array().unwrap().len(), 1);
            assert_eq!(chat["tools"][0]["function"]["name"], "one");
            if mode == "validated" {
                assert_eq!(chat["tools"][0]["function"]["strict"], true);
            }
            let native = encode_request_json(&strict_transcoder(), &req, protocol);
            assert_eq!(native.pointer(pointer), input.pointer(pointer));
        }
    }
    interactions["generation_config"]["tool_choice"]["allowed_tools"]["tools"] =
        json!([{"future_tool":"one"}]);
    let req = super::decode_request_json(&t, "/v1/interactions", &interactions);
    assert!(matches!(
        t.encode_request(&req, Protocol::ChatCompletions),
        Err(Error::InvalidRequest { .. })
    ));
}

#[test]
fn responses_null_fields_do_not_create_ids_namespaces_or_reasoning_seals() {
    let t = strict_transcoder();
    let url = "https://example.org/photo.png";
    let image = super::decode_request_json(
        &t,
        "/v1/responses",
        &json!({
            "model":"m","input":[{"role":"user","content":[{"type":"input_image","image_url":url,"file_id":null}]}]
        }),
    );
    let chat = encode_request_json(&t, &image, Protocol::ChatCompletions);
    assert_eq!(chat["messages"][0]["content"][0]["image_url"]["url"], url);
    let req = super::decode_request_json(
        &t,
        "/v1/responses",
        &json!({"model":"m","input":[
            {"type":"reasoning","encrypted_content":null,"summary":[]},
            {"type":"function_call","namespace":null,"call_id":"c","name":"f","arguments":"{}"},
            {"type":"function_call_output","call_id":"c","output":"done"}
        ]}),
    );
    let [Block::Reasoning(reasoning), Block::ToolCall(call)] = &req.body().messages[0].content[..]
    else {
        panic!("expected reasoning followed by a function call")
    };
    assert!(reasoning.seal().is_none());
    assert!(call.name.namespace.is_none());
}

#[test]
fn later_input_tool_declarations_survive_translation() {
    let t = strict_transcoder();
    let request = super::decode_request_json(
        &t,
        "/v1/responses",
        &json!({"model":"m","input":[
            {"role":"user","content":"hello"},
            {"type":"additional_tools","tools":[{"type":"function","name":"weather","parameters":{"type":"object"}}]},
            {"role":"user","content":"weather?"}
        ]}),
    );
    let chat = encode_request_json(&t, &request, Protocol::ChatCompletions);
    assert_eq!(chat["tools"][0]["function"]["name"], "weather");
    let native = encode_request_json(&t, &request, Protocol::Responses);
    assert_eq!(native["input"][1]["type"], "additional_tools");
}
