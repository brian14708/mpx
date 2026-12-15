//! Request controls are preserved according to model identity and each wire dialect.

use mpx_codec::{Error, RequestExt as _, Transcoder};
use mpx_model::{
    DiagnosticKind, DiagnosticSeverity, DiagnosticStage, EnumToken, ModelRequest, Protocol,
    ReasoningDisplay,
    ReasoningEffort::{High, Low, Max, Medium, Minimal, Off, XHigh},
    ServiceTier,
    capability::{ModelCapabilities, ModelMatch, ReasoningEfforts},
};
use rstest::rstest;
use serde_json::{Value, json};

use super::{decode_request_json as decode, encode_request_json, strict_transcoder, wire_fixture};

const fn profile(protocol: Protocol, model_match: ModelMatch) -> ModelCapabilities {
    let mut profile = ModelCapabilities::for_protocol(protocol);
    profile.model_match = model_match;
    profile.sampling = false;
    profile
}

fn low_only(protocol: Protocol, model_match: ModelMatch) -> ModelCapabilities {
    let mut profile = profile(protocol, model_match);
    profile.reasoning_efforts = [Low].into();
    profile
}

#[track_caller]
fn assert_effort_loss(
    request: &http::Request<ModelRequest>,
    target: Protocol,
    kind: DiagnosticKind,
) {
    let entries = request.context().unwrap().diagnostics().entries();
    assert_eq!(entries.len(), 1, "{entries:?}");
    assert_eq!(entries[0].protocol, target);
    assert_eq!(entries[0].stage, DiagnosticStage::UpstreamRequestEncode);
    assert_eq!(entries[0].severity, DiagnosticSeverity::Warning);
    assert_eq!(entries[0].path, "reasoning.effort");
    assert_eq!(entries[0].kind, kind);
}

#[rstest]
#[case(Protocol::Messages, "/max_tokens")]
#[case(Protocol::ChatCompletions, "/max_completion_tokens")]
#[case(Protocol::Responses, "/max_output_tokens")]
#[case(Protocol::GenerateContent, "/generationConfig/maxOutputTokens")]
#[case(Protocol::Interactions, "/generation_config/max_output_tokens")]
fn output_ceiling_is_attempt_local_and_respects_loss_policy(
    #[case] target: Protocol,
    #[case] path: &str,
) {
    let warn = Transcoder::default();
    let strict = strict_transcoder();
    let input =
        json!({"model":"large","messages":[{"role":"user","content":"hi"}],"max_tokens":8192});
    let mut request = decode(&warn, "/v1/messages", &input);
    request.body_mut().model = "small".into();
    let mut limit = ModelCapabilities::for_protocol(target);
    for relation in [ModelMatch::Different, ModelMatch::Unknown] {
        limit.model_match = relation;
        limit.max_output_tokens = Some(1024);
        request.context_mut().set_model_capabilities(limit.clone());
        let wire = encode_request_json(&warn, &request, target);
        assert_eq!(wire.pointer(path), Some(&json!(1024)));
        assert_eq!(request.body().sampling.max_output_tokens, Some(8192));
        assert!(
            request
                .context()
                .unwrap()
                .diagnostics()
                .entries()
                .iter()
                .any(|d| d.path == "max_output_tokens"
                    && d.kind == DiagnosticKind::Approximated
                    && d.protocol == target)
        );
        assert!(
            matches!(strict.encode_request(&request, target),Err(Error::LossPolicy { message }) if message.contains("max_output_tokens"))
        );
    }
    for (relation, ceiling) in [
        (ModelMatch::Equivalent, Some(1024)),
        (ModelMatch::Different, None),
    ] {
        limit.model_match = relation;
        limit.max_output_tokens = ceiling;
        request.context_mut().set_model_capabilities(limit.clone());
        let wire = encode_request_json(&warn, &request, target);
        assert_eq!(wire.pointer(path), Some(&json!(8192)));
    }
}

#[test]
fn configured_messages_fallback_obeys_model_ceiling_only_on_reroute() {
    let t = Transcoder::builder().default_max_tokens(4096).build();
    let mut req = decode(&t, "/v1/responses", &json!({"model":"m","input":"hi"}));
    let mut model = ModelCapabilities::for_protocol(Protocol::Messages);
    model.max_output_tokens = Some(1024);
    for (relation, expected) in [
        (ModelMatch::Different, 1024),
        (ModelMatch::Equivalent, 4096),
    ] {
        model.model_match = relation;
        req.context_mut().set_model_capabilities(model.clone());
        let wire = encode_request_json(&t, &req, Protocol::Messages);
        assert_eq!(wire["max_tokens"], expected);
        assert_eq!(req.body().sampling.max_output_tokens, None);
    }
}

#[test]
fn stored_requests_keep_their_origin_without_http_extensions() {
    let transcoder = Transcoder::default();
    let input = json!({"model":"m","max_tokens":64,
        "thinking":{"type":"between_tools"},"messages":[{"role":"user","content":"hi"}]});
    let decoded = decode(&transcoder, "/v1/messages", &input);
    let stored = serde_json::to_vec(decoded.body()).unwrap();
    let mut restored = http::Request::new(serde_json::from_slice::<ModelRequest>(&stored).unwrap());
    restored
        .context_mut()
        .set_model_capabilities(profile(Protocol::Messages, ModelMatch::Equivalent));
    let native = encode_request_json(&transcoder, &restored, Protocol::Messages);
    assert_eq!(native["thinking"], input["thinking"]);

    let translated = encode_request_json(&transcoder, &restored, Protocol::Responses);
    assert_eq!(translated["store"], false);
}

#[test]
fn stored_continuation_cannot_move_to_another_protocol() {
    let transcoder = Transcoder::default();
    let input = json!({"model":"m","previous_response_id":"r1","input":"hi"});
    let decoded = decode(&transcoder, "/v1/responses", &input);
    let mut restored = http::Request::new(decoded.into_body());
    restored
        .context_mut()
        .set_model_capabilities(profile(Protocol::Interactions, ModelMatch::Equivalent));
    assert!(matches!(
        transcoder.encode_request(&restored, Protocol::Interactions),
        Err(Error::InvalidRequest { message, .. }) if message.contains("continuation")
    ));
    let native = encode_request_json(&transcoder, &restored, Protocol::Responses);
    assert_eq!(native["previous_response_id"], "r1");
}

#[rstest]
#[case(Protocol::Responses, "/v1/responses", "previous_response_id")]
#[case(Protocol::Interactions, "/v1/interactions", "previous_interaction_id")]
fn changing_the_previous_response_preserves_the_current_storage_choice(
    #[case] protocol: Protocol,
    #[case] path: &str,
    #[case] field: &str,
    #[values(true, false)] store: bool,
) {
    let transcoder = Transcoder::default();
    let input = json!({"model":"m", field:"prior", "input":"hi", "store":store});
    let mut request = decode(&transcoder, path, &input);
    assert_eq!(
        request.body().previous_response_id.as_ref().unwrap(),
        "prior"
    );
    let original = request.body_mut().previous_response_id.take().unwrap();
    let detached = encode_request_json(&transcoder, &request, protocol);
    assert!(detached.get(field).is_none());
    assert_eq!(detached["store"], store);
    request.body_mut().previous_response_id = Some(original);
    let restored = encode_request_json(&transcoder, &request, protocol);
    assert_eq!(restored[field], "prior");
    assert_eq!(restored["store"], store);
    request.body_mut().previous_response_id = Some("  ".into());
    assert!(matches!(
        transcoder.encode_request(&request, protocol),
        Err(Error::InvalidRequest { .. })
    ));
}

const fn control_paths(protocol: Protocol) -> (&'static str, &'static str) {
    match protocol {
        Protocol::Responses => ("/reasoning/effort", "/temperature"),
        Protocol::ChatCompletions => ("/reasoning_effort", "/temperature"),
        Protocol::Messages => ("/output_config/effort", "/temperature"),
        Protocol::GenerateContent => (
            "/generationConfig/thinkingConfig/thinkingLevel",
            "/generationConfig/temperature",
        ),
        Protocol::Interactions => (
            "/generation_config/thinking_level",
            "/generation_config/temperature",
        ),
    }
}

fn controls(
    transcoder: &Transcoder,
    protocol: Protocol,
    label: &str,
) -> http::Request<ModelRequest> {
    let input = match protocol {
        Protocol::Responses => {
            json!({"model":"m","input":"hi","temperature":0.25,"reasoning":{"effort":label}})
        }
        Protocol::ChatCompletions => {
            json!({"model":"m","messages":[{"role":"user","content":"hi"}],
                "temperature":0.25,"reasoning_effort":label})
        }
        Protocol::Messages => {
            json!({"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":64,
                "temperature":0.25,"thinking":{"type":"adaptive"},"output_config":{"effort":label}})
        }
        Protocol::GenerateContent => json!({"contents":[{"role":"user","parts":[{"text":"hi"}]}],
                "generationConfig":{"temperature":0.25,"thinkingConfig":{"thinkingLevel":label}}}),
        Protocol::Interactions => {
            json!({"model":"m","input":"hi","generation_config":{"temperature":0.25,"thinking_level":label}})
        }
    };
    decode(transcoder, wire_fixture(protocol).path, &input)
}

#[rstest]
#[case(" XHIGH ", "high", true)]
#[case("future_level", "high", true)]
#[case(" LOW ", "low", false)]
fn same_protocol_effort_follows_the_destination_list(
    #[values(
        Protocol::Responses,
        Protocol::ChatCompletions,
        Protocol::Messages,
        Protocol::GenerateContent,
        Protocol::Interactions
    )]
    protocol: Protocol,
    #[case] label: &str,
    #[case] expected: &str,
    #[case] approximated: bool,
) {
    let (effort, temperature) = control_paths(protocol);
    let transcoder = Transcoder::default();
    let strict = strict_transcoder();
    let mut decoded = controls(&transcoder, protocol, label);
    for (model, route) in [
        ("m", None),
        ("alias", Some(profile(protocol, ModelMatch::Equivalent))),
    ] {
        model.clone_into(&mut decoded.body_mut().model);
        decoded.context_mut().set_model_capabilities(route);
        let wire = encode_request_json(&strict, &decoded, protocol);
        assert_eq!(wire.pointer(effort), Some(&json!(label)));
        assert_eq!(wire.pointer(temperature), Some(&json!(0.25)));
        assert!(decoded.context().unwrap().diagnostics().is_empty());
    }

    for relation in [
        ModelMatch::Equivalent,
        ModelMatch::Unknown,
        ModelMatch::Different,
    ] {
        let mut decoded = controls(&transcoder, protocol, label);
        let mut model = profile(protocol, relation);
        model.reasoning_efforts = [Low, High].into();
        decoded.context_mut().set_model_capabilities(model);
        let wire = encode_request_json(&transcoder, &decoded, protocol);
        assert_eq!(wire.pointer(effort), Some(&json!(expected)));
        assert_eq!(decoded.body().reasoning_effort_label(), Some(label));
        assert_eq!(
            wire.pointer(temperature).is_some(),
            relation == ModelMatch::Equivalent
        );
        let diagnostics = decoded.context().unwrap().diagnostics().entries();
        let efforts = diagnostics
            .iter()
            .filter(|entry| entry.path == "reasoning.effort")
            .map(|entry| entry.kind);
        assert!(
            efforts.eq(approximated.then_some(DiagnosticKind::Approximated)),
            "{diagnostics:?}"
        );
        if relation == ModelMatch::Equivalent {
            let result = strict.encode_request(&decoded, protocol);
            if approximated {
                assert!(
                    matches!(result, Err(Error::LossPolicy { message }) if message.contains("reasoning.effort"))
                );
            } else {
                result.unwrap();
            }
        }
    }
}

#[rstest]
#[case(Protocol::Responses, Protocol::ChatCompletions, "none", "future_level")]
#[case(
    Protocol::ChatCompletions,
    Protocol::Responses,
    "ultra",
    "future_level"
)]
#[case(
    Protocol::GenerateContent,
    Protocol::Interactions,
    "XHIGH",
    "future_level"
)]
#[case(
    Protocol::Interactions,
    Protocol::GenerateContent,
    "LOW",
    "future_level"
)]
fn shared_effort_dialects_preserve_only_recognized_labels(
    #[case] source: Protocol,
    #[case] target: Protocol,
    #[case] known: &str,
    #[case] unknown: &str,
) {
    let transcoder = Transcoder::default();
    let (effort, temperature) = control_paths(target);
    for label in [known, unknown] {
        let mut decoded = controls(&transcoder, source, label);
        "alias".clone_into(&mut decoded.body_mut().model);
        decoded
            .context_mut()
            .set_model_capabilities(profile(target, ModelMatch::Equivalent));
        let wire = encode_request_json(&transcoder, &decoded, target);
        assert_eq!(wire.pointer(temperature), Some(&json!(0.25)));
        if label == known {
            assert_eq!(wire.pointer(effort), Some(&json!(known)));
            assert!(decoded.context().unwrap().diagnostics().is_empty());
        } else {
            assert_eq!(decoded.body().reasoning_effort(), None);
            assert_eq!(wire.pointer(effort), Some(&json!("medium")));
            assert_effort_loss(&decoded, target, DiagnosticKind::Approximated);
        }
        decoded
            .context_mut()
            .set_model_capabilities(low_only(target, ModelMatch::Equivalent));
        let wire = encode_request_json(&transcoder, &decoded, target);
        assert_eq!(wire.pointer(effort), Some(&json!("low")));
    }
}

#[test]
fn missing_effort_metadata_allows_defaults_but_an_empty_set_requires_a_diagnostic() {
    let warn = Transcoder::default();
    let strict = strict_transcoder();
    let target = Protocol::Responses;
    let input = json!({"model":"m","input":"hi","reasoning":{"effort":"high"}});
    let mut decoded = decode(&warn, "/v1/responses", &input);
    // With no catalog match, changing the model ID disables native replay.
    "other".clone_into(&mut decoded.body_mut().model);
    let wire = encode_request_json(&strict, &decoded, target);
    assert_eq!(wire["reasoning"], input["reasoning"]);

    for relation in [ModelMatch::Unknown, ModelMatch::Equivalent] {
        let mut decoded = decode(&warn, "/v1/responses", &input);
        let mut model = profile(target, relation);
        model.reasoning_efforts = ReasoningEfforts::EMPTY;
        decoded.context_mut().set_model_capabilities(model);
        let wire = encode_request_json(&warn, &decoded, target);
        assert!(wire.pointer("/reasoning/effort").is_none());
        assert_effort_loss(&decoded, target, DiagnosticKind::Dropped);
        assert!(matches!(strict.encode_request(&decoded, target),
            Err(Error::LossPolicy { message }) if message.contains("reasoning.effort")));
    }
}

#[test]
fn effort_selection_uses_only_levels_supported_by_both_model_and_wire() {
    let transcoder = Transcoder::default();
    let input = json!({"model":"m","input":"hi","max_output_tokens":64,
        "reasoning":{"effort":"minimal"}});
    let target = Protocol::Messages;
    // Messages has no minimal label. Low would violate the model profile.
    for (levels, expected, kind) in [
        (
            ReasoningEfforts::from([Minimal, Off]),
            None,
            DiagnosticKind::Dropped,
        ),
        (
            ReasoningEfforts::from([Minimal, Off, High]),
            Some(json!("high")),
            DiagnosticKind::Approximated,
        ),
    ] {
        let mut decoded = decode(&transcoder, "/v1/responses", &input);
        let mut model = profile(target, ModelMatch::Different);
        model.reasoning_efforts = levels;
        decoded.context_mut().set_model_capabilities(model);
        let wire = encode_request_json(&transcoder, &decoded, target);
        assert_eq!(wire.pointer("/output_config/effort"), expected.as_ref());
        assert_effort_loss(&decoded, target, kind);
    }
}

#[test]
fn strict_translation_rejects_enabling_reasoning_when_the_client_requested_none() {
    let transcoder = strict_transcoder();
    let input = json!({"model":"m","reasoning_effort":"none",
        "messages":[{"role":"user","content":"hello"}]});
    for target in [Protocol::Responses, Protocol::GenerateContent] {
        let mut decoded = decode(&transcoder, "/v1/chat/completions", &input);
        decoded
            .context_mut()
            .set_model_capabilities(low_only(target, ModelMatch::Different));
        assert!(matches!(transcoder.encode_request(&decoded, target),
            Err(Error::LossPolicy { message }) if message.contains("reasoning.effort")
                && message.contains("none") && message.contains("low")));
    }
}

#[rstest]
#[case(
    Protocol::GenerateContent,
    "/generationConfig/thinkingConfig",
    "thinkingLevel"
)]
#[case(Protocol::Interactions, "/generation_config", "thinking_level")]
fn gemini_uses_extended_levels_for_foreign_requests_when_advertised(
    #[case] target: Protocol,
    #[case] config: &str,
    #[case] level: &str,
) {
    let transcoder = Transcoder::default();
    let strict = strict_transcoder();
    let mut model = ModelCapabilities::for_protocol(target);
    model.reasoning_efforts = [Minimal, Low, High, XHigh].into();
    for (label, fallback) in [("minimal", "low"), ("xhigh", "high")] {
        let input = json!({"model":"m","input":"hi","reasoning":{"effort":label}});
        let mut decoded = decode(&transcoder, "/v1/responses", &input);
        let wire = encode_request_json(&transcoder, &decoded, target);
        assert_eq!(wire.pointer(config), Some(&json!({(level):fallback})));
        assert_effort_loss(&decoded, target, DiagnosticKind::Approximated);

        decoded.context_mut().set_model_capabilities(model.clone());
        let wire = encode_request_json(&strict, &decoded, target);
        assert_eq!(wire.pointer(config), Some(&json!({(level):label})));
    }
}

#[rstest]
fn responses_preserves_future_reasoning_fields_after_storage_and_model_changes(
    #[values(ModelMatch::Equivalent, ModelMatch::Unknown, ModelMatch::Different)]
    relation: ModelMatch,
) {
    let transcoder = strict_transcoder();
    for effort in [
        json!("future_value"),
        json!(" Mixed-Future "),
        json!({"strategy":[1,2]}),
        json!({}),
        json!([]),
        json!(false),
        json!(3),
        json!(null),
    ] {
        let reasoning = json!({"effort":effort, "summary":"future_summary", "context":"all_turns", "other":{"keep":true}});
        let input = json!({"model":"client-model","input":"hi","reasoning":reasoning});
        let decoded = decode(&transcoder, "/v1/responses", &input);
        let stored = serde_json::to_value(decoded.body()).unwrap();
        let target = Protocol::Responses;
        let mut restored =
            http::Request::new(serde_json::from_value::<ModelRequest>(stored).unwrap());
        let prefs = restored.body().reasoning.as_ref().unwrap();
        assert!(prefs.effort.is_none() && prefs.summary.is_none());
        assert_eq!(prefs.extensions.wire(target), reasoning.as_object());
        "upstream-model".clone_into(&mut restored.body_mut().model);
        restored
            .context_mut()
            .set_model_capabilities(profile(target, relation));
        let wire = encode_request_json(&transcoder, &restored, target);
        assert_eq!(wire["reasoning"], reasoning);
        assert!(restored.context().unwrap().diagnostics().is_empty());

        restored
            .context_mut()
            .set_model_capabilities(low_only(target, relation));
        let mut expected = reasoning;
        if effort.is_string() {
            expected["effort"] = json!("low");
        }
        let wire = encode_request_json(&Transcoder::default(), &restored, target);
        assert_eq!(wire["reasoning"], expected);
        if effort.is_string() {
            assert_effort_loss(&restored, target, DiagnosticKind::Approximated);
        } else {
            assert!(restored.context().unwrap().diagnostics().is_empty());
        }
    }
}

#[rstest]
#[case(
    Protocol::ChatCompletions,
    ReasoningEfforts::UNSPECIFIED,
    Some("medium")
)]
#[case(Protocol::ChatCompletions, [Off, Low, Medium, High].into(), Some("medium"))]
#[case(Protocol::ChatCompletions, [High, Off].into(), Some("high"))]
#[case(Protocol::ChatCompletions, [Minimal, High].into(), Some("high"))]
#[case(Protocol::ChatCompletions, [Low, High].into(), Some("high"))]
#[case(Protocol::ChatCompletions, [Off].into(), None)]
#[case(Protocol::Messages, [Off, Low, Max].into(), Some("low"))]
#[case(Protocol::Messages, [Off, Minimal].into(), None)]
#[case(Protocol::GenerateContent, [Minimal, XHigh].into(), Some("xhigh"))]
#[case(Protocol::Interactions, ReasoningEfforts::UNSPECIFIED, Some("medium"))]
#[case(Protocol::Interactions, ReasoningEfforts::EMPTY, None)]
fn foreign_efforts_with_no_known_meaning_target_medium_within_destination_limits(
    #[case] target: Protocol,
    #[case] levels: ReasoningEfforts,
    #[case] expected: Option<&str>,
) {
    let transcoder = Transcoder::default();
    let input = json!({"model":"m","input":"hi","max_output_tokens":64,
        "reasoning":{"effort":"future_level"}});
    for relation in [
        ModelMatch::Unknown,
        ModelMatch::Equivalent,
        ModelMatch::Different,
    ] {
        let mut decoded = decode(&transcoder, "/v1/responses", &input);
        let mut model = profile(target, relation);
        model.reasoning_efforts = levels.clone();
        decoded.context_mut().set_model_capabilities(model);
        let (effort, _) = control_paths(target);
        let wire = encode_request_json(&transcoder, &decoded, target);
        assert_eq!(
            wire.pointer(effort),
            expected.map(|level| json!(level)).as_ref()
        );
        if let Some(level) = expected {
            assert_effort_loss(&decoded, target, DiagnosticKind::Approximated);
            let entries = decoded.context().unwrap().diagnostics().entries();
            assert!(!entries[0].message.contains("future_level"));
            assert!(entries[0].message.contains(&format!("`{level}`")));
        } else {
            assert_effort_loss(&decoded, target, DiagnosticKind::Dropped);
        }
    }
}

#[test]
fn strict_translation_rejects_cross_protocol_approximation_but_can_retry_responses() {
    let transcoder = strict_transcoder();
    let input = json!({"model":"m","input":"hi",
        "reasoning":{"effort":"future_level"}});
    let mut decoded = decode(&transcoder, "/v1/responses", &input);
    assert!(
        matches!(transcoder.encode_request(&decoded, Protocol::ChatCompletions),
        Err(Error::LossPolicy { message }) if message.contains("reasoning.effort"))
    );

    "alias".clone_into(&mut decoded.body_mut().model);
    let wire = encode_request_json(&transcoder, &decoded, Protocol::Responses);
    assert_eq!(wire["reasoning"], input["reasoning"]);

    decoded.body_mut().set_reasoning_effort(Off);
    let wire = encode_request_json(&transcoder, &decoded, Protocol::Responses);
    assert_eq!(wire["reasoning"], json!({"effort":"none"}));
}

#[test]
fn unknown_reasoning_shapes_round_trip_without_enabling_a_foreign_effort() {
    let transcoder = Transcoder::default();
    let strict = strict_transcoder();
    for value in [json!({}), json!([1]), json!(true), json!(null)] {
        let mut shapes = vec![json!({"effort":value, "summary":value})];
        if !value.is_object() {
            shapes.push(value);
        }
        for reasoning in shapes {
            let input = json!({"model":"client-model", "input":"hi", "reasoning":reasoning});
            let mut decoded = decode(&transcoder, "/v1/responses", &input);
            "upstream-model".clone_into(&mut decoded.body_mut().model);
            let wire = encode_request_json(&strict, &decoded, Protocol::Responses);
            assert_eq!(wire.get("reasoning"), Some(&reasoning));
            assert!(decoded.context().unwrap().diagnostics().is_empty());

            let target = Protocol::ChatCompletions;
            let wire = encode_request_json(&transcoder, &decoded, target);
            assert!(wire.get("reasoning_effort").is_none());
            assert!(wire.get("reasoning").is_none());
            let entries = decoded.context().unwrap().diagnostics().entries();
            assert_eq!(entries.len(), 1, "{entries:?}");
            assert_eq!(entries[0].kind, DiagnosticKind::Dropped);
            assert!(matches!(
                strict.encode_request(&decoded, target),
                Err(Error::LossPolicy { .. })
            ));
        }
    }
}

#[test]
fn every_protocol_replays_opaque_reasoning_controls_natively() {
    let transcoder = Transcoder::default();
    let cases = [
        (
            Protocol::ChatCompletions,
            "/v1/chat/completions",
            json!({"model":"client-model","messages":[{"role":"user","content":"hi"}],
                "reasoning_effort":{"vendor":"shape"}}),
            "reasoning_effort",
        ),
        (
            Protocol::Responses,
            "/v1/responses",
            json!({"model":"client-model","input":"hi","reasoning":["future"]}),
            "reasoning",
        ),
        (
            Protocol::Messages,
            "/v1/messages",
            json!({"model":"client-model","max_tokens":32,"messages":[{"role":"user","content":"hi"}],
                "thinking":false}),
            "thinking",
        ),
        (
            Protocol::Messages,
            "/v1/messages",
            json!({"model":"client-model","max_tokens":32,"messages":[{"role":"user","content":"hi"}],
                "thinking":null}),
            "thinking",
        ),
        (
            Protocol::GenerateContent,
            "/v1beta/models/client-model:generateContent",
            json!({"contents":[{"role":"user","parts":[{"text":"hi"}]}],
                "generationConfig":{"thinkingConfig":[]}}),
            "generationConfig.thinkingConfig",
        ),
        (
            Protocol::GenerateContent,
            "/v1beta/models/client-model:generateContent",
            json!({"contents":[{"role":"user","parts":[{"text":"hi"}]}],
                "generationConfig":{"thinkingConfig":null}}),
            "generationConfig.thinkingConfig",
        ),
        (
            Protocol::Interactions,
            "/v1/interactions",
            json!({"model":"client-model","input":"hi",
                "generation_config":{"thinking_level":{"vendor":"shape"}}}),
            "generation_config.thinking_level",
        ),
    ];
    for (protocol, path, input, pointer) in cases {
        let decoded = decode(&transcoder, path, &input);
        let wire = encode_request_json(&transcoder, &decoded, protocol);
        let pointer = format!("/{}", pointer.replace('.', "/"));
        assert_eq!(
            wire.pointer(&pointer),
            input.pointer(&pointer),
            "{protocol}"
        );
        assert!(
            decoded.context().unwrap().diagnostics().is_empty(),
            "{protocol}"
        );
    }
}

#[test]
fn reasoning_controls_keep_unknown_nested_shapes_and_drop_them_on_reroute() {
    let transcoder = Transcoder::default();
    let strict = strict_transcoder();
    let cases = [
        (
            Protocol::ChatCompletions,
            "/v1/chat/completions",
            json!({"model":"client-model","messages":[{"role":"user","content":"hi"}],
                "reasoning_effort":null}),
            Protocol::Responses,
        ),
        (
            Protocol::Messages,
            "/v1/messages",
            json!({"model":"client-model","max_tokens":32,"messages":[{"role":"user","content":"hi"}],
                "thinking":{"type":"adaptive","vendor_option":[]}}),
            Protocol::Responses,
        ),
        (
            Protocol::GenerateContent,
            "/v1beta/models/client-model:generateContent",
            json!({"contents":[{"role":"user","parts":[{"text":"hi"}]}],
                "generationConfig":{"thinkingConfig":{"thinkingLevel":[],"includeThoughts":{"future":true}}}}),
            Protocol::Responses,
        ),
        (
            Protocol::GenerateContent,
            "/v1beta/models/client-model:generateContent",
            json!({"contents":[{"role":"user","parts":[{"text":"hi"}]}],
                "generationConfig":{"thinkingConfig":null}}),
            Protocol::Responses,
        ),
        (
            Protocol::Interactions,
            "/v1/interactions",
            json!({"model":"client-model","input":"hi",
                "generation_config":{"thinking_level":false,"thinking_summaries":[]}}),
            Protocol::Responses,
        ),
    ];
    for (protocol, path, input, target) in cases {
        let decoded = decode(&transcoder, path, &input);
        let native = encode_request_json(&transcoder, &decoded, protocol);
        let target_wire = encode_request_json(&transcoder, &decoded, target);
        assert!(!target_wire.to_string().contains("vendor_option"));
        assert!(
            matches!(
                strict.encode_request(&decoded, target),
                Err(Error::LossPolicy { .. })
            ),
            "{protocol} -> {target}"
        );
        assert!(
            decoded
                .context()
                .unwrap()
                .diagnostics()
                .entries()
                .iter()
                .any(|entry| { entry.kind == DiagnosticKind::Dropped }),
            "{protocol}: {:?}",
            decoded.context().unwrap().diagnostics().entries()
        );
        let reasoning_pointer = match protocol {
            Protocol::ChatCompletions => "/reasoning_effort",
            Protocol::Messages => "/thinking",
            Protocol::GenerateContent => "/generationConfig/thinkingConfig",
            Protocol::Interactions => "/generation_config/thinking_level",
            Protocol::Responses => "/reasoning",
        };
        assert_eq!(
            native.pointer(reasoning_pointer),
            input.pointer(reasoning_pointer),
            "{protocol}"
        );
    }
}

#[test]
fn typed_reasoning_edits_replace_opaque_wire_shapes() {
    let transcoder = Transcoder::default();
    let cases = [
        (
            Protocol::ChatCompletions,
            "/v1/chat/completions",
            json!({"model":"client-model","messages":[{"role":"user","content":"hi"}],
                "reasoning_effort":{"future":true}}),
            "/reasoning_effort",
            json!("high"),
        ),
        (
            Protocol::Responses,
            "/v1/responses",
            json!({"model":"client-model","input":"hi","reasoning":false}),
            "/reasoning/effort",
            json!("high"),
        ),
        (
            Protocol::Messages,
            "/v1/messages",
            json!({"model":"client-model","max_tokens":32,"messages":[{"role":"user","content":"hi"}],
                "thinking":{"type":"future_mode","future":true}}),
            "/thinking/type",
            json!("future_mode"),
        ),
        (
            Protocol::GenerateContent,
            "/v1beta/models/client-model:generateContent",
            json!({"contents":[{"role":"user","parts":[{"text":"hi"}]}],
                "generationConfig":{"thinkingConfig":{"thinkingLevel":[],"includeThoughts":{"future":true}}}}),
            "/generationConfig/thinkingConfig/thinkingLevel",
            json!("high"),
        ),
        (
            Protocol::GenerateContent,
            "/v1beta/models/client-model:generateContent",
            json!({"contents":[{"role":"user","parts":[{"text":"hi"}]}],
                "generationConfig":{"thinkingConfig":null}}),
            "/generationConfig/thinkingConfig/thinkingLevel",
            json!("high"),
        ),
        (
            Protocol::Interactions,
            "/v1/interactions",
            json!({"model":"client-model","input":"hi",
                "generation_config":{"thinking_level":false,"thinking_summaries":[]}}),
            "/generation_config/thinking_level",
            json!("high"),
        ),
    ];
    for (protocol, path, input, pointer, expected) in cases {
        let mut decoded = decode(&transcoder, path, &input);
        decoded.body_mut().set_reasoning_effort(High);
        decoded
            .body_mut()
            .set_reasoning_summary(ReasoningDisplay::Auto);
        let wire = encode_request_json(&transcoder, &decoded, protocol);
        assert_eq!(wire.pointer(pointer), Some(&expected), "{protocol}");
        if protocol != Protocol::Messages {
            assert!(!wire.to_string().contains("future"), "{protocol}: {wire}");
        }
    }
}

#[test]
fn an_opaque_effort_and_its_sibling_extension_have_separate_loss_reports() {
    let transcoder = Transcoder::default();
    let input = json!({"model":"client-model", "input":"hi",
        "reasoning":{"effort":"future_level","future_option":{"key":"opaque_value"}}});
    let decoded = decode(&transcoder, "/v1/responses", &input);
    let original = decoded.body().clone();
    let wire = encode_request_json(&transcoder, &decoded, Protocol::ChatCompletions);
    assert_eq!(wire["reasoning_effort"], "medium");
    assert!(wire.get("reasoning").is_none());
    let entries = decoded.context().unwrap().diagnostics().entries();
    assert_eq!(entries.len(), 2, "{entries:?}");
    assert!(
        entries
            .iter()
            .any(|d| d.kind == DiagnosticKind::Approximated && d.path == "reasoning.effort")
    );
    let dropped = entries
        .iter()
        .find(|d| d.kind == DiagnosticKind::Dropped)
        .unwrap();
    assert!(dropped.message.contains("future_option"));
    assert!(!dropped.message.contains("effort"));
    for entry in entries {
        assert!(!entry.message.contains("future_level"));
        assert!(!entry.message.contains("opaque_value"));
    }
    assert_eq!(decoded.body(), &original);
    let native = encode_request_json(&strict_transcoder(), &decoded, Protocol::Responses);
    assert_eq!(native["reasoning"], input["reasoning"]);
}

#[test]
fn edits_replace_unfamiliar_reasoning_even_if_the_destination_omits_the_edit() {
    let strict = strict_transcoder();
    for original in [
        json!({"effort":"future_level","summary":"future_summary"}),
        json!({"effort":{}, "summary":[]}),
        json!("future_shape"),
    ] {
        let input = json!({"model":"client-model", "input":"hi", "max_output_tokens":32, "reasoning":original});
        let mut decoded = decode(&strict, "/v1/responses", &input);
        decoded.body_mut().set_reasoning_effort(High);
        decoded
            .body_mut()
            .set_reasoning_summary(ReasoningDisplay::Auto);
        let stored = serde_json::to_value(decoded.body()).unwrap();
        *decoded.body_mut() = serde_json::from_value(stored).unwrap();

        let native = encode_request_json(&strict, &decoded, Protocol::Responses);
        assert_eq!(
            native["reasoning"],
            json!({"effort":"high","summary":"auto"})
        );
        let foreign = encode_request_json(&strict, &decoded, Protocol::Messages);
        assert_eq!(foreign["output_config"]["effort"], "high");
        assert_eq!(foreign["thinking"]["display"], "summarized");
        assert!(decoded.context().unwrap().diagnostics().is_empty());

        let target = Protocol::Responses;
        let mut capabilities = profile(target, ModelMatch::Different);
        capabilities.reasoning_efforts = ReasoningEfforts::EMPTY;
        decoded.context_mut().set_model_capabilities(capabilities);
        let wire = encode_request_json(&Transcoder::default(), &decoded, target);
        assert_eq!(wire["reasoning"], json!({"summary":"auto"}));
        assert_effort_loss(&decoded, target, DiagnosticKind::Dropped);
    }
}

#[test]
fn shared_model_does_not_make_unrelated_controls_wire_supported() {
    let transcoder = Transcoder::default();
    let input = json!({"model":"m","input":"hi","tool_choice":"future_tool",
        "reasoning":{"effort":"extra_high","summary":"hidden"},
        "text":{"format":{"type":"future_format","option":7}}});
    let mut decoded = decode(&transcoder, "/v1/responses", &input);
    let target = Protocol::ChatCompletions;
    decoded
        .context_mut()
        .set_model_capabilities(profile(target, ModelMatch::Equivalent));
    let chat = encode_request_json(&transcoder, &decoded, target);
    assert_eq!(chat["reasoning_effort"], "extra_high");
    assert!(chat.get("tool_choice").is_none());
    assert!(chat.get("response_format").is_none());
    let diagnostics = decoded.context().unwrap().diagnostics().entries();
    for path in ["tool_choice", "output_format.kind", "reasoning"] {
        assert!(
            diagnostics
                .iter()
                .any(|d| d.path == path && d.kind == DiagnosticKind::Dropped)
        );
    }
    // Losses on one attempt must not overwrite the original controls for a retry.
    let responses = encode_request_json(&transcoder, &decoded, Protocol::Responses);
    for key in ["tool_choice", "reasoning", "text"] {
        assert_eq!(responses[key], input[key]);
    }
}

#[test]
fn tool_billing_and_cache_controls_still_require_model_support() {
    let warn = Transcoder::default();
    for choice in [json!("future"), json!({"type":"future","option":3})] {
        let input = json!({"model":"m","input":"hi","temperature":0.25,"max_output_tokens":64,
            "tool_choice":choice,
            "service_tier":"future","prompt_cache_retention":"future"});
        let mut decoded = decode(&warn, "/v1/responses", &input);
        let mut model = ModelCapabilities::for_protocol(Protocol::Responses);
        model.model_match = ModelMatch::Different;
        decoded.context_mut().set_model_capabilities(model.clone());
        let translated = encode_request_json(&warn, &decoded, Protocol::Responses);
        for key in ["tool_choice", "service_tier", "prompt_cache_retention"] {
            assert!(translated.get(key).is_none(), "{key}");
        }
        let entries = decoded.context().unwrap().diagnostics().entries();
        for path in ["tool_choice", "service_tier", "prompt_cache_retention"] {
            assert!(
                entries
                    .iter()
                    .any(|d| d.path == path && d.kind == DiagnosticKind::Dropped),
                "{path}: {entries:?}"
            );
        }
        let messages = encode_request_json(&warn, &decoded, Protocol::Messages);
        assert!(messages.get("thinking").is_none());
        assert_eq!(messages["temperature"], 0.25);

        model.model_match = ModelMatch::Equivalent;
        decoded.context_mut().set_model_capabilities(model);
        let native = encode_request_json(&strict_transcoder(), &decoded, Protocol::Responses);
        for key in ["tool_choice", "service_tier", "prompt_cache_retention"] {
            assert_eq!(native[key], input[key], "{key}");
        }
    }
}

#[test]
fn typed_edits_leave_spelling_to_the_provider_even_after_storage() {
    let transcoder = Transcoder::default();
    let input = json!({"model":"m","input":"hi",
        "reasoning":{"effort":"ultra","summary":"hidden","vendor":{"keep":true}}});
    let mut decoded = decode(&transcoder, "/v1/responses", &input);
    let target = Protocol::Responses;
    decoded.body_mut().set_reasoning_effort(Max);
    decoded
        .body_mut()
        .set_reasoning_summary(ReasoningDisplay::None);
    assert_eq!(
        encode_request_json(&transcoder, &decoded, target)["reasoning"],
        input["reasoning"]
    );

    decoded.body_mut().set_reasoning_effort(Off);
    let stored = serde_json::to_value(decoded.body()).unwrap();
    assert_eq!(stored["reasoning"]["effort"], json!({"value":"off"}));
    *decoded.body_mut() = serde_json::from_value(stored).unwrap();
    let wire = encode_request_json(&transcoder, &decoded, target);
    assert_eq!(
        wire["reasoning"],
        json!({"effort":"none","summary":"hidden","vendor":{"keep":true}})
    );
    assert!(decoded.context().unwrap().diagnostics().is_empty());

    let input = json!({"model":"m","max_tokens":64,"messages":[{"role":"user","content":"hi"}],
        "thinking":{"type":"adaptive","display":"omitted"}});
    let mut decoded = decode(&transcoder, "/v1/messages", &input);
    decoded
        .body_mut()
        .set_reasoning_summary(ReasoningDisplay::Detailed);
    let wire = encode_request_json(&transcoder, &decoded, Protocol::Messages);
    assert_eq!(wire["thinking"]["display"], "summarized");
    assert_eq!(
        decoded.context().unwrap().diagnostics().entries()[0].kind,
        DiagnosticKind::Approximated
    );
}

#[test]
fn edits_override_the_spelling_saved_at_decode() {
    let transcoder = strict_transcoder();
    let input = json!({"model":"m","input":"hi","reasoning":{"effort":"ultra","summary":"hidden"}});
    let mut decoded = decode(&transcoder, "/v1/responses", &input);
    let reasoning = decoded.body_mut().reasoning.as_mut().unwrap();
    // Stored requests can carry spellings that predate the typed edit.
    reasoning.effort = Some(EnumToken::with_text(High, "ultra"));
    reasoning.summary = Some(EnumToken::with_text(ReasoningDisplay::Detailed, "hidden"));
    let target = Protocol::Responses;
    decoded
        .context_mut()
        .set_model_capabilities(profile(target, ModelMatch::Equivalent));
    let wire = encode_request_json(&transcoder, &decoded, target);
    assert_eq!(
        wire["reasoning"],
        json!({"effort":"high","summary":"detailed"})
    );

    decoded
        .context_mut()
        .set_model_capabilities(low_only(target, ModelMatch::Equivalent));
    assert!(matches!(transcoder.encode_request(&decoded, target),
        Err(Error::LossPolicy { message }) if message.contains("high") && message.contains("low")
            && !message.contains("ultra")));
}

#[test]
fn custom_efforts_keep_model_spellings_and_keep_off_distinct() {
    let strict = strict_transcoder();
    let custom = |target| {
        let mut model = low_only(target, ModelMatch::Different);
        model
            .reasoning_efforts
            .insert(EnumToken::with_text(Low, "light"));
        model
            .reasoning_efforts
            .insert(EnumToken::unknown("disabled"));
        model
    };
    for (path, input, target, effort_path) in [
        (
            "/v1/responses",
            json!({"model":"m","input":"hi","reasoning":{"effort":" DISABLED "}}),
            Protocol::Responses,
            "/reasoning/effort",
        ),
        (
            "/v1/chat/completions",
            json!({"model":"m","messages":[{"role":"user","content":"hi"}],
                "reasoning_effort":"DISABLED"}),
            Protocol::Responses,
            "/reasoning/effort",
        ),
        (
            "/v1/responses",
            json!({"model":"m","input":"hi","reasoning":{"effort":"disabled"}}),
            Protocol::ChatCompletions,
            "/reasoning_effort",
        ),
    ] {
        let mut decoded = decode(&strict, path, &input);
        decoded.context_mut().set_model_capabilities(custom(target));

        let wire = encode_request_json(&strict, &decoded, target);
        assert_eq!(wire.pointer(effort_path), Some(&json!("disabled")));
        assert!(decoded.context().unwrap().diagnostics().is_empty());
    }

    let target = Protocol::ChatCompletions;
    let input = json!({"model":"m","input":"hi","reasoning":{"effort":"light"}});
    let mut decoded = decode(&strict, "/v1/responses", &input);
    decoded.context_mut().set_model_capabilities(custom(target));
    let wire = encode_request_json(&strict, &decoded, target);
    assert_eq!(wire["reasoning_effort"], "light");
    assert!(decoded.context().unwrap().diagnostics().is_empty());

    let warn = Transcoder::default();
    let input = json!({"model":"m","input":"hi","reasoning":{"effort":"none"}});
    let mut decoded = decode(&warn, "/v1/responses", &input);
    decoded.context_mut().set_model_capabilities(custom(target));
    let wire = encode_request_json(&warn, &decoded, target);
    // Off falls back to the model's Low spelling, never its custom disabled mode.
    assert_eq!(wire["reasoning_effort"], "light");
    assert_effort_loss(&decoded, target, DiagnosticKind::Approximated);
}

#[rstest]
#[case(Protocol::GenerateContent, "/generationConfig/thinkingConfig/includeThoughts", json!(true))]
#[case(Protocol::Interactions, "/generation_config/thinking_summaries", json!("auto"))]
#[case(Protocol::Messages, "/thinking/display", json!("summarized"))]
fn preserving_visibility_reports_lost_summary_detail(
    #[case] target: Protocol,
    #[case] path: &str,
    #[case] expected: Value,
) {
    let input = json!({"model":"m","input":"hi","max_output_tokens":64,
        "reasoning":{"summary":"detailed"}});
    let transcoder = Transcoder::default();
    let mut decoded = decode(&transcoder, "/v1/responses", &input);
    decoded
        .context_mut()
        .set_model_capabilities(profile(target, ModelMatch::Equivalent));
    let wire = encode_request_json(&transcoder, &decoded, target);
    assert_eq!(wire.pointer(path), Some(&expected));
    let entries = decoded.context().unwrap().diagnostics().entries();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].stage, DiagnosticStage::UpstreamRequestEncode);
    assert_eq!(entries[0].protocol, target);
    assert_eq!(entries[0].path, "reasoning.summary");
    assert_eq!(entries[0].kind, DiagnosticKind::Approximated);
    assert!(entries[0].message.contains("detailed"));
    assert!(
        matches!(strict_transcoder().encode_request(&decoded, target),
        Err(Error::LossPolicy { message }) if message.contains("reasoning.summary"))
    );
}

#[test]
fn sampling_diagnostics_name_only_the_fields_that_were_dropped() {
    let transcoder = Transcoder::default();
    let input = json!({"model":"m","max_tokens":64,"top_p":0.8,"top_k":3,
        "messages":[{"role":"user","content":"hi"}]});
    let target = Protocol::Messages;
    let mut decoded = decode(&transcoder, "/v1/messages", &input);
    decoded
        .context_mut()
        .set_model_capabilities(profile(target, ModelMatch::Different));
    let wire = encode_request_json(&transcoder, &decoded, target);
    assert!(wire.get("top_p").is_none() && wire.get("top_k").is_none());
    let entries = decoded.context().unwrap().diagnostics().entries();
    assert_eq!(
        entries
            .iter()
            .map(|entry| entry.path.as_str())
            .collect::<Vec<_>>(),
        ["sampling.top_p", "sampling.top_k"]
    );
    assert!(
        entries
            .iter()
            .all(|entry| entry.kind == DiagnosticKind::Dropped)
    );
}

#[test]
fn responses_preserves_a_native_summary_alias_but_translates_its_meaning_on_reroute() {
    let transcoder = strict_transcoder();
    let input = json!({"model":"m","input":"hi","reasoning":{"summary":"hidden"}});
    let mut decoded = decode(&transcoder, "/v1/responses", &input);
    let target = Protocol::Responses;
    let native = encode_request_json(&transcoder, &decoded, target);
    assert_eq!(native["reasoning"], input["reasoning"]);
    decoded
        .context_mut()
        .set_model_capabilities(profile(target, ModelMatch::Different));
    let translated = encode_request_json(&transcoder, &decoded, target);
    assert!(translated.pointer("/reasoning/summary").is_none());
    assert!(decoded.context().unwrap().diagnostics().is_empty());
}

#[test]
fn messages_keep_request_and_turn_controls_where_the_client_put_them() {
    let transcoder = strict_transcoder();
    for thinking in [None, Some("disabled"), Some("adaptive")] {
        let mut input = json!({"model":"m","max_tokens":16,
            "output_config":{"effort":"HIGH","format":{"type":"custom","option":true}},
            "messages":[{"role":"user","content":"hi"},
                {"role":"system","content":[],"output_config":{"effort":"Max"}}]});
        if let Some(mode) = thinking {
            input["thinking"] = json!({"type":mode,"display":"hidden"});
        }
        if thinking == Some("adaptive") {
            input["output_config"]
                .as_object_mut()
                .unwrap()
                .remove("effort");
        }
        let mut decoded = decode(&transcoder, "/v1/messages", &input);
        "alias".clone_into(&mut decoded.body_mut().model);
        let target = Protocol::Messages;
        decoded
            .context_mut()
            .set_model_capabilities(profile(target, ModelMatch::Equivalent));
        let wire = encode_request_json(&transcoder, &decoded, target);
        for path in ["/thinking", "/output_config", "/messages/1/output_config"] {
            assert_eq!(wire.pointer(path), input.pointer(path));
        }
        decoded
            .context_mut()
            .set_model_capabilities(low_only(target, ModelMatch::Equivalent));
        let wire = encode_request_json(&Transcoder::default(), &decoded, target);
        assert_eq!(wire.get("thinking"), input.get("thinking"));
        assert_eq!(wire["messages"][1]["output_config"]["effort"], "low");
        if thinking != Some("adaptive") {
            input["output_config"]["effort"] = json!("low");
        }
        assert_eq!(wire["output_config"], input["output_config"]);
    }
}

#[test]
fn equivalent_routes_keep_omitted_defaults_and_still_enforce_the_route_manifest() {
    use mpx_model::capability::RouteCapabilities;

    let transcoder = Transcoder::default();
    let input = json!({"model":"m", "input":"hi",
        "tools":[{"type":"function", "name":"lookup", "parameters":{"type":"object"}}],
        "text":{"format":{"type":"json_object"}}});
    let mut decoded = decode(&transcoder, "/v1/responses", &input);
    let target = Protocol::Responses;
    "alias".clone_into(&mut decoded.body_mut().model);
    decoded
        .context_mut()
        .set_model_capabilities(profile(target, ModelMatch::Equivalent));
    let wire = encode_request_json(&transcoder, &decoded, target);
    assert_eq!(wire["tools"], input["tools"]);
    assert_eq!(wire["text"], input["text"]);
    assert!(wire.get("instructions").is_none());
    assert!(decoded.context().unwrap().diagnostics().is_empty());

    decoded
        .context_mut()
        .set_route_capabilities(RouteCapabilities::default());
    assert!(matches!(transcoder.encode_request(&decoded, target),
        Err(Error::InvalidRequest { message, .. }) if message.contains("output_format")));
    decoded.context_mut().set_route_capabilities(None);
    decoded
        .context_mut()
        .set_model_capabilities(profile(target, ModelMatch::Different));
    let wire = encode_request_json(&transcoder, &decoded, target);
    assert_eq!(wire["tools"][0]["strict"], false);
    assert!(wire["instructions"].as_str().unwrap().contains("JSON"));
    let diagnostic = &decoded.context().unwrap().diagnostics().entries()[0];
    assert_eq!(diagnostic.kind, DiagnosticKind::Synthesized);
    assert_eq!(diagnostic.path, "output_format.kind");
    assert_eq!(diagnostic.severity, DiagnosticSeverity::Warning);
}

#[rstest]
#[case(Protocol::Responses)]
#[case(Protocol::ChatCompletions)]
fn strict_json_mode_requires_an_existing_prompt_instruction(#[case] target: Protocol) {
    let strict = strict_transcoder();
    let input = json!({"model":"m","input":"hi","text":{"format":{"type":"json_object"}}});
    let mut decoded = decode(&strict, "/v1/responses", &input);
    decoded
        .context_mut()
        .set_model_capabilities(profile(target, ModelMatch::Different));
    assert!(matches!(strict.encode_request(&decoded, target),
        Err(Error::LossPolicy { message }) if message.contains("output_format.kind")));
    decoded.body_mut().messages[0] = mpx_model::Message::user("Answer in JSON.");
    assert!(strict.encode_request(&decoded, target).is_ok());
}

#[rstest]
#[case(Protocol::Responses,
    json!({"model":"m","input":"hi","text":{"format":{"type":"json_schema","schema":{}}}}),
    "/text/format/name")]
#[case(Protocol::ChatCompletions,
    json!({"model":"m","messages":[{"role":"user","content":"hi"}],
        "response_format":{"type":"json_schema","json_schema":{"schema":{}}}}),
    "/response_format/json_schema/name")]
fn openai_schema_defaults_respect_replay_and_explicit_names(
    #[case] target: Protocol,
    #[case] input: Value,
    #[case] name: &str,
) {
    let transcoder = strict_transcoder();
    let mut decoded = decode(&transcoder, wire_fixture(target).path, &input);
    for (relation, expected) in [
        (ModelMatch::Equivalent, None),
        (ModelMatch::Different, Some(json!("response"))),
    ] {
        decoded
            .context_mut()
            .set_model_capabilities(profile(target, relation));
        let wire = encode_request_json(&transcoder, &decoded, target);
        assert_eq!(wire.pointer(name), expected.as_ref());
        let diagnostics = decoded.context().unwrap().diagnostics().entries();
        assert_eq!(diagnostics.len(), usize::from(expected.is_some()));
        if let Some(diagnostic) = diagnostics.first() {
            assert_eq!(diagnostic.kind, DiagnosticKind::Synthesized);
            assert_eq!(diagnostic.severity, DiagnosticSeverity::Info);
            assert_eq!(diagnostic.path, "output_format.name");
        }
    }
    decoded.body_mut().output_format.as_mut().unwrap().name = Some("answer".to_owned());
    let wire = encode_request_json(&transcoder, &decoded, target);
    assert_eq!(wire.pointer(name), Some(&json!("answer")));
}

#[test]
fn equivalent_models_translate_the_value_when_the_wire_vocabulary_changes() {
    let transcoder = strict_transcoder();
    let input = json!({"model":"m","input":"hi","max_output_tokens":128,
        "reasoning":{"effort":"extra_high"}});
    let mut decoded = decode(&transcoder, "/v1/responses", &input);
    let target = Protocol::Messages;
    decoded
        .context_mut()
        .set_model_capabilities(profile(target, ModelMatch::Equivalent));
    let wire = encode_request_json(&transcoder, &decoded, target);
    assert_eq!(wire["output_config"]["effort"], "xhigh");
    assert!(decoded.context().unwrap().diagnostics().is_empty());
}

#[test]
fn an_edit_to_message_level_effort_only_changes_the_last_override() {
    let transcoder = strict_transcoder();
    let input = json!({"model":"m","max_tokens":64,"thinking":{"type":"adaptive"},
        "messages":[{"role":"user","content":"first"},
            {"role":"system","content":[],"output_config":{"effort":"LOW"}},
            {"role":"assistant","content":"answer"},
            {"role":"system","content":[],"output_config":{"effort":"Max","other":true}}]});
    let mut decoded = decode(&transcoder, "/v1/messages", &input);
    decoded.body_mut().set_reasoning_effort(High);
    let wire = encode_request_json(&transcoder, &decoded, Protocol::Messages);
    assert!(wire.get("output_config").is_none());
    assert_eq!(
        wire["messages"][1]["output_config"],
        input["messages"][1]["output_config"]
    );
    assert_eq!(
        wire["messages"][3]["output_config"],
        json!({"effort":"high","other":true})
    );

    decoded.body_mut().set_reasoning_effort(Off);
    let wire = encode_request_json(&transcoder, &decoded, Protocol::Messages);
    assert_eq!(wire["thinking"], json!({"type":"disabled"}));
    assert_eq!(wire["messages"][3]["output_config"], json!({"other":true}));

    decoded.body_mut().reasoning.as_mut().unwrap().effort = None;
    let wire = encode_request_json(&transcoder, &decoded, Protocol::Messages);
    assert_eq!(wire["thinking"], input["thinking"]);
    assert_eq!(
        wire["messages"][1]["output_config"],
        input["messages"][1]["output_config"]
    );
    assert_eq!(wire["messages"][3]["output_config"], json!({"other":true}));
}

#[test]
fn an_explicit_effort_edit_can_enable_messages_thinking() {
    let transcoder = strict_transcoder();
    let input = json!({"model":"m","max_tokens":64,"thinking":{"type":"disabled"},
        "messages":[{"role":"user","content":"hello"}]});
    let mut decoded = decode(&transcoder, "/v1/messages", &input);
    assert_eq!(decoded.body().reasoning_effort(), Some(Off));
    decoded.body_mut().set_reasoning_effort(High);
    let wire = encode_request_json(&transcoder, &decoded, Protocol::Messages);
    assert_eq!(wire["thinking"], json!({"type":"adaptive"}));
    assert_eq!(wire["output_config"]["effort"], "high");
}

#[test]
fn rerouting_preserves_tool_allowlists_and_required_hosted_tool_selections() {
    let warn = Transcoder::default();
    let strict = strict_transcoder();

    // 1. Responses required hosted-tool selection & allowlist survive ModelMatch::Different.
    for choice in [
        json!({"type":"web_search"}),
        json!({"type":"mcp","server_label":"docs","name":"search"}),
        json!({"type":"allowed_tools","mode":"required","tools":[{"type":"function","name":"lookup"}]}),
    ] {
        let input = json!({
            "model":"m","input":"hi",
            "tools":[
                {"type":"function","name":"lookup","parameters":{"type":"object"}},
                {"type":"web_search"},
                {"type":"mcp","server_label":"docs","server_url":"https://example.org/mcp"}
            ],
            "tool_choice":choice
        });
        let mut decoded = decode(&warn, "/v1/responses", &input);
        decoded
            .context_mut()
            .set_model_capabilities(profile(Protocol::Responses, ModelMatch::Different));
        let wire = encode_request_json(&strict, &decoded, Protocol::Responses);
        assert_eq!(wire["tool_choice"], choice);
    }

    // 2. Cross-protocol translation rejects a required hosted-tool selection it cannot enforce
    //    under both Warn and Reject policies, while leaving the request intact for native retry.
    let hosted_input = json!({
        "model":"m","input":"hi",
        "tools":[{"type":"web_search"}],
        "tool_choice":{"type":"web_search"}
    });
    let mut decoded = decode(&warn, "/v1/responses", &hosted_input);
    for target in [
        Protocol::ChatCompletions,
        Protocol::GenerateContent,
        Protocol::Interactions,
    ] {
        for transcoder in [&warn, &strict] {
            assert!(
                matches!(
                    transcoder.encode_request(&decoded, target),
                    Err(Error::InvalidRequest { message, .. }) if message.contains("required tool choice")
                ),
                "{target}"
            );
        }
    }
    decoded
        .context_mut()
        .set_model_capabilities(profile(Protocol::Responses, ModelMatch::Equivalent));
    let retry = encode_request_json(&strict, &decoded, Protocol::Responses);
    assert_eq!(retry["tool_choice"], json!({"type":"web_search"}));

    // 3. Chat Completions allowed_tools survives ModelMatch::Different and translates cross-protocol.
    let chat_allowlist = json!({
        "model":"m",
        "messages":[{"role":"user","content":"hi"}],
        "tools":[
            {"type":"function","function":{"name":"a","parameters":{"type":"object"}}},
            {"type":"function","function":{"name":"b","parameters":{"type":"object"}}}
        ],
        "tool_choice":{
            "type":"allowed_tools",
            "allowed_tools":{"mode":"required","tools":[{"type":"function","function":{"name":"a"}}]}
        }
    });
    let mut decoded = decode(&warn, "/v1/chat/completions", &chat_allowlist);
    decoded
        .context_mut()
        .set_model_capabilities(profile(Protocol::ChatCompletions, ModelMatch::Different));
    let same_proto = encode_request_json(&strict, &decoded, Protocol::ChatCompletions);
    assert_eq!(same_proto["tool_choice"], chat_allowlist["tool_choice"]);

    let responses = encode_request_json(&strict, &decoded, Protocol::Responses);
    assert_eq!(
        responses["tool_choice"],
        json!({"type":"allowed_tools","mode":"required","tools":[{"type":"function","name":"a"}]})
    );

    // 4. Interactions validated allowlist survives ModelMatch::Different.
    let interactions_allowlist = json!({
        "model":"m","input":"hi",
        "tools":[{"type":"function","name":"a","parameters":{"type":"object"}}],
        "generation_config":{
            "tool_choice":{"allowed_tools":{"mode":"validated","tools":["a"]}}
        }
    });
    let mut decoded = decode(&warn, "/v1/interactions", &interactions_allowlist);
    decoded
        .context_mut()
        .set_model_capabilities(profile(Protocol::Interactions, ModelMatch::Different));
    let same_proto = encode_request_json(&strict, &decoded, Protocol::Interactions);
    assert_eq!(
        same_proto["generation_config"]["tool_choice"],
        interactions_allowlist["generation_config"]["tool_choice"]
    );
}

#[test]
fn disabled_thinking_diagnoses_lost_summary_preferences() {
    let warn = Transcoder::default();
    let strict = strict_transcoder();

    let input = json!({
        "model":"m","input":"hi","max_output_tokens":64,
        "reasoning":{"effort":"none","summary":"concise"}
    });
    let responses = decode(&warn, "/v1/responses", &input);
    let mut messages = decode(
        &warn,
        "/v1/messages",
        &json!({
            "model":"m","max_tokens":64,
            "thinking":{"type":"adaptive","display":"summarized"},
            "messages":[{"role":"user","content":"hi"}]
        }),
    );
    messages.body_mut().set_reasoning_effort(Off);

    for request in [&responses, &messages] {
        let wire = encode_request_json(&warn, request, Protocol::Messages);
        assert_eq!(wire["thinking"], json!({"type":"disabled"}));
        let entries = request.context().unwrap().diagnostics().entries();
        assert!(
            entries
                .iter()
                .any(|d| d.path == "reasoning.summary" && d.kind == DiagnosticKind::Dropped),
            "{entries:?}"
        );
        assert!(matches!(
            strict.encode_request(request, Protocol::Messages),
            Err(Error::LossPolicy { message }) if message.contains("reasoning.summary")
        ));
    }

    let retry = encode_request_json(&strict, &responses, Protocol::Responses);
    assert_eq!(retry["reasoning"], input["reasoning"]);
}

#[test]
fn unknown_gemini_mime_types_route_through_output_format_support() {
    use mpx_model::capability::RouteCapabilities;

    let warn = Transcoder::default();
    let strict = strict_transcoder();
    let input = json!({
        "contents":[{"role":"user","parts":[{"text":"pick one"}]}],
        "generationConfig":{
            "responseMimeType":"text/x.enum",
            "responseJsonSchema":{"type":"STRING","enum":["A","B"]}
        }
    });
    let mut decoded = decode(&warn, "/v1beta/models/m:generateContent", &input);
    let format = decoded
        .body()
        .output_format
        .as_ref()
        .expect("unknown MIME type decoded as output_format");
    assert_eq!(format.kind.value(), None);
    assert_eq!(format.kind.text(), "text/x.enum");
    assert!(decoded.body().sampling.extensions.is_empty());

    // Native replay (and model alias) preserves MIME type and schema losslessly.
    "alias".clone_into(&mut decoded.body_mut().model);
    decoded
        .context_mut()
        .set_model_capabilities(profile(Protocol::GenerateContent, ModelMatch::Equivalent));
    let native = encode_request_json(&strict, &decoded, Protocol::GenerateContent);
    assert_eq!(native["generationConfig"], input["generationConfig"]);

    // Route manifest without structured_output rejects unknown non-text MIME types.
    decoded
        .context_mut()
        .set_route_capabilities(RouteCapabilities::default());
    assert!(matches!(
        strict.encode_request(&decoded, Protocol::GenerateContent),
        Err(Error::InvalidRequest { message, .. }) if message.contains("output_format")
    ));
    decoded.context_mut().set_route_capabilities(None);

    // Model change or cross-protocol translation drops unknown MIME type with diagnostic.
    decoded
        .context_mut()
        .set_model_capabilities(profile(Protocol::GenerateContent, ModelMatch::Different));
    let changed = encode_request_json(&warn, &decoded, Protocol::GenerateContent);
    assert!(
        changed
            .pointer("/generationConfig/responseMimeType")
            .is_none()
    );
    assert!(
        decoded
            .context()
            .unwrap()
            .diagnostics()
            .entries()
            .iter()
            .any(|d| d.path == "output_format.kind" && d.kind == DiagnosticKind::Dropped)
    );
    assert!(matches!(
        strict.encode_request(&decoded, Protocol::GenerateContent),
        Err(Error::LossPolicy { message }) if message.contains("output_format.kind")
    ));
    assert!(matches!(
        strict.encode_request(&decoded, Protocol::Responses),
        Err(Error::LossPolicy { message }) if message.contains("output_format.kind")
    ));
}

#[test]
fn service_tiers_survive_only_on_supported_protocols() {
    let warn = Transcoder::default();
    let strict = strict_transcoder();
    let messages = |tier: &str| {
        decode(
            &warn,
            "/v1/messages",
            &json!({
                "model":"m","max_tokens":64,"service_tier":tier,
                "messages":[{"role":"user","content":"hi"}]
            }),
        )
    };
    let auto = messages("auto");
    let standard = messages("standard_only");
    let priority = decode(
        &warn,
        "/v1/responses",
        &json!({
            "model":"m","input":"hi","max_output_tokens":64,"service_tier":"priority"
        }),
    );

    for (request, target, tier) in [
        (&auto, Protocol::Responses, "auto"),
        (&auto, Protocol::ChatCompletions, "auto"),
        (&standard, Protocol::Messages, "standard_only"),
        (&priority, Protocol::ChatCompletions, "priority"),
    ] {
        let wire = encode_request_json(&strict, request, target);
        assert_eq!(wire["service_tier"], tier, "{target}");
    }

    for (request, target) in [
        (&standard, Protocol::Responses),
        (&priority, Protocol::Messages),
        (&priority, Protocol::GenerateContent),
    ] {
        let wire = encode_request_json(&warn, request, target);
        assert!(wire.get("service_tier").is_none(), "{target}");
        assert!(
            matches!(
                strict.encode_request(request, target),
                Err(Error::LossPolicy { message }) if message.contains("service_tier")
            ),
            "{target}"
        );
    }
}

#[test]
fn penalties_stay_local_to_their_provider() {
    let warn = Transcoder::default();
    let strict = strict_transcoder();

    let chat = json!({
        "model":"m",
        "messages":[{"role":"user","content":"hi"}],
        "presence_penalty":0.4,
        "frequency_penalty":0.2
    });
    let decoded = decode(&warn, "/v1/chat/completions", &chat);
    assert_eq!(
        encode_request_json(&strict, &decoded, Protocol::ChatCompletions)["presence_penalty"],
        0.4
    );
    assert!(matches!(
        strict.encode_request(&decoded, Protocol::GenerateContent),
        Err(Error::LossPolicy { message }) if message.contains("presence_penalty")
    ));

    let gemini = json!({
        "contents":[{"role":"user","parts":[{"text":"hi"}]}],
        "generationConfig":{"presencePenalty":0.5,"frequencyPenalty":0.1}
    });
    let decoded = decode(&warn, "/v1beta/models/m:generateContent", &gemini);
    assert_eq!(
        encode_request_json(&strict, &decoded, Protocol::GenerateContent)["generationConfig"]["presencePenalty"],
        0.5
    );
    assert!(matches!(
        strict.encode_request(&decoded, Protocol::ChatCompletions),
        Err(Error::LossPolicy { message }) if message.contains("presencePenalty")
    ));
}

#[test]
fn shared_openai_fields_survive_storage_and_both_translation_directions() {
    let strict = strict_transcoder();
    let input = json!({
        "model":"m","input":"hi","max_output_tokens":64,"service_tier":"flex",
        "prompt_cache_key":"thread-7","prompt_cache_retention":"120m","safety_identifier":"user-hash"
    });
    let decoded = decode(&strict, "/v1/responses", &input);
    let model = decoded.body();
    assert!(model.prompt_cache.is_none());
    assert_eq!(model.service_tier, Some(ServiceTier::Flex.into()));
    let fields = [
        "prompt_cache_key",
        "prompt_cache_retention",
        "safety_identifier",
    ];
    let extras = model.extensions.wire(Protocol::Responses).unwrap();
    for key in fields {
        assert_eq!(extras[key], input[key], "{key}");
    }

    let stored = serde_json::to_vec(model).unwrap();
    let responses = http::Request::new(serde_json::from_slice(&stored).unwrap());
    assert_eq!(responses.body(), model);
    let chat = encode_request_json(&strict, &responses, Protocol::ChatCompletions);
    let decoded = decode(&strict, "/v1/chat/completions", &chat);
    let back = encode_request_json(&strict, &decoded, Protocol::Responses);
    for key in fields.into_iter().chain(["service_tier"]) {
        assert_eq!(chat[key], input[key], "{key} to Chat");
        assert_eq!(back[key], input[key], "{key} to Responses");
    }
    assert!(matches!(
        strict.encode_request(&responses, Protocol::Messages),
        Err(Error::LossPolicy { message }) if message.contains("prompt_cache_key")
    ));
}
