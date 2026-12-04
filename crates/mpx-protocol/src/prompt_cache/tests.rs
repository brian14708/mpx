use serde_json::{Value, json};

use super::*;
use crate::{
    CacheWriteHint, ContentBlock, DiagnosticKind, LossPolicy, Message, Protocol, RequestUsageHints,
    Role, Tool, Translator, prelude::*, test_support::request,
};

const CHAT: &str = "/v1/chat/completions";
const MESSAGES: &str = "/v1/messages";
const RESPONSES: &str = "/v1/responses";

fn decoded(
    translator: &Translator,
    path: &str,
    body: &Value,
    profile: PromptCacheProfile,
) -> http::Request<ModelRequest> {
    let mut raw = request(path, body);
    raw.context_mut().set_source_prompt_cache_profile(profile);
    translator.decode_request(raw).unwrap()
}

fn wire(
    translator: &Translator,
    request: &http::Request<ModelRequest>,
    protocol: Protocol,
) -> Value {
    serde_json::from_slice(
        &translator
            .encode_request(request, protocol)
            .unwrap()
            .wire
            .into_body(),
    )
    .unwrap()
}

fn minimum(seconds: u64) -> Lifetime {
    Lifetime::Minimum(seconds.try_into().unwrap())
}

#[test]
fn escaped_cache_keys_keep_their_meaning_beside_escaped_prompt_text() {
    let translator = Translator::default();
    let body = r#"{
        "model":"gpt-6.2-sol",
        "input":[{"role":"user","content":[{"type":"input_text",
            "text":"Quoted \"prompt_cache_options\": and a trailing backslash \\",
            "prompt_cache_\u0062reakpoint":{"mode":"explicit"}}]}],
        "prompt\u005fcache_options":{"mode":"explicit"}
    }"#;
    let raw = http::Request::post(RESPONSES)
        .header(http::header::CONTENT_TYPE, "application/json")
        .body(bytes::Bytes::from_static(body.as_bytes()))
        .unwrap();
    let mut request = translator.decode_request(raw).unwrap();
    let cache = request.body().prompt_cache.as_ref().unwrap();
    assert_eq!(cache.automatic, Some(AutomaticCache::Off));
    assert_eq!(cache.breakpoints.len(), 1);

    request
        .body_mut()
        .messages
        .push(Message::text(Role::User, "suffix"));
    let outgoing = wire(&translator, &request, Protocol::Responses);
    assert_eq!(outgoing["prompt_cache_options"]["mode"], "explicit");
    assert_eq!(
        outgoing["input"][0]["content"][0]["prompt_cache_breakpoint"]["mode"],
        "explicit"
    );
    assert_eq!(
        outgoing["input"][0]["content"][0]["text"],
        r#"Quoted "prompt_cache_options": and a trailing backslash \"#
    );
}

#[test]
fn responses_applies_inheritance_and_preserves_historical_declarations() {
    let translator = Translator::default();
    let mut input = (0..6)
        .map(|index| {
            json!({"type":"input_text","text":format!("part {index}"),
        "prompt_cache_breakpoint":{"mode":"explicit"}})
        })
        .collect::<Vec<_>>();
    input[1]["prompt_cache_breakpoint"]["ttl"] = json!("30m");
    let body = json!({"model":"gpt-6.2-sol","instructions":"per-turn",
        "prompt_cache_options":{"mode":"explicit","ttl":"12h"},
        "input":[{"role":"user","content":input}]});
    let mut decoded = decoded(&translator, RESPONSES, &body, PromptCacheProfile::OpenAi);
    let request = decoded.body_mut();
    let marks = &request.prompt_cache.as_ref().unwrap().breakpoints;
    assert_eq!(marks.len(), 6);
    assert_eq!(marks[0].lifetime, Some(minimum(43_200)));
    assert_eq!(marks[1].lifetime, Some(minimum(1_800)));
    assert_eq!(
        marks[0].after.gap(),
        PromptGap::Part {
            message: 0,
            part: 0
        }
    );
    request.instructions[0] = ContentBlock::text("new per-turn guidance outside the prefix");
    request.messages.push(Message::text(Role::User, "suffix"));
    let prepared = translator
        .encode_request(&decoded, Protocol::Responses)
        .unwrap();
    assert_eq!(
        prepared
            .wire
            .extensions()
            .get::<RequestUsageHints>()
            .unwrap()
            .cache_write,
        CacheWriteHint::Mixed
    );
    let encoded: Value = serde_json::from_slice(prepared.wire.body()).unwrap();
    let reparsed = decoded.body().prompt_cache.as_ref().unwrap();
    let decoded_again = translator
        .decode_request(crate::test_support::request(RESPONSES, &encoded))
        .unwrap();
    assert_eq!(
        decoded_again.body().prompt_cache.as_ref().unwrap(),
        reparsed
    );
}

#[test]
fn responses_emits_literal_default_mark_ttl_under_longer_inheritance() {
    let translator = Translator::default();
    let body = json!({"model":"gpt-6.2-sol", "prompt_cache_options":{"mode":"implicit","ttl":"12h"},
        "input":[{"role":"user","content":[{"type":"input_text","text":"prefix",
            "prompt_cache_breakpoint":{"mode":"explicit","ttl":"30m"}}]}]});
    let mut decoded = decoded(&translator, RESPONSES, &body, PromptCacheProfile::OpenAi);
    decoded.context_mut().disable_replay();
    let prepared = translator
        .encode_request(&decoded, Protocol::Responses)
        .unwrap();
    let encoded: Value = serde_json::from_slice(prepared.wire.body()).unwrap();
    assert_eq!(encoded["prompt_cache_options"]["ttl"], "12h");
    assert_eq!(
        encoded["input"][0]["content"][0]["prompt_cache_breakpoint"]["ttl"],
        "30m"
    );
    assert_eq!(
        prepared
            .wire
            .extensions()
            .get::<RequestUsageHints>()
            .unwrap()
            .cache_write,
        CacheWriteHint::Mixed
    );
    assert_eq!(
        Protocol::Responses
            .request_usage_hints(prepared.wire.body())
            .cache_write,
        CacheWriteHint::Mixed
    );
}

#[test]
fn chat_message_and_part_marks_keep_distinct_wire_positions() {
    let translator = Translator::default();
    let body = json!({"model":"gpt-5.6-sol","prompt_cache_options":{"mode":"explicit"},
        "messages":[{"role":"system","content":"system",
            "prompt_cache_breakpoint":{"mode":"explicit","ttl":"12h"}},
        {"role":"user","content":[{"type":"text","text":"prefix","prompt_cache_breakpoint":{"mode":"explicit"}},
            {"type":"text","text":"suffix"}]}]});
    let profile = PromptCacheProfile::OpenAiDeployment {
        late_instructions: false,
        chat_message_breakpoints: true,
    };
    let mut decoded = decoded(&translator, CHAT, &body, profile);
    decoded.context_mut().set_prompt_cache_profile(profile);
    let marks = &decoded.body().prompt_cache.as_ref().unwrap().breakpoints;
    assert_eq!(marks.len(), 2);
    assert_eq!(marks[0].lifetime, Some(minimum(43_200)));
    decoded
        .body_mut()
        .messages
        .push(Message::text(Role::Assistant, "history"));
    let body = wire(&translator, &decoded, Protocol::ChatCompletions);
    assert_eq!(body["messages"][0]["prompt_cache_breakpoint"]["ttl"], "12h");
    assert_eq!(
        body["messages"][1]["content"][0]["prompt_cache_breakpoint"]["mode"],
        "explicit"
    );
    assert!(body["messages"][1].get("prompt_cache_breakpoint").is_none());
}

#[test]
fn claude_round_trips_tool_instruction_and_moving_marks() {
    let translator = Translator::default();
    let body = json!({"model":"claude-sonnet-4-6","max_tokens":32,
        "tools":[{"name":"lookup","input_schema":{"type":"object"},
            "cache_control":{"type":"ephemeral","ttl":"1h"}}],
        "system":[{"type":"text","text":"policy","cache_control":{"type":"ephemeral"}}],
        "messages":[{"role":"user","content":"question"}], "cache_control":{"type":"ephemeral"}});
    let mut decoded = decoded(&translator, MESSAGES, &body, PromptCacheProfile::Anthropic);
    let cache = decoded.body().prompt_cache.as_ref().unwrap();
    assert_eq!(cache.breakpoints[0].after.gap(), PromptGap::Tool(0));
    assert_eq!(cache.breakpoints[1].after.gap(), PromptGap::Instruction(0));
    assert!(matches!(
        cache.automatic,
        Some(AutomaticCache::LastEligible { .. })
    ));
    decoded
        .body_mut()
        .messages
        .push(Message::text(Role::User, "suffix"));
    let body = wire(&translator, &decoded, Protocol::Messages);
    assert_eq!(body["tools"][0]["cache_control"]["ttl"], "1h");
    assert_eq!(body["system"][0]["cache_control"]["type"], "ephemeral");
    assert_eq!(body["cache_control"]["type"], "ephemeral");
}

#[test]
fn appends_preserve_marks_and_prefix_edits_require_rebinding() {
    let translator = Translator::default();
    let body = json!({"model":"claude-sonnet-4-6","max_tokens":32,
        "messages":[{"role":"user","content":[{"type":"text","text":"prefix","cache_control":{"type":"ephemeral"}}]}]});
    let mut decoded = decoded(&translator, MESSAGES, &body, PromptCacheProfile::Anthropic);
    let after = decoded.body().prompt_cache.as_ref().unwrap().breakpoints[0]
        .after
        .clone();
    decoded.body_mut().messages[0]
        .content
        .push(ContentBlock::text("suffix"));
    assert!(after.matches(decoded.body()));
    assert!(wire(&translator, &decoded, Protocol::Messages)["messages"][0]["content"][0]["cache_control"].is_object());
    decoded
        .body_mut()
        .tools
        .push(Tool::function("new", "Tool", json!({"type":"object"})));
    assert!(
        translator
            .encode_request(&decoded, Protocol::Messages)
            .unwrap_err()
            .to_string()
            .contains("stale")
    );
    let rebound = after.rebind(decoded.body()).unwrap();
    decoded
        .body_mut()
        .prompt_cache
        .as_mut()
        .unwrap()
        .breakpoints[0]
        .after = rebound;
    let body = wire(&translator, &decoded, Protocol::Messages);
    assert_eq!(
        body["messages"][0]["content"][0]["cache_control"]["type"],
        "ephemeral"
    );
}

#[test]
fn merging_instruction_messages_loses_the_old_prefix_under_both_policies() {
    let body = json!({"model":"gpt-5.6-sol","prompt_cache_options":{"mode":"explicit"},
        "messages":[{"role":"system","content":"first"},
            {"role":"system","content":[{"type":"text","text":"second","prompt_cache_breakpoint":{"mode":"explicit"}}]},
            {"role":"user","content":"question"}]});
    for policy in [LossPolicy::Warn, LossPolicy::Reject] {
        let translator = Translator::builder().loss_policy(policy).build();
        let mut decoded = decoded(&translator, CHAT, &body, PromptCacheProfile::OpenAi);
        decoded.context_mut().disable_replay();
        let result = translator.encode_request(&decoded, Protocol::ChatCompletions);
        if policy == LossPolicy::Reject {
            assert!(result.unwrap_err().to_string().contains("same prefix"));
        } else {
            let value: Value = serde_json::from_slice(result.unwrap().wire.body()).unwrap();
            assert_eq!(value["prompt_cache_options"]["mode"], "explicit");
            assert!(
                value["messages"][0]
                    .get("prompt_cache_breakpoint")
                    .is_none()
            );
            assert!(
                decoded
                    .context()
                    .unwrap()
                    .diagnostics()
                    .entries()
                    .iter()
                    .any(|entry| entry.kind == DiagnosticKind::Dropped
                        && entry.path.starts_with("prompt_cache.breakpoints"))
            );
        }
    }
}

#[test]
fn provider_contracts_preserve_an_explicit_opt_out() {
    let translator = Translator::default();
    let explicit = json!({"mode":"explicit"});
    let mut decoded = decoded(
        &translator,
        CHAT,
        &json!({"model":"gpt-5.6-sol",
        "prompt_cache_options":explicit, "messages":[{"role":"user","content":"hi"}]}),
        PromptCacheProfile::OpenAi,
    );
    assert_eq!(
        wire(&translator, &decoded, Protocol::ChatCompletions)["prompt_cache_options"],
        explicit
    );
    for profile in [
        PromptCacheProfile::Alibaba,
        PromptCacheProfile::Kimi,
        PromptCacheProfile::Unknown,
    ] {
        decoded.context_mut().set_prompt_cache_profile(profile);
        assert!(
            translator
                .encode_request(&decoded, Protocol::ChatCompletions)
                .unwrap_err()
                .to_string()
                .contains("opt-out")
        );
    }
}

#[test]
fn kimi_default_is_idle_while_openai_default_is_a_minimum() {
    let translator = Translator::default();
    let body = json!({"model":"gpt-5.6-sol","prompt_cache_options":{},"input":"hi"});
    for (profile, policy, seconds) in [
        (
            PromptCacheProfile::OpenAi,
            AutomaticCache::LastEligible {
                lifetime: Some(minimum(1800)),
            },
            1800,
        ),
        (
            PromptCacheProfile::Kimi,
            AutomaticCache::ProviderManaged {
                lifetime: Some(Lifetime::IdleTimeout(300.try_into().unwrap())),
            },
            300,
        ),
    ] {
        let mut decoded = decoded(&translator, RESPONSES, &body, profile);
        assert_eq!(
            decoded.body().prompt_cache.as_ref().unwrap().automatic,
            Some(policy)
        );
        decoded.context_mut().set_prompt_cache_profile(profile);
        decoded.context_mut().disable_replay();
        let wire = translator
            .encode_request(&decoded, Protocol::Responses)
            .unwrap()
            .wire;
        assert_eq!(
            wire.extensions()
                .get::<RequestUsageHints>()
                .unwrap()
                .cache_write,
            CacheWriteHint::Uniform { seconds }
        );
    }
}

#[test]
fn openrouter_cache_controls_require_the_verified_provider_profile() {
    let translator = Translator::default();
    let body = json!({"model":"google/gemini","messages":[{"role":"user","content":[
        {"type":"text","text":"a","cache_control":{"type":"ephemeral"}},
        {"type":"text","text":"b","cache_control":{"type":"ephemeral"}},
        {"type":"text","text":"c"}]}]});
    let mut decoded = decoded(
        &translator,
        CHAT,
        &body,
        PromptCacheProfile::OpenRouterGemini,
    );
    let cache = decoded.body().prompt_cache.as_ref().unwrap();
    assert_eq!(cache.breakpoints.len(), 1);
    assert_eq!(
        cache.breakpoints[0].after.gap(),
        PromptGap::Part {
            message: 0,
            part: 1
        }
    );
    assert_eq!(
        cache.breakpoints[0].lifetime,
        Some(Lifetime::Fixed(300.try_into().unwrap()))
    );
    decoded
        .context_mut()
        .set_prompt_cache_profile(PromptCacheProfile::OpenRouterGemini);
    assert_eq!(wire(&translator, &decoded, Protocol::ChatCompletions), body);
    decoded
        .context_mut()
        .set_prompt_cache_profile(PromptCacheProfile::Unknown);
    let wire = wire(&translator, &decoded, Protocol::ChatCompletions);
    assert!(
        wire["messages"][0]["content"][0]
            .get("cache_control")
            .is_none()
    );
    assert!(
        wire["messages"][0]["content"][1]
            .get("cache_control")
            .is_none()
    );
}

#[test]
fn alibaba_chat_inherits_from_the_last_valid_eligible_legacy_declaration() {
    let translator = Translator::default();
    for (trailing, seconds, count, raw_hint) in [
        (
            json!({"type":"ephemeral","ttl":"unsupported"}),
            3600,
            1,
            CacheWriteHint::Unknown,
        ),
        (
            json!({"type":"anything_else","ttl":"5m"}),
            3600,
            1,
            CacheWriteHint::Unknown,
        ),
        (
            json!({"type":"ephemeral"}),
            300,
            2,
            CacheWriteHint::Uniform { seconds: 300 },
        ),
        (
            json!({"type":"ephemeral","ttl":"5m"}),
            300,
            2,
            CacheWriteHint::Uniform { seconds: 300 },
        ),
    ] {
        let profile = PromptCacheProfile::Alibaba;
        let body = json!({"model":"qwen4-max", "messages":[{"role":"user", "content":[
            {"type":"text","text":"first", "cache_control":{"type":"ephemeral","ttl":"1h"}},
            {"type":"text","text":"second", "cache_control":trailing}
        ], "cache_control":{"type":"ephemeral","ttl":"5m"}}]});
        let scope = crate::UpstreamScope {
            protocol: Protocol::ChatCompletions,
            base_uri: "https://relay.test".parse().unwrap(),
            account_id: Some("original".into()),
        };
        let mut raw = request(CHAT, &body);
        raw.context_mut()
            .set_source_prompt_cache_scope(scope.clone());
        raw.context_mut().set_source_prompt_cache_profile(profile);
        let mut decoded = translator.decode_request(raw).unwrap();
        let cache = decoded.body().prompt_cache.as_ref().unwrap();
        assert_eq!(cache.automatic, Some(AutomaticCache::Off));
        assert_eq!(cache.breakpoints.len(), count);
        assert!(
            cache
                .breakpoints
                .iter()
                .all(|mark| mark.lifetime
                    == Some(Lifetime::IdleTimeout(seconds.try_into().unwrap())))
        );
        assert_eq!(
            Protocol::ChatCompletions
                .request_usage_hints_for(profile, body.to_string().as_bytes())
                .cache_write,
            raw_hint
        );
        decoded.context_mut().set_prompt_cache_profile(profile);
        let destination = crate::UpstreamScope {
            account_id: Some("other".into()),
            ..scope
        };
        let prepared = translator
            .encode_request_for_upstream(&decoded, &destination)
            .unwrap();
        let encoded: Value = serde_json::from_slice(prepared.wire.body()).unwrap();
        assert_eq!(
            encoded["messages"][0]["content"][0]["prompt_cache_breakpoint"],
            json!({"mode":"explicit"})
        );
        assert_eq!(
            encoded["prompt_cache_options"]["ttl"],
            if seconds == 3600 {
                json!("1h")
            } else {
                Value::Null
            }
        );
        assert_eq!(
            prepared
                .wire
                .extensions()
                .get::<RequestUsageHints>()
                .unwrap()
                .cache_write,
            CacheWriteHint::Uniform { seconds }
        );
    }
}

#[test]
fn alibaba_chat_does_not_treat_invalid_legacy_mark_as_opt_out() {
    let translator = Translator::default();
    let body = json!({"model":"qwen4-max", "prompt_cache_options":{"mode":"explicit"},
        "messages":[{"role":"user","content":[{"type":"text","text":"hello",
            "cache_control":{"type":"ephemeral","ttl":123}}]}]});
    let request = decoded(&translator, CHAT, &body, PromptCacheProfile::Alibaba);
    let cache = request.body().prompt_cache.as_ref().unwrap();
    assert_eq!(
        cache.automatic,
        Some(AutomaticCache::ProviderManaged { lifetime: None })
    );
    assert_eq!(cache.breakpoints, [] as [Breakpoint; 0]);
}

#[test]
fn opaque_root_selector_cannot_conflict_with_off_on_same_origin() {
    let scope = crate::UpstreamScope {
        protocol: Protocol::Responses,
        base_uri: "https://relay.test".parse().unwrap(),
        account_id: Some("original".into()),
    };
    for policy in [LossPolicy::Warn, LossPolicy::Reject] {
        for disable_replay in [false, true] {
            let translator = Translator::builder().loss_policy(policy).build();
            let body = json!({"model":"gpt-6.2-sol", "input":"hello",
                "prompt_cache_options":{"mode":"explicit"},
                "cache_control":{"type":"ephemeral"}});
            let mut raw = request(RESPONSES, &body);
            raw.context_mut()
                .set_source_prompt_cache_scope(scope.clone());
            let mut decoded = translator.decode_request(raw).unwrap();
            decoded
                .context_mut()
                .set_prompt_cache_profile(PromptCacheProfile::OpenAi);
            assert_eq!(
                decoded.body().prompt_cache.as_ref().unwrap().automatic,
                Some(AutomaticCache::Off)
            );
            if disable_replay {
                decoded.context_mut().disable_replay();
            }
            let result = translator.encode_request_for_upstream(&decoded, &scope);
            if policy == LossPolicy::Reject {
                assert!(
                    result
                        .unwrap_err()
                        .to_string()
                        .contains("opaque cache options conflict")
                );
            } else {
                let value: Value = serde_json::from_slice(result.unwrap().wire.body()).unwrap();
                assert_eq!(value["prompt_cache_options"], json!({"mode":"explicit"}));
                assert!(value.get("cache_control").is_none());
            }
        }
    }
}

#[test]
fn alibaba_opaque_selector_cannot_enable_automatic_caching_during_merge() {
    let translator = Translator::default();
    let profile = PromptCacheProfile::Alibaba;
    let scope = crate::UpstreamScope {
        protocol: Protocol::ChatCompletions,
        base_uri: "https://relay.test".parse().unwrap(),
        account_id: Some("original".into()),
    };
    let body = json!({"model":"qwen4-max",
        "prompt_cache_options":{"mode":"implicit","type":"unknown"},
        "messages":[{"role":"user","content":[{"type":"text","text":"hello",
            "cache_control":{"type":"ephemeral","ttl":"1h"}}]}]});
    let mut raw = request(CHAT, &body);
    raw.context_mut()
        .set_source_prompt_cache_scope(scope.clone());
    raw.context_mut().set_source_prompt_cache_profile(profile);
    let mut decoded = translator.decode_request(raw).unwrap();
    decoded.context_mut().set_prompt_cache_profile(profile);
    let cache = decoded.body().prompt_cache.as_ref().unwrap();
    assert_eq!(cache.automatic, Some(AutomaticCache::Off));
    assert_eq!(cache.breakpoints.len(), 1);
    let prepared = translator
        .encode_request_for_upstream(&decoded, &scope)
        .unwrap();
    let encoded: Value = serde_json::from_slice(prepared.wire.body()).unwrap();
    assert_eq!(encoded["prompt_cache_options"], json!({"ttl":"1h"}));
    assert_eq!(
        encoded["messages"][0]["content"][0]["prompt_cache_breakpoint"],
        json!({"mode":"explicit"})
    );
}

#[test]
fn alibaba_off_cannot_be_satisfied_by_opaque_marks_after_invalid_inheritance() {
    let translator = Translator::default();
    let scope = crate::UpstreamScope {
        protocol: Protocol::ChatCompletions,
        base_uri: "https://relay.test".parse().unwrap(),
        account_id: Some("original".into()),
    };
    let body = json!({"model":"qwen4-max", "prompt_cache_options":{"ttl":"unsupported"},
        "messages":[{"role":"user","content":[{"type":"text","text":"hello",
            "cache_control":{"type":"ephemeral","ttl":"1h"}}]}]});
    let mut raw = request(CHAT, &body);
    raw.context_mut()
        .set_source_prompt_cache_scope(scope.clone());
    raw.context_mut()
        .set_source_prompt_cache_profile(PromptCacheProfile::Alibaba);
    let mut decoded = translator.decode_request(raw).unwrap();
    decoded
        .context_mut()
        .set_prompt_cache_profile(PromptCacheProfile::Alibaba);
    let cache = decoded.body().prompt_cache.as_ref().unwrap();
    assert_eq!(cache.automatic, Some(AutomaticCache::Off));
    assert_eq!(cache.breakpoints, [] as [Breakpoint; 0]);
    assert!(
        translator
            .encode_request_for_upstream(&decoded, &scope)
            .unwrap_err()
            .to_string()
            .contains("opt-out")
    );
}

#[test]
fn removing_the_last_alibaba_mark_fails_under_warn() {
    let translator = Translator::default();
    let body = json!({"model":"qwen4-max", "prompt_cache_options":{"mode":"explicit","ttl":"1h"},
        "messages":[{"role":"system","content":"first"}, {"role":"system","content":[
            {"type":"text","text":"second","prompt_cache_breakpoint":{"mode":"explicit"}}]},
            {"role":"user","content":"question"}]});
    let mut decoded = decoded(&translator, CHAT, &body, PromptCacheProfile::Alibaba);
    assert_eq!(
        decoded.body().prompt_cache.as_ref().unwrap().breakpoints[0].lifetime,
        Some(Lifetime::IdleTimeout(3600.try_into().unwrap()))
    );
    decoded
        .context_mut()
        .set_prompt_cache_profile(PromptCacheProfile::Alibaba);
    decoded.context_mut().disable_replay();
    let error = translator
        .encode_request(&decoded, Protocol::ChatCompletions)
        .unwrap_err();
    assert!(error.to_string().contains("opt-out"));
}

#[test]
fn claude_automatic_checkpoint_shares_its_declaration_budget() {
    let translator = Translator::default();
    let mark = json!({"type":"ephemeral"});
    let system = (0..3)
        .map(|index| json!({"type":"text","text":format!("policy {index}"), "cache_control":mark}))
        .collect::<Vec<_>>();
    let body = json!({"model":"claude-sonnet-4-6","max_tokens":32,"system":system,"cache_control":mark,
        "messages":[{"role":"user","content":[{"type":"text","text":"question","cache_control":mark}]}]});
    let mut decoded = decoded(&translator, MESSAGES, &body, PromptCacheProfile::Anthropic);
    decoded.context_mut().disable_replay();
    assert_eq!(
        wire(&translator, &decoded, Protocol::Messages)["cache_control"],
        mark
    );
    decoded.body_mut().messages[0]
        .content
        .push(ContentBlock::text("new last block"));
    let encoded = wire(&translator, &decoded, Protocol::Messages);
    assert!(encoded.get("cache_control").is_none());
    assert_eq!(encoded["messages"][0]["content"][0]["cache_control"], mark);
    assert!(
        decoded
            .context()
            .unwrap()
            .diagnostics()
            .entries()
            .iter()
            .any(|entry| entry.path == "prompt_cache.automatic")
    );
}

#[test]
fn responses_tool_result_parts_use_the_openai_default_mode() {
    let translator = Translator::default();
    let body = json!({"model":"gpt-6.2-sol","prompt_cache_options":{"mode":"explicit"},"input":[
        {"role":"user","content":"question"},
        {"type":"function_call","call_id":"call_1","name":"lookup","arguments":"{}"},
        {"type":"function_call_output","call_id":"call_1","output":[
            {"type":"input_text","text":"result prefix","prompt_cache_breakpoint":{"ttl":"12h"}},
            {"type":"input_text","text":"result tail"}]},
        {"role":"user","content":"finish the task"}]});
    let mut decoded = decoded(&translator, RESPONSES, &body, PromptCacheProfile::OpenAi);
    let mark = &decoded.body().prompt_cache.as_ref().unwrap().breakpoints[0];
    assert_eq!(
        mark.after.gap(),
        PromptGap::ToolResultPart {
            message: 2,
            part: 0,
            result_part: 0
        }
    );
    assert_eq!(mark.lifetime, Some(minimum(43_200)));
    decoded.context_mut().disable_replay();
    let body = wire(&translator, &decoded, Protocol::Responses);
    assert_eq!(
        body["input"][2]["output"][0]["prompt_cache_breakpoint"]["ttl"],
        "12h"
    );
}

#[test]
fn opaque_options_replay_only_on_the_verified_origin_account() {
    let translator = Translator::default();
    let scope = crate::UpstreamScope {
        protocol: Protocol::Responses,
        base_uri: "https://relay.test".parse().unwrap(),
        account_id: Some("original".into()),
    };
    let body = json!({"model":"gpt-6.2-sol","input":"question",
        "prompt_cache_options":{"mode":"implicit","provider_flag":true}});
    let mut raw = request(RESPONSES, &body);
    raw.context_mut()
        .set_source_prompt_cache_scope(scope.clone());
    let mut decoded = translator.decode_request(raw).unwrap();
    decoded
        .context_mut()
        .set_prompt_cache_profile(PromptCacheProfile::OpenAi);
    let send = |scope: &crate::UpstreamScope| -> Value {
        let wire = translator
            .encode_request_for_upstream(&decoded, scope)
            .unwrap()
            .wire;
        serde_json::from_slice(wire.body()).unwrap()
    };
    assert_eq!(send(&scope), body);
    let other = crate::UpstreamScope {
        account_id: Some("other".into()),
        ..scope
    };
    let changed = send(&other);
    assert_eq!(changed["prompt_cache_options"]["mode"], "implicit");
    assert!(
        changed["prompt_cache_options"]
            .get("provider_flag")
            .is_none()
    );
}
