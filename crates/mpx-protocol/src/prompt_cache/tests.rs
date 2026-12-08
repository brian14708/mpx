use crate::test_transport::HttpTranslator as _;
use serde_json::{Value, json};

use super::*;
use crate::{
    CacheWriteHint, ContentBlock, DiagnosticKind, LossPolicy, Message, Protocol, RequestUsageHints,
    Role, Tool, Translator, prelude::*, test_support::request,
};

const CHAT: &str = "/v1/chat/completions";
const MESSAGES: &str = "/v1/messages";
const RESPONSES: &str = "/v1/responses";

fn decoded(translator: &Translator, path: &str, body: &Value) -> http::Request<ModelRequest> {
    translator.decode_http_request(request(path, body)).unwrap()
}

fn wire(
    translator: &Translator,
    request: &http::Request<ModelRequest>,
    protocol: Protocol,
) -> Value {
    serde_json::from_slice(
        &translator
            .encode_http_request(request, protocol)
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
fn openai_cache_dialect_comes_from_the_protocol() {
    let translator = Translator::default();
    for model in ["gpt-6.2-sol", "provider/chat-model"] {
        let body = json!({"model":model,
            "prompt_cache_options":{"mode":"explicit"},
            "messages":[{"role":"user","content":[
                {"type":"text","text":"prefix",
                 "prompt_cache_breakpoint":{"mode":"explicit","ttl":"30m"}}]}]});
        let decoded = decoded(&translator, CHAT, &body);
        let cache = decoded.body().prompt_cache.as_ref().unwrap();
        assert_eq!(cache.automatic, Some(AutomaticCache::Off));
        assert_eq!(cache.breakpoints.len(), 1);
        assert_eq!(cache.breakpoints[0].lifetime, Some(minimum(1_800)));
        let encoded = wire(&translator, &decoded, Protocol::ChatCompletions);
        assert_eq!(
            encoded["messages"][0]["content"][0]["prompt_cache_breakpoint"]["mode"],
            "explicit"
        );
        assert!(
            encoded["messages"][0]["content"][0]["prompt_cache_breakpoint"]
                .get("ttl")
                .is_none()
        );
    }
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
    let mut request = translator.decode_http_request(raw).unwrap();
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
    let mut decoded = decoded(&translator, RESPONSES, &body);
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
    request.messages.push(Message::text(Role::User, "suffix"));
    let prepared = translator
        .encode_http_request(&decoded, Protocol::Responses)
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
        .decode_http_request(crate::test_support::request(RESPONSES, &encoded))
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
    let decoded = decoded(&translator, RESPONSES, &body);
    let prepared = translator
        .encode_http_request(&decoded, Protocol::Responses)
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
            .request_usage_hints(serde_json::from_slice(prepared.wire.body()).unwrap())
            .cache_write,
        CacheWriteHint::Mixed
    );
}

#[test]
fn claude_round_trips_tool_instruction_and_moving_marks() {
    let translator = Translator::default();
    let body = json!({"model":"claude-sonnet-4-6","max_tokens":32,
        "tools":[{"name":"lookup","input_schema":{"type":"object"},
            "cache_control":{"type":"ephemeral","ttl":"1h"}}],
        "system":[{"type":"text","text":"policy","cache_control":{"type":"ephemeral"}}],
        "messages":[{"role":"user","content":"question"}], "cache_control":{"type":"ephemeral"}});
    let mut decoded = decoded(&translator, MESSAGES, &body);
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
    let mut decoded = decoded(&translator, MESSAGES, &body);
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
            .encode_http_request(&decoded, Protocol::Messages)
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
        let decoded = decoded(&translator, CHAT, &body);
        let result = translator.encode_http_request(&decoded, Protocol::ChatCompletions);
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
fn claude_automatic_checkpoint_shares_its_declaration_budget() {
    let translator = Translator::default();
    let mark = json!({"type":"ephemeral"});
    let system = (0..3)
        .map(|index| json!({"type":"text","text":format!("policy {index}"), "cache_control":mark}))
        .collect::<Vec<_>>();
    let body = json!({"model":"claude-sonnet-4-6","max_tokens":32,"system":system,"cache_control":mark,
        "messages":[{"role":"user","content":[{"type":"text","text":"question","cache_control":mark}]}]});
    let mut decoded = decoded(&translator, MESSAGES, &body);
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
    let decoded = decoded(&translator, RESPONSES, &body);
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
    let body = wire(&translator, &decoded, Protocol::Responses);
    assert_eq!(
        body["input"][2]["output"][0]["prompt_cache_breakpoint"]["ttl"],
        "12h"
    );
}

#[test]
fn opaque_options_reencode_only_on_the_verified_origin_account() {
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
    let decoded = translator.decode_http_request(raw).unwrap();
    let send = |scope: &crate::UpstreamScope| -> Value {
        let wire = translator
            .encode_http_request_for_upstream(&decoded, scope)
            .unwrap()
            .wire;
        serde_json::from_slice(wire.body()).unwrap()
    };
    let encoded_origin = send(&scope);
    assert_eq!(encoded_origin["model"], body["model"]);
    assert_eq!(encoded_origin["input"][0]["content"][0]["text"], "question");
    assert_eq!(
        encoded_origin["prompt_cache_options"],
        body["prompt_cache_options"]
    );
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
    let other_host = crate::UpstreamScope {
        base_uri: "https://other.test".parse().unwrap(),
        ..scope
    };
    assert!(
        send(&other_host)["prompt_cache_options"]
            .get("provider_flag")
            .is_none()
    );
}
