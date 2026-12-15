use http::StatusCode;
use serde_json::{Value, json};

use crate::{
    LossPolicy, RequestExt as _, Transcoder, UpstreamScope,
    codec_test_support::json_body,
    test_support::{
        decode_request_json as decoded, encode_request_json as wire, request, strict_transcoder,
        wire_json,
    },
};
use mpx_model::prompt_cache::{AutomaticCache, Lifetime, PromptGap};
use mpx_model::{Block, CacheWriteHint, Message, Protocol, RequestUsageHints, Role, Tool};

const CHAT: &str = "/v1/chat/completions";
const MESSAGES: &str = "/v1/messages";
const RESPONSES: &str = "/v1/responses";

fn minimum(seconds: u64) -> Lifetime {
    Lifetime::Minimum(seconds.try_into().unwrap())
}

#[test]
fn openai_cache_dialect_comes_from_the_protocol() {
    let transcoder = Transcoder::default();
    for model in ["gpt-6.2-sol", "provider/chat-model"] {
        let body = json!({"model":model,
            "prompt_cache_options":{"mode":"explicit"},
            "messages":[{"role":"user","content":[
                {"type":"text","text":"prefix",
                 "prompt_cache_breakpoint":{"mode":"explicit","ttl":"30m"}}]}]});
        let decoded = decoded(&transcoder, CHAT, &body);
        let cache = decoded.body().prompt_cache.as_ref().unwrap();
        assert_eq!(cache.automatic, Some(AutomaticCache::Off));
        assert_eq!(cache.breakpoints.len(), 1);
        assert_eq!(cache.breakpoints[0].lifetime, Some(minimum(1_800)));
        let encoded = wire(&transcoder, &decoded, Protocol::ChatCompletions);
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
    let transcoder = Transcoder::default();
    let body = r#"{
        "model":"gpt-6.2-sol",
        "input":[{"role":"user","content":[{"type":"input_text",
            "text":"Quoted \"prompt_cache_options\": and a trailing backslash \\",
            "prompt_cache_\u0062reakpoint":{"mode":"explicit"}}]}],
        "prompt\u005fcache_options":{"mode":"explicit"}
    }"#;
    let raw = http::Request::post(RESPONSES)
        .header(http::header::CONTENT_TYPE, "application/json")
        .body(body.as_bytes())
        .unwrap();
    let mut request = transcoder.decode_json_request(raw).unwrap();
    let cache = request.body().prompt_cache.as_ref().unwrap();
    assert_eq!(cache.automatic, Some(AutomaticCache::Off));
    assert_eq!(cache.breakpoints.len(), 1);

    request
        .body_mut()
        .messages
        .push(Message::text(Role::User, "suffix"));
    let outgoing = wire(&transcoder, &request, Protocol::Responses);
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
    let transcoder = Transcoder::default();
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
    let mut decoded = decoded(&transcoder, RESPONSES, &body);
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
    let prepared = transcoder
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
    let encoded = wire_json(&prepared);
    let reparsed = decoded.body().prompt_cache.as_ref().unwrap();
    let decoded_again = transcoder
        .decode_json_request(crate::test_support::request(RESPONSES, &encoded))
        .unwrap();
    assert_eq!(
        decoded_again.body().prompt_cache.as_ref().unwrap(),
        reparsed
    );
}

#[test]
fn responses_emits_literal_default_mark_ttl_under_longer_inheritance() {
    let transcoder = Transcoder::default();
    let body = json!({"model":"gpt-6.2-sol", "prompt_cache_options":{"mode":"implicit","ttl":"12h"},
        "input":[{"role":"user","content":[{"type":"input_text","text":"prefix",
            "prompt_cache_breakpoint":{"mode":"explicit","ttl":"30m"}}]}]});
    let decoded = decoded(&transcoder, RESPONSES, &body);
    let prepared = transcoder
        .encode_request(&decoded, Protocol::Responses)
        .unwrap();
    let encoded = wire_json(&prepared);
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
        crate::request_usage_hints(
            Protocol::Responses,
            serde_json::from_str(prepared.wire.body().get()).unwrap()
        )
        .cache_write,
        CacheWriteHint::Mixed
    );
}

#[test]
fn translated_messages_use_the_selected_route_cache_placement_and_lifetime() {
    use std::time::Duration;

    let transcoder = Transcoder::default();
    let request = decoded(
        &transcoder,
        "/v1/chat/completions",
        &json!({
            "model":"m", "max_completion_tokens":64,
            "messages":[{"role":"system","content":"policy"},{"role":"user","content":"hello"}]
        }),
    );
    let prepared = transcoder
        .encode_request(&request, Protocol::Messages)
        .unwrap();
    let wire = wire_json(&prepared);
    assert_eq!(
        wire["system"][0]["cache_control"],
        json!({"type":"ephemeral"})
    );

    let route = Transcoder::builder()
        .messages_automatic_cache(true)
        .default_prompt_cache_duration(Duration::from_hours(1))
        .build();
    let prepared = route.encode_request(&request, Protocol::Messages).unwrap();
    let wire = wire_json(&prepared);
    assert_eq!(
        wire["cache_control"],
        json!({"type":"ephemeral","ttl":"1h"})
    );
    assert!(wire["system"][0].get("cache_control").is_none());
}

#[test]
fn claude_round_trips_tool_instruction_and_moving_marks() {
    let transcoder = Transcoder::default();
    let body = json!({"model":"claude-sonnet-4-8","max_tokens":32,
        "tools":[{"name":"lookup","input_schema":{"type":"object"},
            "cache_control":{"type":"ephemeral","ttl":"1h"}}],
        "system":[{"type":"text","text":"policy","cache_control":{"type":"ephemeral"}}],
        "messages":[{"role":"user","content":"question"}], "cache_control":{"type":"ephemeral"}});
    let mut decoded = decoded(&transcoder, MESSAGES, &body);
    let cache = decoded.body().prompt_cache.as_ref().unwrap();
    assert_eq!(cache.breakpoints[0].after.gap(), PromptGap::Tool(0));
    assert_eq!(
        cache.breakpoints[1].after.gap(),
        PromptGap::Part {
            message: 0,
            part: 0
        }
    );
    assert!(matches!(
        cache.automatic,
        Some(AutomaticCache::LastEligible { .. })
    ));
    decoded
        .body_mut()
        .messages
        .push(Message::text(Role::User, "suffix"));
    let body = wire(&transcoder, &decoded, Protocol::Messages);
    assert_eq!(body["tools"][0]["cache_control"]["ttl"], "1h");
    assert_eq!(body["system"][0]["cache_control"]["type"], "ephemeral");
    assert_eq!(body["cache_control"]["type"], "ephemeral");
}

#[test]
fn appends_preserve_marks_and_prefix_edits_require_rebinding() {
    let transcoder = Transcoder::default();
    let body = json!({"model":"claude-sonnet-4-8","max_tokens":32,
        "messages":[{"role":"user","content":[{"type":"text","text":"prefix","cache_control":{"type":"ephemeral"}}]}]});
    let mut decoded = decoded(&transcoder, MESSAGES, &body);
    let after = decoded.body().prompt_cache.as_ref().unwrap().breakpoints[0]
        .after
        .clone();
    decoded.body_mut().messages[0]
        .content
        .push(Block::text("suffix"));
    assert!(after.matches(decoded.body()));
    assert!(wire(&transcoder, &decoded, Protocol::Messages)["messages"][0]["content"][0]["cache_control"].is_object());
    decoded
        .body_mut()
        .tools
        .push(Tool::function("new", "Tool", json!({"type":"object"})));
    assert!(
        transcoder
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
    let body = wire(&transcoder, &decoded, Protocol::Messages);
    assert_eq!(
        body["messages"][0]["content"][0]["cache_control"]["type"],
        "ephemeral"
    );
}

#[test]
fn chat_instruction_boundaries_preserve_cache_breakpoints() {
    let body = json!({"model":"gpt-5.6-sol","prompt_cache_options":{"mode":"explicit"},
        "messages":[{"role":"system","content":"first"},
            {"role":"system","content":[{"type":"text","text":"second","prompt_cache_breakpoint":{"mode":"explicit"}}]},
            {"role":"user","content":"question"}]});
    for policy in [LossPolicy::Warn, LossPolicy::Reject] {
        let transcoder = Transcoder::builder().loss_policy(policy).build();
        let decoded = decoded(&transcoder, CHAT, &body);
        let encoded = transcoder
            .encode_request(&decoded, Protocol::ChatCompletions)
            .unwrap();
        let value = wire_json(&encoded);
        assert_eq!(value["prompt_cache_options"]["mode"], "explicit");
        assert_eq!(value["messages"][0]["role"], "system");
        assert_eq!(value["messages"][1]["role"], "system");
        assert_eq!(
            value["messages"][1]["content"][0]["prompt_cache_breakpoint"]["mode"],
            "explicit"
        );
        assert!(encoded.reply.diagnostics().is_empty());
    }
}

#[test]
fn claude_automatic_checkpoint_shares_its_declaration_budget() {
    let transcoder = Transcoder::default();
    let mark = json!({"type":"ephemeral"});
    let system = (0..3)
        .map(|index| json!({"type":"text","text":format!("policy {index}"), "cache_control":mark}))
        .collect::<Vec<_>>();
    let body = json!({"model":"claude-sonnet-4-8","max_tokens":32,"system":system,"cache_control":mark,
        "messages":[{"role":"user","content":[{"type":"text","text":"question","cache_control":mark}]}]});
    let mut decoded = decoded(&transcoder, MESSAGES, &body);
    assert_eq!(
        wire(&transcoder, &decoded, Protocol::Messages)["cache_control"],
        mark
    );
    decoded.body_mut().messages[1]
        .content
        .push(Block::text("new last block"));
    let encoded = wire(&transcoder, &decoded, Protocol::Messages);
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
    let transcoder = Transcoder::default();
    let body = json!({"model":"gpt-6.2-sol","prompt_cache_options":{"mode":"explicit"},"input":[
        {"role":"user","content":"question"},
        {"type":"function_call","call_id":"call_1","name":"lookup","arguments":"{}"},
        {"type":"function_call_output","call_id":"call_1","output":[
            {"type":"input_text","text":"result prefix","prompt_cache_breakpoint":{"ttl":"12h"}},
            {"type":"input_text","text":"result tail"}]},
        {"role":"user","content":"finish the task"}]});
    let decoded = decoded(&transcoder, RESPONSES, &body);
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
    let body = wire(&transcoder, &decoded, Protocol::Responses);
    assert_eq!(
        body["input"][2]["output"][0]["prompt_cache_breakpoint"]["ttl"],
        "12h"
    );
}

#[test]
fn opaque_options_reencode_only_on_the_verified_origin_account() {
    let transcoder = Transcoder::default();
    let scope = UpstreamScope {
        protocol: Protocol::Responses,
        base_uri: "https://relay.test".parse().unwrap(),
        account_id: Some("original".into()),
    };
    let body = json!({"model":"gpt-6.2-sol","input":"question",
        "prompt_cache_options":{"mode":"implicit","provider_flag":true}});
    let mut raw = request(RESPONSES, &body);
    raw.context_mut()
        .set_source_prompt_cache_scope(scope.clone());
    let decoded = transcoder.decode_json_request(raw).unwrap();
    let send = |scope: &UpstreamScope| -> Value {
        let wire = transcoder
            .encode_request_for_upstream(&decoded, scope)
            .unwrap()
            .wire;
        serde_json::from_str(wire.body().get()).unwrap()
    };
    let encoded_origin = send(&scope);
    assert_eq!(encoded_origin["model"], body["model"]);
    assert_eq!(encoded_origin["input"][0]["content"][0]["text"], "question");
    assert_eq!(
        encoded_origin["prompt_cache_options"],
        body["prompt_cache_options"]
    );
    let other = UpstreamScope {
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
    let other_host = UpstreamScope {
        base_uri: "https://other.test".parse().unwrap(),
        ..scope
    };
    assert!(
        send(&other_host)["prompt_cache_options"]
            .get("provider_flag")
            .is_none()
    );
}

fn cache_error(
    reply: &crate::ReplyTranscoder,
    status: StatusCode,
    field: &str,
) -> http::Extensions {
    let error = json!({"error":{
        "type":"invalid_request_error", "param":field, "message":format!("Unknown parameter: {field}")
    }});
    let response = http::Response::builder()
        .status(status)
        .body(json_body(&error))
        .unwrap();
    reply
        .decode_reply(response)
        .unwrap()
        .into_parts()
        .0
        .extensions
}

#[test]
fn cache_rejections_are_learned_only_for_the_attempted_route_and_model() {
    let transcoder = Transcoder::default();
    let scope = UpstreamScope {
        protocol: Protocol::Responses,
        base_uri: "https://relay.test/team".parse().unwrap(),
        account_id: Some("first".into()),
    };
    let request = http::Request::new(
        mpx_model::ModelRequest::builder()
            .model("first")
            .messages([Message::user("hi")])
            .prompt_cache(
                mpx_model::PromptCachePolicy::builder()
                    .automatic(AutomaticCache::ProviderManaged { lifetime: None })
                    .build(),
            )
            .build(),
    );
    let original = request.body().clone();
    let mut other = request.clone();
    other.body_mut().model = "second".into();
    let attempt = transcoder
        .encode_request_for_upstream(&request, &scope)
        .unwrap();
    let options = "prompt_cache_options";
    assert_eq!(wire_json(&attempt)[options]["mode"], "implicit");
    let rejection = cache_error(&attempt.reply, StatusCode::BAD_REQUEST, options);
    assert!(!transcoder.prepare_cache_retry(&other, &rejection));
    assert!(!strict_transcoder().prepare_cache_retry(&request, &rejection));
    let shared = transcoder.clone();
    let has_options = |request: &http::Request<mpx_model::ModelRequest>, scope: &UpstreamScope| {
        wire_json(&shared.encode_request_for_upstream(request, scope).unwrap())
            .get(options)
            .is_some()
    };
    assert!(has_options(&request, &scope));
    assert!(transcoder.prepare_cache_retry(&request, &rejection));
    assert!(attempt.reply.diagnostics().is_empty());
    assert!(!has_options(&request, &scope));
    assert!(has_options(&other, &scope));
    assert!(has_options(
        &request,
        &UpstreamScope {
            account_id: Some("second".into()),
            ..scope.clone()
        }
    ));
    assert!(has_options(
        &request,
        &UpstreamScope {
            base_uri: "https://relay.test/other".parse().unwrap(),
            ..scope.clone()
        }
    ));
    assert!(has_options(
        &request,
        &UpstreamScope {
            protocol: Protocol::ChatCompletions,
            ..scope
        }
    ));
    assert_eq!(request.body(), &original);
}

#[test]
fn cache_retry_requires_a_bad_request_naming_a_field_sent_on_that_attempt() {
    let transcoder = Transcoder::default();
    let scope = UpstreamScope {
        protocol: Protocol::Responses,
        base_uri: "https://relay.test".parse().unwrap(),
        account_id: None,
    };
    let request = decoded(
        &transcoder,
        RESPONSES,
        &json!({
            "model":"m", "input":"hi", "prompt_cache_options":{"mode":"implicit"}
        }),
    );
    let initial = transcoder
        .encode_request_for_upstream(&request, &scope)
        .unwrap();
    let options = "prompt_cache_options";
    for (status, field) in [
        (StatusCode::UNPROCESSABLE_ENTITY, options),
        (
            StatusCode::BAD_REQUEST,
            "input[0].content[0].prompt_cache_breakpoint",
        ),
    ] {
        let extensions = cache_error(&initial.reply, status, field);
        assert!(!transcoder.prepare_cache_retry(&request, &extensions));
    }
    let unscoped = transcoder.encode_request(&request, scope.protocol).unwrap();
    let extensions = cache_error(&unscoped.reply, StatusCode::BAD_REQUEST, options);
    assert!(!transcoder.prepare_cache_retry(&request, &extensions));
    let extensions = cache_error(&initial.reply, StatusCode::BAD_REQUEST, options);
    assert!(transcoder.prepare_cache_retry(&request, &extensions));
    let retry = transcoder
        .encode_request_for_upstream(&request, &scope)
        .unwrap();
    assert!(wire_json(&retry).get(options).is_none());
    let extensions = cache_error(&retry.reply, StatusCode::BAD_REQUEST, options);
    assert!(!transcoder.prepare_cache_retry(&request, &extensions));
}
