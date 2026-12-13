use mpx_protocol::{Protocol, RequestExt as _, Transcoder};
use mpx_tower::transport::HttpTranscoder as _;
use serde_json::{Value, json};

use crate::request;

/// Decodes a client request, encodes it for `target`, and returns the
/// upstream body with the repair messages recorded.
fn repaired(path: &str, input: &Value, target: Protocol) -> (Value, Vec<String>) {
    let transcoder = Transcoder::default();
    let decoded = transcoder
        .decode_http_request(request(path, input))
        .expect("request decodes");
    let encoded = transcoder
        .encode_http_request(&decoded, target)
        .expect("request encodes");
    let body = serde_json::from_slice(&encoded.wire.into_body()).expect("upstream body is JSON");
    let diagnostics = decoded
        .context()
        .unwrap()
        .diagnostics()
        .entries()
        .into_iter()
        .map(|diagnostic| diagnostic.message)
        .collect();
    (body, diagnostics)
}

fn call(id: &str) -> Value {
    json!({"id":id,"type":"function","function":{"name":"lookup","arguments":"{}"}})
}

fn has(diagnostics: &[String], needle: &str) -> bool {
    diagnostics.iter().any(|message| message.contains(needle))
}

#[test]
fn results_after_other_messages_move_into_place_in_call_order() {
    let (body, diagnostics) = repaired(
        "/v1/chat/completions",
        &json!({"model":"m","messages":[
            {"role":"user","content":"go"},
            {"role":"assistant","content":null,"tool_calls":[call("a"),call("b")]},
            {"role":"system","content":"note"},
            {"role":"tool","tool_call_id":"b","content":"B"},
            {"role":"user","content":"steer"},
            {"role":"tool","tool_call_id":"a","content":"A"}
        ]}),
        Protocol::Messages,
    );
    let messages = body["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 4, "{body}");
    let content = messages[2]["content"].as_array().unwrap();
    assert_eq!(content[0]["tool_use_id"], "a");
    assert_eq!(content[1]["tool_use_id"], "b");
    assert_eq!(content[2]["text"], "steer");
    assert_eq!(messages[3]["role"], "system");
    assert_eq!(messages[3]["content"][0]["text"], "note");
    assert!(has(&diagnostics, "moved after the results"));
    assert!(has(
        &diagnostics,
        "system updates moved after the user turn"
    ));
}

#[test]
fn a_second_result_for_one_call_is_dropped() {
    let (body, diagnostics) = repaired(
        "/v1/chat/completions",
        &json!({"model":"m","messages":[
            {"role":"user","content":"go"},
            {"role":"assistant","content":null,"tool_calls":[call("a")]},
            {"role":"tool","tool_call_id":"a","content":"first"},
            {"role":"tool","tool_call_id":"a","content":"second"}
        ]}),
        Protocol::Messages,
    );
    let content = body["messages"][2]["content"].as_array().unwrap();
    assert_eq!(content.len(), 1, "{body}");
    assert_eq!(content[0]["content"][0]["text"], "first");
    assert!(has(&diagnostics, "second result"));
}

#[test]
fn orphan_results_become_user_text() {
    let (body, diagnostics) = repaired(
        "/v1/chat/completions",
        &json!({"model":"m","messages":[
            {"role":"user","content":"hi"},
            {"role":"tool","tool_call_id":"ghost","content":"orphan output"}
        ]}),
        Protocol::Messages,
    );
    let text = body.to_string();
    assert!(!text.contains("tool_result"), "{body}");
    assert!(text.contains("orphan output"));
    assert!(has(&diagnostics, "orphan tool result"));

    // A result that answers an earlier exchange's call is an orphan too.
    let (body, _) = repaired(
        "/v1/chat/completions",
        &json!({"model":"m","messages":[
            {"role":"user","content":"go"},
            {"role":"assistant","content":null,"tool_calls":[call("a")]},
            {"role":"tool","tool_call_id":"a","content":"A"},
            {"role":"assistant","content":"done"},
            {"role":"tool","tool_call_id":"a","content":"late"}
        ]}),
        Protocol::Messages,
    );
    let messages = body["messages"].as_array().unwrap();
    assert_eq!(messages.last().unwrap()["content"][0]["text"], "late");
}

#[test]
fn unanswered_calls_receive_a_missing_result_error() {
    let (body, diagnostics) = repaired(
        "/v1/chat/completions",
        &json!({"model":"m","messages":[
            {"role":"user","content":"go"},
            {"role":"assistant","content":null,"tool_calls":[call("a"),call("b")]},
            {"role":"tool","tool_call_id":"b","content":"B"},
            {"role":"user","content":"next"}
        ]}),
        Protocol::Messages,
    );
    let content = body["messages"][2]["content"].as_array().unwrap();
    assert_eq!(content[0]["tool_use_id"], "a");
    assert_eq!(content[0]["is_error"], true);
    assert!(
        content[0]["content"][0]["text"]
            .as_str()
            .unwrap()
            .starts_with("Tool result missing")
    );
    assert_eq!(content[1]["tool_use_id"], "b");
    assert_eq!(content[2]["text"], "next");
    assert!(has(&diagnostics, "unanswered call `a`"));
}

#[test]
fn empty_assistant_messages_inside_an_exchange_are_dropped() {
    let (body, diagnostics) = repaired(
        "/v1/chat/completions",
        &json!({"model":"m","messages":[
            {"role":"user","content":"go"},
            {"role":"assistant","content":null,"tool_calls":[call("a"),call("b")]},
            {"role":"tool","tool_call_id":"a","content":"A"},
            {"role":"assistant","content":""},
            {"role":"tool","tool_call_id":"b","content":"B"}
        ]}),
        Protocol::Messages,
    );
    let messages = body["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 3, "{body}");
    let ids = messages[2]["content"]
        .as_array()
        .unwrap()
        .iter()
        .map(|block| block["tool_use_id"].as_str().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(ids, ["a", "b"]);
    assert!(has(&diagnostics, "empty assistant message"));
}

#[test]
fn same_protocol_messages_histories_are_repaired() {
    let (body, diagnostics) = repaired(
        "/v1/messages",
        &json!({"model":"m","max_tokens":64,"messages":[
            {"role":"user","content":"go"},
            {"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"lookup","input":{}}]},
            {"role":"user","content":[
                {"type":"text","text":"before"},
                {"type":"tool_result","tool_use_id":"toolu_1","content":"R"}
            ]}
        ]}),
        Protocol::Messages,
    );
    let content = body["messages"][2]["content"].as_array().unwrap();
    assert_eq!(content[0]["type"], "tool_result", "{body}");
    assert_eq!(content[1]["text"], "before");
    assert!(has(&diagnostics, "moved after the results"));
}

#[test]
fn same_protocol_histories_with_reordered_results_still_keep_their_pairs() {
    let input = json!({"model":"m","max_tokens":64,
        "tools":[{"name":"lookup","input_schema":{"type":"object","properties":{}}}],
        "messages":[
        {"role":"user","content":"go"},
        {"role":"assistant","content":[
            {"type":"tool_use","id":"toolu_1","name":"lookup","input":{}},
            {"type":"tool_use","id":"toolu_2","name":"lookup","input":{}}]},
        {"role":"user","content":[
            {"type":"tool_result","tool_use_id":"toolu_2","content":"2"},
            {"type":"tool_result","tool_use_id":"toolu_1","content":"1"},
            {"type":"text","text":"after"}
        ]}
    ]});
    let (body, diagnostics) = repaired("/v1/messages", &input, Protocol::Messages);
    let results = &body["messages"][2]["content"];
    assert_eq!(results[0]["tool_use_id"], "toolu_1");
    assert_eq!(results[0]["content"][0]["text"], "1");
    assert_eq!(results[1]["tool_use_id"], "toolu_2");
    assert_eq!(results[1]["content"][0]["text"], "2");
    assert!(diagnostics.is_empty(), "{diagnostics:?}");
}

#[test]
fn same_protocol_gemini_histories_are_repaired() {
    let (body, diagnostics) = repaired(
        "/v1beta/models/gemini:generateContent",
        &json!({"contents":[
            {"role":"user","parts":[{"text":"go"}]},
            {"role":"model","parts":[{"functionCall":{"id":"c1","name":"lookup","args":{}}}]},
            {"role":"user","parts":[{"text":"no answer"}]}
        ]}),
        Protocol::GenerateContent,
    );
    let parts = body["contents"][2]["parts"].as_array().unwrap();
    assert_eq!(parts[0]["functionResponse"]["id"], "c1", "{body}");
    assert!(has(&diagnostics, "unanswered call `c1`"));
}

#[test]
fn reused_call_identifiers_are_renamed_per_exchange() {
    let (body, diagnostics) = repaired(
        "/v1/chat/completions",
        &json!({"model":"m","messages":[
            {"role":"user","content":"go"},
            {"role":"assistant","content":null,"tool_calls":[call("call_0")]},
            {"role":"tool","tool_call_id":"call_0","content":"first"},
            {"role":"user","content":"again"},
            {"role":"assistant","content":null,"tool_calls":[call("call_0")]},
            {"role":"tool","tool_call_id":"call_0","content":"second"}
        ]}),
        Protocol::Messages,
    );
    let messages = body["messages"].as_array().unwrap();
    assert_eq!(messages[1]["content"][0]["id"], "call_0", "{body}");
    assert_eq!(messages[2]["content"][0]["tool_use_id"], "call_0");
    assert_eq!(messages[3]["content"][0]["id"], "call_0_2");
    assert_eq!(messages[4]["content"][0]["tool_use_id"], "call_0_2");
    assert_eq!(messages[4]["content"][0]["content"][0]["text"], "second");
    assert!(has(&diagnostics, "renamed"));
}

#[test]
fn same_protocol_chat_repairs_reach_the_wire() {
    let input = json!({"model":"m","messages":[
        {"role":"user","content":"hi"},
        {"role":"tool","tool_call_id":"ghost","content":"orphan output"}
    ]});
    let (body, diagnostics) = repaired("/v1/chat/completions", &input, Protocol::ChatCompletions);
    let messages = body["messages"].as_array().unwrap();
    assert!(
        messages.iter().all(|message| message["role"] != "tool"),
        "{body}"
    );
    assert!(body.to_string().contains("orphan output"));
    assert!(has(&diagnostics, "orphan tool result"));
}

#[test]
fn same_protocol_chat_decode_repairs_reach_the_wire() {
    // Decode-time repairs must reach the re-encoded upstream request.
    let (body, diagnostics) = repaired(
        "/v1/chat/completions",
        &json!({"model":"m","messages":[
            {"role":"user","content":"go"},
            {"role":"assistant"},
            {"role":"user","content":"again"},
            {"role":"assistant","tool_calls":[
                {"type":"function","function":{"name":"lookup","arguments":"{}"}}]},
            {"role":"tool","content":"R"}
        ]}),
        Protocol::ChatCompletions,
    );
    let messages = body["messages"].as_array().unwrap();
    assert!(
        messages.iter().all(|message| message["role"] != "assistant"
            || message.get("tool_calls").is_some()
            || message.get("content").is_some()),
        "silent assistant replayed: {body}"
    );
    let call = messages
        .iter()
        .find_map(|message| message["tool_calls"].get(0))
        .expect("tool call kept");
    assert!(
        call["id"].as_str().is_some_and(|id| !id.is_empty()),
        "{body}"
    );
    assert!(has(&diagnostics, "synthesized"), "{diagnostics:?}");
}
