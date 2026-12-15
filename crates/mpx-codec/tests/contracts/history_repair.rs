use mpx_codec::{RequestExt as _, Transcoder};
use mpx_model::Protocol;
use serde_json::{Value, json};

use crate::request;

/// Decodes a client request, encodes it for `target`, and returns the
/// upstream body with the repair messages recorded.
fn repaired(path: &str, input: &Value, target: Protocol) -> (Value, Vec<String>) {
    let transcoder = Transcoder::default();
    let decoded = transcoder
        .decode_json_request(request(path, input))
        .expect("request decodes");
    let encoded = transcoder
        .encode_request(&decoded, target)
        .expect("request encodes");
    let body = serde_json::from_str(encoded.wire.body().get()).expect("upstream body is JSON");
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

#[test]
fn missing_ids_pair_parallel_history_without_reusing_reported_ids() {
    let cases = [
        (
            "/v1/responses",
            json!({"model":"m","input":[
                {"type":"function_call","name":"a","arguments":"{}"},
                {"type":"function_call","name":"b","arguments":"{}"},
                {"type":"function_call","name":"c","call_id":"call_0","arguments":"{}"},
                {"type":"function_call_output","output":"A"},
                {"type":"function_call_output","output":"B"},
                {"type":"function_call_output","call_id":"call_0","output":"C"}
            ]}),
        ),
        (
            "/v1/messages",
            json!({"model":"m","max_tokens":10,"messages":[
                {"role":"assistant","content":[
                    {"type":"tool_use","name":"a","input":{}},
                    {"type":"tool_use","name":"b","input":{}},
                    {"type":"tool_use","name":"c","id":"call_0","input":{}}
                ]},
                {"role":"user","content":[
                    {"type":"tool_result","content":"A"},
                    {"type":"tool_result","content":"B"},
                    {"type":"tool_result","tool_use_id":"call_0","content":"C"}
                ]}
            ]}),
        ),
        (
            "/v1beta/models/gemini:generateContent",
            json!({"contents":[
                {"role":"model","parts":[
                    {"functionCall":{"name":"a","args":{}}},
                    {"functionCall":{"name":"b","args":{}}},
                    {"functionCall":{"name":"c","id":"call_0","args":{}}}
                ]},
                {"role":"user","parts":[
                    {"functionResponse":{"name":"a","response":{"output":"A"}}},
                    {"functionResponse":{"name":"b","response":{"output":"B"}}},
                    {"functionResponse":{"id":"call_0","response":{"output":"C"}}}
                ]}
            ]}),
        ),
        (
            "/v1/chat/completions",
            json!({"model":"m","messages":[
                {"role":"assistant","tool_calls":[call(""),call(""),call("call_0")]},
                {"role":"tool","content":"A"},
                {"role":"tool","content":"B"},
                {"role":"tool","tool_call_id":"call_0","content":"C"}
            ]}),
        ),
    ];
    for (path, input) in cases {
        let decode = || {
            Transcoder::default()
                .decode_json_request(request(path, &input))
                .unwrap()
                .into_body()
        };
        let history = decode();
        assert_eq!(history.messages, decode().messages);
        let blocks = history.messages.iter().flat_map(|m| &m.content);
        let calls = blocks
            .clone()
            .filter_map(|b| b.as_tool_call().map(|c| &c.id))
            .collect::<Vec<_>>();
        let results = blocks
            .filter_map(|b| b.as_tool_result().map(|r| &r.call_id))
            .collect::<Vec<_>>();
        assert_eq!(calls, results, "{path}");
        assert_eq!(calls[2].as_str(), "call_0");
        assert_eq!(
            calls.iter().collect::<std::collections::HashSet<_>>().len(),
            3,
            "{path}"
        );
    }
}

#[test]
fn missing_ids_are_scoped_to_their_own_exchange() {
    let input = json!({"model":"m","messages":[
        {"role":"assistant","tool_calls":[call("abandoned")]},
        {"role":"user","content":"try again"},
        {"role":"assistant","tool_calls":[call("active")]},
        {"role":"tool","content":"success"},
        {"role":"assistant","tool_calls":[call("active")]},
        {"role":"tool","tool_call_id":"active","content":"second"}
    ]});
    let (body, _) = repaired("/v1/chat/completions", &input, Protocol::ChatCompletions);
    let results = body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|m| m["role"] == "tool")
        .collect::<Vec<_>>();
    assert_eq!(results.len(), 3);
    assert_eq!(results[1]["tool_call_id"], "active");
    assert_eq!(results[1]["content"], "success");
    assert_eq!(results[2]["content"], "second");
}

#[test]
fn anonymous_results_leave_matching_calls_for_named_results() {
    let input = json!({"model":"m","messages":[
        {"role":"assistant","tool_calls":[
            {"id":"a","type":"function","function":{"name":"read","arguments":"{}"}},
            {"id":"b","type":"function","function":{"name":"write","arguments":"{}"}}
        ]},
        {"role":"tool","content":"written"},
        {"role":"tool","name":"read","content":"found"}
    ]});
    let (body, _) = repaired("/v1/chat/completions", &input, Protocol::ChatCompletions);
    let messages = &body["messages"];
    assert_eq!(messages[1]["tool_call_id"], "b");
    assert_eq!(messages[1]["content"], "written");
    assert_eq!(messages[2]["tool_call_id"], "a");
    assert_eq!(messages[2]["content"], "found");
}

#[test]
fn renaming_a_reused_call_leaves_literal_suffixes_intact() {
    let input = json!({"model":"m","messages":[
        {"role":"assistant","tool_calls":[call("c")]},
        {"role":"tool","tool_call_id":"c","content":"first"},
        {"role":"assistant","tool_calls":[call("c"),call("c_2")]},
        {"role":"tool","tool_call_id":"c","content":"second"},
        {"role":"tool","tool_call_id":"c_2","content":"parallel"},
        {"role":"assistant","tool_calls":[call("c_3")]},
        {"role":"tool","tool_call_id":"c_3","content":"last"}
    ]});
    let (body, _) = repaired("/v1/chat/completions", &input, Protocol::ChatCompletions);
    let messages = &body["messages"];
    assert_eq!(messages[2]["tool_calls"][0]["id"], "c_4");
    assert_eq!(messages[3]["tool_call_id"], "c_4");
    assert_eq!(messages[4]["tool_call_id"], "c_2");
    assert_eq!(messages[6]["tool_call_id"], "c_3");
}

#[test]
fn ambiguous_parallel_ids_are_rejected_even_if_used_in_an_earlier_exchange() {
    let transcoder = Transcoder::default();
    for id in ["fresh", "reused"] {
        let decoded = transcoder
            .decode_json_request(request(
                "/v1/chat/completions",
                &json!({"model":"m","messages":[
                    {"role":"assistant","tool_calls":[call("reused")]},
                    {"role":"tool","tool_call_id":"reused","content":"first"},
                    {"role":"assistant","tool_calls":[call(id),call(id)]},
                    {"role":"tool","tool_call_id":id,"content":"ambiguous"}
                ]}),
            ))
            .unwrap();
        let error = transcoder
            .encode_request(&decoded, Protocol::ChatCompletions)
            .unwrap_err();
        assert!(error.to_string().contains("duplicate tool-call identifier"));
    }
}

#[test]
fn gemini_generated_ids_do_not_collide_with_supplied_ids() {
    let input = json!({"contents":[
        {"role":"model","parts":[
            {"functionCall":{"name":"lookup","args":{}}},
            {"functionCall":{"id":"call_0_0","name":"lookup","args":{}}}
        ]},
        {"role":"user","parts":[
            {"functionResponse":{"name":"lookup","response":{"output":"first"}}},
            {"functionResponse":{"id":"call_0_0","response":{"output":"second"}}}
        ]}
    ]});
    let (body, _) = repaired(
        "/v1beta/models/gemini:generateContent",
        &input,
        Protocol::ChatCompletions,
    );
    let messages = &body["messages"];
    let calls = &messages[0]["tool_calls"];
    assert_ne!(calls[0]["id"], "call_0_0");
    assert_eq!(calls[1]["id"], "call_0_0");
    assert_eq!(messages[1]["tool_call_id"], calls[0]["id"]);
    assert_eq!(messages[2]["tool_call_id"], calls[1]["id"]);
}
