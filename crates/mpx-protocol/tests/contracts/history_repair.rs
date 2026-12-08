use mpx_tower::transport::HttpTranslator as _;
use serde_json::value::RawValue;
use std::sync::Arc;

use mpx_protocol::adapter::{AdapterContext, ProtocolAdapter, StreamDecoder, StreamEncoder};
use mpx_protocol::{
    ApiError, ClientContext, ContentBlock, Diagnostic, DiagnosticKind, DiagnosticStage, Endpoint,
    ModelRequest, ModelResponse, Protocol, Result, Translator, prelude::*,
};
use serde_json::{Value, json};

use super::request;

/// Decodes a client request, encodes it for `target`, and returns the
/// upstream body with the repair messages recorded.
fn repaired(path: &str, input: &Value, target: Protocol) -> (Value, Vec<String>) {
    let translator = Translator::default();
    let decoded = translator
        .decode_http_request(request(path, input))
        .expect("request decodes");
    let encoded = translator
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

#[tokio::test]
async fn results_after_other_messages_move_into_place_in_call_order() {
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

#[tokio::test]
async fn a_second_result_for_one_call_is_dropped() {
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

#[tokio::test]
async fn orphan_results_become_user_text() {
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

#[tokio::test]
async fn unanswered_calls_receive_a_missing_result_error() {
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

#[tokio::test]
async fn empty_assistant_messages_inside_an_exchange_are_dropped() {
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

#[tokio::test]
async fn same_protocol_messages_histories_are_repaired() {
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

#[tokio::test]
async fn same_protocol_histories_with_reordered_results_still_keep_their_pairs() {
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

#[tokio::test]
async fn same_protocol_gemini_histories_are_repaired() {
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

#[tokio::test]
async fn reused_call_identifiers_are_renamed_per_exchange() {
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

#[tokio::test]
async fn same_protocol_chat_repairs_reach_the_wire() {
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

/// Wraps the Chat adapter and repairs every request while decoding it.
#[derive(Debug)]
struct RepairingChat(Arc<dyn ProtocolAdapter>);

impl RepairingChat {
    fn warning() -> Diagnostic {
        Diagnostic::builder()
            .stage(DiagnosticStage::ClientRequestDecode)
            .kind(DiagnosticKind::Synthesized)
            .protocol(Protocol::ChatCompletions)
            .path("model")
            .message("decoding repaired the request")
            .build()
    }
}

impl ProtocolAdapter for RepairingChat {
    fn protocol(&self) -> Protocol {
        Protocol::ChatCompletions
    }

    fn decode_request(
        &self,
        endpoint: &Endpoint,
        parts: &http::request::Parts,
        body: &RawValue,
        cx: &AdapterContext,
    ) -> Result<ModelRequest> {
        let mut request = self.0.decode_request(endpoint, parts, body, cx)?;
        "repaired-model".clone_into(&mut request.model);
        cx.diagnostics.push(Self::warning());
        Ok(request)
    }

    fn encode_request(
        &self,
        request: &ModelRequest,
        _client: Option<&ClientContext>,
        cx: &AdapterContext,
    ) -> Result<http::Request<Box<RawValue>>> {
        self.0.encode_request(request, None, cx)
    }

    fn decode_response(
        &self,
        parts: &http::response::Parts,
        body: &RawValue,
        cx: &AdapterContext,
    ) -> Result<ModelResponse> {
        self.0.decode_response(parts, body, cx)
    }

    fn decode_error(&self, parts: &http::response::Parts, body: &RawValue) -> ApiError {
        self.0.decode_error(parts, body)
    }

    fn encode_response(
        &self,
        response: &ModelResponse,
        client: &ClientContext,
        cx: &AdapterContext,
    ) -> Result<http::Response<Box<RawValue>>> {
        self.0.encode_response(response, client, cx)
    }

    fn encode_error(&self, error: &ApiError) -> http::Response<Box<RawValue>> {
        self.0.encode_error(error)
    }

    fn stream_decoder(&self) -> Box<dyn StreamDecoder> {
        self.0.stream_decoder()
    }

    fn stream_encoder(&self, client: &ClientContext) -> Box<dyn StreamEncoder> {
        self.0.stream_encoder(client)
    }
}

#[tokio::test]
async fn repeat_decode_warnings_are_reported_after_reencoding() {
    let chat = Translator::default()
        .adapter(Protocol::ChatCompletions)
        .expect("Chat is built in");
    let translator = Translator::builder()
        .adapters(vec![Arc::new(RepairingChat(chat))])
        .build();
    let mut input = request(
        "/v1/chat/completions",
        &json!({"model":"original","messages":[{"role":"user","content":"hi"}]}),
    );
    input
        .context_mut()
        .diagnostics()
        .push(RepairingChat::warning());
    let decoded = translator.decode_http_request(input).unwrap();
    let encoded = translator
        .encode_http_request(&decoded, Protocol::ChatCompletions)
        .unwrap();
    let body: Value = serde_json::from_slice(&encoded.wire.into_body()).unwrap();
    assert_eq!(body["model"], "repaired-model");
    assert_eq!(body["messages"][0]["content"], "hi");
    assert_eq!(
        encoded.reply.diagnostics().entries(),
        [RepairingChat::warning()]
    );
    // Untouched content blocks still decode as they came.
    assert!(matches!(
        decoded.body().messages[0].content[0],
        ContentBlock::Text { .. }
    ));
}

#[tokio::test]
async fn same_protocol_chat_decode_repairs_reach_the_wire() {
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
