//! Regression tests for Chat Completions protocol conformance.

use serde_json::{Value, json};

use super::{
    ChatCompletionsAdapter,
    stream::{ChatStreamDecoder, ChatStreamEncoder},
};
use crate::adapter_test_support::{encode_stream, json_frames};
use crate::test_support::request;
use crate::{
    AdapterContext, ApiError, ApiErrorKind, BlockDelta, ClientContext, ContentBlock, Extra,
    MediaSource, ModelResponse, Protocol, ProtocolAdapter, SseEvent, StopReason, StreamDecoder,
    StreamEvent, ToolArguments, ToolCallId, Translator, Usage, prelude::*,
};

const CHAT: &str = "/v1/chat/completions";

fn sse(data: &str) -> SseEvent {
    SseEvent {
        data: data.to_owned(),
        ..SseEvent::default()
    }
}

fn decode_stream(chunks: &[Value]) -> Vec<StreamEvent> {
    let cx = AdapterContext::default();
    let mut decoder = ChatStreamDecoder::new();
    let mut events = Vec::new();
    for chunk in chunks {
        events.extend(decoder.decode(sse(&chunk.to_string()), &cx).unwrap());
    }
    events.extend(decoder.decode(sse("[DONE]"), &cx).unwrap());
    events
}

fn chunk(delta: &Value) -> Value {
    json!({"id":"c","object":"chat.completion.chunk","created":1,"model":"m",
           "choices":[{"index":0,"delta":delta,"logprobs":null,"finish_reason":null}]})
}

fn finish(reason: &str) -> Value {
    json!({"id":"c","object":"chat.completion.chunk","created":1,"model":"m",
           "choices":[{"index":0,"delta":{},"logprobs":null,"finish_reason":reason}]})
}

fn block_starts(events: &[StreamEvent]) -> Vec<&ContentBlock> {
    events
        .iter()
        .filter_map(|event| match event {
            StreamEvent::BlockStart { block, .. } => Some(block),
            _ => None,
        })
        .collect()
}

fn tool_calls(events: &[StreamEvent]) -> Vec<(String, String, String)> {
    let mut calls: Vec<(u32, String, String, String)> = Vec::new();
    for event in events {
        match event {
            StreamEvent::BlockStart {
                index,
                block: ContentBlock::ToolCall { id, name, .. },
            } => calls.push((*index, id.as_str().to_owned(), name.clone(), String::new())),
            StreamEvent::BlockDelta {
                index,
                delta: BlockDelta::ToolArguments(arguments),
            } => {
                let call = calls.iter_mut().find(|call| call.0 == *index).unwrap();
                call.3.push_str(arguments);
            }
            _ => {}
        }
    }
    calls
        .into_iter()
        .map(|(_, id, name, arguments)| (id, name, arguments))
        .collect()
}

fn encode_events(events: Vec<StreamEvent>, include_usage: bool) -> Vec<SseEvent> {
    let client = ClientContext::new(Protocol::ChatCompletions).with_include_usage(include_usage);
    encode_stream(&mut ChatStreamEncoder::new(&client), events)
}

fn chat_wire(path: &str, input: &Value) -> Value {
    let translator = Translator::default();
    let decoded = translator.decode_request(request(path, input)).unwrap();
    let encoded = translator
        .encode_request(&decoded, Protocol::ChatCompletions)
        .unwrap();
    serde_json::from_slice(&encoded.wire.into_body()).unwrap()
}

fn decode_chat(input: &Value) -> crate::ModelRequest {
    Translator::default()
        .decode_request(request(CHAT, input))
        .unwrap()
        .into_body()
}

fn encode_response(response: &ModelResponse) -> Value {
    crate::adapter_test_support::encode_response(&ChatCompletionsAdapter, response)
}

fn decode_response(body: &Value) -> ModelResponse {
    let parts = http::Response::new(()).into_parts().0;
    ChatCompletionsAdapter
        .decode_response(
            &parts,
            body.to_string().as_bytes(),
            &AdapterContext::default(),
        )
        .unwrap()
}

fn tool_call(id: &str, name: &str, extra: Option<Extra>) -> ContentBlock {
    ContentBlock::ToolCall {
        executor: crate::ToolExecutor::Client,
        id: ToolCallId::new(id),
        name: name.to_owned(),
        arguments: ToolArguments::new("{}"),
        seal: None,
        extra,
    }
}

fn server_tool_extra() -> Extra {
    let mut fields = serde_json::Map::new();
    fields.insert("type".to_owned(), json!("server_tool_use"));
    Extra::with_fields(Protocol::Messages, fields)
}

// 1. Keepalives are SSE comments and never follow the finish.
#[test]
fn ping_is_an_sse_comment_and_never_follows_the_stop() {
    let frames = encode_events(
        vec![
            StreamEvent::Ping,
            StreamEvent::MessageStop {
                stop_reason: StopReason::EndTurn,
            },
            StreamEvent::Ping,
        ],
        false,
    );
    let comments = frames
        .iter()
        .filter(|frame| frame.event == crate::sse::COMMENT_EVENT)
        .count();
    assert_eq!(comments, 1);
    assert!(frames.iter().all(|frame| !frame.data.is_empty()));
    let last_comment = frames
        .iter()
        .rposition(|frame| frame.event == crate::sse::COMMENT_EVENT)
        .unwrap();
    let stop = frames
        .iter()
        .position(|frame| frame.data.contains("finish_reason\":\"stop"))
        .unwrap();
    assert!(last_comment < stop);
}

// 2. `logprobs: null` does not fragment the text into one block per chunk.
#[test]
fn null_logprobs_keep_one_text_block() {
    let events = decode_stream(&[
        json!({"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"gpt-4o",
               "system_fingerprint":"fp","choices":[{"index":0,"delta":{"role":"assistant","content":"","refusal":null},
               "logprobs":null,"finish_reason":null}]}),
        json!({"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"gpt-4o",
               "system_fingerprint":"fp","choices":[{"index":0,"delta":{"content":"Hello"},
               "logprobs":null,"finish_reason":null}]}),
        json!({"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"gpt-4o",
               "system_fingerprint":"fp","choices":[{"index":0,"delta":{"content":" world"},
               "logprobs":null,"finish_reason":null}]}),
        json!({"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"gpt-4o",
               "system_fingerprint":"fp","choices":[{"index":0,"delta":{},"logprobs":null,"finish_reason":"stop"}]}),
    ]);
    let starts = block_starts(&events);
    assert_eq!(starts.len(), 1, "{events:?}");
    assert!(matches!(starts[0], ContentBlock::Text { .. }));
    assert!(matches!(
        events.last(),
        Some(StreamEvent::MessageStop {
            stop_reason: StopReason::EndTurn
        })
    ));
}

// 3. Id-less calls get identifiers unique within the request and across turns.
#[tokio::test]
async fn idless_calls_in_two_turns_get_distinct_ids_that_pair() {
    let input = json!({"model":"m","max_tokens":10,"messages":[
        {"role":"user","content":"go"},
        {"role":"assistant","tool_calls":[{"type":"function","function":{"name":"a","arguments":"{}"}}]},
        {"role":"tool","content":"one"},
        {"role":"assistant","tool_calls":[{"type":"function","function":{"name":"a","arguments":"{}"}}]},
        {"role":"tool","content":"two"}
    ]});
    let decoded = decode_chat(&input);
    let ids: Vec<String> = decoded
        .messages
        .iter()
        .flat_map(|message| &message.content)
        .filter_map(|block| match block {
            ContentBlock::ToolCall { id, .. } => Some(id.as_str().to_owned()),
            ContentBlock::ToolResult { call_id, .. } => Some(call_id.as_str().to_owned()),
            _ => None,
        })
        .collect();
    assert_eq!(ids.len(), 4);
    assert_eq!(ids[0], ids[1]);
    assert_eq!(ids[2], ids[3]);
    assert_ne!(ids[0], ids[2]);
    // Validation would reject a duplicate identifier.
    let translator = Translator::default();
    let request = translator.decode_request(request(CHAT, &input)).unwrap();
    translator
        .encode_request(&request, Protocol::Messages)
        .unwrap();

    let body = json!({"id":"r","model":"m","choices":[{"index":0,"finish_reason":"tool_calls",
        "message":{"role":"assistant","tool_calls":[{"type":"function","function":{"name":"a","arguments":"{}"}}]}}]});
    let first = decode_response(&body);
    let second = decode_response(&body);
    let id = |response: &ModelResponse| match &response.content[0] {
        ContentBlock::ToolCall { id, .. } => id.as_str().to_owned(),
        block => panic!("unexpected {}", block.kind()),
    };
    assert_ne!(id(&first), id(&second));

    let events = decode_stream(&[
        chunk(
            &json!({"tool_calls":[{"index":0,"type":"function","function":{"name":"a","arguments":"{}"}}]}),
        ),
        finish("tool_calls"),
    ]);
    let calls = tool_calls(&events);
    assert!(calls[0].0.starts_with("call_") && calls[0].0.len() > "call_0".len());
}

// 4. Images in a tool result go to a following user message.
#[tokio::test]
async fn tool_result_images_follow_in_a_user_message() {
    let wire = chat_wire(
        "/v1/messages",
        &json!({"model":"m","max_tokens":10,"messages":[
            {"role":"user","content":"look"},
            {"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"shot","input":{}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":[
                {"type":"text","text":"captured"},
                {"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}}
            ]},{"type":"text","text":"what is it?"}]}
        ]}),
    );
    let messages = wire["messages"].as_array().unwrap();
    let tool = messages
        .iter()
        .find(|message| message["role"] == "tool")
        .unwrap();
    let text = tool["content"].as_str().unwrap();
    assert!(text.contains("captured") && text.contains("follows in the next message"));
    let user = messages.last().unwrap();
    assert_eq!(user["role"], "user");
    let parts = user["content"].as_array().unwrap();
    assert!(
        parts[0]["text"]
            .as_str()
            .unwrap()
            .contains("shot (tool call toolu_1)")
    );
    assert_eq!(parts[1]["image_url"]["url"], "data:image/png;base64,AAAA");
    assert_eq!(parts[2]["text"], "what is it?");
}

// 5. An assistant turn that says nothing is dropped.
#[tokio::test]
async fn silent_assistant_messages_are_dropped() {
    let wire = chat_wire(
        "/v1/messages",
        &json!({"model":"m","max_tokens":10,"messages":[
            {"role":"user","content":"first"},
            {"role":"assistant","content":[{"type":"thinking","thinking":"hmm","signature":"s"}]},
            {"role":"user","content":"second"}
        ]}),
    );
    let messages = wire["messages"].as_array().unwrap();
    assert!(
        messages
            .iter()
            .all(|message| message["role"] != "assistant")
    );
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0]["content"], "first\n\nsecond");
}

// 6. Reasoning is sent as `reasoning_effort` only, and read from relay fields.
#[tokio::test]
async fn reasoning_is_sent_as_reasoning_effort_only() {
    let wire = chat_wire(
        "/v1/messages",
        &json!({"model":"m","max_tokens":30000,"thinking":{"type":"enabled","budget_tokens":20000},
                "messages":[{"role":"user","content":"hi"}]}),
    );
    assert_eq!(wire["reasoning_effort"], "high");
    assert!(wire.get("reasoning").is_none());

    let wire = chat_wire(
        "/v1/responses",
        &json!({"model":"m","input":"hi","reasoning":{"effort":"max","summary":"auto"}}),
    );
    assert_eq!(wire["reasoning_effort"], "xhigh");
    assert!(wire.get("reasoning").is_none());

    let decoded = decode_chat(
        &json!({"model":"m","messages":[{"role":"user","content":"hi"}],
        "output_config":{"effort":"low"}}),
    );
    assert_eq!(decoded.reasoning.unwrap().effort.as_deref(), Some("low"));
    let decoded = decode_chat(
        &json!({"model":"m","messages":[{"role":"user","content":"hi"}],
        "thinking":{"type":"enabled","budget_tokens":2000}}),
    );
    let reasoning = decoded.reasoning.unwrap();
    assert_eq!(reasoning.effort.as_deref(), Some("low"));
    assert_eq!(reasoning.budget_tokens, Some(2000));
    let decoded = decode_chat(
        &json!({"model":"m","messages":[{"role":"user","content":"hi"}],
        "reasoning_effort":"none"}),
    );
    let reasoning = decoded.reasoning.unwrap();
    assert_eq!(crate::tool::requested_effort(&reasoning), Some("none"));
}

#[tokio::test]
async fn vendor_thinking_toggles_are_reasoning() {
    let hi = json!([{"role":"user","content":"hi"}]);
    for (toggle, effort) in [
        (json!({"enable_thinking":false}), Some("none")),
        (
            json!({"chat_template_kwargs":{"enable_thinking":false}}),
            Some("none"),
        ),
        (json!({"chat_template_kwargs":{"thinking":true}}), None),
        (
            json!({"extra_body":{"google":{"thinking_config":{"thinking_budget":0}}}}),
            Some("none"),
        ),
    ] {
        let mut body = json!({"model":"m","messages":hi});
        body.as_object_mut()
            .unwrap()
            .extend(toggle.as_object().unwrap().clone());
        let reasoning = decode_chat(&body).reasoning.expect("toggle is reasoning");
        assert_eq!(
            crate::tool::requested_effort(&reasoning),
            effort,
            "{toggle}"
        );
    }
    let reasoning = decode_chat(&json!({"model":"m","messages":hi,
        "extra_body":{"google":{"thinking_config":{"thinking_level":"low","include_thoughts":true}}}}))
    .reasoning
    .unwrap();
    assert_eq!(reasoning.effort.as_deref(), Some("low"));
    assert_eq!(reasoning.summary.as_deref(), Some("auto"));

    // A Chat upstream gets the toggle as the client sent it, and nothing more.
    let mut decoded = Translator::default()
        .decode_request(request(
            CHAT,
            &json!({"model":"m","messages":hi,"enable_thinking":false}),
        ))
        .unwrap();
    decoded.context_mut().disable_replay();
    let encoded = Translator::default()
        .encode_request(&decoded, Protocol::ChatCompletions)
        .unwrap();
    let wire: Value = serde_json::from_slice(&encoded.wire.into_body()).unwrap();
    assert_eq!(wire["enable_thinking"], false);
    assert!(wire.get("reasoning_effort").is_none());
    // Another protocol's upstream turns thinking off.
    let wire = Translator::default().encode_request(&decoded, Protocol::Messages);
    let wire: Value = serde_json::from_slice(&wire.unwrap().wire.into_body()).unwrap();
    assert_eq!(wire["thinking"], json!({"type":"disabled"}));
}

// 7. Usage counts cache writes in the prompt and reads other vendors' names.
#[test]
fn usage_reports_cache_writes_and_vendor_cache_names() {
    let usage = Usage {
        input_tokens: Some(10),
        output_tokens: Some(5),
        cached_input_tokens: Some(20),
        cache_writes: vec![crate::CacheWrite::new(30, None)],
        reasoning_tokens: Some(2),
        extra: None,
    };
    let wire = serde_json::to_value(
        super::adapter::encode_usage(&usage, &AdapterContext::default()).unwrap(),
    )
    .unwrap();
    assert_eq!(wire["prompt_tokens"], 60);
    assert_eq!(wire["total_tokens"], 65);
    assert_eq!(wire["prompt_tokens_details"]["cached_tokens"], 20);
    assert_eq!(wire["prompt_tokens_details"]["cache_write_tokens"], 30);

    let decode = |value: Value| super::adapter::decode_usage(serde_json::from_value(value).ok());
    let deepseek =
        decode(json!({"prompt_tokens":100,"completion_tokens":5,"prompt_cache_hit_tokens":60}));
    assert_eq!(
        (deepseek.input_tokens, deepseek.cached_input_tokens),
        (Some(40), Some(60))
    );
    let anthropic = decode(json!({"prompt_tokens":10,"completion_tokens":5,
        "cache_read_input_tokens":50,"cache_creation_input_tokens":7}));
    assert_eq!(
        (
            anthropic.input_tokens,
            anthropic.cached_input_tokens,
            anthropic.cache_writes.first().map(|write| write.tokens)
        ),
        (Some(10), Some(50), Some(7))
    );
    let copilot = decode(json!({"prompt_tokens":1,"completion_tokens":88,"reasoning_tokens":48}));
    assert_eq!(copilot.reasoning_tokens, Some(48));
    let openrouter = decode(json!({"prompt_tokens":100,"completion_tokens":1,
        "prompt_tokens_details":{"cached_tokens":10,"cache_write_tokens":40}}));
    assert_eq!(
        (
            openrouter.input_tokens,
            openrouter.cache_writes.first().map(|write| write.tokens)
        ),
        (Some(50), Some(40))
    );
}

// 7. Prompt usage on an early chunk is reported before the end.
#[test]
fn early_prompt_usage_is_reported() {
    let events = decode_stream(&[
        json!({"id":"c","model":"m","choices":[{"index":0,"delta":{"content":"hi"}}],
               "usage":{"prompt_tokens":12,"completion_tokens":0}}),
        finish("stop"),
        json!({"id":"c","model":"m","choices":[],"usage":{"prompt_tokens":12,"completion_tokens":3}}),
    ]);
    let usages: Vec<&Usage> = events
        .iter()
        .filter_map(|event| match event {
            StreamEvent::Usage { usage } | StreamEvent::UsageUpdate { usage } => Some(usage),
            _ => None,
        })
        .collect();
    assert_eq!(usages.len(), 2);
    assert_eq!(
        (usages[0].input_tokens, usages[0].output_tokens),
        (Some(12), None)
    );
    assert_eq!(usages[1].output_tokens, Some(3));
}

// 8. Only the four contract finish reasons are encoded.
#[test]
fn finish_reasons_use_contract_values() {
    let encoded = |stop_reason: StopReason, content: Vec<ContentBlock>| {
        encode_response(&ModelResponse {
            content,
            stop_reason,
            ..ModelResponse::default()
        })["choices"][0]["finish_reason"]
            .clone()
    };
    assert_eq!(encoded(StopReason::Refusal, vec![]), "content_filter");
    assert_eq!(encoded(StopReason::PauseTurn, vec![]), "stop");
    assert_eq!(
        encoded(StopReason::Other("weird".to_owned()), vec![]),
        "stop"
    );
    assert_eq!(
        encoded(
            StopReason::Other("model_context_window_exceeded".to_owned()),
            vec![]
        ),
        "length"
    );
    assert_eq!(
        encoded(StopReason::ToolUse, vec![ContentBlock::text("no calls")]),
        "stop"
    );
    assert_eq!(
        encoded(StopReason::ToolUse, vec![tool_call("call_1", "a", None)]),
        "tool_calls"
    );

    let frames = encode_events(
        vec![StreamEvent::MessageStop {
            stop_reason: StopReason::ToolUse,
        }],
        false,
    );
    assert_eq!(
        json_frames(&frames)[1]["choices"][0]["finish_reason"],
        "stop"
    );

    let events = decode_stream(&[
        json!({"id":"c","model":"m","choices":[{"index":0,"delta":{"content":"a"},"finish_reason":""}]}),
        json!({"id":"c","model":"m","choices":[{"index":0,"delta":{"content":"b"},"finish_reason":""}]}),
        finish("stop"),
    ]);
    assert_eq!(block_starts(&events).len(), 1, "{events:?}");
}

// 9. A usage-only chunk before content does not end the stream.
#[test]
fn usage_only_chunk_before_content_does_not_terminate() {
    let events = decode_stream(&[
        json!({"id":"c","model":"m","choices":[],"usage":{"prompt_tokens":5,"completion_tokens":0}}),
        chunk(&json!({"content":"late"})),
        finish("stop"),
    ]);
    assert!(events.iter().any(|event| matches!(
        event,
        StreamEvent::BlockDelta { delta: BlockDelta::Text(text), .. } if text == "late"
    )));
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, StreamEvent::MessageStop { .. }))
            .count(),
        1
    );
}

// 10. File parts carry their media type and are re-encoded as data URLs.
#[tokio::test]
async fn file_parts_decode_data_urls_and_encode_them() {
    let decoded = decode_chat(&json!({"model":"m","messages":[{"role":"user","content":[
        {"type":"file","file":{"file_data":"data:application/pdf;base64,JVBE","filename":"a.pdf"}},
        {"type":"file","file":{"file_data":"SGVsbG8=","filename":"notes.txt"}}
    ]}]}));
    let sources: Vec<(&str, &str)> = decoded.messages[0]
        .content
        .iter()
        .map(|block| match block {
            ContentBlock::File {
                source: MediaSource::Base64 { media_type, data },
                ..
            } => (media_type.as_str(), &**data),
            block => panic!("unexpected {}", block.kind()),
        })
        .collect();
    assert_eq!(
        sources,
        [("application/pdf", "JVBE"), ("text/plain", "SGVsbG8=")]
    );

    let wire = chat_wire(
        "/v1/messages",
        &json!({"model":"m","max_tokens":10,"messages":[{"role":"user","content":[
            {"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"JVBE"}},
            {"type":"text","text":"summarize"}
        ]}]}),
    );
    let file = &wire["messages"][0]["content"][0]["file"];
    assert_eq!(file["file_data"], "data:application/pdf;base64,JVBE");
}

// 11. Tools in other APIs' shapes become Chat function tools.
#[tokio::test]
async fn tools_in_other_shapes_become_functions() {
    let decoded = decode_chat(
        &json!({"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[
            {"name":"mcp","description":"d","inputSchema":{"type":"object"}},
            {"name":"anthropic","input_schema":{"type":"object"}},
            {"type":"function","name":"flat","parameters":{"type":"object"}}
        ]}),
    );
    assert_eq!(decoded.tools.len(), 3);
    for (tool, expected) in decoded.tools.iter().zip(["mcp", "anthropic", "flat"]) {
        assert!(matches!(
            tool,
            crate::Tool::Function { name, parameters, .. }
                if name == expected && parameters["type"] == "object"
        ));
    }

    // A tool another protocol kept as hosted is reshaped rather than dropped.
    let request = crate::ModelRequest::builder()
        .model("m")
        .messages(vec![crate::Message::text(crate::Role::User, "hi")])
        .tools(vec![crate::Tool::Hosted {
            protocol: Protocol::Messages,
            json: json!({"name":"lookup","input_schema":{"type":"object"}}),
        }])
        .build();
    let request = http::Request::builder()
        .extension(crate::RequestContext::new(ClientContext::new(
            Protocol::ChatCompletions,
        )))
        .body(request)
        .unwrap();
    let encoded = Translator::default()
        .encode_request(&request, Protocol::ChatCompletions)
        .unwrap();
    let wire: Value = serde_json::from_slice(&encoded.wire.into_body()).unwrap();
    assert_eq!(wire["tools"][0]["type"], "function");
    assert_eq!(wire["tools"][0]["function"]["name"], "lookup");
    assert_eq!(wire["tools"][0]["function"]["parameters"]["type"], "object");
}

// 12. A translated request uses `max_completion_tokens`.
#[tokio::test]
async fn translated_requests_use_max_completion_tokens() {
    let wire = chat_wire(
        "/v1/messages",
        &json!({"model":"m","max_tokens":77,"messages":[{"role":"user","content":"hi"}]}),
    );
    assert_eq!(wire["max_completion_tokens"], 77);
    assert!(wire.get("max_tokens").is_none());
}

// 13. Text parts join with newlines; `created` is the current time.
#[tokio::test]
async fn text_parts_join_with_newlines_and_created_is_now() {
    let wire = chat_wire(
        "/v1/messages",
        &json!({"model":"m","max_tokens":10,"messages":[{"role":"user","content":[
            {"type":"text","text":"one"},{"type":"text","text":"two"}
        ]}]}),
    );
    assert_eq!(wire["messages"][0]["content"], "one\ntwo");

    let response = encode_response(&ModelResponse::default());
    assert!(response["created"].as_u64().unwrap() > 1_600_000_000);
    let frames = encode_events(vec![StreamEvent::Ping], false);
    assert!(json_frames(&frames)[0]["created"].as_u64().unwrap() > 1_600_000_000);
}

// 14. Mistral's typed content parts are read as text and thinking.
#[test]
fn array_content_in_deltas_is_read() {
    let events = decode_stream(&[
        chunk(&json!({"content":[
            {"type":"thinking","thinking":[{"type":"text","text":"ponder"}]},
            {"type":"text","text":"ok"}
        ]})),
        finish("stop"),
    ]);
    let deltas: Vec<&BlockDelta> = events
        .iter()
        .filter_map(|event| match event {
            StreamEvent::BlockDelta { delta, .. } => Some(delta),
            _ => None,
        })
        .collect();
    assert_eq!(
        deltas,
        [
            &BlockDelta::Reasoning("ponder".to_owned()),
            &BlockDelta::Text("ok".to_owned())
        ]
    );
}

// 14. The same thought under both names is reported once.
#[test]
fn duplicate_reasoning_fields_are_deduplicated() {
    let events = decode_stream(&[
        chunk(&json!({"reasoning_content":"think","reasoning":"think"})),
        chunk(&json!({"reasoning_details":[{"type":"reasoning.text","text":" more"}]})),
        chunk(&json!({"content":"done"})),
        finish("stop"),
    ]);
    let reasoning: String = events
        .iter()
        .filter_map(|event| match event {
            StreamEvent::BlockDelta {
                delta: BlockDelta::Reasoning(text),
                ..
            } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(reasoning, "think more");
}

// 14. `reasoning_details` on an inbound assistant message becomes reasoning.
#[tokio::test]
async fn inbound_reasoning_details_become_reasoning() {
    let decoded = decode_chat(&json!({"model":"m","messages":[
        {"role":"user","content":"hi"},
        {"role":"assistant","content":"answer","reasoning_details":[
            {"type":"reasoning.text","text":"because","signature":"sig"}]},
        {"role":"user","content":"more"}
    ]}));
    assert!(matches!(
        &decoded.messages[1].content[0],
        ContentBlock::Reasoning { text, .. } if text == "because"
    ));
    let wire = chat_wire(
        CHAT,
        &json!({"model":"m","messages":[
            {"role":"user","content":"hi"},
            {"role":"assistant","content":"answer","reasoning_details":[
                {"type":"reasoning.text","text":"because","signature":"sig"}]},
            {"role":"user","content":"more"}
        ]}),
    );
    assert_eq!(
        wire["messages"][1]["reasoning_details"][0]["signature"],
        "sig"
    );
    assert!(wire["messages"][1].get("reasoning_content").is_none());
}

// 14. Interleaved tool-call fragments are released whole in index order.
#[test]
fn interleaved_tool_call_fragments_stay_whole() {
    let events = decode_stream(&[
        chunk(
            &json!({"tool_calls":[{"index":0,"id":"call_a","type":"function","function":{"name":"a","arguments":"{\"x\":"}}]}),
        ),
        chunk(
            &json!({"tool_calls":[{"index":1,"id":"call_b","type":"function","function":{"name":"b","arguments":"{\"y\":"}}]}),
        ),
        chunk(&json!({"tool_calls":[{"index":0,"function":{"name":"","arguments":"1}"}}]})),
        chunk(&json!({"tool_calls":[{"index":1,"function":{"name":"","arguments":"2}"}}]})),
        chunk(&json!({"tool_calls":[]})),
        chunk(&json!({"function_call":{"name":"","arguments":""}})),
        finish("tool_calls"),
    ]);
    assert_eq!(
        tool_calls(&events),
        [
            ("call_a".to_owned(), "a".to_owned(), "{\"x\":1}".to_owned()),
            ("call_b".to_owned(), "b".to_owned(), "{\"y\":2}".to_owned())
        ]
    );
    assert!(
        !block_starts(&events)
            .iter()
            .any(|block| matches!(block, ContentBlock::Native { .. }))
    );
}

// 14. Gemini's stream omits `index`; each new id is the next call.
#[test]
fn tool_calls_without_index_are_separated_by_id() {
    let events = decode_stream(&[
        chunk(
            &json!({"tool_calls":[{"id":"g1","type":"function","function":{"name":"a","arguments":"{}"}}]}),
        ),
        chunk(
            &json!({"tool_calls":[{"id":"g2","type":"function","function":{"name":"b","arguments":"{}"}}]}),
        ),
        finish("tool_calls"),
    ]);
    let calls = tool_calls(&events);
    assert_eq!(calls.len(), 2);
    assert_eq!((calls[0].1.as_str(), calls[1].1.as_str()), ("a", "b"));
}

// 15. Nameless calls and their results are dropped.
#[tokio::test]
async fn nameless_calls_and_results_are_dropped() {
    let decoded = decode_chat(&json!({"model":"m","messages":[
        {"role":"user","content":"hi"},
        {"role":"assistant","content":"x","tool_calls":[{"id":"bad","type":"function","function":{"name":"","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"bad","content":"r"},
        {"role":"user","content":"again"}
    ]}));
    assert_eq!(decoded.messages.len(), 3);
    assert!(
        decoded
            .messages
            .iter()
            .flat_map(|message| &message.content)
            .all(|block| !matches!(
                block,
                ContentBlock::ToolCall { .. } | ContentBlock::ToolResult { .. }
            ))
    );
    let events = decode_stream(&[
        chunk(
            &json!({"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"arguments":"{}"}}]}),
        ),
        finish("tool_calls"),
    ]);
    assert_eq!(tool_calls(&events).len(), 0);
    assert!(matches!(
        events.last(),
        Some(StreamEvent::MessageStop {
            stop_reason: StopReason::EndTurn
        })
    ));
}

// 16. Errors use OpenAI's types, and overflow uses its exact code.
#[test]
fn errors_use_openai_types_and_overflow_code() {
    let body = |error: ApiError| -> Value {
        serde_json::from_slice(ChatCompletionsAdapter.encode_error(&error).body()).unwrap()
    };
    let rate = body(ApiError::new(ApiErrorKind::RateLimit, "slow down"));
    assert_eq!(rate["error"]["type"], "rate_limit_error");
    let upstream = body(ApiError::new(ApiErrorKind::Upstream, "boom"));
    assert_eq!(upstream["error"]["type"], "server_error");
    let overflow = body(ApiError::new(
        ApiErrorKind::ContextLengthExceeded,
        "too long",
    ));
    assert_eq!(overflow["error"]["type"], "invalid_request_error");
    assert_eq!(overflow["error"]["code"], "context_length_exceeded");

    let parts = http::Response::builder()
        .status(400)
        .body(())
        .unwrap()
        .into_parts()
        .0;
    let error = ChatCompletionsAdapter.decode_error(
        &parts,
        br#"{"error":{"message":"This model's maximum context length is 128000 tokens.","type":"invalid_request_error"}}"#,
    );
    assert_eq!(error.kind, ApiErrorKind::ContextLengthExceeded);
}

// 17. Anthropic server tool calls never reach a Chat client.
#[test]
fn server_tool_calls_are_not_sent_to_chat_clients() {
    let mut result_fields = serde_json::Map::new();
    result_fields.insert("tool_use_id".to_owned(), json!("srvtoolu_1"));
    let response = ModelResponse {
        content: vec![
            tool_call("srvtoolu_1", "web_search", Some(server_tool_extra())),
            ContentBlock::WebSearchResult {
                query: None,
                results: Vec::new(),
                extra: Some(Extra::with_fields(Protocol::Messages, result_fields)),
            },
            ContentBlock::text("answer"),
        ],
        stop_reason: StopReason::EndTurn,
        ..ModelResponse::default()
    };
    let wire = encode_response(&response);
    let message = &wire["choices"][0]["message"];
    assert!(message.get("tool_calls").is_none());
    assert_eq!(message["content"], "answer");

    let frames = encode_events(
        vec![
            StreamEvent::BlockStart {
                index: 0,
                block: tool_call("srvtoolu_1", "web_search", Some(server_tool_extra())),
            },
            StreamEvent::BlockDelta {
                index: 0,
                delta: BlockDelta::ToolArguments("{\"query\":\"q\"}".to_owned()),
            },
            StreamEvent::BlockStop { index: 0 },
            StreamEvent::MessageStop {
                stop_reason: StopReason::EndTurn,
            },
        ],
        false,
    );
    assert!(json_frames(&frames).iter().all(|frame| {
        frame["choices"][0]["delta"].get("tool_calls").is_none()
            && frame["choices"][0]["finish_reason"] != "tool_calls"
    }));
}

// 18. Gemini thought signatures survive Chat and GenerateContent round trips.
#[tokio::test]
async fn gemini_thought_signatures_round_trip() {
    let input = json!({"model":"m","messages":[
        {"role":"user","content":"hi"},
        {"role":"assistant","tool_calls":[{"id":"c1","type":"function",
            "function":{"name":"a","arguments":"{}"},
            "extra_content":{"google":{"thought_signature":"SIG"}}}]},
        {"role":"tool","tool_call_id":"c1","content":"done"}
    ]});
    let decoded = decode_chat(&input);
    assert!(matches!(
        &decoded.messages[1].content[0],
        ContentBlock::ToolCall { seal: Some(seal), .. }
            if seal.protocol == Protocol::GenerateContent && seal.value == "SIG"
    ));
    let translator = Translator::default();
    let mut request = translator.decode_request(request(CHAT, &input)).unwrap();
    // Edit the request so it is re-encoded rather than replayed.
    request.body_mut().sampling.temperature = Some(0.5);
    let encoded = translator
        .encode_request(&request, Protocol::ChatCompletions)
        .unwrap();
    let wire: Value = serde_json::from_slice(&encoded.wire.into_body()).unwrap();
    assert_eq!(
        wire["messages"][1]["tool_calls"][0]["extra_content"]["google"]["thought_signature"],
        "SIG"
    );
    let encoded = translator
        .encode_request(&request, Protocol::GenerateContent)
        .unwrap();
    let wire: Value = serde_json::from_slice(&encoded.wire.into_body()).unwrap();
    assert!(wire.to_string().contains("\"thoughtSignature\":\"SIG\""));

    let events = decode_stream(&[
        chunk(
            &json!({"tool_calls":[{"id":"c9","type":"function","function":{"name":"a","arguments":"{}"},
            "extra_content":{"google":{"thought_signature":"S2"}}}]}),
        ),
        finish("tool_calls"),
    ]);
    let frames = encode_events(events, false);
    let call = json_frames(&frames)
        .into_iter()
        .find(|frame| frame["choices"][0]["delta"].get("tool_calls").is_some())
        .unwrap();
    assert_eq!(
        call["choices"][0]["delta"]["tool_calls"][0]["extra_content"]["google"]["thought_signature"],
        "S2"
    );
}

// 19. A Chat client's own `developer` message is kept on a Chat relay.
#[tokio::test]
async fn chat_developer_messages_are_kept_on_same_protocol() {
    let translator = Translator::default();
    let mut request = translator
        .decode_request(request(
            CHAT,
            &json!({"model":"m","messages":[
                {"role":"system","content":"sys"},
                {"role":"developer","content":"dev"},
                {"role":"user","content":"hi"}
            ]}),
        ))
        .unwrap();
    request.body_mut().sampling.temperature = Some(0.5);
    let encoded = translator
        .encode_request(&request, Protocol::ChatCompletions)
        .unwrap();
    let wire: Value = serde_json::from_slice(&encoded.wire.into_body()).unwrap();
    assert_eq!(wire["messages"][0]["role"], "system");
    assert_eq!(wire["messages"][1]["role"], "developer");

    let wire = chat_wire(
        "/v1/responses",
        &json!({"model":"m","instructions":"sys","input":[
            {"role":"developer","content":"dev"},{"role":"user","content":"hi"}]}),
    );
    let messages = wire["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0]["role"], "system");
    assert_eq!(messages[0]["content"], "sys\ndev");
}

// 20. JSON mode adds the instruction OpenAI requires when none mentions JSON.
#[tokio::test]
async fn json_mode_adds_a_json_instruction() {
    let wire = chat_wire(
        "/v1/responses",
        &json!({"model":"m","input":"list three colors","text":{"format":{"type":"json_object"}}}),
    );
    assert_eq!(wire["response_format"]["type"], "json_object");
    assert_eq!(wire["messages"][0]["role"], "system");
    assert_eq!(
        wire["messages"][0]["content"],
        "Respond with a single JSON value."
    );

    let wire = chat_wire(
        "/v1/responses",
        &json!({"model":"m","input":"answer in JSON","text":{"format":{"type":"json_object"}}}),
    );
    assert_eq!(wire["messages"][0]["role"], "user");
}

#[test]
fn response_text_blocks_join_without_separator() {
    // Anthropic splits one answer into several text blocks around citations.
    let response = ModelResponse {
        content: vec![
            ContentBlock::text("Rust was first released "),
            ContentBlock::text("in 2015"),
            ContentBlock::text("."),
        ],
        stop_reason: StopReason::EndTurn,
        ..ModelResponse::default()
    };
    let wire = encode_response(&response);
    assert_eq!(
        wire["choices"][0]["message"]["content"],
        "Rust was first released in 2015."
    );
}

// Error frames inside a Chat stream are classified by their status or code.
#[test]
fn stream_error_frames_use_their_status() {
    let error_of = |frame: Value| {
        let cx = AdapterContext::default();
        let events = ChatStreamDecoder::new()
            .decode(sse(&frame.to_string()), &cx)
            .unwrap();
        match events.as_slice() {
            [StreamEvent::Error { error }] => error.clone(),
            other => panic!("expected one error, got {other:?}"),
        }
    };
    let nested = error_of(json!({"error":{"message":"slow down","code":429}}));
    assert_eq!(nested.kind, ApiErrorKind::RateLimit);
    assert_eq!(nested.status, Some(429));
    let top = error_of(json!({"error":{"message":"busy"},"code":503}));
    assert_eq!(top.kind, ApiErrorKind::Overloaded);
    assert_eq!(top.status, Some(503));
    let named = error_of(json!({"error":{"message":"x","type":"authentication_error"}}));
    assert_eq!(named.kind, ApiErrorKind::Authentication);
    // A string code is the vendor's own, not a status.
    let vendor = error_of(json!({"error":{"message":"x","code":"1113"}}));
    assert_eq!(vendor.kind, ApiErrorKind::Upstream);
}
