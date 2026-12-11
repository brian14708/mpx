use bytes::Bytes;
use serde_json::{Value, json};

use super::{
    ChatCompletionsAdapter,
    stream::{ChatStreamDecoder, ChatStreamEncoder},
};
use crate::adapter_test_support::{encode_stream, json_frames};
use crate::test_support::{body, collect_body, request};
use crate::test_transport::HttpTranslator as _;
use crate::{
    AdapterContext, ApiError, ApiErrorKind, BlockDelta, ClientContext, ContentBlock, Error,
    Extensions, MediaSource, ModelResponse, ModelResponseBody, Operation, Protocol,
    ProtocolAdapter, RefusalCause, Role, SseEvent, StopReason, StreamDecoder, StreamEvent,
    ToolArguments, ToolCallId, Translator, Usage,
};

#[test]
fn chat_schema_retains_only_unmodeled_fields_and_reads_legacy_copies() {
    let translator = Translator::default();
    let response_format = json!({
        "type": "json_schema",
        "json_schema": {
            "schema": null,
            "name": "answer",
            "strict": true,
            "vendor": {"enabled": false}
        }
    });
    let decoded = translator
        .decode_http_request(request(
            "/v1/chat/completions",
            &json!({"model":"m", "messages": [], "response_format": response_format}),
        ))
        .unwrap();
    let format = decoded.body().output_format.as_ref().unwrap();
    assert_eq!(
        format
            .extensions
            .wire_field(Protocol::ChatCompletions, "json_schema"),
        Some(&json!({
            "vendor": {"enabled": false}
        }))
    );
    let normalized = serde_json::to_value(decoded.body()).unwrap();
    let restored: crate::ModelRequest = serde_json::from_value(normalized).unwrap();
    assert_eq!(&restored, decoded.body());
    let encoded = translator
        .encode_http_request(&decoded.map(|_| restored), Protocol::ChatCompletions)
        .unwrap();
    let encoded: Value = serde_json::from_slice(encoded.wire.body()).unwrap();
    assert_eq!(encoded["response_format"], response_format);
}

#[test]
fn chat_stop_sequences_accept_both_shapes_and_encode_by_count() {
    let translator = Translator::default();
    for (stop, sequences, encoded_stop) in [
        (None, vec![], None),
        (Some(Value::Null), vec![], None),
        (Some(json!([])), vec![], None),
        (Some(json!("end")), vec!["end"], Some(json!("end"))),
        (Some(json!(["end"])), vec!["end"], Some(json!("end"))),
        (
            Some(json!(["end", "stop"])),
            vec!["end", "stop"],
            Some(json!(["end", "stop"])),
        ),
    ] {
        let mut wire = json!({
            "model":"m",
            "messages":[{"role":"user","content":"hello"}]
        });
        if let Some(stop) = stop {
            wire["stop"] = stop;
        }
        let decoded = translator
            .decode_http_request(request("/v1/chat/completions", &wire))
            .unwrap();
        assert_eq!(decoded.body().sampling.stop_sequences, sequences);

        let encoded = translator
            .encode_http_request(&decoded, Protocol::ChatCompletions)
            .unwrap();
        let output: Value = serde_json::from_slice(encoded.wire.body()).unwrap();
        assert_eq!(output.get("stop"), encoded_stop.as_ref());
    }
}

#[test]
fn chat_rejects_max_tokens_even_when_null_escaped_or_paired_with_the_current_field() {
    let translator = Translator::default();
    for fields in [
        r#""max_tokens":800"#,
        r#""max_tokens":null"#,
        r#""max_\u0074okens":null"#,
        r#""max_tokens":800,"max_completion_tokens":1000"#,
    ] {
        let body = Bytes::from(format!(
            r#"{{"model":"gpt-5.6-sol","messages":[{{"role":"user","content":"Hello"}}],{fields}}}"#
        ));
        let raw = http::Request::post("/v1/chat/completions")
            .body(body)
            .unwrap();
        let result = translator.decode_http_request(raw);
        assert!(
            matches!(result, Err(Error::InvalidRequest { message, .. })
            if message.contains("max_completion_tokens")),
            "{fields}"
        );
    }
}

#[test]
fn old_azure_deployment_route_is_not_chat() {
    let translator = Translator::default();
    for (uri, classification) in [
        (
            "/v1/chat/completions",
            Some((Protocol::ChatCompletions, Some(Operation::Generate))),
        ),
        (
            "/openai/deployments/my-model/chat/completions?api-version=2024-10-21",
            None,
        ),
    ] {
        let (parts, ()) = http::Request::post(uri).body(()).unwrap().into_parts();
        assert_eq!(translator.classify_request(&parts), classification, "{uri}");
    }
}

#[tokio::test]
async fn chat_response_extras_keep_their_wire_objects_after_serialization() {
    let translator = Translator::default();
    let wire = json!({
        "id":"c","model":"m","__mpx_chat_choice_extra":{"vendor":"top"},
        "choices":[{"index":0,"vendor":"choice",
                    "message":{"role":"assistant","content":"hi","vendor":"message"}}]
    });
    let decoded = translator
        .decode_response(
            http::Response::new(body(wire.to_string())),
            Protocol::ChatCompletions,
        )
        .await
        .unwrap();
    let ModelResponseBody::Complete(decoded) = decoded.into_body() else {
        panic!("expected complete response");
    };

    let serialized = serde_json::to_value(decoded).unwrap();
    let response: ModelResponse = serde_json::from_value(serialized).unwrap();
    let encoded = translator
        .encode_response(
            http::Response::new(ModelResponseBody::Complete(response)),
            &ClientContext::new(Protocol::ChatCompletions),
        )
        .await
        .unwrap();
    let output: Value = serde_json::from_slice(&collect_body(encoded.into_body()).await).unwrap();
    assert_eq!(output["choices"][0]["vendor"], "choice");
    assert_eq!(output["choices"][0]["message"]["vendor"], "message");
    assert_eq!(
        output["__mpx_chat_choice_extra"],
        wire["__mpx_chat_choice_extra"]
    );
}

#[test]
fn chat_rejects_retired_tool_fields() {
    let translator = Translator::default();
    for input in [
        json!({"model":"m","messages":[],"functions":[]}),
        json!({"model":"m","messages":[],"function_call":"auto"}),
        json!({"model":"m","messages":[{"role":"assistant","function_call":{"name":"lookup"}}]}),
        json!({"model":"m","messages":[{"role":"function","name":"lookup","content":"hi"}]}),
    ] {
        let decoded = translator.decode_http_request(request("/v1/chat/completions", &input));
        assert!(matches!(decoded, Err(Error::InvalidRequest { .. })));
    }
}

#[test]
fn flattened_request_extras_cannot_shadow_modeled_fields() {
    let translator = Translator::default();
    for (protocol, shadowed, unset) in [
        (Protocol::ChatCompletions, "messages", "stream"),
        (Protocol::GenerateContent, "contents", "systemInstruction"),
    ] {
        let mut fields = serde_json::Map::new();
        fields.insert(shadowed.to_owned(), json!("shadow"));
        fields.insert(unset.to_owned(), json!("shadow"));
        fields.insert("vendor_flag".to_owned(), json!(true));
        let request = crate::ModelRequest::builder()
            .model("m")
            .protocol(protocol)
            .messages(vec![crate::Message::text(Role::User, "hi")])
            .extensions(Extensions::from_wire(protocol, fields))
            .build();
        let request = http::Request::builder()
            .extension(crate::RequestContext::new(ClientContext::new(protocol)))
            .body(request)
            .unwrap();
        let encoded = translator.encode_http_request(&request, protocol).unwrap();
        let bytes = encoded.wire.into_body();
        let output: Value = serde_json::from_slice(&bytes).unwrap();
        assert!(output[shadowed].is_array());
        assert!(output.get(unset).is_none());
        assert_eq!(output["vendor_flag"], true);
    }
}

#[test]
fn reencoding_chat_filters_retired_nested_extras_but_keeps_siblings() {
    let fields = json!({
        "max_tokens": 10,
        "reasoning": {"effort":"low"},
        "chat_template_kwargs": {"thinking":true,"enable_thinking":false,"vendor":"keep"},
        "extra_body": {"google":{"thinking_config":{"thinking_budget":0}},"vendor":"keep"}
    });
    let request = crate::ModelRequest::builder()
        .model("m")
        .protocol(Protocol::ChatCompletions)
        .messages(vec![crate::Message::text(Role::User, "hi")])
        .extensions(Extensions::from_wire(
            Protocol::ChatCompletions,
            fields.as_object().unwrap().clone(),
        ))
        .build();
    let encoded = Translator::default()
        .encode_http_request(&http::Request::new(request), Protocol::ChatCompletions)
        .unwrap();
    let wire: Value = serde_json::from_slice(encoded.wire.body()).unwrap();
    assert!(wire.get("max_tokens").is_none());
    assert!(wire.get("reasoning").is_none());
    assert_eq!(wire["chat_template_kwargs"], json!({"vendor":"keep"}));
    assert_eq!(wire["extra_body"], json!({"vendor":"keep"}));
}

#[tokio::test]
async fn response_messages_keep_only_message_level_extensions() {
    let translator = Translator::default();
    let wire = json!({
        "id":"c","model":"m","system_fingerprint":"fp",
        "choices":[{"index":0,"vendor":"choice",
                    "message":{"role":"assistant","content":"hi","vendor":"message"}}]
    });
    let decoded = translator
        .decode_response(
            http::Response::new(body(wire.to_string())),
            Protocol::ChatCompletions,
        )
        .await
        .unwrap();
    let ModelResponseBody::Complete(response) = decoded.into_body() else {
        panic!("expected complete response");
    };
    let message = response.to_message();
    assert_eq!(message.protocol, Some(Protocol::ChatCompletions));
    let extra = message
        .extensions
        .wire(Protocol::ChatCompletions)
        .expect("message fields are kept");
    assert_eq!(Value::Object(extra.clone()), json!({"vendor":"message"}));

    // ModelResponse-level fields alone leave the message without extensions.
    let response = ModelResponse::builder()
        .id("r")
        .model("m")
        .protocol(Protocol::Interactions)
        .extensions(Extensions::from_wire(
            Protocol::Interactions,
            serde_json::from_value::<serde_json::Map<String, Value>>(json!({
                "created":"2026-01-01T00:00:00Z"
            }))
            .unwrap(),
        ))
        .build();
    assert!(response.to_message().extensions.is_empty());
}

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
        decoder.decode(sse(&chunk.to_string()), &cx, &mut events).unwrap();
    }
    decoder.decode(sse("[DONE]"), &cx, &mut events).unwrap();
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
    let decoded = translator
        .decode_http_request(request(path, input))
        .unwrap();
    let encoded = translator
        .encode_http_request(&decoded, Protocol::ChatCompletions)
        .unwrap();
    serde_json::from_slice(&encoded.wire.into_body()).unwrap()
}

fn decode_chat(input: &Value) -> crate::ModelRequest {
    Translator::default()
        .decode_http_request(request(CHAT, input))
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
            &serde_json::value::to_raw_value(body).unwrap(),
            &AdapterContext::default(),
        )
        .unwrap()
}

fn tool_call(id: &str, name: &str, extensions: Extensions) -> ContentBlock {
    ContentBlock::ToolCall {
        executor: crate::ToolExecutor::Client,
        id: ToolCallId::new(id),
        name: name.to_owned(),
        arguments: ToolArguments::json("{}"),
        seal: None,
        extensions,
    }
}

fn server_tool_extra() -> Extensions {
    let mut fields = serde_json::Map::new();
    fields.insert("type".to_owned(), json!("server_tool_use"));
    Extensions::from_wire(Protocol::Messages, fields)
}

#[test]
fn ping_is_an_sse_comment_and_never_follows_the_stop() {
    let frames = encode_events(
        vec![
            StreamEvent::Ping,
            StreamEvent::MessageStop {
                stop_reason: StopReason::EndTurn.into(),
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

#[test]
fn null_logprobs_keep_one_text_block() {
    let events = decode_stream(&[
        json!({"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"gpt-5.6-sol",
               "system_fingerprint":"fp","choices":[{"index":0,"delta":{"role":"assistant","content":"","refusal":null},
               "logprobs":null,"finish_reason":null}]}),
        json!({"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"gpt-5.6-sol",
               "system_fingerprint":"fp","choices":[{"index":0,"delta":{"content":"Hello"},
               "logprobs":null,"finish_reason":null}]}),
        json!({"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"gpt-5.6-sol",
               "system_fingerprint":"fp","choices":[{"index":0,"delta":{"content":" world"},
               "logprobs":null,"finish_reason":null}]}),
        json!({"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"gpt-5.6-sol",
               "system_fingerprint":"fp","choices":[{"index":0,"delta":{},"logprobs":null,"finish_reason":"stop"}]}),
    ]);
    let starts = block_starts(&events);
    assert_eq!(starts.len(), 1, "{events:?}");
    assert!(matches!(starts[0], ContentBlock::Text { .. }));
    assert!(matches!(
        events.last(),
        Some(StreamEvent::MessageStop { stop_reason }) if stop_reason.value() == Some(&StopReason::EndTurn)
    ));
}

#[test]
fn idless_calls_in_two_turns_get_distinct_ids_that_pair() {
    let input = json!({"model":"m","max_completion_tokens":10,"messages":[
        {"role":"user","content":"go"},
        {"role":"assistant","tool_calls":[{"id":"","type":"function","function":{"name":"a","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"","content":"one"},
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
    let request = translator
        .decode_http_request(request(CHAT, &input))
        .unwrap();
    translator
        .encode_http_request(&request, Protocol::Messages)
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

#[test]
fn tool_result_images_follow_in_a_user_message() {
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

#[test]
fn silent_assistant_messages_are_dropped() {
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

#[test]
fn reasoning_is_sent_as_reasoning_effort_only() {
    let wire = chat_wire(
        "/v1/messages",
        &json!({"model":"claude-opus-4-8","max_tokens":30000,"thinking":{"type":"adaptive"},"output_config":{"effort":"high"},
                "messages":[{"role":"user","content":"hi"}]}),
    );
    assert_eq!(wire["reasoning_effort"], "high");
    for field in ["reasoning", "thinking", "output_config"] {
        assert!(wire.get(field).is_none(), "{wire}");
    }

    let wire = chat_wire(
        "/v1/responses",
        &json!({"model":"m","input":"hi","reasoning":{"effort":"max","summary":"auto"}}),
    );
    assert_eq!(wire["reasoning_effort"], "xhigh");
    assert!(wire.get("reasoning").is_none());

    let decoded = decode_chat(
        &json!({"model":"m","messages":[{"role":"user","content":"hi"}],
        "reasoning_effort":"none"}),
    );
    let reasoning = decoded.reasoning.unwrap();
    assert_eq!(
        reasoning.effort.unwrap(),
        crate::EnumToken::with_text(crate::ReasoningEffort::Off, "none")
    );

    let wire = chat_wire(
        CHAT,
        &json!({"model":"m","messages":[{"role":"user","content":"hi"}],
                "reasoning_effort":""}),
    );
    assert!(wire.get("reasoning_effort").is_none(), "{wire}");
}

#[test]
fn retired_reasoning_request_controls_are_rejected() {
    let translator = Translator::default();
    for fields in [
        json!({"reasoning":{"effort":"low"}}),
        json!({"output_config":{"effort":"low"}}),
        json!({"thinking":{"type":"enabled","budget_tokens":2000}}),
        json!({"enable_thinking":false}),
        json!({"thinking_config":{"thinking_budget":0}}),
        json!({"chat_template_kwargs":{"enable_thinking":false}}),
        json!({"chat_template_kwargs":{"thinking":true}}),
        json!({"extra_body":{"google":{"thinking_config":{"thinking_budget":0}}}}),
    ] {
        let mut input = json!({"model":"m","messages":[{"role":"user","content":"hi"}]});
        input
            .as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        let result = translator.decode_http_request(request(CHAT, &input));
        assert!(
            matches!(result, Err(Error::InvalidRequest { .. })),
            "{fields}"
        );
    }
}

#[test]
fn usage_reports_cache_writes_and_vendor_cache_names() {
    let usage = Usage {
        input_tokens: Some(10),
        output_tokens: Some(5),
        cached_input_tokens: Some(20),
        cache_writes: vec![crate::CacheWrite::new(30, None)],
        reasoning_tokens: Some(2),
        granular: Vec::new(),
        extensions: Extensions::new(),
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
}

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

#[test]
fn finish_reasons_use_contract_values() {
    let encoded = |stop_reason: crate::EnumToken<StopReason>, content: Vec<ContentBlock>| {
        encode_response(&ModelResponse {
            content,
            stop_reason,
            ..ModelResponse::default()
        })["choices"][0]["finish_reason"]
            .clone()
    };
    for cause in [RefusalCause::ContentFilter, RefusalCause::Unspecified] {
        assert_eq!(
            encoded(StopReason::Refusal(cause).into(), vec![]),
            "content_filter"
        );
    }
    assert_eq!(encoded(StopReason::PauseTurn.into(), vec![]), "stop");
    assert_eq!(encoded(crate::EnumToken::unknown("weird"), vec![]), "stop");
    assert_eq!(
        encoded(
            crate::EnumToken::unknown("model_context_window_exceeded"),
            vec![]
        ),
        "length"
    );
    assert_eq!(
        encoded(
            StopReason::ToolUse.into(),
            vec![ContentBlock::text("no calls")]
        ),
        "stop"
    );
    assert_eq!(
        encoded(
            StopReason::ToolUse.into(),
            vec![tool_call("call_1", "a", Extensions::new())]
        ),
        "tool_calls"
    );

    let frames = encode_events(
        vec![StreamEvent::MessageStop {
            stop_reason: StopReason::ToolUse.into(),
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

#[test]
fn file_parts_decode_data_urls_and_encode_them() {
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

#[test]
fn tools_in_other_shapes_become_functions() {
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
        .messages(vec![crate::Message::text(Role::User, "hi")])
        .tools(vec![crate::Tool::Hosted {
            protocol: Protocol::Messages,
            json: json!({"name":"lookup","input_schema":{"type":"object"}}),
            extensions: Extensions::new(),
        }])
        .build();
    let request = http::Request::builder()
        .extension(crate::RequestContext::new(ClientContext::new(
            Protocol::ChatCompletions,
        )))
        .body(request)
        .unwrap();
    let encoded = Translator::default()
        .encode_http_request(&request, Protocol::ChatCompletions)
        .unwrap();
    let wire: Value = serde_json::from_slice(&encoded.wire.into_body()).unwrap();
    assert_eq!(wire["tools"][0]["type"], "function");
    assert_eq!(wire["tools"][0]["function"]["name"], "lookup");
    assert_eq!(wire["tools"][0]["function"]["parameters"]["type"], "object");
}

#[test]
fn translated_requests_use_max_completion_tokens() {
    let wire = chat_wire(
        "/v1/messages",
        &json!({"model":"m","max_tokens":77,"messages":[{"role":"user","content":"hi"}]}),
    );
    assert_eq!(wire["max_completion_tokens"], 77);
    assert!(wire.get("max_tokens").is_none());
}

#[test]
fn text_parts_join_with_newlines_and_created_is_now() {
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

#[test]
fn noncanonical_stream_deltas_are_rejected() {
    let cx = AdapterContext::default();
    for delta in [
        json!({"content":[{"type":"thinking","thinking":[{"type":"text","text":"ponder"}]},{"type":"text","text":"ok"}]}),
        json!({"reasoning_content":"think","reasoning":"think"}),
        json!({"reasoning_details":[{"type":"reasoning.text","text":" more"}]}),
    ] {
        assert!(
            ChatStreamDecoder::new()
                .decode(sse(&chunk(&delta).to_string()), &cx, &mut Vec::new())
                .is_err(),
            "{delta}"
        );
    }
}

#[test]
fn reasoning_content_is_kept_in_buffered_and_streaming_chat_replies() {
    let response = decode_response(&json!({"id":"c","model":"m","choices":[{"index":0,
        "message":{"role":"assistant","content":"done","reasoning_content":"think"},
        "finish_reason":"stop"
    }]}));
    assert!(
        matches!(&response.content[0], ContentBlock::Reasoning { text, .. } if text == "think")
    );
    let wire = encode_response(&response);
    let message = &wire["choices"][0]["message"];
    assert_eq!(message["reasoning_content"], "think");
    assert_eq!(message["content"], "done");

    let frames = json_frames(&encode_events(
        decode_stream(&[
            chunk(&json!({"reasoning_content":"think"})),
            chunk(&json!({"content":"done"})),
            finish("stop"),
        ]),
        false,
    ));
    assert!(
        frames
            .iter()
            .any(|frame| frame["choices"][0]["delta"]["reasoning_content"] == "think")
    );
    assert!(
        frames
            .iter()
            .any(|frame| frame["choices"][0]["delta"]["content"] == "done")
    );
}

#[test]
fn chat_replays_reasoning_content_history_and_rejects_alternate_reply_reasoning_fields() {
    let translator = Translator::default();
    let parts = http::Response::new(()).into_parts().0;
    let cx = AdapterContext::default();
    let history = json!({"model":"m","messages":[
        {"role":"user","content":"hi"},
        {"role":"assistant","content":"answer","reasoning_content":"consider"},
        {"role":"user","content":"more"}
    ]});
    let wire = chat_wire(CHAT, &history);
    assert_eq!(wire["messages"][1]["reasoning_content"], "consider");

    for (field, value) in [
        ("reasoning", json!("consider")),
        (
            "reasoning_details",
            json!([{"type":"reasoning.text","text":"consider","signature":"sig"}]),
        ),
    ] {
        let assistant = json!({"role":"assistant","content":"answer",(field):value});
        let input = json!({"model":"m","messages":[
            {"role":"user","content":"hi"}, assistant, {"role":"user","content":"more"}
        ]});
        assert!(
            translator
                .decode_http_request(request(CHAT, &input))
                .is_err(),
            "{field}"
        );
        let body = json!({"id":"c","model":"m","choices":[{"index":0,"message":assistant}]});
        assert!(
            ChatCompletionsAdapter
                .decode_response(
                    &parts,
                    &serde_json::value::to_raw_value(&body).unwrap(),
                    &cx
                )
                .is_err(),
            "{field}"
        );
    }
}

#[test]
fn chat_request_preserves_reasoning_history() {
    let wire = chat_wire(
        "/v1/messages",
        &json!({
            "model":"m","max_tokens":10,"messages":[
                {"role":"user","content":"hi"},
                {"role":"assistant","content":[{"type":"thinking","thinking":"consider","signature":"sig"},
                    {"type":"text","text":"answer"}]},
                {"role":"user","content":"more"}
            ]
        }),
    );
    assert_eq!(
        wire["messages"][1],
        json!({"role":"assistant","content":"answer","reasoning_content":"consider"})
    );
}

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

#[test]
fn tool_call_fragment_with_late_index_reuses_its_id() {
    let events = decode_stream(&[
        chunk(
            &json!({"tool_calls":[{"id":"call_a","type":"function","function":{"name":"a","arguments":"{\"x\":"}}]}),
        ),
        chunk(&json!({"tool_calls":[{"index":0,"id":"call_a","function":{"arguments":"1,"}}]})),
        chunk(&json!({"tool_calls":[{"index":0,"function":{"arguments":"2}"}}]})),
        finish("tool_calls"),
    ]);
    assert_eq!(
        tool_calls(&events),
        [(
            "call_a".to_owned(),
            "a".to_owned(),
            "{\"x\":1,2}".to_owned()
        )]
    );
}

#[test]
fn nameless_calls_and_results_are_dropped() {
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
        Some(StreamEvent::MessageStop { stop_reason }) if stop_reason.value() == Some(&StopReason::EndTurn)
    ));
}

#[test]
fn errors_use_openai_types_and_overflow_code() {
    let body = |error: ApiError| -> Value {
        serde_json::from_str(ChatCompletionsAdapter.encode_error(&error).body().get()).unwrap()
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
}

#[test]
fn server_tool_calls_are_not_sent_to_chat_clients() {
    let mut result_fields = serde_json::Map::new();
    result_fields.insert("tool_use_id".to_owned(), json!("srvtoolu_1"));
    let provider_call = || ContentBlock::ToolCall {
        id: "srvtoolu_1".into(),
        name: "web_search".to_owned(),
        arguments: ToolArguments::default(),
        executor: crate::ToolExecutor::Provider,
        seal: None,
        extensions: server_tool_extra(),
    };
    let response = ModelResponse {
        protocol: Some(Protocol::Messages),
        content: vec![
            provider_call(),
            ContentBlock::WebSearchResult {
                query: None,
                results: Vec::new(),
                extensions: Extensions::from_wire(Protocol::Messages, result_fields),
            },
            ContentBlock::text("answer"),
        ],
        stop_reason: StopReason::EndTurn.into(),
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
                block: provider_call(),
            },
            StreamEvent::BlockDelta {
                index: 0,
                delta: BlockDelta::ToolArguments("{\"query\":\"q\"}".to_owned()),
            },
            StreamEvent::BlockStop { index: 0 },
            StreamEvent::MessageStop {
                stop_reason: StopReason::EndTurn.into(),
            },
        ],
        false,
    );
    assert!(json_frames(&frames).iter().all(|frame| {
        frame["choices"][0]["delta"].get("tool_calls").is_none()
            && frame["choices"][0]["finish_reason"] != "tool_calls"
    }));
}

#[test]
fn relay_thought_signatures_are_rejected_in_chat() {
    let translator = Translator::default();
    let call = json!({"id":"c1","type":"function", "function":{"name":"a","arguments":"{}"},
        "extra_content":{"google":{"thought_signature":"SIG"}}});
    let input = json!({"model":"m","messages":[
        {"role":"user","content":"hi"},
        {"role":"assistant","tool_calls":[call]},
        {"role":"tool","tool_call_id":"c1","content":"done"}
    ]});
    assert!(
        translator
            .decode_http_request(request(CHAT, &input))
            .is_err()
    );
    let parts = http::Response::new(()).into_parts().0;
    let cx = AdapterContext::default();
    let body = json!({"id":"c","model":"m","choices":[{"index":0,
        "message":{"role":"assistant","tool_calls":[call]}
    }]});
    assert!(
        ChatCompletionsAdapter
            .decode_response(
                &parts,
                &serde_json::value::to_raw_value(&body).unwrap(),
                &cx
            )
            .is_err()
    );

    let mut indexed_call = call;
    indexed_call["index"] = json!(0);
    let frame = chunk(&json!({"tool_calls":[indexed_call]}));
    assert!(
        ChatStreamDecoder::new()
            .decode(sse(&frame.to_string()), &cx, &mut Vec::new())
            .is_err()
    );
}

#[test]
fn gemini_signatures_are_native_only() {
    let translator = Translator::default();
    let mut decoded = translator.decode_http_request(request("/v1beta/models/gemini-3-flash-preview:generateContent", &json!({
        "contents":[
            {"role":"user","parts":[{"text":"hi"}]},
            {"role":"model","parts":[{"functionCall":{"id":"c1","name":"a","args":{}},"thoughtSignature":"SIG"}]},
            {"role":"user","parts":[{"functionResponse":{"id":"c1","name":"a","response":{"result":"done"}}}]}
        ]
    }))).unwrap();
    decoded.body_mut().sampling.temperature = Some(0.5);
    let call = &decoded.body().messages[1].content[0];
    assert!(
        matches!(call, ContentBlock::ToolCall { seal: Some(seal), .. }
        if seal.protocol == Protocol::GenerateContent && seal.value == "SIG")
    );
    let native = translator
        .encode_http_request(&decoded, Protocol::GenerateContent)
        .unwrap();
    let wire: Value = serde_json::from_slice(native.wire.body()).unwrap();
    assert_eq!(wire["contents"][1]["parts"][0]["thoughtSignature"], "SIG");

    let chat = translator
        .encode_http_request(&decoded, Protocol::ChatCompletions)
        .unwrap();
    let wire: Value = serde_json::from_slice(chat.wire.body()).unwrap();
    let chat_call = &wire["messages"][1]["tool_calls"][0];
    assert_eq!(chat_call["id"], "c1");
    assert!(chat_call.get("extra_content").is_none());

    let response = ModelResponse::builder()
        .id("response")
        .model("m")
        .content(vec![call.clone()])
        .build();
    let wire = encode_response(&response);
    let chat_call = &wire["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(chat_call["id"], "c1");
    assert!(chat_call.get("extra_content").is_none());
    let frames = encode_events(
        vec![
            StreamEvent::BlockStart {
                index: 0,
                block: call.clone(),
            },
            StreamEvent::BlockStop { index: 0 },
            StreamEvent::MessageStop {
                stop_reason: StopReason::ToolUse.into(),
            },
        ],
        false,
    );
    let frames = json_frames(&frames);
    let delta_call = frames
        .iter()
        .find_map(|frame| frame["choices"][0]["delta"]["tool_calls"].get(0))
        .unwrap();
    assert_eq!(delta_call["id"], "c1");
    assert!(delta_call.get("extra_content").is_none());
}

#[test]
fn chat_preserves_named_instruction_turns() {
    let translator = Translator::default();
    let messages = json!([
        {"role":"system","name":"setup","content":"sys"},
        {"role":"system","content":"second"},
        {"role":"developer","name":"policy","content":"dev"},
        {"role":"user","content":"hi"}
    ]);
    let request = translator
        .decode_http_request(request(
            CHAT,
            &json!({"model":"gpt-5.6-sol","messages":messages}),
        ))
        .unwrap();
    let encoded = translator
        .encode_http_request(&request, Protocol::ChatCompletions)
        .unwrap();
    let wire: Value = serde_json::from_slice(&encoded.wire.into_body()).unwrap();
    assert_eq!(wire["messages"], messages);
}

#[test]
fn json_mode_adds_a_json_instruction() {
    let wire = chat_wire(
        "/v1/responses",
        &json!({"model":"m","input":"list three colors","text":{"format":{"type":"json_object"}}}),
    );
    assert_eq!(wire["response_format"]["type"], "json_object");
    assert_eq!(wire["messages"][0]["role"], "developer");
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
        stop_reason: StopReason::EndTurn.into(),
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
        let mut events = Vec::new();
        ChatStreamDecoder::new()
            .decode(sse(&frame.to_string()), &cx, &mut events)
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
