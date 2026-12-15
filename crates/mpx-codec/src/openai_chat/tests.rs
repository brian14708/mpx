use rstest::rstest;
use serde_json::{Value, json};

use super::{
    ChatCompletionsCodec,
    stream::{ChatStreamDecoder, ChatStreamEncoder},
};
use crate::RequestExt as _;
use crate::codec_test_support::{encode_stream, json_frames};
use crate::test_support::{decode_request_json, encode_request_json, request};
use crate::{ClientContext, Codec, CodecContext, Error, SseEvent, StreamDecoder, Transcoder};
use mpx_model::{
    ApiError, ApiErrorKind, Block, BlockDelta, Extensions, MediaSource, ModelResponse, Protocol,
    RefusalCause, Role, StopReason, StreamEvent, ToolArguments, ToolCallId, Usage,
};

const CHAT: &str = "/v1/chat/completions";

#[test]
fn chat_stream_options_keep_usage_and_require_an_object() {
    let transcoder = Transcoder::default();
    let mut body = json!({
        "model": "m",
        "stream": true,
        "stream_options": {"include_usage": true, "vendor": {"enabled": true}},
    });
    let decoded = decode_request_json(&transcoder, CHAT, &body);
    assert!(
        decoded
            .context()
            .unwrap()
            .client_context()
            .unwrap()
            .include_usage()
    );
    let wire = encode_request_json(&transcoder, &decoded, Protocol::ChatCompletions);
    assert_eq!(wire["stream_options"], json!({"include_usage": true}));

    body["stream_options"] = json!([true]);
    assert!(
        transcoder
            .decode_json_request(request(CHAT, &body))
            .is_err()
    );
}

#[test]
fn chat_schema_keeps_only_unmodeled_fields_in_extensions() {
    let transcoder = Transcoder::default();
    let response_format = json!({
        "type": "json_schema",
        "json_schema": {
            "schema": null,
            "name": "answer",
            "strict": true,
            "vendor": {"enabled": false}
        }
    });
    let input = json!({"model":"m", "messages": [], "response_format": response_format});
    let decoded = decode_request_json(&transcoder, CHAT, &input);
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
    let restored: mpx_model::ModelRequest = serde_json::from_value(normalized).unwrap();
    assert_eq!(&restored, decoded.body());
    let encoded = encode_request_json(
        &transcoder,
        &decoded.map(|_| restored),
        Protocol::ChatCompletions,
    );
    assert_eq!(encoded["response_format"], response_format);
}

#[rstest]
#[case::absent(None, &[], None)]
#[case::null(Some(Value::Null), &[], None)]
#[case::empty_array(Some(json!([])), &[], None)]
#[case::single_string(Some(json!("end")), &["end"], Some(json!("end")))]
#[case::single_element_array(Some(json!(["end"])), &["end"], Some(json!("end")))]
#[case::multiple_elements(Some(json!(["end","stop"])), &["end","stop"], Some(json!(["end","stop"])))]
fn chat_stop_sequences_accept_both_shapes_and_encode_by_count(
    #[case] stop: Option<Value>,
    #[case] sequences: &[&str],
    #[case] encoded_stop: Option<Value>,
) {
    let transcoder = Transcoder::default();
    let mut wire = json!({
        "model":"m",
        "messages":[{"role":"user","content":"hello"}]
    });
    if let Some(stop) = stop {
        wire["stop"] = stop;
    }
    let decoded = decode_request_json(&transcoder, CHAT, &wire);
    assert_eq!(decoded.body().sampling.stop_sequences, sequences);

    let output = encode_request_json(&transcoder, &decoded, Protocol::ChatCompletions);
    assert_eq!(output.get("stop"), encoded_stop.as_ref());
}

#[rstest]
#[case::integer(r#""max_tokens":800"#)]
#[case::null(r#""max_tokens":null"#)]
#[case::escaped_key(r#""max_\u0074okens":null"#)]
#[case::paired_with_current(r#""max_tokens":800,"max_completion_tokens":1000"#)]
fn chat_rejects_max_tokens_even_when_null_escaped_or_paired_with_the_current_field(
    #[case] fields: &str,
) {
    let transcoder = Transcoder::default();
    let body = format!(
        r#"{{"model":"gpt-5.6-sol","messages":[{{"role":"user","content":"Hello"}}],{fields}}}"#
    );
    let raw = http::Request::post(CHAT).body(body).unwrap();
    let result = transcoder.decode_json_request(raw);
    assert!(
        matches!(result, Err(Error::InvalidRequest { message, .. })
            if message.contains("max_completion_tokens")),
        "{fields}"
    );
}

#[test]
fn chat_response_extras_keep_their_wire_objects_after_serialization() {
    let wire = json!({
        "id":"c","model":"m","system_fingerprint":"fp","__mpx_chat_choice_extra":{"vendor":"top"},
        "choice":{"index":42},"message":{"role":"vendor","content":"envelope"},
        "choices":[{"index":0,"vendor":"choice",
                    "message":{"role":"assistant","content":"hi","vendor":"message"}}]
    });
    let serialized = serde_json::to_value(decode_response(&wire)).unwrap();
    let response: ModelResponse = serde_json::from_value(serialized).unwrap();
    let output = encode_response(&response);
    let message = response.to_message();
    assert_eq!(response.into_message(), message);
    assert_eq!(message.protocol, Some(Protocol::ChatCompletions));
    assert_eq!(
        message.extensions,
        Extensions::from_wire_fields(Protocol::ChatCompletions, [("vendor", "message")])
    );

    for key in [
        "system_fingerprint",
        "message",
        "choice",
        "__mpx_chat_choice_extra",
    ] {
        assert_eq!(output[key], wire[key], "{key}");
    }
    assert_eq!(output["choices"][0]["message"]["role"], "assistant");
    assert_eq!(output["choices"][0]["vendor"], "choice");
    assert_eq!(output["choices"][0]["message"]["vendor"], "message");
}

#[test]
fn chat_rejects_retired_request_fields_and_message_shapes() {
    let transcoder = Transcoder::default();
    for mut input in [
        json!({"functions":[]}),
        json!({"function_call":"auto"}),
        json!({"user":null}),
        json!({"messages":[{"role":"assistant","function_call":{"name":"lookup"}}]}),
        json!({"messages":[{"role":"function","name":"lookup","content":"hi"}]}),
        json!({"reasoning":{"effort":"low"}}),
        json!({"output_config":{"effort":"low"}}),
        json!({"thinking":{"type":"enabled","budget_tokens":2000}}),
        json!({"enable_thinking":false}),
        json!({"thinking_config":{"thinking_budget":0}}),
        json!({"chat_template_kwargs":{"enable_thinking":false}}),
        json!({"chat_template_kwargs":{"thinking":true}}),
        json!({"extra_body":{"google":{"thinking_config":{"thinking_budget":0}}}}),
    ] {
        input["model"] = json!("m");
        if input.get("messages").is_none() {
            input["messages"] = json!([{"role":"user","content":"hi"}]);
        }
        let result = transcoder.decode_json_request(request(CHAT, &input));
        assert!(
            matches!(result, Err(Error::InvalidRequest { .. })),
            "{input}"
        );
    }
}

fn sse(data: &str) -> SseEvent {
    SseEvent {
        data: data.to_owned(),
        ..SseEvent::default()
    }
}

fn decode_stream(chunks: &[Value]) -> Vec<StreamEvent> {
    let cx = CodecContext::default();
    let mut decoder = ChatStreamDecoder::new();
    let mut events = Vec::new();
    for chunk in chunks {
        decoder
            .decode(sse(&chunk.to_string()), &cx, &mut events)
            .unwrap();
    }
    decoder.decode(sse("[DONE]"), &cx, &mut events).unwrap();
    events
}

fn chunk(delta: &Value) -> Value {
    json!({"id":"c","object":"chat.completion.chunk","created":1,"model":"m",
           "choices":[{"index":0,"delta":delta,"finish_reason":null}]})
}

fn finish(reason: &str) -> Value {
    json!({"id":"c","object":"chat.completion.chunk","created":1,"model":"m",
           "choices":[{"index":0,"delta":{},"finish_reason":reason}]})
}

fn block_starts(events: &[StreamEvent]) -> Vec<&Block> {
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
                block:
                    Block::ToolCall(mpx_model::ToolCallBlock {
                        id,
                        name: mpx_model::ToolName { local: name, .. },
                        ..
                    }),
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
    crate::test_support::translate(path, input, Protocol::ChatCompletions)
}

fn decode_chat(input: &Value) -> mpx_model::ModelRequest {
    decode_request_json(&Transcoder::default(), CHAT, input).into_body()
}

fn encode_response(response: &ModelResponse) -> Value {
    crate::codec_test_support::encode_response(Protocol::ChatCompletions, response)
}

fn decode_response(body: &Value) -> ModelResponse {
    ChatCompletionsCodec
        .decode_response(
            &serde_json::value::to_raw_value(body).unwrap(),
            &CodecContext::default(),
        )
        .unwrap()
}

fn tool_call(id: &str, name: &str, extensions: Extensions) -> Block {
    Block::ToolCall(mpx_model::ToolCallBlock {
        executor: mpx_model::ToolExecutor::Client,
        id: ToolCallId::new(id),
        name: mpx_model::ToolName::new(name.to_owned()),
        arguments: ToolArguments::json("{}"),
        seal: None,
        extensions,
    })
}

fn server_tool_extra() -> Extensions {
    Extensions::from_wire_fields(Protocol::Messages, [("type", "server_tool_use")])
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
fn choice_metadata_does_not_split_text() {
    let mut first = chunk(&json!({"content":"Hello"}));
    first["choices"][0]["logprobs"] = json!({"content":[{"token":"Hello","logprob":-0.25}]});
    let events = decode_stream(&[first, chunk(&json!({"content":" world"})), finish("stop")]);
    let response = events
        .into_iter()
        .collect::<mpx_model::ResponseAccumulator>()
        .finish()
        .unwrap();
    assert_eq!(response.content, [Block::text("Hello world")]);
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
    let transcoder = Transcoder::default();
    let decoded = decode_request_json(&transcoder, CHAT, &input);
    let ids: Vec<_> = decoded
        .body()
        .messages
        .iter()
        .flat_map(|message| &message.content)
        .filter_map(|block| match block {
            Block::ToolCall(call) => Some(call.id.as_str()),
            Block::ToolResult(result) => Some(result.call_id.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(ids.len(), 4);
    assert_eq!(ids[0], ids[1]);
    assert_eq!(ids[2], ids[3]);
    assert_ne!(ids[0], ids[2]);
    transcoder
        .encode_request(&decoded, Protocol::Messages)
        .unwrap();

    let body = json!({"id":"r","model":"m","choices":[{"index":0,"finish_reason":"tool_calls",
        "message":{"role":"assistant","tool_calls":[{"type":"function","function":{"name":"a","arguments":"{}"}}]}}]});
    let first = decode_response(&body);
    let second = decode_response(&body);
    assert_ne!(
        first.content[0].as_tool_call().unwrap().id,
        second.content[0].as_tool_call().unwrap().id
    );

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
    assert_eq!(wire["reasoning_effort"], "max");
    assert!(wire.get("reasoning").is_none());

    let wire = chat_wire(
        CHAT,
        &json!({"model":"m","messages":[{"role":"user","content":"hi"}],
                "reasoning_effort":""}),
    );
    assert!(wire.get("reasoning_effort").is_none(), "{wire}");
}

#[test]
fn usage_reports_cache_writes_and_vendor_cache_names() {
    let usage = Usage::builder()
        .input_tokens(10)
        .output_tokens(5)
        .cached_input_tokens(20)
        .cache_writes(vec![mpx_model::CacheWrite::new(30, None)])
        .reasoning_tokens(2)
        .build();
    let wire =
        serde_json::to_value(super::codec::encode_usage(&usage, &CodecContext::default()).unwrap())
            .unwrap();
    assert_eq!(wire["prompt_tokens"], 60);
    assert_eq!(wire["total_tokens"], 65);
    assert_eq!(wire["prompt_tokens_details"]["cached_tokens"], 20);
    assert_eq!(wire["prompt_tokens_details"]["cache_write_tokens"], 30);

    let decode = |value: Value| super::codec::decode_usage(serde_json::from_value(value).ok());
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
fn trailing_usage_reports_update_the_same_segment_until_done() {
    let events = decode_stream(&[
        chunk(&json!({"content":"hi"})),
        finish("stop"),
        json!({"choices":[],"usage":{"prompt_tokens":12}}),
        json!({"choices":[],"usage":{"prompt_tokens_details":{"cached_tokens":7}}}),
        json!({"choices":[],"usage":{"completion_tokens":3}}),
    ]);
    let response = events
        .into_iter()
        .collect::<mpx_model::ResponseAccumulator>()
        .finish()
        .unwrap();
    assert_eq!(response.usage.input_tokens, Some(5));
    assert_eq!(response.usage.cached_input_tokens, Some(7));
    assert_eq!(response.usage.output_tokens, Some(3));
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
    let encoded = |stop_reason: mpx_model::EnumToken<StopReason>, content: Vec<Block>| {
        encode_response(
            &ModelResponse::builder()
                .content(content)
                .stop_reason(stop_reason)
                .build(),
        )["choices"][0]["finish_reason"]
            .clone()
    };
    for cause in [RefusalCause::ContentFilter, RefusalCause::Unspecified] {
        assert_eq!(
            encoded(StopReason::Refusal(cause).into(), vec![]),
            "content_filter"
        );
    }
    assert_eq!(encoded(StopReason::PauseTurn.into(), vec![]), "stop");
    assert_eq!(
        encoded(mpx_model::EnumToken::unknown("weird"), vec![]),
        "stop"
    );
    assert_eq!(
        encoded(
            mpx_model::EnumToken::unknown("model_context_window_exceeded"),
            vec![]
        ),
        "length"
    );
    assert_eq!(
        encoded(StopReason::ToolUse.into(), vec![Block::text("no calls")]),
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
            Block::File(mpx_model::FileBlock {
                source: MediaSource::Base64 { media_type, data },
                ..
            }) => (media_type.as_str(), &**data),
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
            mpx_model::Tool::Function { name, parameters, .. }
                if name == expected && parameters["type"] == "object"
        ));
    }

    // A tool another protocol kept as hosted is reshaped rather than dropped.
    let request = mpx_model::ModelRequest::builder()
        .model("m")
        .messages(vec![mpx_model::Message::text(Role::User, "hi")])
        .tools(vec![mpx_model::Tool::Hosted {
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
    let wire = encode_request_json(&Transcoder::default(), &request, Protocol::ChatCompletions);
    assert_eq!(wire["tools"][0]["type"], "function");
    assert_eq!(wire["tools"][0]["function"]["name"], "lookup");
    assert_eq!(wire["tools"][0]["function"]["parameters"]["type"], "object");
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
    let cx = CodecContext::default();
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
    let reasoning = response.content[0].as_reasoning().unwrap();
    assert_eq!(reasoning.content().parts().0, "think");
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
    let transcoder = Transcoder::default();
    let cx = CodecContext::default();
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
            transcoder
                .decode_json_request(request(CHAT, &input))
                .is_err(),
            "{field}"
        );
        let body = json!({"id":"c","model":"m","choices":[{"index":0,"message":assistant}]});
        assert!(
            ChatCompletionsCodec
                .decode_response(&serde_json::value::to_raw_value(&body).unwrap(), &cx)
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
            .any(|block| matches!(block, Block::Native(_)))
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
            .all(|block| !matches!(block, Block::ToolCall(_) | Block::ToolResult(_)))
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
        serde_json::from_str(ChatCompletionsCodec.encode_error(&error).get()).unwrap()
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
    let provider_call = || {
        Block::ToolCall(mpx_model::ToolCallBlock {
            id: "srvtoolu_1".into(),
            name: mpx_model::ToolName::new("web_search".to_owned()),
            arguments: ToolArguments::default(),
            executor: mpx_model::ToolExecutor::Provider,
            seal: None,
            extensions: server_tool_extra(),
        })
    };
    let response = ModelResponse::builder()
        .protocol(Protocol::Messages)
        .content(vec![
            provider_call(),
            Block::WebSearchResult(mpx_model::WebSearchResultBlock {
                call_id: Some("srvtoolu_1".into()),
                query: None,
                results: Vec::new(),
                extensions: Extensions::new(),
            }),
            Block::text("answer"),
        ])
        .stop_reason(StopReason::EndTurn)
        .build();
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
    let transcoder = Transcoder::default();
    let call = json!({"id":"c1","type":"function", "function":{"name":"a","arguments":"{}"},
        "extra_content":{"google":{"thought_signature":"SIG"}}});
    let input = json!({"model":"m","messages":[
        {"role":"user","content":"hi"},
        {"role":"assistant","tool_calls":[call]},
        {"role":"tool","tool_call_id":"c1","content":"done"}
    ]});
    assert!(
        transcoder
            .decode_json_request(request(CHAT, &input))
            .is_err()
    );
    let cx = CodecContext::default();
    let body = json!({"id":"c","model":"m","choices":[{"index":0,
        "message":{"role":"assistant","tool_calls":[call]}
    }]});
    assert!(
        ChatCompletionsCodec
            .decode_response(&serde_json::value::to_raw_value(&body).unwrap(), &cx)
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
    let transcoder = Transcoder::default();
    let mut decoded = transcoder.decode_json_request(request("/v1beta/models/gemini-3-flash-preview:generateContent", &json!({
        "contents":[
            {"role":"user","parts":[{"text":"hi"}]},
            {"role":"model","parts":[{"functionCall":{"id":"c1","name":"a","args":{}},"thoughtSignature":"SIG"}]},
            {"role":"user","parts":[{"functionResponse":{"id":"c1","name":"a","response":{"result":"done"}}}]}
        ]
    }))).unwrap();
    decoded.body_mut().sampling.temperature = Some(0.5);
    let call = &decoded.body().messages[1].content[0];
    assert!(
        matches!(call, Block::ToolCall(mpx_model::ToolCallBlock { seal: Some(seal), .. })
        if seal.protocol == Protocol::GenerateContent && seal.value == "SIG")
    );
    let wire = encode_request_json(&transcoder, &decoded, Protocol::GenerateContent);
    assert_eq!(wire["contents"][1]["parts"][0]["thoughtSignature"], "SIG");

    let wire = encode_request_json(&transcoder, &decoded, Protocol::ChatCompletions);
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
    let messages = json!([
        {"role":"system","name":"setup","content":"sys"},
        {"role":"system","content":"second"},
        {"role":"developer","name":"policy","content":"dev"},
        {"role":"user","content":"hi"}
    ]);
    let wire = chat_wire(CHAT, &json!({"model":"gpt-5.6-sol","messages":messages}));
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
    let response = ModelResponse::builder()
        .content(vec![
            Block::text("Rust was first released "),
            Block::text("in 2015"),
            Block::text("."),
        ])
        .stop_reason(StopReason::EndTurn)
        .build();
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
        let cx = CodecContext::default();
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

#[test]
fn native_delta_appears_once_in_collection_and_replay() {
    let frames = decode_stream(&[
        chunk(&json!({"content":"ok","x_provider":{"part":"chunk"}})),
        finish("stop"),
    ]);
    let response = frames
        .iter()
        .cloned()
        .collect::<mpx_model::ResponseAccumulator>()
        .finish()
        .unwrap();
    assert_eq!(response.output_text(), "ok");
    let [Block::Text(_), Block::Native(native)] = &response.content[..] else {
        panic!("expected one text block and one native block")
    };
    assert_eq!(native.json["x_provider"]["part"], "chunk");
    let message = &encode_response(&response)["choices"][0]["message"];
    assert_eq!(message["content"], "ok");
    assert_eq!(message["x_provider"]["part"], "chunk");
    for events in [frames, response.into_stream_events()] {
        let replay = json_frames(&encode_events(events, false));
        let parts: Vec<_> = replay
            .iter()
            .filter_map(|chunk| chunk.pointer("/choices/0/delta/x_provider"))
            .collect();
        assert_eq!(parts, [&json!({"part":"chunk"})]);
    }
}
