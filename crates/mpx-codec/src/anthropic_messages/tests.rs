use crate::test_support::translate;
use crate::test_support::wire_json;
use serde_json::{Value, json};

use crate::{
    ClientContext, Codec, CodecContext, SseEvent,
    anthropic_messages::{MessagesCodec, codec::decode_block, wire},
};
use mpx_model::{
    ApiError, ApiErrorKind, Block, BlockDelta, Extensions, Message, ModelRequest, ModelResponse,
    OutputFormat, OutputFormatKind, Protocol, ReasoningEffort, ReasoningParams, ReasoningSeal,
    RefusalCause, Role, SearchResult, StopReason, StreamEvent, Tool, ToolCallId, ToolChoice, Usage,
};

fn user(text: &str) -> Message {
    Message::text(Role::User, text)
}

fn request(model: &str, messages: Vec<Message>) -> ModelRequest {
    ModelRequest::builder()
        .model(model)
        .messages(messages)
        .build()
}

fn encode_with(req: &ModelRequest, source: Option<Protocol>, cx: &CodecContext) -> Value {
    let client = source.map(ClientContext::new);
    let cx = cx.clone().with_request_route(
        client.as_ref(),
        req,
        Protocol::Messages,
        Some(&cx.model_capabilities(Protocol::Messages)),
    );
    let encoded = MessagesCodec
        .encode_request(&Protocol::Messages.into(), req, &cx)
        .unwrap();
    serde_json::from_str(encoded.body().get()).unwrap()
}

fn encode(req: &ModelRequest) -> Value {
    encode_with(req, None, &CodecContext::default())
}

fn decode(body: &Value) -> ModelRequest {
    MessagesCodec
        .decode_request(
            &Protocol::Messages.into(),
            &serde_json::value::to_raw_value(body).unwrap(),
            &CodecContext::default(),
        )
        .unwrap()
}

fn signed(text: &str) -> Block {
    Block::Reasoning(
        mpx_model::ReasoningBlock::visible(text)
            .with_seal(ReasoningSeal::new(Protocol::Messages, "sig"))
            .unwrap(),
    )
}

fn assistant(content: Vec<Block>) -> Message {
    Message::builder()
        .role(Role::Assistant)
        .content(content)
        .build()
}

fn tool_message(content: Vec<Block>) -> Message {
    Message::builder().role(Role::Tool).content(content).build()
}

fn tool_result(id: &str, text: &str) -> Block {
    Block::ToolResult(mpx_model::ToolResultBlock {
        call_id: ToolCallId::new(id),
        name: None,
        output: mpx_model::ToolOutput::text(text),
        status: mpx_model::ToolResultStatus::Success,
        extensions: Extensions::new(),
    })
}

fn encode_stream(events: Vec<StreamEvent>) -> Vec<SseEvent> {
    let client = ClientContext::new(Protocol::Messages);
    crate::codec_test_support::encode_stream(&mut *MessagesCodec.stream_encoder(&client), events)
}

fn encode_response(response: &ModelResponse) -> Value {
    crate::codec_test_support::encode_response(Protocol::Messages, response)
}

#[test]
fn adaptive_thinking_uses_supported_effort_levels() {
    let mut req = request("claude-opus-4-8", vec![user("hi")]);
    req.set_reasoning_effort(ReasoningEffort::High);
    let body = encode(&req);
    assert_eq!(body["thinking"], json!({"type":"adaptive"}));
    assert_eq!(body["output_config"]["effort"], "high");

    req.set_reasoning_effort(ReasoningEffort::Minimal);
    assert_eq!(encode(&req)["output_config"]["effort"], "low");

    req.set_reasoning_effort(ReasoningEffort::XHigh);
    assert_eq!(encode(&req)["output_config"]["effort"], "xhigh");

    req.set_reasoning_effort(ReasoningEffort::Off);
    let body = encode(&req);
    assert_eq!(body["thinking"], json!({"type":"disabled"}));
    assert!(body.get("output_config").is_none());

    req.reasoning = Some(
        ReasoningParams::builder()
            .effort(mpx_model::EnumToken::unknown("turbo"))
            .build(),
    );
    req.sampling.temperature = Some(0.5);
    let body = encode(&req);
    assert_eq!(body["output_config"]["effort"], "medium");
    assert_eq!(body["thinking"], json!({"type":"adaptive"}));
    assert!(body.get("temperature").is_none());
}

#[test]
fn unsigned_thinking_is_omitted_from_requests() {
    let unsigned = Block::Reasoning(
        mpx_model::ReasoningBlock::visible("plan")
            .with_seal(ReasoningSeal::new(Protocol::Responses, "enc"))
            .unwrap(),
    );
    let req = request(
        "claude",
        vec![
            user("hi"),
            assistant(vec![unsigned, Block::text("answer")]),
            assistant(vec![signed("kept"), Block::text("more")]),
            user("next"),
        ],
    );
    let body = encode(&req);
    let content = body["messages"][1]["content"].as_array().unwrap();
    assert_eq!(content.len(), 3, "consecutive assistant messages merge");
    assert_eq!(content[0], json!({"type":"text","text":"answer"}));
    assert_eq!(
        content[1],
        json!({"type":"thinking","thinking":"kept","signature":"sig"})
    );
}

#[test]
fn empty_stream_signature_decodes_as_unsigned() {
    let block = decode_block(
        json!({"type":"thinking","thinking":"","signature":""}),
        &CodecContext::default(),
    )
    .unwrap();
    assert!(matches!(
        block,
        Block::Reasoning(part) if part.seal().is_none()
    ));
}

#[test]
fn blank_text_and_empty_messages_are_skipped_and_roles_alternate() {
    let mut req = request(
        "claude",
        vec![
            user("hi"),
            assistant(vec![
                Block::text("  "),
                Block::tool_call("call_a", "a", "{}"),
                Block::tool_call("call_b", "b", "{}"),
            ]),
            tool_message(vec![tool_result("call_b", "B")]),
            tool_message(vec![tool_result("call_a", "A")]),
            user(" "),
            user("go on"),
        ],
    );
    req.tools = vec![
        Tool::function("a", "", json!({"type":"object"})),
        Tool::function("b", "", json!({"type":"object"})),
    ]
    .into();
    let body = encode(&req);
    let messages = body["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 3);
    assert_eq!(messages[1]["content"].as_array().unwrap().len(), 2);
    let results = messages[2]["content"].as_array().unwrap();
    assert_eq!(results.len(), 3);
    assert_eq!(results[0]["tool_use_id"], "call_a");
    assert_eq!(results[1]["tool_use_id"], "call_b");
    assert_eq!(results[2], json!({"type":"text","text":"go on"}));
}

#[test]
fn tool_schemas_are_object_schemas() {
    let mut req = request("claude", vec![user("hi")]);
    req.tools = vec![
        Tool::function("empty", "", json!({})),
        Tool::function(
            "union",
            "",
            json!({"anyOf":[
                {"type":"object","properties":{"a":{"type":"string"}},"required":["a","c"]},
                {"type":"object","properties":{"b":{"type":"number"}},"required":["c"]}
            ]}),
        ),
    ]
    .into();
    let body = encode(&req);
    assert_eq!(
        body["tools"][0]["input_schema"],
        json!({"type":"object","properties":{}})
    );
    assert_eq!(
        body["tools"][1]["input_schema"],
        json!({"type":"object","properties":{"a":{"type":"string"},"b":{"type":"number"}},"required":["c"]})
    );
}

#[test]
fn sampling_respects_thinking_and_model_limits() {
    let mut req = request("claude-sonnet-4-8", vec![user("hi")]);
    req.sampling.temperature = Some(0.5);
    req.sampling.top_p = Some(0.9);
    req.sampling.top_k = Some(5);
    let body = encode(&req);
    assert_eq!(body["temperature"], 0.5);
    assert!(body.get("top_p").is_none());
    assert_eq!(body["top_k"], 5);

    req.set_reasoning_effort(ReasoningEffort::Low);
    let body = encode(&req);
    assert!(body.get("temperature").is_none() && body.get("top_k").is_none());

    req.reasoning = None;
    let mut profile = mpx_model::capability::ModelCapabilities::for_protocol(Protocol::Messages);
    profile.sampling = false;
    let cx = CodecContext::default().with_model_capabilities(profile);
    let body: Value = serde_json::from_str(
        MessagesCodec
            .encode_request(&Protocol::Messages.into(), &req, &cx)
            .unwrap()
            .body()
            .get(),
    )
    .unwrap();
    assert!(body.get("temperature").is_none() && body.get("top_k").is_none());
}

#[test]
fn metadata_and_output_format_use_accepted_shapes() {
    let mut req = request("claude", vec![user("hi")]);
    req.metadata.insert("user_id".to_owned(), json!("u1"));
    req.metadata.insert("trace".to_owned(), json!("t"));
    req.output_format = Some(
        OutputFormat::builder()
            .kind(OutputFormatKind::JsonSchema)
            .schema(json!({"type":"object"}))
            .name("answer".to_owned())
            .strict(true)
            .build(),
    );
    let body = encode(&req);
    assert_eq!(body["metadata"], json!({"user_id":"u1"}));
    assert_eq!(
        body["output_config"]["format"],
        json!({"type":"json_schema","schema":{"type":"object"}})
    );

    req.output_format = Some(
        OutputFormat::builder()
            .kind(OutputFormatKind::JsonObject)
            .build(),
    );
    let body = encode(&req);
    assert!(body.get("output_config").is_none());
    let system = body["system"].as_array().unwrap();
    assert!(
        system.last().unwrap()["text"]
            .as_str()
            .unwrap()
            .contains("JSON")
    );
}

#[test]
fn tool_choice_follows_declared_tools() {
    let mut req = request("claude", vec![user("hi")]);
    req.tool_choice = Some(ToolChoice::None.into());
    req.parallel_tool_calls = Some(false);
    req.tools = vec![Tool::function("a", "", json!({"type":"object"}))].into();
    assert_eq!(encode(&req)["tool_choice"], json!({"type":"none"}));

    req.tools.clear();
    req.tool_choice = Some(ToolChoice::Required.into());
    assert!(
        MessagesCodec
            .encode_request(&Protocol::Messages.into(), &req, &CodecContext::default())
            .unwrap_err()
            .to_string()
            .contains("no callable tools")
    );

    req.messages = vec![
        user("hi"),
        assistant(vec![Block::tool_call("call_1", "lookup", "{}")]),
        tool_message(vec![tool_result("call_1", "ok")]),
    ];
    assert!(
        MessagesCodec
            .encode_request(&Protocol::Messages.into(), &req, &CodecContext::default())
            .is_err()
    );
    req.tool_choice = None;
    let body = encode(&req);
    assert_eq!(body["tools"][0]["name"], "lookup");
    assert_eq!(body["tools"][0]["input_schema"], json!({"type":"object"}));
    assert_eq!(body["tool_choice"], json!({"type":"none"}));
}

#[test]
fn free_form_tool_arguments_are_wrapped() {
    let req = request(
        "claude",
        vec![
            user("hi"),
            assistant(vec![Block::tool_call(
                "call_1",
                "apply_patch",
                "*** Begin Patch",
            )]),
        ],
    );
    assert_eq!(
        encode(&req)["messages"][1]["content"][0]["input"],
        json!({"input":"*** Begin Patch"})
    );
}

#[test]
fn stop_reasons_map_to_the_documented_set() {
    let decode =
        |reason: &str| mpx_model::EnumToken::from(&reason.parse::<wire::StopReason>().unwrap());
    assert_eq!(
        decode("model_context_window_exceeded").into_value(),
        Some(StopReason::MaxTokens)
    );
    assert_eq!(
        decode("refusal").into_value(),
        Some(StopReason::Refusal(RefusalCause::Unspecified))
    );
    assert_eq!(
        wire::StopReason::from(&mpx_model::EnumToken::from(StopReason::Refusal(
            RefusalCause::ContentFilter
        )))
        .as_ref(),
        "refusal"
    );
    assert_eq!(
        wire::StopReason::from(&mpx_model::EnumToken::unknown("RECITATION")).as_ref(),
        "end_turn"
    );
}

#[test]
fn errors_use_anthropic_types() {
    let body = |kind, message: &str| -> Value {
        let error = ApiError::new(kind, message).with_code(Some("context_length_exceeded"));
        serde_json::from_str(MessagesCodec.encode_error(&error).get()).unwrap()
    };
    let overflow = body(ApiErrorKind::ContextLengthExceeded, "too many tokens");
    assert_eq!(overflow["error"]["type"], "invalid_request_error");
    assert_eq!(
        overflow["error"]["message"],
        "prompt is too long: too many tokens"
    );
    assert_eq!(
        body(ApiErrorKind::Upstream, "x")["error"]["type"],
        "api_error"
    );
    assert_eq!(
        body(ApiErrorKind::Timeout, "x")["error"]["type"],
        "api_error"
    );
    assert_eq!(
        body(ApiErrorKind::BodyTooLarge, "x")["error"]["type"],
        "request_too_large"
    );
}

#[test]
fn stream_start_is_never_preceded_by_ping_and_is_always_sent() {
    let frames = encode_stream(vec![StreamEvent::Ping]);
    assert_eq!(frames[0].event, crate::sse::COMMENT_EVENT);
    let json = crate::codec_test_support::json_frames(&frames);
    assert_eq!(json[0]["type"], "message_start");
    assert_eq!(
        json[0]["message"]["usage"],
        json!({"input_tokens":0,"output_tokens":0})
    );
    assert_eq!(json[1]["usage"], json!({}));
    assert!(
        json[0]["message"]["id"]
            .as_str()
            .unwrap()
            .starts_with("msg_")
    );
    assert_eq!(json.last().unwrap()["type"], "message_stop");
}

#[test]
fn stream_thinking_start_has_an_empty_signature_and_start_carries_usage() {
    let frames = encode_stream(vec![
        StreamEvent::MessageStart {
            id: "chatcmpl-1".into(),
            model: "m".to_owned(),
            protocol: None,
            extensions: Extensions::new(),
        },
        StreamEvent::Usage {
            usage: Usage::builder().input_tokens(12).build(),
        },
        StreamEvent::BlockStart {
            index: 0,
            block: Block::Reasoning(mpx_model::ReasoningBlock::omitted()),
        },
        StreamEvent::BlockDelta {
            index: 0,
            delta: BlockDelta::Reasoning("x".to_owned()),
        },
        StreamEvent::BlockStop { index: 0 },
        StreamEvent::MessageStop {
            stop_reason: StopReason::EndTurn.into(),
        },
    ]);
    let json = crate::codec_test_support::json_frames(&frames);
    assert_eq!(json[0]["message"]["id"], "msg_1");
    assert_eq!(json[0]["message"]["usage"]["input_tokens"], 12);
    assert_eq!(
        json[1]["content_block"],
        json!({"type":"thinking","thinking":"","signature":""})
    );
}

#[test]
fn stream_omits_unrepresentable_blocks_and_renumbers_interleaved_blocks() {
    let frames = encode_stream(vec![
        StreamEvent::BlockStart {
            index: 9,
            block: Block::text("first"),
        },
        StreamEvent::BlockStart {
            index: 3,
            block: Block::native(Protocol::Responses, json!({"type":"foreign"}), vec![]),
        },
        StreamEvent::BlockDelta {
            index: 3,
            delta: BlockDelta::Text("discarded".to_owned()),
        },
        StreamEvent::BlockStart {
            index: 7,
            block: Block::text("second"),
        },
        StreamEvent::BlockStop { index: 9 },
        StreamEvent::BlockStop { index: 3 },
        StreamEvent::BlockDelta {
            index: 7,
            delta: BlockDelta::Text("!".to_owned()),
        },
        StreamEvent::BlockStop { index: 7 },
    ]);
    let json = crate::codec_test_support::json_frames(&frames);
    let blocks: Vec<_> = json
        .iter()
        .filter(|frame| frame.get("index").is_some())
        .collect();
    assert_eq!(
        blocks,
        vec![
            &json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":"first"}}),
            &json!({"type":"content_block_stop","index":0}),
            &json!({"type":"content_block_start","index":1,"content_block":{"type":"text","text":"second"}}),
            &json!({"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"!"}}),
            &json!({"type":"content_block_stop","index":1}),
        ]
    );
}

#[test]
fn stream_usage_distinguishes_omission_from_zero() {
    let mut decoder = MessagesCodec.stream_decoder();
    let cx = CodecContext::default();
    let mut decode = |data| {
        let mut out = Vec::new();
        decoder
            .decode(crate::sse::named("", data), &cx, &mut out)
            .unwrap();
        out
    };
    let mut events = decode(
        r#"{"type":"message_start","message":{"id":"msg_1","model":"m","usage":{"input_tokens":9,"output_tokens":1,"cache_read_input_tokens":4}}}"#,
    );
    assert!(matches!(
        events.as_slice(),
        [StreamEvent::MessageStart { .. }, StreamEvent::UsageUpdate { usage }]
            if usage.input_tokens == Some(9)
    ));
    events.extend(decode(
        r#"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":"hi"}}"#,
    ));
    events.extend(decode(r#"{"type":"content_block_stop","index":0}"#));
    let update = decode(
        r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":0}}"#,
    );
    assert!(
        matches!(update.as_slice(), [StreamEvent::UsageUpdate { usage }]
        if usage.input_tokens.is_none() && usage.output_tokens == Some(0))
    );
    events.extend(update);
    events.extend(decode(r#"{"type":"message_stop"}"#));

    let mut accumulator = mpx_model::ResponseAccumulator::new();
    accumulator.extend(events.iter().cloned());
    let usage = accumulator.finish().unwrap().usage;
    assert_eq!(
        (
            usage.input_tokens,
            usage.cached_input_tokens,
            usage.output_tokens
        ),
        (Some(9), Some(4), Some(0))
    );
    let frames = crate::codec_test_support::json_frames(&encode_stream(events));
    assert_eq!(frames[0]["message"]["usage"]["output_tokens"], 1);
    assert_eq!(frames[3]["usage"]["output_tokens"], 0);
    assert_eq!(frames[3]["usage"]["input_tokens"], 9);
}

#[test]
fn streamed_unknown_fields_stay_on_the_response_and_block() {
    let mut decoder = MessagesCodec.stream_decoder();
    let cx = CodecContext::default();
    let mut decode = |data| {
        let mut out = Vec::new();
        decoder
            .decode(crate::sse::named("", data), &cx, &mut out)
            .unwrap();
        out
    };

    let mut events = decode(
        r#"{"type":"message_start","message":{"id":"msg_1","model":"m","future_response":{"keep":true},"usage":{}}}"#,
    );
    events.extend(decode(
        r#"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":"","future_block":[]}}"#,
    ));
    events.extend(decode(
        r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi","future_delta":false}}"#,
    ));
    events.extend(decode(
        r#"{"type":"message_delta","delta":{"stop_reason":"end_turn","future_stop":null},"future_envelope":{"x":1}}"#,
    ));

    let message = events.iter().find_map(|event| match event {
        StreamEvent::MessageStart { extensions, .. } => Some(extensions),
        _ => None,
    });
    assert_eq!(
        message.and_then(|extensions| {
            extensions.wire_field(Protocol::Messages, "future_response")
        }),
        Some(&json!({"keep":true}))
    );
    let block = events.iter().find_map(|event| match event {
        StreamEvent::BlockStart {
            block: Block::Text(block),
            ..
        } => Some(block),
        _ => None,
    });
    assert_eq!(
        block.and_then(|block| {
            block
                .extensions
                .wire_field(Protocol::Messages, "future_block")
        }),
        Some(&json!([]))
    );
    assert!(events.iter().any(|event| {
        matches!(
            event,
            StreamEvent::ResponseMetadata { extensions }
                if extensions.wire_field(Protocol::Messages, "future_stop") == Some(&json!(null))
        )
    }));
}

#[tokio::test]
async fn buffered_response_seeds_opening_usage_before_streaming_content() {
    use crate::codec_test_support::{frames, json_frames};

    let response = ModelResponse::builder()
        .id("msg_1")
        .model("m")
        .content(vec![Block::text("hi")])
        .usage(
            Usage::builder()
                .input_tokens(12)
                .output_tokens(2)
                .cached_input_tokens(9)
                .cache_writes(vec![mpx_model::CacheWrite::new(4, None)])
                .build(),
        )
        .build();
    let client = ClientContext::new(crate::Endpoint::from(Protocol::Messages).with_stream(true));
    let wire = crate::Transcoder::default()
        .encode_reply(
            http::Response::new(crate::ModelResponseBody::Complete(response)),
            &client,
        )
        .unwrap()
        .into_body();
    let frames = json_frames(&frames(wire).await);
    let usage = &frames[0]["message"]["usage"];
    assert_eq!(usage["input_tokens"], 12);
    assert_eq!(usage["output_tokens"], 0);
    assert_eq!(usage["cache_read_input_tokens"], 9);
    assert_eq!(usage["cache_creation_input_tokens"], 4);
    assert_eq!(frames[frames.len() - 2]["usage"]["output_tokens"], 2);
}

#[test]
fn responses_report_cache_usage_and_message_ids() {
    let response = ModelResponse::builder()
        .id("resp_1")
        .model("m")
        .usage(
            Usage::builder()
                .input_tokens(1)
                .output_tokens(2)
                .cached_input_tokens(3)
                .cache_writes(vec![mpx_model::CacheWrite::new(0, None)])
                .build(),
        )
        .build();
    let body = encode_response(&response);
    assert_eq!(body["id"], "msg_resp_1");
    assert_eq!(body["usage"]["cache_read_input_tokens"], 3);
    assert_eq!(body["usage"]["cache_creation_input_tokens"], 0);
    assert_eq!(
        body["usage"]["cache_creation"],
        json!({"ephemeral_5m_input_tokens":0,"ephemeral_1h_input_tokens":0})
    );
    let unknown = encode_response(&ModelResponse::builder().id("r").model("m").build());
    assert_eq!(unknown["usage"], json!({}));
}

#[test]
fn foreign_web_search_is_paired_and_hosted_search_translated() {
    let response = ModelResponse::builder()
        .id("msg_1")
        .model("m")
        .content(vec![Block::WebSearchResult(
            mpx_model::WebSearchResultBlock {
                call_id: None,
                query: Some("weather".to_owned()),
                results: vec![
                    SearchResult::builder()
                        .title("W")
                        .url("https://example.com")
                        .text("sunny")
                        .build(),
                ],
                extensions: Extensions::new(),
            },
        )])
        .build();
    let body = encode_response(&response);
    let content = body["content"].as_array().unwrap();
    assert_eq!(content[0]["type"], "server_tool_use");
    assert_eq!(content[0]["input"], json!({"query":"weather"}));
    assert_eq!(
        content[1],
        json!({"type":"web_search_tool_result","tool_use_id":content[0]["id"],"content":[
            {"type":"web_search_result","url":"https://example.com","title":"W",
             "encrypted_content":"","page_age":null}
        ]})
    );

    let mut req = request("claude", vec![user("hi")]);
    req.tools = vec![
        Tool::Hosted {
            protocol: Protocol::Responses,
            json: json!({"type":"web_search_preview"}),
            extensions: Extensions::new(),
        },
        Tool::Hosted {
            protocol: Protocol::GenerateContent,
            json: json!({"googleSearch":{}}),
            extensions: Extensions::new(),
        },
    ]
    .into();
    assert_eq!(
        encode(&req)["tools"],
        json!([{"type":"web_search_20250305","name":"web_search"}])
    );
}

#[test]
fn server_tool_use_stays_identifiable() {
    let call = json!({"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{}});
    let mut decoder = MessagesCodec.stream_decoder();
    let cx = CodecContext::default();
    let mut accumulator = mpx_model::ResponseAccumulator::new();
    for frame in [
        json!({"type":"message_start","message":{"id":"msg_1","model":"claude"}}),
        json!({"type":"content_block_start","index":0,"content_block":call}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"}}),
        json!({"type":"message_stop"}),
    ] {
        let mut events = Vec::new();
        decoder
            .decode(crate::sse::named("", frame.to_string()), &cx, &mut events)
            .unwrap();
        accumulator.extend(events);
    }
    let buffered = accumulator.finish().unwrap();
    assert_eq!(
        buffered.content[0].as_tool_call().map(|call| call.executor),
        Some(mpx_model::ToolExecutor::Provider)
    );
    assert_eq!(buffered.stop_reason.value(), Some(&StopReason::EndTurn));
    let wire = encode_response(&buffered);
    assert_eq!(wire["content"][0], call);
    assert_eq!(wire["stop_reason"], "end_turn");
}

#[test]
fn text_documents_and_tool_references_decode_as_text() {
    let body = json!({
        "model":"claude","max_tokens":10,
        "messages":[{"role":"user","content":[
            {"type":"document","title":"notes","source":{"type":"text","media_type":"text/plain","data":"hello"}},
            {"type":"tool_result","tool_use_id":"toolu_1","content":[
                {"type":"tool_reference","tool_name":"Grep"}
            ]}
        ]}]
    });
    let req = decode(&body);
    assert!(matches!(
        &req.messages[0].content[0],
        Block::Text(part) if part.text() == "hello"
    ));
    let Block::ToolResult(mpx_model::ToolResultBlock {
        output: mpx_model::ToolOutput::Content(content),
        ..
    }) = &req.messages[1].content[0]
    else {
        panic!("expected tool result");
    };
    assert!(matches!(
        &content[0],
        Block::Text(part) if part.text() == "Tool Grep is loaded and can be called now."
    ));
    let encoded = encode(&req);
    let content = &encoded["messages"][0]["content"];
    assert_eq!(content[1], body["messages"][0]["content"][0]);
    assert_eq!(
        content[0]["content"][0],
        json!({"type":"tool_reference","tool_name":"Grep"})
    );
}

#[test]
fn native_output_config_keeps_effort_in_its_original_location() {
    use mpx_model::capability::ModelCapabilities;

    let mut profile = ModelCapabilities::for_protocol(Protocol::Messages);
    profile.reasoning_efforts = [ReasoningEffort::Medium].into();
    let cx = CodecContext::default().with_model_capabilities(profile);
    for (input, path, effort) in [
        (
            json!({"model":"claude","max_tokens":10,
            "messages":[{"role":"user","content":"hi"}],"output_config":{"effort":"low"}}),
            "/output_config/effort",
            None,
        ),
        (
            json!({"model":"claude","max_tokens":10,"thinking":{"type":"adaptive"},
            "messages":[{"role":"user","content":"hi"},
                        {"role":"system","content":[],"output_config":{"effort":"low"}}]}),
            "/messages/1/output_config/effort",
            Some(ReasoningEffort::Low),
        ),
    ] {
        let req = decode(&input);
        assert_eq!(req.reasoning_effort(), effort);
        let body = encode_with(&req, Some(Protocol::Messages), &cx);
        assert_eq!(body.get("thinking"), input.get("thinking"));
        assert_eq!(
            body.get("output_config").is_some(),
            input.get("output_config").is_some()
        );
        assert_eq!(body.pointer(path), Some(&json!("medium")));
    }
}

#[test]
fn mid_conversation_system_role_keeps_its_position() {
    let history = json!([
        {"role":"user","content":"before"},
        {"role":"system","content":"update"},
        {"role":"assistant","content":"ack"},
        {"role":"user","content":"after"}
    ]);
    let req = decode(&json!({
        "model":"claude-opus-5-5",
        "max_tokens":10,
        "messages":history,
    }));
    let translated = translate(
        "/v1/responses",
        &json!({"model":"claude-opus-5-5", "input":history}),
        Protocol::Messages,
    );
    for body in [encode(&req), translated] {
        let roles: Vec<_> = body["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|message| message["role"].as_str().unwrap())
            .collect();
        assert_eq!(roles, ["user", "system", "assistant", "user"]);
        assert_eq!(body["messages"][1]["content"][0]["text"], "update");
    }
}

#[test]
fn routed_messages_aliases_preserve_system_updates() {
    let transcoder = crate::Transcoder::default();
    let body = json!({"model":"provider-alias","max_tokens":8,"messages":[
        {"role":"user","content":"before"},
        {"role":"system","content":"update"}
    ]});
    let upstream = crate::UpstreamScope {
        protocol: Protocol::Messages,
        base_uri: "https://relay.example".parse().unwrap(),
        account_id: None,
    };
    for path in ["/v1/messages", "/v1/messages/count_tokens"] {
        let req = transcoder
            .decode_json_request(crate::test_support::request(path, &body))
            .unwrap();
        let encoded = transcoder
            .encode_request_for_upstream(&req, &upstream)
            .unwrap();
        let wire = wire_json(&encoded);
        assert_eq!(encoded.wire.uri().path(), path);
        assert_eq!(wire["messages"][1]["role"], "system");
        assert_eq!(wire["messages"][1]["content"][0]["text"], "update");
    }
}

#[test]
fn translated_requests_get_cache_breakpoints() {
    let body = json!({"model":"claude","tools":[{"type":"function","function":{
        "name":"a","parameters":{"type":"object"}
    }}],"messages":[{"role":"system","content":"system"},{"role":"user","content":"hi"},
        {"role":"user","content":"there"}]});
    let body = translate("/v1/chat/completions", &body, Protocol::Messages);
    let mark = json!({"type":"ephemeral"});
    assert_eq!(body["system"][0]["cache_control"], mark);
    assert!(body["tools"][0].get("cache_control").is_none());
    assert_eq!(body["messages"][0]["content"][1]["cache_control"], mark);
    assert!(
        body["messages"][0]["content"][0]
            .get("cache_control")
            .is_none()
    );
}

#[test]
fn responses_developer_updates_keep_the_anthropic_system_prefix_stable() {
    let mut body = json!({
        "model":"claude-sonnet-5-5",
        "instructions":"base",
        "input":[
            {"type":"additional_tools","role":"developer","tools":[
                {"type":"function","name":"lookup","parameters":{"type":"object"}}
            ]},
            {"role":"developer","content":"policy"},
            {"role":"developer","content":"workspace"},
            {"role":"user","content":"question"}
        ]
    });
    let first = translate("/v1/responses", &body, Protocol::Messages);
    let mark = json!({"type":"ephemeral"});
    assert_eq!(
        first["system"],
        json!([
            {"type":"text","text":"base"},
            {"type":"text","text":"policy"},
            {"type":"text","text":"workspace","cache_control":mark}
        ])
    );
    assert_eq!(first["tools"][0]["name"], "lookup");
    assert!(first["tools"][0].get("cache_control").is_none());
    assert_eq!(first["messages"][0]["content"][0]["text"], "question");
    assert_eq!(first["messages"][0]["content"][0]["cache_control"], mark);

    body["input"].as_array_mut().unwrap().extend([
        json!({"role":"assistant","content":"answer"}),
        json!({"role":"developer","content":"updated workspace"}),
        json!({"role":"user","content":"follow-up"}),
    ]);
    let second = translate("/v1/responses", &body, Protocol::Messages);
    assert_eq!(second["system"], first["system"]);
    assert_eq!(second["messages"][2]["role"], "user");
    assert_eq!(second["messages"][2]["content"][0]["text"], "follow-up");
    assert_eq!(second["messages"][2]["content"][0]["cache_control"], mark);
    assert_eq!(second["messages"][3]["role"], "system");
    assert_eq!(
        second["messages"][3]["content"][0]["text"],
        "updated workspace"
    );
}

#[test]
fn responses_cache_retention_does_not_set_the_messages_breakpoint_ttl() {
    let body = translate(
        "/v1/responses",
        &json!({
            "model":"claude","input":"question","prompt_cache_retention":"in_memory"
        }),
        Protocol::Messages,
    );
    assert_eq!(
        body["messages"][0]["content"][0]["cache_control"],
        json!({"type":"ephemeral"})
    );
}

#[test]
fn omitted_thinking_display_maps_to_hidden_gemini_thoughts_in_both_directions() {
    let hidden = json!({
        "model":"claude-opus-4-8","max_tokens":4000,
        "thinking":{"type":"adaptive","display":"omitted"},
        "output_config":{"effort":"high"},
        "messages":[{"role":"user","content":"hi"}]
    });
    let req = decode(&hidden);
    let reasoning = req.reasoning.as_ref().unwrap();
    assert_eq!(reasoning.summary(), Some(mpx_model::ReasoningDisplay::None));
    assert_eq!(reasoning.summary.as_ref().unwrap().text(), "omitted");
    // The client's own display returns unchanged.
    assert_eq!(
        encode_with(&req, Some(Protocol::Messages), &CodecContext::default())["thinking"],
        json!({"type":"adaptive","display":"omitted"})
    );
    let gemini = translate("/v1/messages", &hidden, Protocol::GenerateContent);
    assert_eq!(
        gemini["generationConfig"]["thinkingConfig"]["includeThoughts"],
        false
    );

    let gemini = json!({
        "contents":[{"role":"user","parts":[{"text":"hi"}]}],
        "generationConfig":{"thinkingConfig":{"thinkingLevel":"high","includeThoughts":false}}
    });
    let messages = translate(
        "/v1beta/models/claude-opus-4-8:generateContent",
        &gemini,
        Protocol::Messages,
    );
    assert_eq!(messages["thinking"]["display"], "omitted");
}

#[test]
fn thinking_tokens_are_reasoning_tokens() {
    let body = json!({
        "id":"msg_1","type":"message","role":"assistant","model":"m",
        "content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn",
        "usage":{"input_tokens":2,"output_tokens":1277,
            "output_tokens_details":{"thinking_tokens":710}}
    });
    let response = MessagesCodec
        .decode_response(
            &serde_json::value::to_raw_value(&body).unwrap(),
            &CodecContext::default(),
        )
        .unwrap();
    assert_eq!(response.usage.reasoning_tokens, Some(710));
    let encoded = encode_response(&response);
    assert_eq!(
        encoded["usage"]["output_tokens_details"],
        json!({"thinking_tokens":710})
    );

    let mut decoder = MessagesCodec.stream_decoder();
    let mut events = Vec::new();
    decoder
        .decode(
            SseEvent {
                event: "message_delta".to_owned(),
                data: json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},
                    "usage":{"output_tokens":1277,"output_tokens_details":{"thinking_tokens":710}}})
                .to_string(),
                ..SseEvent::default()
            },
            &CodecContext::default(),
            &mut events,
        )
        .unwrap();
    assert!(events.iter().any(|event| matches!(
        event,
        StreamEvent::UsageUpdate { usage } if usage.reasoning_tokens == Some(710)
    )));
}

#[test]
fn tool_result_status_round_trips_missing_success_and_failure() {
    for status in [None, Some(false), Some(true)] {
        let mut result = json!({"type":"tool_result","tool_use_id":"t1","content":"done"});
        if let Some(flag) = status {
            result["is_error"] = json!(flag);
        }
        let req = decode(&json!({
            "model":"claude","max_tokens":128,
            "messages":[
                {"role":"user","content":"run"},
                {"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"run","input":{}}]},
                {"role":"user","content":[result]}
            ]
        }));
        let block = &req.messages.last().unwrap().content[0];
        let Block::ToolResult(mpx_model::ToolResultBlock {
            status: outcome, ..
        }) = block
        else {
            panic!("missing tool result")
        };
        assert_eq!(outcome.error_flag(), status);
        let stored = serde_json::to_value(block).unwrap();
        let wire = encode(&req);
        assert_eq!(
            stored.get("status"),
            status.map(|_| json!(outcome)).as_ref()
        );
        let value = &wire["messages"][2]["content"][0];
        {
            assert_eq!(value.get("is_error"), status.map(Value::Bool).as_ref());
        }
    }
}

#[test]
fn custom_documents_keep_citation_sections_and_portable_parts() {
    for second in [
        json!({"type":"text","text":"second"}),
        json!({"type":"image","source":{"type":"url","url":"https://example.org/img.png"}}),
    ] {
        let document = json!({"type":"document","title":"source","citations":{"enabled":true},
            "source":{"type":"content","content":[{"type":"text","text":"first"},second]}});
        let request = decode(&json!({"model":"m","max_tokens":64,
            "messages":[{"role":"user","content":[document]}]}));
        let [Block::Native(native)] = &request.messages[0].content[..] else {
            panic!("expected a preserved custom document")
        };
        assert_eq!(native.fallback.len(), 2);
        assert_eq!(native.fallback[0], Block::text("first"));
        assert_eq!(
            matches!(native.fallback[1], Block::Image(_)),
            second["type"] == "image"
        );
        assert_eq!(encode(&request)["messages"][0]["content"][0], document);
    }
}

#[test]
fn carried_redacted_seal_requires_redacted_thinking() {
    let mut seal = ReasoningSeal::new(Protocol::GenerateContent, "opaque");
    seal.kind = mpx_model::SealKind::RedactedContent;
    let signature = super::signature::wrap_foreign_seal(&seal, &Extensions::new());
    let cx = CodecContext::default();
    let visible = json!({"type":"thinking", "thinking":"visible", "signature": signature});
    assert!(matches!(
        decode_block(visible, &cx),
        Err(crate::Error::Protocol {
            protocol: Protocol::Messages,
            ..
        })
    ));

    let hidden = json!({"type":"redacted_thinking", "data":signature});
    let block = decode_block(hidden, &cx).unwrap();
    let part = block.as_reasoning().unwrap();
    assert!(part.content().is_redacted());
    assert_eq!(part.seal(), Some(&seal));
    assert_eq!(
        serde_json::from_value::<Block>(json!(block)).unwrap(),
        block
    );
}
