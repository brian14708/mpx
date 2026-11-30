mod conformance {
    use serde_json::{Value, json};

    use crate::{
        AdapterContext, ApiError, ApiErrorKind, BlockDelta, ClientContext, ContentBlock,
        DiagnosticKind, Extra, Message, ModelRequest, ModelResponse, OutputFormat,
        OutputFormatKind, Protocol, ProtocolAdapter, ReasoningParams, ReasoningSeal, Role,
        SearchResult, SseEvent, StopReason, StreamEvent, Tool, ToolCallId, ToolChoice, Usage,
        anthropic_messages::{MessagesAdapter, adapter::decode_block, wire},
        prelude::*,
        tool::requested_effort,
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

    fn encode_with(req: &ModelRequest, source: Option<Protocol>, cx: &AdapterContext) -> Value {
        let client = source.map(ClientContext::new);
        let encoded = MessagesAdapter
            .encode_request(req, client.as_ref(), cx)
            .unwrap();
        serde_json::from_slice(encoded.body()).unwrap()
    }

    fn encode(req: &ModelRequest) -> Value {
        encode_with(req, None, &AdapterContext::default())
    }

    fn decode(body: &Value) -> ModelRequest {
        let (parts, body) = http::Request::post("/v1/messages")
            .body(body.to_string())
            .unwrap()
            .into_parts();
        MessagesAdapter
            .decode_request(
                &Protocol::Messages.into(),
                &parts,
                body.as_bytes(),
                &AdapterContext::default(),
            )
            .unwrap()
    }

    fn reasoning(effort: &str) -> ReasoningParams {
        ReasoningParams::builder().effort(effort).build()
    }

    fn signed(text: &str) -> ContentBlock {
        ContentBlock::Reasoning {
            text: text.to_owned(),
            summary: Vec::new(),
            seal: Some(ReasoningSeal::new(Protocol::Messages, "sig")),
            redacted: false,
            extra: None,
        }
    }

    fn assistant(content: Vec<ContentBlock>) -> Message {
        Message::builder()
            .role(Role::Assistant)
            .content(content)
            .build()
    }

    fn tool_message(content: Vec<ContentBlock>) -> Message {
        Message::builder().role(Role::Tool).content(content).build()
    }

    fn tool_result(id: &str, text: &str) -> ContentBlock {
        ContentBlock::ToolResult {
            call_id: ToolCallId::new(id),
            name: None,
            content: vec![ContentBlock::text(text)],
            is_error: false,
            discovered_tools: None,
            extra: None,
        }
    }

    fn encode_stream(events: Vec<StreamEvent>) -> Vec<SseEvent> {
        let client = ClientContext::new(Protocol::Messages);
        crate::adapter_test_support::encode_stream(
            &mut *MessagesAdapter.stream_encoder(&client),
            events,
        )
    }

    fn encode_response(response: &ModelResponse) -> Value {
        crate::adapter_test_support::encode_response(&MessagesAdapter, response)
    }

    #[test]
    fn thinking_budget_below_the_minimum_omits_thinking() {
        let cx = AdapterContext::default();
        let mut req = request("claude-sonnet-4-5", vec![user("hi")]);
        req.reasoning = Some(reasoning("high"));
        req.sampling.max_output_tokens = Some(1500);
        let body = encode_with(&req, None, &cx);
        assert!(body.get("thinking").is_none());
        assert!(cx.diagnostics.entries().iter().any(|diagnostic| {
            diagnostic.kind == DiagnosticKind::Dropped && diagnostic.path == "thinking"
        }));

        req.sampling.max_output_tokens = Some(4000);
        assert_eq!(
            encode(&req)["thinking"],
            json!({"type":"enabled","budget_tokens":2976})
        );
    }

    #[test]
    fn effort_selects_adaptive_or_budget_thinking_by_model() {
        let mut req = request("claude-opus-4-7", vec![user("hi")]);
        req.reasoning = Some(reasoning("high"));
        let body = encode(&req);
        assert_eq!(
            body["thinking"],
            json!({"type":"adaptive","display":"summarized"})
        );
        assert_eq!(body["output_config"]["effort"], "high");

        req.reasoning = Some(reasoning("minimal"));
        assert_eq!(encode(&req)["output_config"]["effort"], "low");

        req.model = "claude-opus-4-6".to_owned();
        req.reasoning = Some(reasoning("xhigh"));
        assert_eq!(encode(&req)["output_config"]["effort"], "max");

        req.reasoning = Some(reasoning("none"));
        let body = encode(&req);
        assert_eq!(body["thinking"], json!({"type":"disabled"}));
        assert!(body.get("output_config").is_none());

        req.model = "claude-sonnet-4-5".to_owned();
        req.reasoning = Some(reasoning("low"));
        let body = encode(&req);
        assert_eq!(
            body["thinking"],
            json!({"type":"enabled","budget_tokens":4096})
        );
        assert!(body.get("output_config").is_none());

        req.reasoning = Some(reasoning("turbo"));
        let body = encode(&req);
        assert!(body.get("output_config").is_none());
        assert_eq!(body["thinking"]["type"], "enabled");
    }

    #[test]
    fn decoded_thinking_budget_maps_to_an_effort() {
        let req = decode(&json!({
            "model":"claude-sonnet-4-5","max_tokens":4000,
            "thinking":{"type":"enabled","budget_tokens":2048},
            "messages":[{"role":"user","content":"hi"}]
        }));
        let reasoning = req.reasoning.unwrap();
        assert_eq!(reasoning.budget_tokens, Some(2048));
        assert_eq!(requested_effort(&reasoning), Some("low"));

        let req = decode(&json!({
            "model":"claude-sonnet-4-5","max_tokens":4000,
            "thinking":{"type":"disabled"},
            "messages":[{"role":"user","content":"hi"}]
        }));
        assert_eq!(requested_effort(&req.reasoning.unwrap()), Some("none"));
    }

    #[test]
    fn unsigned_thinking_is_omitted_from_requests() {
        let unsigned = ContentBlock::Reasoning {
            text: "plan".to_owned(),
            summary: Vec::new(),
            seal: Some(ReasoningSeal::new(Protocol::Responses, "enc")),
            redacted: false,
            extra: None,
        };
        let req = request(
            "claude",
            vec![
                user("hi"),
                assistant(vec![unsigned, ContentBlock::text("answer")]),
                assistant(vec![signed("kept"), ContentBlock::text("more")]),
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
            &AdapterContext::default(),
        )
        .unwrap();
        assert!(matches!(block, ContentBlock::Reasoning { seal: None, .. }));
    }

    #[test]
    fn blank_text_and_empty_messages_are_skipped_and_roles_alternate() {
        let mut req = request(
            "claude",
            vec![
                user("hi"),
                assistant(vec![
                    ContentBlock::text("  "),
                    ContentBlock::tool_call("call_a", "a", "{}"),
                    ContentBlock::tool_call("call_b", "b", "{}"),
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
        ];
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
        ];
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
        let mut req = request("claude-sonnet-4-5", vec![user("hi")]);
        req.sampling.temperature = Some(0.5);
        req.sampling.top_p = Some(0.9);
        req.sampling.top_k = Some(5);
        let body = encode(&req);
        assert_eq!(body["temperature"], 0.5);
        assert!(body.get("top_p").is_none());
        assert_eq!(body["top_k"], 5);

        req.reasoning = Some(reasoning("low"));
        let body = encode(&req);
        assert!(body.get("temperature").is_none() && body.get("top_k").is_none());

        req.reasoning = None;
        req.model = "claude-opus-4-7".to_owned();
        let body = encode(&req);
        assert!(body.get("temperature").is_none() && body.get("top_k").is_none());
    }

    #[test]
    fn metadata_and_output_format_use_accepted_shapes() {
        let mut req = request("claude", vec![user("hi")]);
        req.metadata.insert("user_id".to_owned(), json!("u1"));
        req.metadata.insert("trace".to_owned(), json!("t"));
        req.output_format = Some(OutputFormat {
            kind: OutputFormatKind::JsonSchema,
            schema: Some(json!({"type":"object"})),
            name: Some("answer".to_owned()),
            strict: Some(true),
            extra: None,
        });
        let body = encode(&req);
        assert_eq!(body["metadata"], json!({"user_id":"u1"}));
        assert_eq!(
            body["output_config"]["format"],
            json!({"type":"json_schema","schema":{"type":"object"}})
        );

        req.output_format = Some(OutputFormat {
            kind: OutputFormatKind::JsonObject,
            schema: None,
            name: None,
            strict: None,
            extra: None,
        });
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
        req.tool_choice = Some(ToolChoice::None);
        req.parallel_tool_calls = Some(false);
        req.tools = vec![Tool::function("a", "", json!({"type":"object"}))];
        assert_eq!(encode(&req)["tool_choice"], json!({"type":"none"}));

        req.tools.clear();
        req.tool_choice = Some(ToolChoice::Required);
        assert!(encode(&req).get("tool_choice").is_none());

        req.messages = vec![
            user("hi"),
            assistant(vec![ContentBlock::tool_call("call_1", "lookup", "{}")]),
            tool_message(vec![tool_result("call_1", "ok")]),
        ];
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
                assistant(vec![ContentBlock::tool_call(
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
        let decode = |reason: &str| StopReason::from(&wire::StopReason::from(reason.to_owned()));
        assert_eq!(
            decode("model_context_window_exceeded"),
            StopReason::MaxTokens
        );
        assert_eq!(decode("refusal"), StopReason::Refusal);
        assert_eq!(
            wire::StopReason::from(&StopReason::ContentFilter).as_str(),
            "refusal"
        );
        assert_eq!(
            wire::StopReason::from(&StopReason::Other("RECITATION".to_owned())).as_str(),
            "end_turn"
        );
    }

    #[test]
    fn errors_use_anthropic_types() {
        let body = |kind, message: &str| -> Value {
            let error = ApiError::new(kind, message).with_code(Some("context_length_exceeded"));
            serde_json::from_slice(MessagesAdapter.encode_error(&error).body()).unwrap()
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

        let (parts, ()) = http::Response::builder()
            .status(400)
            .body(())
            .unwrap()
            .into_parts();
        let error = MessagesAdapter.decode_error(
            &parts,
            br#"{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 210000 tokens > 200000 maximum"}}"#,
        );
        assert_eq!(error.kind, ApiErrorKind::ContextLengthExceeded);
    }

    #[test]
    fn stream_start_is_never_preceded_by_ping_and_is_always_sent() {
        let frames = encode_stream(vec![StreamEvent::Ping]);
        assert_eq!(frames[0].event, crate::sse::COMMENT_EVENT);
        let json = crate::adapter_test_support::json_frames(&frames);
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
                id: "chatcmpl-1".to_owned(),
                model: "m".to_owned(),
                extra: None,
            },
            StreamEvent::Usage {
                usage: Usage {
                    input_tokens: Some(12),
                    ..Usage::default()
                },
            },
            StreamEvent::BlockStart {
                index: 0,
                block: ContentBlock::reasoning(),
            },
            StreamEvent::BlockDelta {
                index: 0,
                delta: BlockDelta::Reasoning("x".to_owned()),
            },
            StreamEvent::BlockStop { index: 0 },
            StreamEvent::MessageStop {
                stop_reason: StopReason::EndTurn,
            },
        ]);
        let json = crate::adapter_test_support::json_frames(&frames);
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
                block: ContentBlock::text("first"),
            },
            StreamEvent::BlockStart {
                index: 3,
                block: ContentBlock::Native {
                    protocol: Protocol::Responses,
                    json: json!({"type":"foreign"}),
                },
            },
            StreamEvent::BlockDelta {
                index: 3,
                delta: BlockDelta::Text("discarded".to_owned()),
            },
            StreamEvent::BlockStart {
                index: 7,
                block: ContentBlock::text("second"),
            },
            StreamEvent::BlockStop { index: 9 },
            StreamEvent::BlockStop { index: 3 },
            StreamEvent::BlockDelta {
                index: 7,
                delta: BlockDelta::Text("!".to_owned()),
            },
            StreamEvent::BlockStop { index: 7 },
        ]);
        let json = crate::adapter_test_support::json_frames(&frames);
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
        let mut decoder = MessagesAdapter.stream_decoder();
        let cx = AdapterContext::default();
        let mut decode = |data| decoder.decode(crate::sse::named("", data), &cx).unwrap();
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

        let mut accumulator = crate::ResponseAccumulator::new();
        accumulator.extend(events.iter().cloned());
        let usage = accumulator.finish().usage;
        assert_eq!(
            (
                usage.input_tokens,
                usage.cached_input_tokens,
                usage.output_tokens
            ),
            (Some(9), Some(4), Some(0))
        );
        let frames = crate::adapter_test_support::json_frames(&encode_stream(events));
        assert_eq!(frames[0]["message"]["usage"]["output_tokens"], 1);
        assert_eq!(frames[3]["usage"]["output_tokens"], 0);
        assert_eq!(frames[3]["usage"]["input_tokens"], 9);
    }

    #[tokio::test]
    async fn buffered_response_seeds_opening_usage_before_streaming_content() {
        use http_body_util::BodyExt;

        let response = ModelResponse::builder()
            .id("msg_1")
            .model("m")
            .content(vec![ContentBlock::text("hi")])
            .usage(Usage {
                input_tokens: Some(12),
                output_tokens: Some(2),
                cached_input_tokens: Some(9),
                cache_writes: vec![crate::CacheWrite::new(4, None)],
                ..Usage::default()
            })
            .build();
        let client =
            ClientContext::new(crate::Endpoint::from(Protocol::Messages).with_stream(true));
        let wire = crate::Translator::default()
            .encode_response(
                http::Response::new(crate::ModelResponseBody::Complete(response)),
                &client,
            )
            .await
            .unwrap()
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes();
        let frames: Vec<Value> = String::from_utf8_lossy(&wire)
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .map(|data| serde_json::from_str(data).unwrap())
            .collect();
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
            .usage(Usage {
                input_tokens: Some(1),
                output_tokens: Some(2),
                cached_input_tokens: Some(3),
                cache_writes: vec![crate::CacheWrite::new(0, None)],
                ..Usage::default()
            })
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
            .content(vec![ContentBlock::WebSearchResult {
                query: Some("weather".to_owned()),
                results: vec![
                    SearchResult::builder()
                        .title("W")
                        .url("https://example.com")
                        .text("sunny")
                        .build(),
                ],
                extra: None,
            }])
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
            },
            Tool::Hosted {
                protocol: Protocol::GenerateContent,
                json: json!({"googleSearch":{}}),
            },
        ];
        assert_eq!(
            encode(&req)["tools"],
            json!([{"type":"web_search_20250305","name":"web_search"}])
        );
    }

    #[test]
    fn server_tool_use_stays_identifiable() {
        let call =
            json!({"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{}});
        let mut decoder = MessagesAdapter.stream_decoder();
        let cx = AdapterContext::default();
        let mut accumulator = crate::ResponseAccumulator::new();
        for frame in [
            json!({"type":"message_start","message":{"id":"msg_1","model":"claude"}}),
            json!({"type":"content_block_start","index":0,"content_block":call}),
            json!({"type":"content_block_stop","index":0}),
            json!({"type":"message_delta","delta":{"stop_reason":"end_turn"}}),
            json!({"type":"message_stop"}),
        ] {
            accumulator.extend(
                decoder
                    .decode(crate::sse::named("", frame.to_string()), &cx)
                    .unwrap(),
            );
        }
        let buffered = accumulator.finish();
        assert_eq!(
            buffered.content[0].tool_executor(),
            Some(crate::ToolExecutor::Provider)
        );
        assert_eq!(buffered.stop_reason, StopReason::EndTurn);
        let wire = encode_response(&buffered);
        assert_eq!(wire["content"][0], call);
        assert_eq!(wire["stop_reason"], "end_turn");

        let mut legacy = serde_json::to_value(&buffered.content[0]).unwrap();
        assert_eq!(legacy["executor"], "provider");
        legacy.as_object_mut().unwrap().remove("executor");
        legacy["extra"] = serde_json::to_value(Extra::with_fields(
            Protocol::Messages,
            serde_json::Map::from_iter([("type".to_owned(), json!("server_tool_use"))]),
        ))
        .unwrap();
        let legacy: ContentBlock = serde_json::from_value(legacy).unwrap();
        assert_eq!(legacy.tool_executor(), Some(crate::ToolExecutor::Provider));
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
            ContentBlock::Text { text, .. } if text == "hello"
        ));
        let ContentBlock::ToolResult { content, .. } = &req.messages[1].content[0] else {
            panic!("expected tool result");
        };
        assert!(matches!(
            &content[0],
            ContentBlock::Text { text, .. } if text == "Tool Grep is loaded and can be called now."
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
    fn in_message_output_config_effort_is_decoded() {
        let req = decode(&json!({
            "model":"claude-opus-4-7","max_tokens":10,
            "thinking":{"type":"adaptive"},
            "messages":[
                {"role":"user","content":"hi"},
                {"role":"system","content":[],"output_config":{"effort":"low"}}
            ]
        }));
        assert_eq!(
            req.reasoning
                .as_ref()
                .and_then(|reasoning| reasoning.effort.as_deref()),
            Some("low")
        );
        let body = encode(&req);
        assert!(body.get("output_config").is_none());
        assert_eq!(body["messages"][1]["role"], "system");
        assert_eq!(body["messages"][1]["output_config"]["effort"], "low");
    }

    #[test]
    fn translated_requests_get_cache_breakpoints() {
        let mut req = request("claude", vec![user("hi"), user("there")]);
        req.instructions = vec![ContentBlock::text("system")];
        req.tools = vec![Tool::function("a", "", json!({"type":"object"}))];
        let cx = AdapterContext::default();
        let body = encode_with(&req, Some(Protocol::ChatCompletions), &cx);
        let mark = json!({"type":"ephemeral","ttl":"1h"});
        assert_eq!(body["system"][0]["cache_control"], mark);
        assert!(body["tools"][0].get("cache_control").is_none());
        assert_eq!(body["messages"][0]["content"][1]["cache_control"], mark);
        assert!(
            body["messages"][0]["content"][0]
                .get("cache_control")
                .is_none()
        );

        let native = encode_with(&req, Some(Protocol::Messages), &cx);
        assert!(native["system"][0].get("cache_control").is_none());

        let mut marked = req;
        marked.messages = (0..4)
            .map(|index| {
                let role = if index % 2 == 0 {
                    Role::User
                } else {
                    Role::Assistant
                };
                Message::builder()
                    .role(role)
                    .content(vec![ContentBlock::Text {
                        text: format!("m{index}"),
                        extra: Some(Extra::with_fields(
                            Protocol::Messages,
                            serde_json::Map::from_iter([(
                                "cache_control".to_owned(),
                                json!({"type":"ephemeral"}),
                            )]),
                        )),
                    }])
                    .build()
            })
            .collect();
        let body = encode_with(&marked, Some(Protocol::Responses), &cx);
        assert!(body["system"][0].get("cache_control").is_none());
    }

    fn translated(path: &str, body: &Value, target: Protocol) -> Value {
        let translator = crate::Translator::default();
        let mut decoded = translator
            .decode_request(crate::test_support::request(path, body))
            .expect("request decodes");
        decoded.context_mut().disable_replay();
        let encoded = translator
            .encode_request(&decoded, target)
            .expect("request encodes");
        serde_json::from_slice(&encoded.wire.into_body()).expect("JSON body")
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
        let first = translated("/v1/responses", &body, Protocol::Messages);
        let mark = json!({"type":"ephemeral","ttl":"1h"});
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
        let second = translated("/v1/responses", &body, Protocol::Messages);
        assert_eq!(second["system"], first["system"]);
        assert_eq!(second["messages"][2]["role"], "user");
        assert_eq!(
            second["messages"][2]["content"][0]["text"],
            "<system-reminder>\nupdated workspace\n</system-reminder>"
        );
        assert_eq!(second["messages"][2]["content"][1]["cache_control"], mark);
    }

    #[test]
    fn responses_one_hour_cache_marks_respect_retention_and_explicit_marks() {
        let cx = AdapterContext::default();
        let mut req = request("model", vec![user("question")]);
        req.tools = vec![Tool::function("lookup", "", json!({"type":"object"}))];
        let encode = |req: &ModelRequest| encode_with(req, Some(Protocol::Responses), &cx);
        let hour = json!({"type":"ephemeral","ttl":"1h"});
        let body = encode(&req);
        assert_eq!(body["tools"][0]["cache_control"], hour);
        assert_eq!(body["messages"][0]["content"][0]["cache_control"], hour);

        req.prompt_cache_retention = Some("24h".to_owned().into());
        let body = encode_with(&req, Some(Protocol::Responses), &AdapterContext::default());
        assert_eq!(body["tools"][0]["cache_control"], hour);

        req.prompt_cache_retention = Some(crate::PromptCacheRetention::InMemory);
        let body = encode(&req);
        assert_eq!(
            body["tools"][0]["cache_control"],
            json!({"type":"ephemeral"})
        );

        req.instructions = vec![ContentBlock::Text {
            text: "policy".to_owned(),
            extra: Some(Extra::with_fields(
                Protocol::Messages,
                serde_json::Map::from_iter([("cache_control".to_owned(), hour.clone())]),
            )),
        }];
        let body = encode(&req);
        assert_eq!(body["system"][0]["cache_control"], hour);
        assert!(
            body["messages"][0]["content"][0]
                .get("cache_control")
                .is_none()
        );
    }

    #[test]
    fn thinking_display_is_the_portable_reasoning_visibility() {
        let hidden = json!({
            "model":"claude-opus-4-7","max_tokens":4000,
            "thinking":{"type":"adaptive","display":"omitted"},
            "output_config":{"effort":"high"},
            "messages":[{"role":"user","content":"hi"}]
        });
        let req = decode(&hidden);
        let reasoning = req.reasoning.as_ref().unwrap();
        assert_eq!(reasoning.summary.as_deref(), Some("omitted"));
        // The client's own display returns unchanged.
        assert_eq!(
            encode_with(&req, Some(Protocol::Messages), &AdapterContext::default())["thinking"],
            json!({"type":"adaptive","display":"omitted"})
        );
        let responses = translated("/v1/messages", &hidden, Protocol::Responses);
        assert!(responses["reasoning"].get("summary").is_none());
        let gemini = translated("/v1/messages", &hidden, Protocol::GenerateContent);
        assert_eq!(
            gemini["generationConfig"]["thinkingConfig"]["includeThoughts"],
            false
        );

        let shown = json!({
            "model":"claude-opus-4-7","max_tokens":4000,
            "thinking":{"type":"adaptive","display":"summarized"},
            "messages":[{"role":"user","content":"hi"}]
        });
        let responses = translated("/v1/messages", &shown, Protocol::Responses);
        assert_eq!(responses["reasoning"]["summary"], "auto");

        // A Gemini client hiding its thoughts asks Claude to omit them.
        let gemini = json!({
            "contents":[{"role":"user","parts":[{"text":"hi"}]}],
            "generationConfig":{"thinkingConfig":{"thinkingLevel":"high","includeThoughts":false}}
        });
        let messages = translated(
            "/v1beta/models/claude-opus-4-7:generateContent",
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
        let (parts, ()) = http::Response::new(()).into_parts();
        let response = MessagesAdapter
            .decode_response(
                &parts,
                body.to_string().as_bytes(),
                &AdapterContext::default(),
            )
            .unwrap();
        assert_eq!(response.usage.reasoning_tokens, Some(710));
        let encoded = encode_response(&response);
        assert_eq!(
            encoded["usage"]["output_tokens_details"],
            json!({"thinking_tokens":710})
        );

        let mut decoder = MessagesAdapter.stream_decoder();
        let events = decoder
            .decode(
                SseEvent {
                    event: "message_delta".to_owned(),
                    data: json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},
                        "usage":{"output_tokens":1277,"output_tokens_details":{"thinking_tokens":710}}})
                    .to_string(),
                    ..SseEvent::default()
                },
                &AdapterContext::default(),
            )
            .unwrap();
        assert!(events.iter().any(|event| matches!(
            event,
            StreamEvent::UsageUpdate { usage } if usage.reasoning_tokens == Some(710)
        )));
    }
}
