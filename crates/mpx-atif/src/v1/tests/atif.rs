use mpx_graph::{CallOutcome, MessageGraph, Result, snapshot::Snapshot};
use mpx_protocol::{
    ApiError, ApiErrorKind, CacheWrite, ContentBlock, Extensions, MediaSource, Message,
    ModelResponse, ModelResponseBody, Protocol, ReasoningSeal, Role, SearchResult, StopReason,
    Transcoder, Usage, WireResponseBody,
};
use mpx_tower::transport::HttpTranscoder as _;
use serde_json::{Value, json};

use super::support::{atif_branches, record, request, response};

#[test]
fn atif_reports_only_known_token_counts_and_totals() -> Result<()> {
    let mut snapshot = Snapshot::empty("conversation");
    for (sequence, id, previous, usage) in [
        (
            1,
            "explicit-zero",
            None,
            Usage::builder()
                .input_tokens(0)
                .output_tokens(0)
                .cached_input_tokens(0)
                .build(),
        ),
        (
            2,
            "cached",
            Some("explicit-zero"),
            Usage::builder()
                .input_tokens(7)
                .output_tokens(2)
                .cached_input_tokens(5)
                .cache_writes(vec![CacheWrite::new(3, None)])
                .build(),
        ),
        (
            3,
            "output-only",
            Some("cached"),
            Usage::builder().output_tokens(3).build(),
        ),
        (
            4,
            "cache-only",
            Some("output-only"),
            Usage::builder().cached_input_tokens(4).build(),
        ),
    ] {
        let mut response = response(id, "reply");
        response.usage = usage;
        snapshot.push(record(
            id,
            sequence,
            request(vec![], previous),
            CallOutcome::complete(response),
        ))?;
    }
    let graph = MessageGraph::from_snapshot(snapshot);
    let reported = crate::v1::at_tip(&graph, "cached")?;
    assert_eq!(
        reported["steps"][0]["metrics"],
        json!({"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0})
    );
    assert_eq!(
        reported["steps"][1]["metrics"],
        json!({"prompt_tokens": 15, "completion_tokens": 2, "cached_tokens": 5})
    );
    assert_eq!(
        reported["final_metrics"],
        json!({"total_steps": 2, "total_prompt_tokens": 15, "total_completion_tokens": 2, "total_cached_tokens": 5})
    );

    let output_only = crate::v1::at_tip(&graph, "output-only")?;
    assert_eq!(
        output_only["steps"][2]["metrics"],
        json!({"completion_tokens": 3})
    );
    assert_eq!(
        output_only["final_metrics"],
        json!({"total_steps": 3, "total_completion_tokens": 5})
    );

    let trajectories = atif_branches(&graph)?;
    assert_eq!(trajectories.len(), 1);
    let cache_only = &trajectories[0];
    assert_eq!(
        cache_only["steps"][3]["metrics"],
        json!({"cached_tokens": 4})
    );
    assert_eq!(cache_only["final_metrics"], json!({"total_steps": 4}));
    Ok(())
}

#[test]
fn atif_reemits_instructions_after_an_empty_instruction_request() -> Result<()> {
    let instruction = Message::text(Role::System, "stable instructions");
    let mut transcript = Snapshot::empty("conversation");
    for (sequence, id, previous, messages) in [
        (
            1,
            "first",
            None,
            vec![instruction.clone(), Message::text(Role::User, "first")],
        ),
        (
            2,
            "empty",
            Some("r1"),
            vec![Message::text(Role::User, "empty")],
        ),
        (
            3,
            "restored",
            Some("r2"),
            vec![instruction, Message::text(Role::User, "restored")],
        ),
    ] {
        transcript.push(record(
            id,
            sequence,
            request(messages, previous),
            CallOutcome::complete(response(&format!("r{sequence}"), "reply")),
        ))?;
    }

    let document = crate::v1::at_tip(&MessageGraph::from_snapshot(transcript), "restored")?;
    assert_eq!(
        document["steps"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|step| step["message"] == "stable instructions")
            .count(),
        2
    );
    Ok(())
}

#[test]
fn atif_moves_prepended_request_instructions_after_new_input() -> Result<()> {
    let question = json!({"role": "user", "content": "First question"});
    let transcoder = Transcoder::default();
    let turn = |id, sequence, instructions, input, reply| {
        let wire = json!({"model": "gpt-6.1", "instructions": instructions, "input": input});
        let wire = http::Request::post("/v1/responses")
            .body(wire.to_string().into())
            .unwrap();
        record(
            id,
            sequence,
            transcoder.decode_http_request(wire).unwrap().into_body(),
            CallOutcome::complete(response(id, reply)),
        )
    };
    let first = turn(
        "first",
        1,
        "First instruction",
        json!([question]),
        "First reply",
    );
    let second = turn(
        "second",
        2,
        "New instruction",
        json!([
            question,
            {"role": "assistant", "content": "First reply"},
            {"role": "user", "content": "Next question"}
        ]),
        "Next reply",
    );
    let graph = MessageGraph::from_snapshot(Snapshot::from_calls("conversation", [first, second])?);
    let document = crate::v1::at_tip(&graph, "second")?;
    let steps = document["steps"].as_array().unwrap();
    assert_eq!(
        steps
            .iter()
            .map(|step| step["message"].as_str().unwrap())
            .collect::<Vec<_>>(),
        [
            "First question",
            "First instruction",
            "First reply",
            "Next question",
            "New instruction",
            "Next reply"
        ]
    );
    assert!(
        steps
            .iter()
            .all(|step| !step["is_copied_context"].is_boolean())
    );
    Ok(())
}

#[test]
fn atif_exports_partial_replies_and_skips_calls_without_responses() -> Result<()> {
    let mut snapshot = Snapshot::empty("conversation");
    let error = ApiError::builder()
        .kind(ApiErrorKind::RateLimit)
        .message("Rate limited")
        .code("quota")
        .status(429)
        .build();
    let mut partial = response("partial", "until disconnect");
    partial.stop_reason = StopReason::Incomplete.into();
    partial.usage.reasoning_tokens = Some(7);
    for (sequence, id, outcome) in [
        (
            1,
            "failed",
            CallOutcome::Error {
                error: error.clone(),
            },
        ),
        (
            2,
            "interrupted",
            CallOutcome::Interrupted {
                partial: None,
                error: None,
            },
        ),
        (
            3,
            "partial",
            CallOutcome::Interrupted {
                partial: Some(partial),
                error: Some(error),
            },
        ),
    ] {
        snapshot.push(record(id, sequence, request(vec![], None), outcome))?;
    }
    let graph = MessageGraph::from_snapshot(snapshot);
    for id in ["failed", "interrupted"] {
        let document = crate::v1::at_tip(&graph, id)?;
        assert_eq!(
            document["steps"],
            json!([{"step_id": 1, "source": "system", "message": ""}])
        );
        assert!(document.get("extra").is_none());
    }
    let partial = crate::v1::at_tip(&graph, "partial")?;
    assert_eq!(partial["steps"][0]["message"], "until disconnect");
    assert_eq!(partial["steps"][0]["llm_call_count"], 1);
    assert!(partial["steps"][0].get("extra").is_none());
    assert!(partial["steps"][0].get("metrics").is_none());
    Ok(())
}

#[test]
fn atif_preserves_repeated_supported_media() -> Result<()> {
    let image = |source| ContentBlock::Image {
        source,
        detail: None,
        extensions: Extensions::new(),
    };
    let png = image(MediaSource::Base64 {
        media_type: "image/png".into(),
        data: "iVBORw0KGgo=".into(),
    });
    let message = Message::builder()
        .role(Role::User)
        .content(vec![
            ContentBlock::text("Compare these images"),
            png.clone(),
            png,
            image(MediaSource::File {
                file_id: "provider-file".into(),
                media_type: None,
                owner: None,
            }),
            image(MediaSource::Url {
                url: "https://example.test/pixel.svg".into(),
                media_type: Some("image/svg+xml".into()),
            }),
            image(MediaSource::Base64 {
                media_type: "image/png".into(),
                data: "a💥".into(),
            }),
        ])
        .build();
    let mut snapshot = Snapshot::empty("conversation");
    snapshot.push(record(
        "main",
        1,
        request(vec![message], None),
        CallOutcome::complete(response("main", "reply")),
    ))?;
    let documents = atif_branches(&MessageGraph::from_snapshot(snapshot))?;
    let document = &documents[0];
    assert!(document.get("extra").is_none());
    let parts = document["steps"][0]["message"].as_array().unwrap();
    assert_eq!(parts.len(), 3);
    assert_eq!(parts[1], parts[2]);
    Ok(())
}

#[test]
fn atif_emits_replayed_replies_once_and_marks_copied_context() -> Result<()> {
    let history = [
        Message::text(Role::User, "Earlier question"),
        Message::text(Role::Assistant, "Copied reply"),
        Message::text(Role::User, "First question"),
        Message::text(Role::Assistant, "First captured reply"),
        Message::text(Role::User, "Follow-up"),
    ];
    let turn = |id, sequence, messages: &[Message], previous, reply| {
        record(
            id,
            sequence,
            request(messages.to_vec(), previous),
            CallOutcome::complete(response(id, reply)),
        )
    };
    let fork = [&history[..4], &[Message::text(Role::User, "Fork question")]].concat();
    let snapshot = Snapshot::from_calls(
        "conversation",
        [
            turn("first", 1, &history[..3], None, "First captured reply"),
            turn("second", 2, &history, None, "Second captured reply"),
            turn("fork", 3, &fork, Some("first"), "Fork reply"),
        ],
    )?;
    let documents = atif_branches(&MessageGraph::from_snapshot(snapshot))?;
    let [fork, replay] = documents.as_slice() else {
        panic!("expected two trajectories");
    };
    let messages = |document: &Value| {
        document["steps"]
            .as_array()
            .unwrap()
            .iter()
            .map(|step| step["message"].clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(fork["trajectory_id"], "fork");
    assert_eq!(replay["trajectory_id"], "second");
    assert_eq!(
        messages(fork),
        [
            "Earlier question",
            "Copied reply",
            "First question",
            "First captured reply",
            "Fork question",
            "Fork reply"
        ]
    );
    assert_eq!(
        messages(replay),
        [
            "Earlier question",
            "Copied reply",
            "First question",
            "First captured reply",
            "Follow-up",
            "Second captured reply"
        ]
    );
    let copied: Vec<_> = replay["steps"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|step| step["is_copied_context"] == true)
        .map(|step| step["message"].as_str().unwrap())
        .collect();
    assert_eq!(copied, ["Copied reply"]);
    Ok(())
}

#[test]
fn atif_renders_readable_and_opaque_provider_compaction() -> Result<()> {
    let mut snapshot = Snapshot::empty("conversation");
    let cases = [
        (
            "readable",
            Protocol::Messages,
            json!({"type": "compaction", "content": "kept summary"}),
        ),
        (
            "opaque",
            Protocol::Responses,
            json!({"type": "compaction", "id": "cmp_1", "encrypted_content": "encrypted context"}),
        ),
    ];
    for (sequence, (id, protocol, item)) in (1..).zip(cases) {
        let context = Message::builder()
            .role(Role::Assistant)
            .content(vec![ContentBlock::native(protocol, item, vec![])])
            .build();
        let next = if protocol == Protocol::Responses {
            Message::builder()
                .role(Role::System)
                .protocol(protocol)
                .extensions(Extensions::from_wire_fields(
                    protocol,
                    [("instructions", json!({}))],
                ))
                .content(vec![ContentBlock::text("Current instruction")])
                .build()
        } else {
            Message::text(Role::User, "Continue")
        };
        let input = request(vec![context, next], None);
        snapshot.push(record(
            id,
            sequence,
            input,
            CallOutcome::complete(response(id, "answer")),
        ))?;
        let view = crate::v1::at_tip(&MessageGraph::from_snapshot(snapshot.clone()), id)?;
        let boundary = &view["steps"][0];
        assert_eq!(
            boundary["extra"],
            json!({"context_management": {"type": "compaction", "boundary": "replace"}})
        );
        if id == "opaque" {
            assert_eq!(boundary["observation"]["results"], json!([]));
            assert_eq!(view["steps"][1]["message"], "Current instruction");
            assert_eq!(view["steps"][2]["message"], "answer");
            assert!(!view.to_string().contains("encrypted context"));
        } else {
            assert_eq!(
                boundary["observation"]["results"][0]["content"],
                "kept summary"
            );
        }
    }
    Ok(())
}

#[test]
fn atif_projects_visible_content_without_mpx_metadata() -> Result<()> {
    let extra = Extensions::from_wire_fields(
        Protocol::Messages,
        [("cache_control", json!({"type": "ephemeral"}))],
    );
    let native = json!({"type": "future_block", "payload": [1, 2, 3]});
    let user = Message::builder()
        .role(Role::User)
        .content(vec![
            ContentBlock::Text {
                text: "visible".into(),
                extensions: extra.clone(),
            },
            ContentBlock::Json {
                value: json!({"answer": 42}),
                extensions: Extensions::new(),
            },
            ContentBlock::File {
                source: MediaSource::File {
                    file_id: "file-1".into(),
                    media_type: Some("application/pdf".into()),
                    owner: Some(Protocol::Responses),
                },
                filename: Some("report.pdf".into()),
                extensions: Extensions::new(),
            },
            ContentBlock::WebSearchResult {
                query: Some("weather".into()),
                results: vec![
                    SearchResult::builder()
                        .title("Forecast")
                        .url("https://example.com")
                        .text("Sunny")
                        .build(),
                ],
                extensions: Extensions::new(),
            },
            ContentBlock::native(Protocol::Messages, native.clone(), vec![]),
        ])
        .extensions(extra.clone())
        .build();
    let reasoning = ContentBlock::Reasoning {
        text: String::new(),
        summary: vec![],
        seal: Some(Box::new(ReasoningSeal::new(
            Protocol::Messages,
            "signature",
        ))),
        redacted: true,
        extensions: Extensions::new(),
    };
    let answer = ModelResponse::builder()
        .id("answer")
        .model("model")
        .content(vec![reasoning, ContentBlock::text("answer")])
        .build();
    let mut transcript = Snapshot::empty("conversation");
    transcript.push(record(
        "call",
        1,
        request(vec![user], None),
        CallOutcome::complete(answer),
    ))?;

    let graph = MessageGraph::from_snapshot(transcript);
    let document = crate::v1::at_tip(&graph, "call")?;
    assert_eq!(
        document["steps"][0]["message"],
        format!("visible\n{}\n{native}", json!({"answer": 42}))
    );
    assert_eq!(document["steps"][1]["message"], "answer");
    assert!(document.get("extra").is_none());
    for step in document["steps"].as_array().unwrap() {
        assert!(step.get("extra").is_none());
    }
    let captured = graph.snapshot().call("call").unwrap();
    assert_eq!(captured.request.messages[0].extensions, extra);
    Ok(())
}

#[test]
fn atif_exports_stored_tool_names_and_definitions() -> Result<()> {
    let wire = json!({
        "model": "model",
        "tools": [
            {"type": "function", "name": "lookup", "parameters": {
                "type": "object", "properties": {"extra": {"type": "string"}}
            }},
            {"type": "namespace", "name": "clock", "tools": [
                {"type": "function", "name": "inspect", "parameters": {"type": "object"}}
            ]},
            {"type": "function", "name": "review__list", "parameters": {"type": "object"}},
            {"type": "web_search"}
        ],
        "input": [
            {"type": "additional_tools", "role": "developer", "tools": [
                {"name": "functions", "tools": [
                    {"type": "function", "name": "inspect", "parameters": {"type": "object"}, "defer_loading": true}
                ]},
                {"name": "review", "tools": [
                    {"type": "custom", "name": "edit", "description": "  Edit a value.  ", "format": {"type": "text"}},
                    {"type": "function", "name": "inspect", "parameters": {"type": "object"}, "defer_loading": false}
                ]}
            ]},
            {"role": "user", "content": "Run it"}
        ]
    });
    let transcoder = Transcoder::default();
    let wire = ::http::Request::post("/v1/responses")
        .body(wire.to_string().into())
        .unwrap();
    let input = transcoder.decode_http_request(wire).unwrap().into_body();
    let wire_response = json!({
        "id": "reply", "model": "model", "status": "completed", "output": [
            {"type": "function_call", "name": "lookup", "call_id": "lookup", "arguments": "{}"},
            {"type": "function_call", "name": "inspect", "namespace": "functions", "call_id": "plain", "arguments": "{}"},
            {"type": "function_call", "name": "inspect", "namespace": "clock", "call_id": "clock", "arguments": "{}"},
            {"type": "function_call", "name": "review__list", "call_id": "flat", "arguments": "{}"},
            {"type": "function_call", "name": "inspect", "namespace": "review", "call_id": "review", "arguments": "{}"},
            {"type": "custom_tool_call", "name": "edit", "namespace": "review", "call_id": "edit", "input": "x"}
        ]
    });
    let upstream = http::Response::new(WireResponseBody::Json(serde_json::value::to_raw_value(
        &wire_response,
    )?));
    let ModelResponseBody::Complete(reply) = transcoder
        .decode_reply(upstream, Protocol::Responses)
        .unwrap()
        .into_body()
    else {
        panic!("expected a complete Responses reply");
    };
    let mut transcript = Snapshot::empty("conversation");
    transcript.push(record("call", 1, input, CallOutcome::complete(reply)))?;

    let document = crate::v1::at_tip(&MessageGraph::from_snapshot(transcript), "call")?;
    let definitions = document["agent"]["tool_definitions"].as_array().unwrap();
    let names: Vec<_> = definitions
        .iter()
        .map(|tool| tool["function"]["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["lookup", "inspect", "review__list", "edit"]);
    assert_eq!(
        definitions[0]["function"]["parameters"]["properties"]["extra"],
        json!({"type": "string"})
    );
    assert!(document["agent"].get("extra").is_none());
    assert_eq!(document["steps"][0]["message"], "Run it");
    let step = &document["steps"][1];
    let calls = step["tool_calls"].as_array().unwrap();
    let called_names: Vec<_> = calls
        .iter()
        .map(|call| call["function_name"].as_str().unwrap())
        .collect();
    assert_eq!(
        called_names,
        [
            "lookup",
            "inspect",
            "inspect",
            "review__list",
            "inspect",
            "edit",
        ]
    );
    assert!(step.get("extra").is_none());
    assert!(document.get("extra").is_none());
    Ok(())
}

#[test]
fn atif_includes_definitions_from_tool_search_results() -> Result<()> {
    let wire = json!({
        "model": "model",
        "input": [
            {"role": "user", "content": "Find a tool"},
            {"type": "tool_search_call", "call_id": "search", "execution": "client", "arguments": {}},
            {"type": "tool_search_output", "call_id": "search", "execution": "client", "tools": [
                {"type": "namespace", "name": "files", "tools": [
                    {"type": "function", "name": "read", "parameters": {"type": "object"}}
                ]}
            ]}
        ]
    });
    let wire = http::Request::post("/v1/responses")
        .body(wire.to_string().into())
        .unwrap();
    let input = Transcoder::default()
        .decode_http_request(wire)
        .unwrap()
        .into_body();
    let mut reply = response("reply", "Found it");
    reply
        .content
        .push(ContentBlock::tool_call("file", "read", "{}"));
    let mut transcript = Snapshot::empty("conversation");
    transcript.push(record("call", 1, input, CallOutcome::complete(reply)))?;

    let document = crate::v1::at_tip(&MessageGraph::from_snapshot(transcript), "call")?;
    let step = document["steps"].as_array().unwrap().last().unwrap();
    assert_eq!(step["tool_calls"][0]["function_name"], "read");
    assert_eq!(
        document["agent"]["tool_definitions"][0]["function"]["name"],
        "read"
    );
    Ok(())
}
