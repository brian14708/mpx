//! Contracts for the message graph.

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use mpx_graph::{
    CallOutcome, CallPath, CallRecord, Error, MessageGraph, MessageNode, Result, StepPart, Thread,
    ThreadMetadata, ThreadRole,
};
use mpx_protocol::{
    ContentBlock, Continuation, Message, ModelRequest, ModelResponse, Role, StopReason, Transcoder,
};
use proptest::prelude::*;
use serde_json::json;

#[test]
fn snapshots_recover_exact_calls_and_resolve_thread_tips() -> Result<()> {
    let user = Message::text(Role::User, "weather");
    let tool = ContentBlock::tool_call("tool_1", "weather", r#"{ "city": "Oakland" }"#);
    let reply = Message::builder()
        .role(Role::Assistant)
        .content(vec![tool])
        .build();
    let first = record(
        "first",
        1,
        request(vec![user.clone()], None),
        CallOutcome::Complete {
            response: response("resp_1", "upstream projection"),
            reply: Some(reply.clone()),
        },
    );
    let result = Message::builder()
        .role(Role::Tool)
        .content(vec![ContentBlock::ToolResult {
            call_id: "tool_1".into(),
            name: Some("weather".to_owned()),
            content: vec![ContentBlock::text("raining")],
            discovered_tools: None,
            is_error: Some(false),
            extensions: mpx_protocol::Extensions::new(),
        }])
        .build();
    let continued = request(vec![result.clone()], Some("resp_1"));
    let final_call = record(
        "final",
        3,
        continued.clone(),
        CallOutcome::complete(response("resp_3", "rain")),
    );
    let inline = record(
        "inline",
        4,
        request(vec![user, reply, result], None),
        CallOutcome::complete(response("resp_4", "rain")),
    );

    let mut graph = MessageGraph::empty("conversation");
    graph.push_call(final_call)?;
    assert_eq!(
        graph.thread("final").unwrap().external_parent(),
        Some("resp_1")
    );
    for call in [first, inline] {
        graph.push_call(call)?;
    }
    assert_eq!(graph.call("final").unwrap().request, continued);
    let first = graph.thread("first").unwrap();
    assert!(first.id().is_none());
    assert_eq!(
        first.tips().map(Thread::tip).collect::<Vec<_>>(),
        ["inline", "final"]
    );
    assert_eq!(
        graph.tips().map(Thread::tip).collect::<Vec<_>>(),
        ["inline", "final"]
    );
    for (id, from) in [("final", 0), ("inline", 2)] {
        let thread = graph.thread(id).unwrap();
        assert_eq!(thread.external_parent(), None);
        assert_eq!(
            thread
                .calls()
                .iter()
                .map(|call| (call.id, call.submitted_from))
                .collect::<Vec<_>>(),
            [("first", 0), (id, from)],
        );
    }
    Ok(())
}

#[test]
fn request_only_instructions_finish_each_call_when_history_is_replayed() -> Result<()> {
    for (first_model, next_model, previous) in [
        ("gpt-6.1", "gpt-6.1", None),
        ("gpt-6.1", "gpt-6.2", None),
        ("gpt-6.2", "gpt-6.2", None),
        ("gpt-6.2", "gpt-6.1", Some("resp_1")),
        ("gpt-6.2", "gpt-6.2", Some("resp_1")),
    ] {
        let first = responses_request(&json!({
            "model": first_model,
            "instructions": "X",
            "input": [{"role": "user", "content": "A"}]
        }));
        let second = responses_request(&json!({
            "model": next_model,
            "instructions": "Y",
            "input": [
                {"role": "user", "content": "A"},
                {"role": "assistant", "content": "B"},
                {"role": "user", "content": "C"}
            ],
            "previous_response_id": previous
        }));
        let snapshot = MessageGraph::from_calls(
            "conversation",
            [
                record(
                    "first",
                    1,
                    first,
                    CallOutcome::complete(response("resp_1", "B")),
                ),
                record(
                    "second",
                    2,
                    second.clone(),
                    CallOutcome::complete(response("resp_2", "D")),
                ),
            ],
        )?;
        let graph = MessageGraph::new(
            "conversation",
            snapshot.nodes().cloned(),
            snapshot.calls().cloned(),
            [],
        )?;
        assert_eq!(graph.call("second").unwrap().request, second);

        assert_eq!(
            graph.tips().map(Thread::tip).collect::<Vec<_>>(),
            ["second"]
        );
        let thread = graph.thread("second").unwrap();
        let calls = thread.calls();
        assert_eq!(
            calls.iter().map(|call| call.id).collect::<Vec<_>>(),
            ["first", "second"]
        );
        let (offset, indices) = if next_model == "gpt-6.1" {
            (3, [3, 0])
        } else {
            (2, [2, 3])
        };
        assert_eq!(calls[1].submitted_from, offset);
        assert_eq!(
            calls[1]
                .projected_input(offset)?
                .map(|(index, _)| index)
                .collect::<Vec<_>>(),
            indices
        );
        let expected = ["A", "X", "B", "C", "Y", "D"];
        let messages = thread.messages();
        let steps = thread.steps();
        assert_eq!(messages.len(), expected.len());
        assert_eq!(steps.len(), expected.len());
        for ((message, step), text) in messages.into_iter().zip(steps).zip(expected) {
            let block = ContentBlock::text(text);
            assert_eq!(message.content.as_slice(), std::slice::from_ref(&block));
            assert_eq!(step.content, [StepPart::Block(block)]);
        }
    }
    Ok(())
}

#[test]
fn changed_developer_input_still_prevents_a_replay_match() -> Result<()> {
    let first = responses_request(&json!({
        "model": "gpt-6.2",
        "instructions": "X",
        "input": [
            {"role": "developer", "content": "Policy A"},
            {"role": "user", "content": "A"}
        ]
    }));
    let second = responses_request(&json!({
        "model": "gpt-6.2",
        "instructions": "Y",
        "input": [
            {"role": "developer", "content": "Policy B"},
            {"role": "user", "content": "A"},
            {"role": "assistant", "content": "B"},
            {"role": "user", "content": "C"}
        ]
    }));
    let graph = MessageGraph::from_calls(
        "conversation",
        [
            record(
                "first",
                1,
                first,
                CallOutcome::complete(response("resp_1", "B")),
            ),
            record(
                "second",
                2,
                second,
                CallOutcome::complete(response("resp_2", "D")),
            ),
        ],
    )?;
    assert_eq!(graph.thread("second").unwrap().root().id, "second");
    Ok(())
}

#[test]
fn batch_capture_preserves_signed_zero() -> Result<()> {
    let capture = |id, sequence, value| {
        let message = Message::builder()
            .role(Role::User)
            .content(vec![ContentBlock::Json {
                value,
                extensions: mpx_protocol::Extensions::new(),
            }])
            .build();
        record(
            id,
            sequence,
            request(vec![message], None),
            CallOutcome::complete(response(id, "reply")),
        )
    };
    let calls = [
        capture("positive", 1, json!({ "amount": 0.0 })),
        capture("negative", 2, json!({ "amount": -0.0 })),
    ];
    let batch = MessageGraph::from_calls("conversation", calls.clone())?;
    let mut incremental = MessageGraph::empty("conversation");
    for call in calls {
        let expected = serde_json::to_vec(&call)?;
        let recovered = batch.call(&call.id).unwrap();
        assert_eq!(serde_json::to_vec(&recovered)?, expected);
        incremental.push_call(call)?;
    }
    assert_eq!(batch.nodes().len(), 2);
    assert_eq!(batch, incremental);
    Ok(())
}

#[test]
fn restoring_compact_paths_preserves_shared_nodes() -> Result<()> {
    let mut snapshot = MessageGraph::empty("conversation");
    let shared_request = request(vec![Message::text(Role::User, "shared")], None);
    let calls = ["left", "right"].map(|id| {
        record(
            id,
            1,
            shared_request.clone(),
            CallOutcome::complete(response(id, id)),
        )
    });
    for call in &calls {
        snapshot.push_call(call.clone())?;
    }

    // The compact representation gives identical submitted messages the same key.
    assert_eq!(
        snapshot
            .nodes()
            .map(|node| node.id.as_str())
            .collect::<Vec<_>>(),
        ["j-lCwSy8muQJCtdcYYatUWlGWpu9r5kOo7BTV2toJww"]
    );
    let capture = rebuild_paths(&snapshot, |_| {})?;
    assert_eq!(capture, snapshot);
    assert_eq!(capture.calls().len(), calls.len());
    let left = capture.submitted("left", 0)?;
    let right = capture.submitted("right", 0)?;
    assert!(std::ptr::eq(left[0], right[0]));
    assert_eq!(capture.submitted("left", 1)?, [] as [&MessageNode; 0]);
    for call in calls {
        let recovered = capture.call(&call.id);
        assert_eq!(recovered, Some(call));
    }
    let invalid = rebuild_paths(&snapshot, |call| call.length = 0);
    assert!(matches!(
        invalid,
        Err(Error::Invalid("call path length mismatch"))
    ));
    Ok(())
}

#[test]
fn message_node_id_uses_compact_serialization() -> Result<()> {
    let message = json!({
        "role": {"value": "tool", "text": "tool"},
        "extra": {"protocol": "responses", "fields": {}, "nested": {"message": {}}},
        "content": [{
            "type": "tool_result", "call_id": "prior", "name": null, "is_error": false, "extra": null,
            "content": [
                {
                    "type": "tool_call", "id": "nested", "name": "lookup",
                    "arguments": "{ \"x\": 1 }",
                    "seal": null, "extra": null
                },
                {
                    "type": "tool_call", "id": "custom", "name": "write",
                    "arguments": {"text": "free-form input"},
                    "seal": null, "extra": null
                },
                {
                    "type": "image", "extra": null,
                    "source": {"type": "url", "url": "https://example.com/image", "media_type": null}
                },
                {
                    "type": "reasoning", "text": "", "summary": [], "seal": null,
                    "redacted": false, "extra": null
                },
                {
                    "type": "web_search_result", "query": null, "extra": null,
                    "results": [{"title": null, "url": null, "text": null, "extra": null}]
                }
            ],
            "discovered_tools": [
                {
                    "type": "function", "name": "lookup", "parameters": {},
                    "description": null, "strict": false, "defer_loading": null, "extra": null
                },
                {"type": "custom", "name": "write", "description": null, "format": null, "extra": null},
                {
                    "type": "hosted", "protocol": "responses", "json": {"type": "web_search"},
                    "extra": {"protocol": "responses", "fields": {}}
                }
            ]
        }]
    });
    let message: Message = serde_json::from_value(message)?;
    let mut compact = serde_json::to_value(&message)?;
    compact.sort_all_objects();
    let (hash, _) = mpx_protocol::json::digest_counted(&(None::<&str>, &compact))?;
    let message = serde_json::from_value(compact)?;
    let snapshot = MessageGraph::from_calls(
        "conversation",
        [record(
            "call",
            1,
            request(vec![message], None),
            CallOutcome::complete(response("reply", "done")),
        )],
    )?;
    assert_eq!(
        snapshot.nodes().next().unwrap().id,
        URL_SAFE_NO_PAD.encode(hash)
    );
    Ok(())
}

fn rebuild_paths(
    snapshot: &MessageGraph,
    mut edit: impl FnMut(&mut CallPath),
) -> Result<MessageGraph> {
    let nodes = snapshot.nodes().cloned();
    let calls = snapshot.calls().cloned().map(|mut path| {
        edit(&mut path);
        path
    });
    MessageGraph::new(snapshot.session(), nodes, calls, [])
}

#[test]
fn restoring_paths_rejects_duplicate_calls() {
    let call = CallPath {
        envelope: record(
            "call",
            0,
            request(vec![], None),
            CallOutcome::complete(response("response", "reply")),
        ),
        tip: None,
        length: 0,
    };
    assert!(matches!(
        MessageGraph::new("conversation", [], [call.clone(), call], []),
        Err(Error::Invalid("duplicate call ID"))
    ));
}

#[test]
fn call_serde_retains_decoded_request_flags_and_partial_outcomes() {
    let raw = serde_json::value::RawValue::from_string(
        r#"{"model":"model","messages":[{"role":"user","content":"hello"}],"max_completion_tokens":42,"stream":true,"stream_options":{"include_usage":true}}"#.to_owned(),
    ).unwrap();
    let wire = ::http::Request::post("/v1/chat/completions")
        .body(raw)
        .unwrap();
    let request = Transcoder::default()
        .decode_request(wire)
        .unwrap()
        .into_body();
    let mut partial = response("partial", "part");
    partial.stop_reason = StopReason::Incomplete.into();
    let partial = record(
        "same",
        1,
        request.clone(),
        CallOutcome::Interrupted {
            partial: Some(partial),
            error: None,
        },
    );
    let serialized = serde_json::to_string(&partial).unwrap();
    let decoded: CallRecord = serde_json::from_str(&serialized).unwrap();
    assert_eq!(decoded, partial);
    let mut snapshot = MessageGraph::empty("conversation");
    snapshot.push_call(decoded).unwrap();
    let recovered = snapshot.call("same").unwrap();
    assert_eq!(recovered.request, request);
    assert_eq!(recovered, partial);
    assert!(recovered.outcome.reply().is_none());
}

#[test]
fn rejected_pushes_preserve_prior_calls_and_allow_a_retry() -> Result<()> {
    let capture = |id: &str, text: &str| {
        record(
            id,
            0,
            request(vec![Message::text(Role::User, text)], None),
            CallOutcome::complete(response(id, "reply")),
        )
    };
    let first = capture("first", "accepted");
    let mut transcript = MessageGraph::empty("conversation");
    transcript.push_call(first.clone())?;
    assert!(matches!(
        transcript.push_call(capture("first", "duplicate")),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        transcript.push_call(capture("", "empty ID")),
        Err(Error::Invalid(_))
    ));
    let mut invalid = codex_observation("thread", None);
    invalid.role = ThreadRole::Delegated { parent: " ".into() };
    assert!(matches!(
        transcript.push_call(with_thread(capture("retry", "rejected"), invalid)),
        Err(Error::Invalid(_))
    ));

    let retry = with_thread(
        capture("retry", "accepted after retry"),
        codex_observation("thread", None),
    );
    transcript.push_call(retry.clone())?;

    assert_eq!(transcript.calls().len(), 2);
    assert_eq!(transcript.nodes().count(), 2);
    assert_eq!(transcript.call("first"), Some(first));
    assert_eq!(transcript.call("retry"), Some(retry));
    Ok(())
}

proptest! {
    #[test]
    fn node_ids_ignore_json_key_order_and_include_the_parent(a in any::<u64>(), b in ".{0,24}") {
        let message = |value| Message::builder()
            .role(Role::User)
            .content(vec![ContentBlock::Json {
                value,
                extensions: mpx_protocol::Extensions::new(),
            }])
            .build();
        let build = |messages| MessageGraph::from_calls("conversation", [record(
            "call", 0, request(messages, None), CallOutcome::complete(response("id", "reply")),
        )]);
        let first = message(json!({"nested": {"a": a, "b": b}}));
        let reordered = message(json!({"nested": {"b": b, "a": a}}));
        let path = build(vec![first.clone(), first])?;
        let other = build(vec![reordered.clone(), reordered])?;
        prop_assert_eq!(&path, &other);
        let (root, child) = path.nodes().partition::<Vec<_>, _>(|node| node.parent.is_none());
        prop_assert_eq!(child[0].parent.as_deref(), Some(root[0].id.as_str()));
        prop_assert_ne!(&root[0].id, &child[0].id);
    }
}

fn request(messages: Vec<Message>, previous: Option<&str>) -> ModelRequest {
    let mut request = ModelRequest::builder()
        .model("model")
        .messages(messages)
        .build();
    request.continuation = previous.map(|id| {
        Continuation::builder()
            .previous_response_id(id.into())
            .build()
    });
    request
}

fn responses_request(body: &serde_json::Value) -> ModelRequest {
    let raw = serde_json::value::RawValue::from_string(body.to_string()).unwrap();
    let wire = ::http::Request::post("/v1/responses").body(raw).unwrap();
    Transcoder::default()
        .decode_request(wire)
        .unwrap()
        .into_body()
}

fn response(id: &str, text: &str) -> ModelResponse {
    ModelResponse::builder()
        .id(id)
        .model("model")
        .content(vec![ContentBlock::text(text)])
        .build()
}

fn record(id: &str, sequence: u64, request: ModelRequest, outcome: CallOutcome) -> CallRecord {
    CallRecord::builder()
        .id(id)
        .sequence(sequence)
        .request(request)
        .outcome(outcome)
        .build()
}

fn codex_observation(thread: &str, parent: Option<&str>) -> ThreadMetadata {
    ThreadMetadata {
        role: parent.map_or(
            ThreadRole::User {
                matches_session: thread == "conversation",
            },
            |parent| ThreadRole::Delegated {
                parent: format!("codex:{parent}"),
            },
        ),
        ..ThreadMetadata::new(format!("codex:{thread}"))
    }
}

fn with_thread(mut call: CallRecord, thread: ThreadMetadata) -> CallRecord {
    call.thread = Some(thread);
    call
}

fn runtime_call(id: &str, seq: u64) -> CallRecord {
    let mut reply = response(id, "");
    reply.content = vec![ContentBlock::tool_call("tool", "Read", "{}")];
    record(
        id,
        seq,
        request(vec![Message::text(Role::User, "run")], None),
        CallOutcome::complete(reply),
    )
}

#[test]
fn trace_ids_read_persisted_bytes_and_validate_hex_width() {
    use mpx_graph::TraceContext;
    let legacy = json!({"trace_id": vec![7_u8; 16], "span_id": vec![0_u8; 8], "flags": 0});
    let trace: TraceContext = serde_json::from_value(legacy).unwrap();
    let mut wire = serde_json::to_value(trace).unwrap();
    assert_eq!(
        wire,
        json!({
            "trace_id": "07070707070707070707070707070707",
            "span_id": "0000000000000000",
            "flags": 0
        })
    );
    for invalid in ["abc", "not_hex!", "000000000000000000"] {
        wire["span_id"] = json!(invalid);
        assert!(serde_json::from_value::<TraceContext>(wire.clone()).is_err());
    }
}

#[test]
fn runtime_events_resolve_out_of_order_and_reject_ambiguity() -> Result<()> {
    use mpx_graph::{Event, Signal, TraceContext};
    let mut call = runtime_call("first", 1);
    call.links.trace =
        TraceContext::from_traceparent("00-01010101010101010101010101010101-0202020202020202-01");
    let span_event = |id: &str, name: &str, current: u8, parent: Option<[u8; 8]>| {
        Event::builder()
            .id(id)
            .timestamp_ns(1)
            .duration_ns(100)
            .trace(TraceContext {
                trace_id: [1; 16],
                span_id: Some([current; 8]),
                parent_span_id: parent,
                flags: 1,
            })
            .source("claude")
            .name(name)
            .signal(Signal::Interval)
            .build()
    };
    let mut events = vec![
        span_event("request", "claude_code.llm_request", 2, Some([3; 8])),
        span_event("turn", "claude_code.interaction", 3, None),
    ];
    let tool = Event::builder()
        .id("tool")
        .timestamp_ns(99)
        .duration_ns(20)
        .source("claude")
        .name("claude_code.tool.execution")
        .signal(Signal::Interval)
        .attributes(std::collections::BTreeMap::from([(
            "tool_use_id".into(),
            json!("tool"),
        )]))
        .build();
    events.push(tool.clone());
    let mut graph = MessageGraph::empty("test");
    for e in events.iter().rev() {
        graph.push_event(e.clone())?;
    }
    graph.push_event(tool.clone())?;
    let mut conflict = tool;
    conflict.timestamp_ns += 1;
    assert!(graph.push_event(conflict).is_err());
    graph.push_call(call.clone())?;
    let thread = graph.thread("first").unwrap();
    assert_eq!(thread.turns()[0].id(), "turn");
    assert_eq!(thread.turns()[0].timing().end_ns, Some(101));
    let steps = thread.steps();
    assert_eq!(steps.last().unwrap().turn_id.as_deref(), Some("turn"));
    assert_eq!(steps.last().unwrap().actions[0].end_time_ns, Some(119));
    assert_eq!(graph.annotation_stats().matched, 3);
    let mut replay = MessageGraph::from_calls("test", [call])?;
    for event in events {
        replay.push_event(event)?;
    }
    assert_eq!(replay.thread("first").unwrap().steps(), steps);
    graph.push_call(runtime_call("second", 2))?;
    assert_eq!(graph.unresolved_events().next().unwrap().id, "tool");
    Ok(())
}

#[test]
fn codex_header_groups_calls_and_scopes_tool_ids() -> Result<()> {
    use mpx_graph::{Event, Signal};
    let mut graph = MessageGraph::empty("conv");
    for (seq, id) in [(1, "conv"), (2, "other")] {
        let mut call = runtime_call(id, seq);
        let header = json!({"thread_id":id,"thread_source":"user","turn_id":"t1"}).to_string();
        let _ = mpx_graph::classify_call(
            "conv",
            &[("x-codex-turn-metadata", &header)],
            Some(&mut call),
        );
        graph.push_call(call)?;
    }
    graph.push_event(
        Event::builder()
            .id("result")
            .timestamp_ns(4_000_000)
            .source("codex")
            .name("codex.tool_result")
            .signal(Signal::Instant)
            .attributes(std::collections::BTreeMap::from([
                ("call_id".into(), json!("tool")),
                ("conversation.id".into(), json!("conv")),
                ("duration_ms".into(), json!(3)),
            ]))
            .build(),
    )?;
    let thread = graph.thread("conv").unwrap();
    assert_eq!(thread.turns()[0].id(), "t1");
    assert_eq!(
        thread.steps().last().unwrap().actions[0].start_time_ns,
        Some(1_000_000)
    );
    assert_eq!(graph.annotation_stats().matched, 1);
    Ok(())
}

#[test]
fn typed_annotations_use_the_original_reply_locator() -> Result<()> {
    use mpx_graph::{Event, Fact, Locator, Timing};
    let mut graph = MessageGraph::empty("test");
    let target = Locator::Reply {
        call: "second".into(),
        block: Some(0),
    };
    graph.push_event(Event::annotation(
        "timing",
        5,
        target,
        Fact::Timing(Timing {
            start_ns: Some(2),
            end_ns: Some(5),
        }),
    )?)?;
    graph.push_event(Event::annotation(
        "turn",
        5,
        Locator::Call {
            call: "second".into(),
        },
        Fact::TurnMembership("turn-1".into()),
    )?)?;
    graph.push_call(runtime_call("first", 1))?;
    graph.push_call(runtime_call("second", 2))?;
    let turns = graph.thread("second").unwrap().turns();
    assert_eq!(turns[0].steps()[0].source, mpx_graph::StepSource::User);
    assert_eq!(
        turns[0].steps().last().unwrap().actions[0].end_time_ns,
        Some(5)
    );
    assert_eq!(
        graph
            .thread("first")
            .unwrap()
            .steps()
            .last()
            .unwrap()
            .actions[0]
            .end_time_ns,
        None
    );
    Ok(())
}

#[test]
fn repeated_tool_ids_require_agreement_with_the_owning_call() -> Result<()> {
    use mpx_graph::{Event, Signal};
    let mut graph = MessageGraph::from_calls("test", [runtime_call("a", 1), runtime_call("b", 2)])?;
    for (id, response) in [("matched", "b"), ("conflict", "a")] {
        graph.push_event(
            Event::builder()
                .id(id)
                .timestamp_ns(42)
                .duration_ns(3)
                .name("tool.execution")
                .signal(Signal::Interval)
                .attributes(std::collections::BTreeMap::from([
                    ("mpx.call_id".into(), json!("b")),
                    ("tool_call_id".into(), json!("tool")),
                    ("response_id".into(), json!(response)),
                    ("success".into(), json!(false)),
                ]))
                .build(),
        )?;
    }
    assert_eq!(graph.annotation_stats().matched, 1);
    assert_eq!(graph.unresolved_events().next().unwrap().id, "conflict");
    for (id, failed) in [("a", false), ("b", true)] {
        let steps = graph.thread(id).unwrap().steps();
        let action = &steps.last().unwrap().actions[0];
        assert_eq!(action.errored, failed.then_some(true));
        assert_eq!(action.end_time_ns, failed.then_some(45));
    }
    Ok(())
}

#[test]
fn typed_usage_and_metrics_merge_without_clobbering_partial_timing() -> Result<()> {
    use mpx_graph::{CallMetrics, Event, Fact, Locator, Signal};
    let mut graph = MessageGraph::from_calls("test", [runtime_call("a", 1)])?;
    let usage = mpx_protocol::Usage::builder()
        .cached_input_tokens(22)
        .reasoning_tokens(9)
        .build();
    graph.push_event(Event::annotation(
        "usage",
        1,
        Locator::Call { call: "a".into() },
        Fact::Usage(Box::new(usage.clone())),
    )?)?;
    // First log has full timing; second log only has end_ns and must not wipe start_ns.
    graph.push_event(
        Event::builder()
            .id("req-log")
            .timestamp_ns(200_000_000)
            .source("codex")
            .name("codex.api_request")
            .signal(Signal::Instant)
            .attributes(std::collections::BTreeMap::from([
                ("response_id".into(), json!("a")),
                ("duration_ms".into(), json!(100)),
            ]))
            .build(),
    )?;
    graph.push_event(
        Event::builder()
            .id("sse-log")
            .timestamp_ns(210_000_000)
            .source("codex")
            .name("codex.sse_event")
            .signal(Signal::Instant)
            .attributes(std::collections::BTreeMap::from([(
                "response_id".into(),
                json!("a"),
            )]))
            .build(),
    )?;
    let steps = graph.thread("a").unwrap().steps();
    let agent_step = steps.last().unwrap();
    assert_eq!(agent_step.usage.as_ref(), Some(&usage));
    assert_eq!(agent_step.start_time_ns, Some(100_000_000));
    assert_eq!(agent_step.end_time_ns, Some(210_000_000));

    // Direct Fact::Metrics overrides step timing and surfaces via call_metrics().
    graph.push_event(Event::annotation(
        "metrics",
        220,
        Locator::Call { call: "a".into() },
        Fact::Metrics(Box::new(
            CallMetrics::builder()
                .started_at_ns(50)
                .observed_at_ns(250)
                .provider("openai")
                .build(),
        )),
    )?)?;
    assert_eq!(
        graph.call_metrics()["a"].provider.as_deref(),
        Some("openai")
    );
    let steps = graph.thread("a").unwrap().steps();
    let agent_step = steps.last().unwrap();
    assert_eq!(agent_step.start_time_ns, Some(50));
    assert_eq!(agent_step.end_time_ns, Some(250));
    Ok(())
}

#[test]
fn late_event_and_call_refresh_an_already_resolved_graph() -> Result<()> {
    use mpx_graph::{Event, Fact, Locator};

    let mut graph = MessageGraph::empty("test");
    assert_eq!(graph.tips().len(), 0);
    graph.push_event(Event::annotation(
        "membership",
        10,
        Locator::Call { call: "a".into() },
        Fact::TurnMembership("turn-1".into()),
    )?)?;
    assert_eq!(graph.unresolved_events().len(), 1);

    graph.push_call(runtime_call("a", 1))?;
    assert_eq!(graph.tips().map(Thread::tip).collect::<Vec<_>>(), ["a"]);
    assert_eq!(graph.unresolved_events().len(), 0);
    assert_eq!(graph.thread("a").unwrap().turns()[0].id(), "turn-1");
    Ok(())
}

#[test]
fn arbitrary_source_events_keep_their_attributes_without_trace_context() -> Result<()> {
    use mpx_graph::Event;
    let mut call = runtime_call("a", 1);
    call.agent = Some("codex".into());
    let mut graph = MessageGraph::from_calls("test", [call])?;
    let event = Event::builder()
        .id("checkpoint")
        .timestamp_ns(10)
        .source("task-runner")
        .name("checkpoint.saved")
        .attributes(std::collections::BTreeMap::from([
            ("mpx.call_id".into(), json!("a")),
            ("checkpoint".into(), json!({"files": ["a.rs", "b.rs"]})),
        ]))
        .build();
    graph.push_event(event.clone())?;
    assert_eq!(graph.events_for_call("a").collect::<Vec<_>>(), [&event]);
    assert_eq!(graph.events_for_call("missing").len(), 0);
    Ok(())
}

#[test]
fn with_call_metrics_invalidates_resolved_cache() -> Result<()> {
    use std::collections::BTreeMap;

    use mpx_graph::CallMetrics;
    let graph = MessageGraph::from_calls("test", [runtime_call("a", 1)])?;
    assert!(graph.call_metrics().is_empty());
    let mut updated = BTreeMap::new();
    updated.insert(
        "a".into(),
        CallMetrics::builder()
            .cost_usd(0.25)
            .cost_source("estimated")
            .provider("openai")
            .build(),
    );
    let graph = graph.with_call_metrics(updated);
    assert_eq!(graph.call_metrics()["a"].cost_usd, Some(0.25));
    assert_eq!(
        graph.call_metrics()["a"].provider.as_deref(),
        Some("openai")
    );
    let clone = graph.clone();
    let graph = graph.with_call_metrics(BTreeMap::new());
    assert!(graph.call_metrics().is_empty());
    assert_eq!(clone.call_metrics()["a"].cost_usd, Some(0.25));
    assert_eq!(graph, clone);
    Ok(())
}

#[test]
fn matching_point_and_interval_keep_both_events_and_use_interval_timing() -> Result<()> {
    use mpx_graph::{Event, Signal, TraceContext};
    let mut call = runtime_call("a", 1);
    let trace_id = [7; 16];
    let span_id = [8; 8];
    call.links.trace = Some(TraceContext {
        trace_id,
        span_id: None,
        parent_span_id: Some(span_id),
        flags: 1,
    });
    let mut graph = MessageGraph::from_calls("test", [call])?;
    graph.push_event(
        Event::builder()
            .id("log-mirror")
            .timestamp_ns(200)
            .trace(TraceContext {
                trace_id,
                span_id: Some(span_id),
                parent_span_id: None,
                flags: 1,
            })
            .source("antigravity")
            .name("antigravity.gen_ai.usage")
            .signal(Signal::Instant)
            .attributes(std::collections::BTreeMap::from([
                ("antigravity.execution_id".into(), json!("exec-1")),
                ("extra.log_only".into(), json!("kept")),
            ]))
            .build(),
    )?;
    graph.push_event(
        Event::builder()
            .id("span-main")
            .timestamp_ns(100)
            .duration_ns(100)
            .trace(TraceContext {
                trace_id,
                span_id: Some(span_id),
                parent_span_id: Some([9; 8]),
                flags: 1,
            })
            .source("antigravity")
            .name("antigravity.gen_ai.usage")
            .signal(Signal::Interval)
            .attributes(std::collections::BTreeMap::from([(
                "antigravity.execution_id".into(),
                json!("exec-1"),
            )]))
            .build(),
    )?;
    let events: Vec<_> = graph.events_for_call("a").collect();
    assert_eq!(events.len(), 2);
    let log = events
        .iter()
        .find(|event| event.id == "log-mirror")
        .unwrap();
    let attributes = &log.attributes;
    assert_eq!(attributes["extra.log_only"], "kept");
    let span = events.iter().find(|event| event.id == "span-main").unwrap();
    assert_eq!(span.trace.unwrap().parent_span_id, Some([9; 8]));
    let steps = graph.thread("a").unwrap().steps();
    assert_eq!(steps.last().unwrap().start_time_ns, Some(100));
    assert_eq!(steps.last().unwrap().end_time_ns, Some(200));
    Ok(())
}

#[test]
fn tool_status_preserves_unknown_and_failure_overrides_success() -> Result<()> {
    use mpx_graph::{Event, Fact, Locator};
    for (success, expected) in [
        (None, None),
        (Some(json!(true)), Some(false)),
        (Some(json!("false")), Some(true)),
    ] {
        let mut snapshot = MessageGraph::from_calls("test", [runtime_call("a", 1)])?;
        let mut attributes =
            std::collections::BTreeMap::from([("tool_call_id".into(), json!("tool"))]);
        if let Some(value) = success {
            attributes.insert("success".into(), value);
        }
        snapshot.push_event(
            Event::builder()
                .id("tool")
                .timestamp_ns(1)
                .name("tool.execution")
                .attributes(attributes)
                .build(),
        )?;
        let status = |graph: &MessageGraph| {
            graph.thread("a").unwrap().steps().last().unwrap().actions[0].errored
        };
        assert_eq!(status(&snapshot), expected);
        for (timestamp_ns, ok, failed) in [
            (2, true, expected == Some(true)),
            (3, false, true),
            (4, true, true),
        ] {
            snapshot.push_event(Event::annotation(
                timestamp_ns.to_string(),
                timestamp_ns,
                Locator::Reply {
                    call: "a".into(),
                    block: Some(0),
                },
                Fact::Success(ok),
            )?)?;
            assert_eq!(status(&snapshot), Some(failed));
        }
    }
    Ok(())
}
