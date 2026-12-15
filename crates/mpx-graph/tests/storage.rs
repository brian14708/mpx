//! Contracts for the message graph.

use mpx_graph::{
    CallOutcome, CallPath, CallRecord, Error, MessageGraph, Result, StepPart, Thread,
    ThreadMetadata, ThreadRole,
};
use mpx_model::{Block, Message, ModelRequest, ModelResponse, Protocol, Role, StopReason};
use proptest::prelude::*;
use serde_json::json;

#[test]
fn continuations_match_only_a_unique_compatible_protocol_and_scope() -> Result<()> {
    let parent = |id: &str, protocol, scope: &str| {
        let mut input = request(vec![Message::user(id)], None);
        input.protocol = protocol;
        let mut r = CallRecord::new(id, 1, input, response("shared", "parent"));
        r.links.response_scope = Some(scope.to_owned());
        r
    };
    let check = |mut records: Vec<CallRecord>, protocol, expected: &str| -> Result<()> {
        let mut child = request(vec![Message::user("next")], Some("shared"));
        child.protocol = protocol;
        let mut call = CallRecord::new("child", 2, child, response("new", "end"));
        call.links.response_scope = Some("a".into());
        records.push(call);
        let g = MessageGraph::from_calls("s", records)?;
        assert_eq!(g.thread("child").unwrap().root().id(), expected);
        Ok(())
    };
    let p = Some(Protocol::Responses);
    let r = parent("r", p, "a");
    let i = parent("i", Some(Protocol::Interactions), "a");
    let b = parent("b", p, "b");
    let unknown = parent("unknown", None, "a");
    check(vec![i.clone(), b.clone()], p, "child")?;
    check(vec![i.clone(), b, r.clone()], p, "r")?;
    check(vec![r.clone(), i], None, "child")?;
    check(vec![r.clone(), unknown.clone()], p, "child")?;
    check(vec![unknown], p, "unknown")?;
    check(vec![r], None, "r")
}

#[test]
fn inferring_a_thread_from_a_continuation_keeps_the_response_namespace() -> Result<()> {
    let parent = |id, scope: &str, client, upstream| {
        let mut input = request(vec![Message::user(id)], None);
        input.protocol = client;
        let mut reply = response("shared", "reply");
        reply.protocol = Some(upstream);
        let mut record = CallRecord::new(id, 1, input, reply);
        record.links.response_scope = Some(scope.into());
        record.thread = Some(ThreadMetadata::new(id));
        record
    };
    let r = Protocol::Responses;
    let i = Protocol::Interactions;
    let mut child = request(vec![Message::user("continue")], Some("shared"));
    child.protocol = Some(r);
    let mut call = CallRecord::new("child", 2, child, response("next", "ok"));
    call.links.response_scope = Some("one".into());
    let graph = MessageGraph::from_calls(
        "s",
        [
            parent("other-account", "two", Some(r), r),
            parent("different-protocol", "one", None, i),
            parent("correct", "one", Some(r), i),
            call,
        ],
    )?;
    let thread = graph.thread("child").unwrap();
    assert_eq!(thread.id(), Some("correct"));
    assert_eq!(thread.root().id(), "correct");
    assert_eq!(thread.external_parent(), None);
    Ok(())
}

#[test]
fn snapshots_recover_exact_calls_and_resolve_thread_tips() -> Result<()> {
    let user = Message::user("weather");
    let tool = Block::tool_call("tool_1", "weather", r#"{ "city": "Oakland" }"#);
    let reply = Message::new(Role::Assistant, [tool]);
    let first = record(
        "first",
        1,
        request(vec![user.clone()], None),
        CallOutcome::Complete {
            response: response("resp_1", "upstream projection"),
            reply: Some(reply.clone()),
        },
    );
    let result = Message::new(
        Role::Tool,
        [Block::ToolResult(mpx_model::ToolResultBlock::success(
            "tool_1", "raining",
        ))],
    );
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

    let mut graph = MessageGraph::new("conversation");
    graph.push_call(final_call)?;
    assert_eq!(
        graph
            .thread("final")
            .unwrap()
            .external_parent()
            .map(|key| key.response_id),
        Some("resp_1")
    );
    for call in [first, inline] {
        graph.push_call(call)?;
    }
    assert_eq!(
        graph.calls().map(|call| call.id).collect::<Vec<_>>(),
        ["first", "final", "inline"]
    );
    assert_eq!(graph.main_or_latest().map(Thread::tip_id), Some("inline"));
    assert_eq!(graph.call("final").unwrap().request, continued);
    let first = graph.thread("first").unwrap();
    assert!(first.id().is_none());
    assert_eq!(
        first.tips().map(Thread::tip_id).collect::<Vec<_>>(),
        ["inline", "final"]
    );
    for (id, from) in [("final", 0), ("inline", 2)] {
        let thread = graph.thread(id).unwrap();
        assert_eq!(thread.external_parent(), None);
        let tip = thread.tip();
        let submitted = tip.submitted();
        let nodes = graph.submitted_nodes_rev(id).unwrap();
        assert_eq!(nodes.len(), submitted.len());
        assert!(
            nodes
                .map(|node| &node.message)
                .eq(submitted.iter().rev().copied())
        );
        assert_eq!(tip.input().collect::<Vec<_>>(), [(from, submitted[from])]);
        assert_eq!(
            &graph.submitted_node(id, from).unwrap().message,
            submitted[from]
        );

        assert_eq!(
            thread
                .calls()
                .iter()
                .map(|call| (call.id(), call.submitted_from()))
                .collect::<Vec<_>>(),
            [("first", 0), (id, from)],
        );
        assert_eq!(
            thread
                .calls_rev()
                .map(mpx_graph::ThreadCall::id)
                .collect::<Vec<_>>(),
            [id, "first"]
        );
        assert!(
            thread
                .messages_rev()
                .eq(thread.messages().into_iter().rev())
        );
    }
    Ok(())
}

#[test]
fn compact_snapshot_preserves_evidence_and_rejects_corrupt_nodes() -> Result<()> {
    use mpx_graph::{CallMetrics, Event, Fact, GraphParts, Locator};

    let mut graph = MessageGraph::new("conversation");
    assert!(graph.main_or_latest().is_none());
    let capture = |id: &str, seq| {
        CallRecord::new(
            id,
            seq,
            ModelRequest::new("model", [Message::user("shared"), Message::user(id)]),
            ModelResponse::text(id),
        )
    };
    graph.push_call(capture("z", 4))?;
    assert_eq!(graph.call_paths().len(), 1);
    graph.push_call(capture("a", 4))?;
    graph.push_call(capture("earlier", 1))?;
    let order = || {
        graph
            .call_paths()
            .map(|c| c.envelope.id.as_str())
            .collect::<Vec<_>>()
    };
    assert_eq!(order(), ["earlier", "a", "z"]);
    assert!(graph.push_call(capture("z", 9)).is_err());
    graph.push_event(Event::annotation(
        "turn",
        5,
        Locator::Call { call: "a".into() },
        Fact::TurnMembership("first".into()),
    )?)?;
    let graph = graph
        .with_call_metrics([("a".into(), CallMetrics::builder().duration_ns(5).build())].into());
    let bytes = serde_json::to_vec(&graph.clone().into_parts())?;
    let mut parts: GraphParts = serde_json::from_slice(&bytes)?;
    assert_eq!(parts.nodes.len(), 4);
    parts.nodes.reverse();
    parts.calls.reverse();
    let restored = MessageGraph::try_from(parts.clone())?;
    assert_eq!(restored, graph);
    assert_eq!(restored.call_metrics(), graph.call_metrics());
    assert_eq!(restored.thread("a").unwrap().turns()[0].id(), "first");
    assert!(restored.calls().eq(graph.calls()));
    assert!(restored.clone().into_call("missing").is_none());
    assert_eq!(restored.into_call("a"), graph.call("a"));
    parts.nodes[0].message = Message::user("tampered");
    assert!(matches!(
        MessageGraph::try_from(parts),
        Err(Error::Invalid("message node key mismatch"))
    ));
    Ok(())
}

#[test]
fn changing_the_prefix_keeps_the_same_ids_as_independent_capture() -> Result<()> {
    use mpx_model::Extensions;

    let prefix = Message::system("rule");
    let question = Message::user("question");
    let attachment = |value| {
        let mut message = Message::user("same text");
        message.extensions = Extensions::new().with_wire_field(Protocol::Responses, "score", value);
        message
    };
    let items = [
        vec![prefix.clone(), question.clone()],
        vec![prefix.clone()],
        vec![prefix.clone(), attachment(json!(0.0)), question.clone()],
        vec![prefix.clone(), attachment(json!(-0.0)), question.clone()],
        vec![prefix.clone(), question.clone()],
        vec![],
        vec![prefix, question],
    ];
    let mut graph = MessageGraph::new("session");
    for (i, messages) in items.into_iter().enumerate() {
        let id = i.to_string();
        let call = CallRecord::new(
            &id,
            i as u64,
            ModelRequest::new("test", messages),
            ModelResponse::text("ok"),
        );
        let single = MessageGraph::from_calls("session", [call.clone()])?;
        graph.push_call(call)?;
        assert_eq!(graph.call_path(&id), single.call_path(&id));
        assert_eq!(
            serde_json::to_vec(&graph.call(&id))?,
            serde_json::to_vec(&single.into_call(&id))?
        );
    }
    assert_eq!(graph.nodes().len(), 6);
    Ok(())
}

fn instruction(text: &str) -> Message {
    Message::request_instruction([Block::text(text)])
}

fn developer(text: &str) -> Message {
    Message::text(
        mpx_model::EnumToken::with_text(Role::System, "developer"),
        text,
    )
}

#[test]
fn request_only_instructions_finish_each_call_when_history_is_replayed() -> Result<()> {
    // The graph accepts either position for request-scoped instructions.
    for (first_index, next_index, previous) in [
        (0, 0, None),
        (0, 3, None),
        (1, 3, None),
        (1, 0, Some("resp_1")),
        (1, 3, Some("resp_1")),
    ] {
        let mut first = request(vec![Message::user("A")], None);
        first.messages.insert(first_index, instruction("X"));
        let mut second = request(
            vec![
                Message::user("A"),
                Message::assistant("B"),
                Message::user("C"),
            ],
            previous,
        );
        second.messages.insert(next_index, instruction("Y"));
        let graph = replay_graph(first, second.clone())?;
        assert_eq!(graph.call("second").unwrap().request, second);

        assert_eq!(
            graph.tips().map(Thread::tip_id).collect::<Vec<_>>(),
            ["second"]
        );
        let thread = graph.thread("second").unwrap();
        let tip = thread.tip();
        let (offset, indices) = if next_index == 0 {
            (3, [3, 0])
        } else {
            (2, [2, 3])
        };
        assert_eq!(tip.submitted_from(), offset);
        assert_eq!(
            tip.input().map(|(index, _)| index).collect::<Vec<_>>(),
            indices
        );
        let expected = ["A", "X", "B", "C", "Y", "D"];
        let messages = thread.messages();
        let steps = thread.steps();
        assert_eq!(messages.len(), expected.len());
        assert_eq!(steps.len(), expected.len());
        for ((message, step), text) in messages.into_iter().zip(steps).zip(expected) {
            let block = Block::text(text);
            assert_eq!(message.content.as_slice(), std::slice::from_ref(&block));
            assert_eq!(step.content, [StepPart::Block(block)]);
        }
    }
    Ok(())
}

#[test]
fn responses_output_replayed_as_separate_items_links_to_one_reply() -> Result<()> {
    use mpx_model::{ReasoningBlock, ReasoningSeal};

    let reasoning = ReasoningBlock::omitted()
        .with_seal(ReasoningSeal::new(Protocol::Responses, "opaque"))
        .unwrap();
    for items in [
        [Block::Reasoning(reasoning), Block::text("answer")],
        [Block::text("first"), Block::text("second")],
    ] {
        let reply = ModelResponse::builder()
            .id("response")
            .model("model")
            .protocol(Protocol::Responses)
            .content(items.clone())
            .build();
        let first = record(
            "first",
            1,
            request(vec![Message::user("question")], None),
            CallOutcome::complete(reply),
        );
        for previous in [None, Some("response")] {
            let mut input = vec![Message::user("question")];
            input.extend(
                items
                    .clone()
                    .map(|item| Message::new(Role::Assistant, [item])),
            );
            input.push(Message::user("next"));
            let second = record(
                "second",
                2,
                request(input, previous),
                CallOutcome::complete(response("next", "done")),
            );
            let graph = MessageGraph::from_calls("session", [first.clone(), second.clone()])?;
            let thread = graph.thread("second").unwrap();
            assert_eq!(thread.root().id(), "first");
            assert_eq!(thread.tip().submitted_from(), 3);
            assert_eq!(thread.steps().len(), 4);
            assert_eq!(thread.tip().to_record(), second);
            assert_eq!(graph.tips().len(), 1);
        }
    }
    Ok(())
}

#[test]
fn changing_a_responses_message_id_does_not_keep_a_retried_failure() -> Result<()> {
    use mpx_model::{ApiError, ApiErrorKind};

    let with_id = |id: &str, body: &str| {
        let mut message = Message::user(body);
        message.protocol = Some(Protocol::Responses);
        message
            .extensions
            .insert_wire_field(Protocol::Responses, "id", id);
        request(vec![message], None)
    };
    let failed = |id, n, body| {
        record(
            id,
            n,
            with_id(id, body),
            CallOutcome::Error {
                error: ApiError::new(ApiErrorKind::BadResponse, "unavailable"),
            },
        )
    };
    for retry in [
        with_id("second", "question"),
        request(vec![Message::user("question")], None),
    ] {
        let mut calls = [
            failed("different", 1, "other"),
            failed("first", 2, "question"),
            record(
                "retry",
                3,
                retry,
                CallOutcome::complete(response("answer", "done")),
            ),
        ];
        for call in &mut calls {
            call.thread = Some(ThreadMetadata::new("main"));
        }
        let graph = MessageGraph::from_calls("session", calls.clone())?;
        assert_eq!(
            graph.tips().map(Thread::tip_id).collect::<Vec<_>>(),
            ["retry", "different"]
        );
        for call in calls {
            assert_eq!(graph.call(&call.id), Some(call));
        }
    }
    Ok(())
}

#[test]
fn replay_preserves_the_difference_between_system_and_developer() -> Result<()> {
    let first = request(vec![developer("rules")], None);
    let second = request(
        vec![
            Message::system("rules"),
            Message::assistant("B"),
            Message::user("new"),
        ],
        None,
    );
    assert_eq!(replay_graph(first, second)?.tips().len(), 2);
    Ok(())
}

#[test]
fn changed_developer_input_still_prevents_a_replay_match() -> Result<()> {
    let first = request(
        vec![developer("Policy A"), Message::user("A"), instruction("X")],
        None,
    );
    let second = request(
        vec![
            developer("Policy B"),
            Message::user("A"),
            Message::assistant("B"),
            Message::user("C"),
            instruction("Y"),
        ],
        None,
    );
    let graph = replay_graph(first, second)?;
    assert_eq!(graph.thread("second").unwrap().root().id(), "second");
    Ok(())
}

fn replay_graph(first: ModelRequest, second: ModelRequest) -> Result<MessageGraph> {
    let before = record(
        "first",
        1,
        first,
        CallOutcome::complete(response("resp_1", "B")),
    );
    let after = record(
        "second",
        2,
        second,
        CallOutcome::complete(response("resp_2", "D")),
    );
    MessageGraph::from_calls("conversation", [before, after])
}

#[test]
fn batch_capture_preserves_signed_zero() -> Result<()> {
    let capture = |id, sequence, value| {
        let message = Message::builder()
            .role(Role::User)
            .content(vec![Block::Json(mpx_model::JsonBlock {
                value,
                extensions: mpx_model::Extensions::new(),
            })])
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
    let mut incremental = MessageGraph::new("conversation");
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
    let shared_request = ModelRequest::new("model", [Message::user("shared")]);
    let calls = ["left", "right"].map(|id| {
        record(
            id,
            1,
            shared_request.clone(),
            CallOutcome::complete(response(id, id)),
        )
    });
    let snapshot = MessageGraph::from_calls("conversation", calls.iter().rev().cloned())?;
    let restored = MessageGraph::from_parts(
        snapshot.session(),
        snapshot.nodes().cloned(),
        snapshot.call_paths().cloned(),
        [],
    )?;

    assert_eq!(restored.calls().collect::<Vec<_>>(), calls);
    assert_eq!(restored.nodes().len(), 1);
    let left = restored.submitted_nodes("left").unwrap();
    let right = restored.submitted_node("right", 0).unwrap();
    assert!(std::ptr::eq(left[0], right));
    assert_eq!(restored.node(&right.id), Some(right));
    assert!(restored.submitted_node("left", 1).is_none());
    assert!(restored.submitted_nodes("missing").is_none());
    Ok(())
}

#[test]
fn restoring_paths_rejects_duplicate_calls_and_inconsistent_lengths() {
    let mut path = CallPath {
        envelope: record(
            "call",
            1,
            request(vec![], None),
            CallOutcome::interrupted(None),
        ),
        tip: None,
        length: 0,
    };
    assert!(matches!(
        MessageGraph::from_parts("session", [], [path.clone(), path.clone()], []),
        Err(Error::Invalid("duplicate call ID"))
    ));
    path.length = 1;
    assert!(matches!(
        MessageGraph::from_parts("session", [], [path], []),
        Err(Error::Invalid("call path length mismatch"))
    ));
}

#[test]
fn call_serde_retains_request_flags_and_partial_outcomes() {
    let mut request = ModelRequest::new("model", [Message::user("hello")]);
    request.protocol = Some(Protocol::ChatCompletions);
    request.stream = true;
    request.sampling.max_output_tokens = Some(42);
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
    let mut snapshot = MessageGraph::new("conversation");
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
    let mut transcript = MessageGraph::new("conversation");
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
            .content(vec![Block::Json(mpx_model::JsonBlock {
                value,
                extensions: mpx_model::Extensions::new(),
            })])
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
    let mut request = ModelRequest::new("model", messages);
    request.previous_response_id = previous.map(Into::into);
    request
}

fn response(id: &str, text: &str) -> ModelResponse {
    ModelResponse::builder()
        .id(id)
        .model("model")
        .content(vec![Block::text(text)])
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
    reply.content = vec![Block::tool_call("tool", "Read", "{}")];
    record(
        id,
        seq,
        request(vec![Message::text(Role::User, "run")], None),
        CallOutcome::complete(reply),
    )
}

#[test]
fn trace_ids_use_fixed_width_hex() {
    use mpx_graph::TraceContext;
    let mut wire = json!({
        "trace_id": "07070707070707070707070707070707",
        "span_id": "0000000000000000",
        "flags": 0
    });
    let trace: TraceContext = serde_json::from_value(wire.clone()).unwrap();
    assert_eq!(serde_json::to_value(trace).unwrap(), wire);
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
    let mut graph = MessageGraph::new("test");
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
    let mut graph = MessageGraph::new("conv");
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
    let mut graph = MessageGraph::new("test");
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
    let usage = mpx_model::Usage::builder()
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

    let mut graph = MessageGraph::new("test");
    assert_eq!(graph.tips().len(), 0);
    graph.push_event(Event::annotation(
        "membership",
        10,
        Locator::Call { call: "a".into() },
        Fact::TurnMembership("turn-1".into()),
    )?)?;
    assert_eq!(graph.unresolved_events().len(), 1);

    graph.push_call(runtime_call("a", 1))?;
    assert_eq!(graph.tips().map(Thread::tip_id).collect::<Vec<_>>(), ["a"]);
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
fn replacing_external_metrics_leaves_captured_evidence_unchanged() -> Result<()> {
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
