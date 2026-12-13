//! Contracts for the message graph.

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use mpx_graph::{
    CallOutcome, CallRecord, Error, MessageGraph, Result, StepPart, Thread, ThreadMetadata,
    ThreadRole,
    snapshot::{CallPath, MessageNode, Snapshot},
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
            is_error: false,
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

    let mut snapshot = Snapshot::empty("conversation");
    snapshot.push(final_call)?;
    assert_eq!(
        MessageGraph::from_snapshot(snapshot.clone())
            .thread("final")
            .unwrap()
            .external_parent(),
        Some("resp_1")
    );
    for call in [first, inline] {
        snapshot.push(call)?;
    }
    assert_eq!(snapshot.call("final").unwrap().request, continued);
    let graph = MessageGraph::from_snapshot(snapshot);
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
        let snapshot = Snapshot::from_calls(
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
        let restored = Snapshot::new(
            "conversation",
            snapshot.nodes().cloned(),
            snapshot.calls().cloned(),
        )?;
        assert_eq!(restored.call("second").unwrap().request, second);

        let graph = MessageGraph::from_snapshot(restored);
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
    let snapshot = Snapshot::from_calls(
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
    let graph = MessageGraph::from_snapshot(snapshot);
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
    let batch = Snapshot::from_calls("conversation", calls.clone())?;
    let mut incremental = Snapshot::empty("conversation");
    for call in calls {
        let expected = serde_json::to_vec(&call)?;
        let recovered = batch.call(&call.id).unwrap();
        assert_eq!(serde_json::to_vec(&recovered)?, expected);
        incremental.push(call)?;
    }
    assert_eq!(batch.nodes().len(), 2);
    assert_eq!(batch, incremental);
    Ok(())
}

#[test]
fn restoring_compact_paths_preserves_shared_nodes() -> Result<()> {
    let mut snapshot = Snapshot::empty("conversation");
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
        snapshot.push(call.clone())?;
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
    let snapshot = Snapshot::from_calls(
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

fn rebuild_paths(snapshot: &Snapshot, mut edit: impl FnMut(&mut CallPath)) -> Result<Snapshot> {
    let nodes = snapshot.nodes().cloned();
    let calls = snapshot.calls().cloned().map(|mut path| {
        edit(&mut path);
        path
    });
    Snapshot::new(snapshot.session(), nodes, calls)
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
        Snapshot::new("conversation", [], [call.clone(), call]),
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
    let mut snapshot = Snapshot::empty("conversation");
    snapshot.push(decoded).unwrap();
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
    let mut transcript = Snapshot::empty("conversation");
    transcript.push(first.clone())?;
    assert!(matches!(
        transcript.push(capture("first", "duplicate")),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        transcript.push(capture("", "empty ID")),
        Err(Error::Invalid(_))
    ));
    let mut invalid = codex_observation("thread", None);
    invalid.role = ThreadRole::Delegated { parent: " ".into() };
    assert!(matches!(
        transcript.push(with_thread(capture("retry", "rejected"), invalid)),
        Err(Error::Invalid(_))
    ));

    let retry = with_thread(
        capture("retry", "accepted after retry"),
        codex_observation("thread", None),
    );
    transcript.push(retry.clone())?;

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
        let build = |messages| Snapshot::from_calls("conversation", [record(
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
