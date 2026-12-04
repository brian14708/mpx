//! Contract tests for the in-memory conversation graph.

use bytes::Bytes;
use mpx_protocol::{
    ApiError, ApiErrorKind, ContentBlock, Continuation, Message, ModelRequest, ModelResponse, Role,
    StopReason, Translator,
};
use mpx_store::{
    AtifMode, CallOutcome, CallRecord, CallTokens, CompactCall, Conversation, ConversationKey,
    Error, ReadLimits,
    conversation::{Call, ConversationError, ConversationGraph},
};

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

fn insert_call(snapshot: &mut Conversation, record: CallRecord) -> mpx_store::Result<()> {
    let (call, nodes) = CompactCall::split(record)?;
    snapshot.calls.insert(call.header.id.clone(), call);
    snapshot
        .nodes
        .extend(nodes.into_iter().map(|node| (node.id.clone(), node)));
    Ok(())
}

#[test]
fn incremental_and_restored_graphs_recover_branched_requests() {
    let user = Message::text(Role::User, "weather");
    let initial = request(vec![user.clone()], None);
    let tool = ContentBlock::tool_call("tool_1", "weather", r#"{ "city": "Oakland" }"#);
    let reply = Message::builder()
        .role(Role::Assistant)
        .content(vec![tool])
        .build();
    let first = record(
        "first",
        1,
        initial.clone(),
        CallOutcome::Complete {
            response: response("resp_1", "upstream projection"),
            reply: Some(reply.clone()),
        },
    );
    let resample = record(
        "resample",
        2,
        initial,
        CallOutcome::complete(response("resp_2", "clear")),
    );
    let result = Message::builder()
        .role(Role::Tool)
        .content(vec![ContentBlock::ToolResult {
            call_id: "tool_1".into(),
            name: Some("weather".to_owned()),
            content: vec![ContentBlock::text("raining")],
            discovered_tools: None,
            is_error: false,
            extra: None,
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

    let mut live = ConversationGraph::new();
    assert!(live.record(final_call.clone()).unwrap());
    assert_eq!(
        live.history("final")
            .unwrap()
            .external_parent
            .unwrap()
            .as_str(),
        "resp_1"
    );
    for call in [&first, &resample, &inline] {
        assert!(live.record(call.clone()).unwrap());
    }
    assert!(!live.record(inline.clone()).unwrap());

    let restored =
        ConversationGraph::from_records([inline.clone(), final_call, resample, first, inline])
            .unwrap();
    assert_eq!(live.nodes(), restored.nodes());
    assert!(live.calls().eq(restored.calls()));
    assert_eq!(live.request("final"), Some(&continued));
    let first = live.call("first").unwrap();
    let resample = live.call("resample").unwrap();
    let continued = live.call("final").unwrap();
    let inline = live.call("inline").unwrap();
    assert_eq!(first.input, resample.input);
    assert_ne!(first.output, resample.output);
    assert_eq!(continued.output, inline.output);
    assert_ne!(continued.record.request, inline.record.request);
    let history = live.history("final").unwrap();
    assert!(history.external_parent.is_none());
    assert_eq!(history.messages.len(), 3);
    let link = live
        .tool_call_for_result(history.messages[2].id, 0)
        .unwrap();
    assert_eq!(Some(link.message), first.output);

    let serialized = serde_json::to_vec(&live).unwrap();
    let round_trip: ConversationGraph = serde_json::from_slice(&serialized).unwrap();
    assert_eq!(live.nodes(), round_trip.nodes());
    assert!(live.calls().eq(round_trip.calls()));
    let round_trip_call: Call =
        serde_json::from_value(serde_json::to_value(inline).unwrap()).unwrap();
    assert_eq!(&round_trip_call, inline);
}

#[test]
fn ambiguous_and_cyclic_response_references_stay_external() {
    let mut graph = ConversationGraph::new();
    let initial = request(vec![Message::text(Role::User, "hello")], None);
    graph
        .record(record(
            "first",
            1,
            initial.clone(),
            CallOutcome::complete(response("shared", "one")),
        ))
        .unwrap();
    graph
        .record(record(
            "follow",
            2,
            request(vec![], Some("shared")),
            CallOutcome::complete(response("followed", "three")),
        ))
        .unwrap();
    assert!(graph.history("follow").unwrap().external_parent.is_none());
    graph
        .record(record(
            "collision",
            3,
            initial,
            CallOutcome::complete(response("shared", "two")),
        ))
        .unwrap();
    assert_eq!(
        graph
            .history("follow")
            .unwrap()
            .external_parent
            .unwrap()
            .as_str(),
        "shared"
    );

    let cycle = ConversationGraph::from_records([
        record(
            "left",
            1,
            request(vec![], Some("right")),
            CallOutcome::complete(response("left", "1")),
        ),
        record(
            "right",
            2,
            request(vec![], Some("left")),
            CallOutcome::complete(response("right", "2")),
        ),
    ])
    .unwrap();
    assert_eq!(
        cycle
            .history("left")
            .unwrap()
            .external_parent
            .unwrap()
            .as_str(),
        "right"
    );
    assert_eq!(
        cycle
            .history("right")
            .unwrap()
            .external_parent
            .unwrap()
            .as_str(),
        "left"
    );
}

#[test]
fn reversible_atif_counts_rows_outside_the_selected_branch() -> mpx_store::Result<()> {
    let mut snapshot = Conversation::new(ConversationKey {
        owner: "owner".into(),
        conversation: "conversation".into(),
    });
    for id in ["first", "second"] {
        let record = record(
            id,
            0,
            request(vec![Message::text(Role::User, id)], None),
            CallOutcome::complete(response(id, "reply")),
        );
        insert_call(&mut snapshot, record)?;
    }
    let limits = ReadLimits {
        rows: 3,
        ..ReadLimits::default()
    };
    snapshot.atif_with_limits("first", AtifMode::Branch, limits)?;
    assert!(matches!(
        snapshot.atif_with_limits("first", AtifMode::Reversible, limits),
        Err(Error::Limit("conversation rows"))
    ));
    Ok(())
}

#[test]
fn atif_trajectories_reuse_the_deepest_replayed_reply() -> mpx_store::Result<()> {
    let mut snapshot = Conversation::new(ConversationKey {
        owner: "owner".into(),
        conversation: "conversation".into(),
    });
    let question = |text| Message::text(Role::User, text);
    let answer = |text| Message::text(Role::Assistant, text);
    let history = [
        question("q1"),
        answer("a1"),
        question("q2"),
        answer("a2"),
        question("q3"),
    ];
    let fork = [question("q1"), answer("a1"), question("fork question")];
    for (sequence, id, messages, previous, reply) in [
        (0, "first", &history[..1], None, "a1"),
        (1, "second", &history[..3], None, "a2"),
        (2, "third", &history[..], None, "a3"),
        (3, "fork", &fork[..], Some("first"), "fork answer"),
    ] {
        insert_call(
            &mut snapshot,
            record(
                id,
                sequence,
                request(messages.to_vec(), previous),
                CallOutcome::complete(response(id, reply)),
            ),
        )?;
    }
    let mut trajectories = Vec::new();
    snapshot.visit_atif_trajectories(ReadLimits::default(), |document| {
        trajectories.push(document);
        Ok(())
    })?;
    let actual: Vec<_> = trajectories
        .iter()
        .map(|document| {
            let id = document["trajectory_id"].as_str().unwrap();
            let messages: Vec<_> = document["steps"]
                .as_array()
                .unwrap()
                .iter()
                .map(|step| step["message"].as_str().unwrap())
                .collect();
            (id, messages)
        })
        .collect();
    assert_eq!(
        actual,
        [
            ("fork", vec!["q1", "a1", "fork question", "fork answer"]),
            ("third", vec!["q1", "a1", "q2", "a2", "q3", "a3"]),
        ]
    );
    snapshot.calls.get_mut("second").unwrap().header.length -= 1;
    assert!(matches!(
        snapshot.atif_trajectories(ReadLimits::default()),
        Err(Error::Invalid("message path length"))
    ));
    Ok(())
}

#[test]
fn selecting_a_branch_rejects_mismatched_call_keys() -> mpx_store::Result<()> {
    let mut snapshot = Conversation::new(ConversationKey {
        owner: "owner".into(),
        conversation: "conversation".into(),
    });
    let (call, _) = CompactCall::split(record(
        "call",
        0,
        request(vec![], None),
        CallOutcome::complete(response("response", "reply")),
    ))?;
    snapshot.calls.insert("wrong-key".into(), call);
    assert!(matches!(
        snapshot.select_branch("call"),
        Err(Error::Invalid(_))
    ));
    Ok(())
}

#[test]
fn call_serde_retains_decoded_request_flags_and_partial_outcomes() {
    let wire = ::http::Request::post("/v1/chat/completions").body(Bytes::from_static(
        br#"{"model":"model","messages":[{"role":"user","content":"hello"}],"max_completion_tokens":42,"stream":true,"stream_options":{"include_usage":true}}"#,
    )).unwrap();
    let request = Translator::default()
        .decode_request(wire)
        .unwrap()
        .into_body();
    let mut partial = response("partial", "part");
    partial.stop_reason = StopReason::Incomplete;
    let mut partial = record(
        "same",
        1,
        request.clone(),
        CallOutcome::Interrupted {
            partial: Some(partial),
            error: None,
        },
    );
    partial.tokens = Some(
        CallTokens::builder()
            .prompt_ids(vec![11, 12])
            .sampled_ids(vec![21])
            .prompt_message_indices(vec![None, Some(0)])
            .sampled_block_indices(vec![Some(0)])
            .build(),
    );
    let serialized = serde_json::to_string(&partial).unwrap();
    let decoded: CallRecord = serde_json::from_str(&serialized).unwrap();
    assert_eq!(decoded, partial);
    let mut graph = ConversationGraph::from_records([decoded]).unwrap();
    assert_eq!(graph.request("same"), Some(&request));
    assert!(graph.call("same").unwrap().output.is_none());
    let error = record(
        "same",
        2,
        request,
        CallOutcome::Error {
            error: ApiError::new(ApiErrorKind::Upstream, "failed"),
        },
    );
    assert!(matches!(
        graph.record(error.clone()),
        Err(ConversationError::ConflictingCall { .. })
    ));
    assert_eq!(graph.call("same").unwrap().record, partial);
    assert!(ConversationGraph::from_records([partial, error]).is_err());
}
