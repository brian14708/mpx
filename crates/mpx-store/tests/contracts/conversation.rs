//! Contract tests for the in-memory conversation graph.

use std::collections::BTreeMap;

use bytes::Bytes;
use mpx_protocol::{
    ApiError, ApiErrorKind, CacheWrite, ContentBlock, Continuation, MediaSource, Message,
    ModelRequest, ModelResponse, Role, StopReason, Translator, Usage,
};
use mpx_store::{
    AtifMode, CallOutcome, CallRecord, CallTokens, CompactCall, Conversation, ConversationKey,
    Error, HttpHeader, ReadLimits, agents,
    conversation::{Call, ConversationError, ConversationGraph},
};
use serde_json::json;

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
fn atif_reports_only_known_token_counts_and_totals() -> mpx_store::Result<()> {
    let mut snapshot = Conversation::new(ConversationKey {
        owner: "owner".into(),
        conversation: "conversation".into(),
    });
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
        insert_call(
            &mut snapshot,
            record(
                id,
                sequence,
                request(vec![], previous),
                CallOutcome::complete(response),
            ),
        )?;
    }
    let reported = snapshot.atif("cached", AtifMode::Branch)?;
    assert_eq!(
        reported["steps"][0]["metrics"],
        json!({"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0})
    );
    assert_eq!(
        reported["steps"][1]["metrics"],
        json!({"prompt_tokens": 15, "completion_tokens": 2, "cached_tokens": 5, "extra": {"cache_write_input_tokens": 3}})
    );
    assert_eq!(
        reported["final_metrics"],
        json!({"total_steps": 2, "total_prompt_tokens": 15, "total_completion_tokens": 2, "total_cached_tokens": 5})
    );

    let output_only = snapshot.atif("output-only", AtifMode::Branch)?;
    assert_eq!(
        output_only["steps"][2]["metrics"],
        json!({"completion_tokens": 3})
    );
    assert_eq!(
        output_only["final_metrics"],
        json!({"total_steps": 3, "total_completion_tokens": 5})
    );

    let trajectories = snapshot.atif_trajectories(ReadLimits::default())?;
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
fn atif_preserves_outcomes_without_inventing_failed_replies() -> mpx_store::Result<()> {
    let mut snapshot = Conversation::new(ConversationKey {
        owner: "owner".into(),
        conversation: "conversation".into(),
    });
    let error = ApiError::builder()
        .kind(ApiErrorKind::RateLimit)
        .message("Rate limited")
        .code("quota")
        .status(429)
        .build();
    let mut partial = response("partial", "until disconnect");
    partial.stop_reason = StopReason::Incomplete;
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
        insert_call(
            &mut snapshot,
            record(id, sequence, request(vec![], None), outcome),
        )?;
    }
    let failed = snapshot.atif("failed", AtifMode::Branch)?;
    assert_eq!(
        failed["steps"],
        json!([{"step_id": 1, "source": "system", "message": "", "extra": {"mpx": {"empty_projection": true}}}])
    );
    assert_eq!(failed["extra"]["mpx"]["omitted_calls"], json!(["failed"]));
    assert_eq!(
        failed["extra"]["mpx"]["call_failures"],
        json!([{
            "call_id": "failed", "outcome": "error", "error": {"kind": "rate_limit", "code": "quota", "status": 429},
        }])
    );
    let interrupted = snapshot.atif("interrupted", AtifMode::Branch)?;
    assert_eq!(
        interrupted["extra"]["mpx"]["call_failures"],
        json!([{"call_id": "interrupted", "outcome": "interrupted"}])
    );
    let partial = snapshot.atif("partial", AtifMode::Branch)?;
    assert_eq!(partial["steps"][0]["message"], "until disconnect");
    assert_eq!(
        partial["steps"][0]["extra"]["mpx"],
        json!({
            "call_id": "partial", "outcome": "interrupted", "stop_reason": "incomplete",
            "error": {"kind": "rate_limit", "code": "quota", "status": 429},
        })
    );
    Ok(())
}

#[test]
fn atif_preserves_repeated_media_and_reports_omissions() -> mpx_store::Result<()> {
    let image = |source| ContentBlock::Image {
        source,
        detail: None,
        extra: None,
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
    let mut snapshot = Conversation::new(ConversationKey {
        owner: "owner".into(),
        conversation: "conversation".into(),
    });
    insert_call(
        &mut snapshot,
        record(
            "main",
            1,
            request(vec![message], None),
            CallOutcome::complete(response("main", "reply")),
        ),
    )?;
    let documents = snapshot.atif_trajectories(ReadLimits::default())?;
    let document = &documents[0];
    assert_eq!(document["extra"]["mpx"]["omitted_content"], 3);
    assert_eq!(
        document["extra"]["mpx"]["omitted_media"],
        json!({"image": {
            "invalid_base64": 1, "provider_file_reference": 1, "unsupported_media_type": 1,
        }})
    );
    let parts = document["steps"][0]["message"].as_array().unwrap();
    assert_eq!(parts.len(), 3);
    assert_eq!(parts[1], parts[2]);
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

fn launch_messages(
    id: &str,
    name: &str,
    arguments: &serde_json::Value,
    is_error: bool,
) -> [Message; 2] {
    [
        Message::builder()
            .role(Role::Assistant)
            .content(vec![ContentBlock::tool_call(
                id,
                name,
                arguments.to_string(),
            )])
            .build(),
        Message::builder()
            .role(Role::Tool)
            .content(vec![ContentBlock::ToolResult {
                call_id: id.into(),
                name: Some(name.into()),
                content: vec![ContentBlock::text("result")],
                discovered_tools: None,
                is_error,
                extra: None,
            }])
            .build(),
    ]
}

#[test]
fn atif_embeds_nested_agents_on_the_launch_branch() -> mpx_store::Result<()> {
    let launch = |prompt: &str, id: &str, name: &str, is_error| {
        launch_messages(
            id,
            name,
            &serde_json::json!({"prompt": prompt, "description": prompt}),
            is_error,
        )
    };
    let mut snapshot = Conversation::new(ConversationKey {
        owner: "owner".into(),
        conversation: "conversation".into(),
    });
    let message = |text| Message::text(Role::User, text);
    for (sequence, id, messages) in [
        (
            1,
            "parent-launch",
            std::iter::once(message("main"))
                .chain(launch("unrelated tool", "reused", "check", true))
                .chain(launch("worker", "reused", "Agent", false))
                .collect(),
        ),
        (
            2,
            "parent-latest",
            std::iter::once(message("main"))
                .chain(launch("unobserved worker", "reused", "Agent", false))
                .collect(),
        ),
        (
            3,
            "worker-launch",
            std::iter::once(message("worker"))
                .chain(launch("nested", "reused", "Agent", false))
                .collect(),
        ),
        (
            4,
            "worker-latest",
            vec![message("worker"), message("another branch")],
        ),
        (5, "nested", vec![message("nested")]),
    ] {
        insert_call(
            &mut snapshot,
            record(
                id,
                sequence,
                request(messages, None),
                CallOutcome::complete(response(id, "reply")),
            ),
        )?;
    }
    let documents = snapshot.atif_trajectories(ReadLimits::default())?;
    assert_eq!(documents.len(), 2);
    assert_eq!(documents[0]["trajectory_id"], "parent-latest");
    assert!(documents[0].get("subagent_trajectories").is_none());
    let parent = &documents[1];
    assert_eq!(parent["trajectory_id"], "parent-launch");
    let workers = parent["subagent_trajectories"].as_array().unwrap();
    assert_eq!(workers.len(), 2);
    let refs = parent
        .pointer("/steps/2/observation/results/0/subagent_trajectory_ref")
        .unwrap();
    for (worker, id) in workers.iter().zip(["worker-latest", "worker-launch"]) {
        assert_eq!(worker["trajectory_id"], id);
        assert_eq!(worker["extra"]["mpx"]["agent_label"], "worker");
    }
    assert_eq!(refs[0]["trajectory_id"], workers[0]["trajectory_id"]);
    assert_eq!(refs[1]["trajectory_id"], workers[1]["trajectory_id"]);
    assert_eq!(
        parent.pointer("/steps/2/observation/results/0/source_call_id"),
        parent.pointer("/steps/2/tool_calls/0/tool_call_id"),
    );
    assert!(workers[0].get("subagent_trajectories").is_none());
    let nested = &workers[1]["subagent_trajectories"][0];
    assert_eq!(nested["trajectory_id"], "nested");
    assert_eq!(nested["steps"][0]["step_id"], 1);
    assert_eq!(
        workers[1]
            .pointer("/steps/1/observation/results/0/subagent_trajectory_ref/0/trajectory_id"),
        nested.get("trajectory_id"),
    );
    Ok(())
}

fn codex_headers(thread: &str, parent: Option<&str>) -> Vec<HttpHeader> {
    let mut headers = vec![HttpHeader {
        name: "x-codex-turn-metadata".into(),
        value: serde_json::json!({
            "thread_id": thread,
            "thread_source": if parent.is_none() { "user" } else { "subagent" },
        })
        .to_string(),
    }];
    if let Some(parent) = parent {
        headers.push(HttpHeader {
            name: "x-codex-parent-thread-id".into(),
            value: parent.into(),
        });
    }
    headers
}

fn trajectories_with_headers(
    snapshot: &Conversation,
    headers: &BTreeMap<String, Vec<HttpHeader>>,
) -> mpx_store::Result<Vec<serde_json::Value>> {
    let mut documents = Vec::new();
    snapshot.visit_atif_trajectories_with_headers(ReadLimits::default(), headers, |document| {
        documents.push(document);
        Ok(())
    })?;
    Ok(documents)
}

#[test]
fn combines_thread_metadata_with_launches_across_tool_formats() -> mpx_store::Result<()> {
    let mut snapshot = Conversation::new(ConversationKey {
        owner: "owner".into(),
        conversation: "conversation".into(),
    });
    let launches = [
        (
            "worker-a",
            "subagent",
            serde_json::json!({"prompt": "worker-a", "agent": "explore"}),
        ),
        (
            "worker-b",
            "task",
            serde_json::json!({"prompt": "worker-b", "subagent_type": "explore"}),
        ),
        (
            "worker-c",
            "spawn_agent",
            serde_json::json!({"message": "worker-c", "task_name": "Check"}),
        ),
        (
            "ordinary-task",
            "task",
            serde_json::json!({"prompt": "ordinary-task"}),
        ),
    ];
    let messages = std::iter::once(Message::text(Role::User, "Coordinate work"))
        .chain(
            launches
                .iter()
                .flat_map(|(id, name, args)| launch_messages(id, name, args, false)),
        )
        .collect();
    let histories = std::iter::once(("main", messages)).chain(
        [
            "worker-a",
            "worker-b",
            "worker-c",
            "ordinary-task",
            "explicit",
        ]
        .into_iter()
        .map(|id| (id, vec![Message::text(Role::User, id)])),
    );
    for (sequence, (id, messages)) in (0..).zip(histories) {
        insert_call(
            &mut snapshot,
            record(
                id,
                sequence,
                request(messages, None),
                CallOutcome::complete(response(id, "reply")),
            ),
        )?;
    }
    let headers = BTreeMap::from([
        ("main".into(), codex_headers("conversation", None)),
        (
            "explicit".into(),
            codex_headers("explicit", Some("conversation")),
        ),
    ]);
    let graph = agents::resolve(
        &snapshot.key,
        snapshot.calls.values().map(|call| &call.header),
        &snapshot.nodes,
        &headers,
    );
    assert_eq!(
        graph.default_call().map(|call| call.id.as_str()),
        Some("main")
    );
    assert!(graph.agent_for_call("ordinary-task").is_none());
    for id in ["worker-a", "worker-b", "worker-c", "explicit"] {
        assert_eq!(
            graph.root_agent(graph.agent_for_call(id).unwrap()),
            graph.main()
        );
    }
    let roots = trajectories_with_headers(&snapshot, &headers)?;
    assert_eq!(roots.len(), 2);
    let main = &roots[1];
    assert_eq!(main["trajectory_id"], "main");
    assert_eq!(main["subagent_trajectories"].as_array().unwrap().len(), 4);
    let references: Vec<_> = main["steps"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|step| {
            step.pointer("/observation/results/0/subagent_trajectory_ref/0/trajectory_id")?
                .as_str()
        })
        .collect();
    assert_eq!(references, ["worker-a", "worker-b", "worker-c"]);
    Ok(())
}

#[test]
fn claude_forked_skill_links_to_the_main_history_that_records_the_launch() -> mpx_store::Result<()>
{
    let mut snapshot = Conversation::new(ConversationKey {
        owner: "owner".into(),
        conversation: "conversation".into(),
    });
    let launch = concat!(
        "<local-command-stdout>Running in the background as @review</local-command-stdout>\n",
        r#"<forked-skill-launch>{"agentId":"worker","skillName":"review"}</forked-skill-launch>"#,
    );
    let prompt = Message::text(Role::User, "/review");
    let worker = Message::text(Role::User, "Review the changes");
    let classifier = Message::text(Role::User, format!("<transcript>{launch}</transcript>"));
    let reply = "Reply";
    let mut headers = BTreeMap::new();
    for (i, (id, messages, agent_id)) in [
        ("title", vec![Message::text(Role::User, "Title")], None),
        ("worker-start", vec![worker.clone()], Some("worker")),
        (
            "worker-end",
            vec![
                worker,
                Message::text(Role::Assistant, reply),
                Message::text(Role::User, "Finish the review"),
            ],
            Some("worker"),
        ),
        (
            "main",
            vec![prompt.clone(), Message::text(Role::User, launch)],
            None,
        ),
        ("classifier", vec![classifier], None),
    ]
    .into_iter()
    .enumerate()
    {
        insert_call(
            &mut snapshot,
            record(
                id,
                i as u64,
                request(messages, None),
                CallOutcome::complete(response(id, reply)),
            ),
        )?;
        let mut request_headers = vec![HttpHeader {
            name: "x-claude-code-session-id".into(),
            value: "conversation".into(),
        }];
        if let Some(agent_id) = agent_id {
            request_headers.push(HttpHeader {
                name: "x-claude-code-agent-id".into(),
                value: agent_id.into(),
            });
        }
        headers.insert(id.into(), request_headers);
    }
    let graph = agents::resolve(
        &snapshot.key,
        snapshot.calls.values().map(|call| &call.header),
        &snapshot.nodes,
        &headers,
    );
    assert_eq!(graph.default_call().unwrap().id, "main");
    assert_eq!(graph.agents().len(), 2);
    let worker = graph.agent_for_call("worker-start").unwrap();
    assert_eq!(graph.agent_for_call("worker-end"), Some(worker));
    assert_eq!(graph.root_agent(worker), graph.main());
    assert_eq!(graph.agents()[worker].label.as_deref(), Some("review"));
    assert!(graph.agent_for_call("classifier").is_none());

    insert_call(
        &mut snapshot,
        record(
            "other-main-branch",
            5,
            request(vec![prompt], None),
            CallOutcome::complete(response("other-main-branch", reply)),
        ),
    )?;
    let documents = trajectories_with_headers(&snapshot, &headers)?;
    assert_eq!(documents.len(), 4);
    let main = documents
        .iter()
        .find(|doc| doc["trajectory_id"] == "main")
        .unwrap();
    let children = main["subagent_trajectories"].as_array().unwrap();
    assert_eq!(children.len(), 1);
    assert_eq!(children[0]["trajectory_id"], "worker-end");
    assert_eq!(
        children[0]["extra"]["mpx"]["parent_agent_id"],
        main["extra"]["mpx"]["agent_id"]
    );
    Ok(())
}

fn trajectory_call_ids(trajectory: &serde_json::Value) -> Vec<&str> {
    trajectory["steps"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|step| step.pointer("/extra/mpx/call_id")?.as_str())
        .collect()
}

#[test]
fn atif_restricts_replays_and_response_continuations_to_their_threads() -> mpx_store::Result<()> {
    let mut snapshot = Conversation::new(ConversationKey {
        owner: "owner".into(),
        conversation: "conversation".into(),
    });
    let headers = [
        ("main", "conversation", None),
        ("main-latest", "conversation", None),
        ("worker", "worker", Some("conversation")),
        ("worker-latest", "worker", Some("conversation")),
        ("nested", "nested", Some("worker")),
    ]
    .into_iter()
    .map(|(id, thread, parent)| (id.into(), codex_headers(thread, parent)))
    .collect();
    let history: &[Message] = &[
        Message::text(Role::User, "Question"),
        Message::text(Role::Assistant, "Reply"),
    ];
    for (sequence, (id, messages, previous, reply_id)) in (1..).zip([
        ("main", &history[..1], None, "shared-id"),
        ("worker", history, None, "shared-id"),
        ("main-latest", history, Some("shared-id"), "main-latest"),
        ("worker-latest", history, None, "worker-latest"),
        ("nested", history, Some("main-latest"), "nested"),
        ("unknown", history, None, "unknown"),
        ("ambiguous", history, Some("shared-id"), "ambiguous"),
    ]) {
        insert_call(
            &mut snapshot,
            record(
                id,
                sequence,
                request(messages.to_vec(), previous),
                CallOutcome::complete(response(reply_id, "Reply")),
            ),
        )?;
    }
    let documents = trajectories_with_headers(&snapshot, &headers)?;
    assert_eq!(documents.len(), 3);
    assert_eq!(trajectory_call_ids(&documents[0]), ["ambiguous"]);
    assert_eq!(documents[0]["extra"]["mpx"]["external_parent"], "shared-id");
    assert_eq!(trajectory_call_ids(&documents[1]), ["unknown"]);
    let main = &documents[2];
    assert_eq!(trajectory_call_ids(main), ["main", "main-latest"]);
    let workers = main["subagent_trajectories"].as_array().unwrap();
    assert_eq!(workers.len(), 2);
    assert_eq!(trajectory_call_ids(&workers[0]), ["worker-latest"]);
    assert_eq!(trajectory_call_ids(&workers[1]), ["worker"]);
    let nested = &workers[0]["subagent_trajectories"][0];
    assert_eq!(trajectory_call_ids(nested), ["nested"]);
    assert_eq!(nested["extra"]["mpx"]["external_parent"], "main-latest");
    Ok(())
}

#[test]
fn atif_infers_worker_for_headerless_continuations() -> mpx_store::Result<()> {
    let mut snapshot = Conversation::new(ConversationKey {
        owner: "owner".into(),
        conversation: "conversation".into(),
    });
    let headers = BTreeMap::from([
        ("main".into(), codex_headers("conversation", None)),
        (
            "worker".into(),
            codex_headers("worker", Some("conversation")),
        ),
    ]);
    for (sequence, (id, previous)) in (1..).zip([
        ("main", None),
        ("worker-start", None),
        ("worker", Some("worker-start")),
        ("worker-follow-up", Some("worker")),
        ("worker-end", Some("worker-follow-up")),
    ]) {
        insert_call(
            &mut snapshot,
            record(
                id,
                sequence,
                request(vec![Message::text(Role::User, id)], previous),
                CallOutcome::complete(response(id, "Reply")),
            ),
        )?;
    }

    let documents = trajectories_with_headers(&snapshot, &headers)?;
    assert_eq!(documents.len(), 1);
    assert_eq!(documents[0]["trajectory_id"], "main");
    let workers = documents[0]["subagent_trajectories"].as_array().unwrap();
    assert_eq!(workers.len(), 1);
    let worker = &workers[0];
    assert_eq!(worker["trajectory_id"], "worker-end");
    assert!(worker.pointer("/extra/mpx/external_parent").is_none());
    assert_eq!(
        trajectory_call_ids(worker),
        ["worker-start", "worker", "worker-follow-up", "worker-end"]
    );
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
