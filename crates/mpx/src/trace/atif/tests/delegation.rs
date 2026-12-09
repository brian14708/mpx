use mpx_graph::{
    CallOutcome, MessageGraph, Result, Thread, ThreadLink, ThreadMetadata, classify_call,
    snapshot::Snapshot,
};
use mpx_protocol::{ContentBlock, Message, Role};
use serde_json::{Value, json};

use super::support::{
    atif_branches, codex_observation, record, request, response, trajectory_replies,
    trajectory_reply_texts, with_thread,
};

fn launch_messages(id: &str, name: &str, arguments: &Value, is_error: bool) -> [Message; 2] {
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
fn atif_embeds_nested_agents_on_the_branch_with_a_unique_launch() -> Result<()> {
    let launch = |prompt: &str, id: &str, name: &str, is_error| {
        launch_messages(
            id,
            name,
            &serde_json::json!({"prompt": prompt, "description": prompt}),
            is_error,
        )
    };
    let mut snapshot = Snapshot::empty("conversation");
    let message = |text| Message::text(Role::User, text);
    let worker = launch("worker", "reused", "Agent", false);
    let [mut calls, mut results] = launch("unrelated", "check", "check", true);
    let [worker_call, worker_result] = worker.clone();
    calls.content.extend(worker_call.content);
    results.content.extend(worker_result.content);
    let parent: Vec<_> = std::iter::once(message("main"))
        .chain(launch(
            "earlier use of the same ID",
            "reused",
            "check",
            true,
        ))
        .chain([calls, results])
        .collect();
    let ambiguous = parent.iter().cloned().chain(worker).collect();
    for (sequence, id, messages) in [
        (1, "parent-launch", parent),
        (2, "parent-ambiguous", ambiguous),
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
        snapshot.push(record(
            id,
            sequence,
            request(messages, None),
            CallOutcome::complete(response(id, "reply")),
        ))?;
    }
    let documents = atif_branches(&MessageGraph::from_snapshot(snapshot))?;
    assert_eq!(documents.len(), 2);
    assert_eq!(documents[0]["trajectory_id"], "parent-ambiguous");
    assert!(documents[0].get("subagent_trajectories").is_none());
    let parent = &documents[1];
    assert_eq!(parent["trajectory_id"], "parent-launch");
    let workers = parent["subagent_trajectories"].as_array().unwrap();
    assert_eq!(workers.len(), 2);
    let step = &parent["steps"][2];
    let results = &step["observation"]["results"];
    assert!(results[0].get("subagent_trajectory_ref").is_none());
    let refs = &results[1]["subagent_trajectory_ref"];
    for (worker, id) in workers.iter().zip(["worker-latest", "worker-launch"]) {
        assert_eq!(worker["trajectory_id"], id);
        assert!(worker.get("extra").is_none());
    }
    assert_eq!(refs[0]["trajectory_id"], workers[0]["trajectory_id"]);
    assert_eq!(refs[1]["trajectory_id"], workers[1]["trajectory_id"]);
    assert_eq!(
        results[1]["source_call_id"],
        step["tool_calls"][1]["tool_call_id"],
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

#[test]
fn unidentified_client_pairs_delegation_results_with_calls_on_the_same_path() -> Result<()> {
    let mut snapshot = Snapshot::empty("conversation");
    let root = Message::text(Role::User, "main prompt");
    let capture = |id, sequence, messages| {
        let request = request(messages, None);
        let user_agent = "unrecognized-client/1.0";
        let mut call = record(
            id,
            sequence,
            request,
            CallOutcome::complete(response(id, "reply")),
        );
        assert_eq!(
            classify_call("session", &[("user-agent", user_agent)], Some(&mut call)),
            None
        );
        assert!(call.thread.is_none());
        assert!(call.agent.is_none());
        call.user_agent = Some(user_agent.into());
        call
    };
    for (id, name, prompt, is_error) in [
        ("failed", "Agent", "failed worker", true),
        ("unrelated", "lookup", "unrelated tool", false),
        ("successful", "Agent", "successful worker", false),
    ] {
        let messages = std::iter::once(root.clone())
            .chain(launch_messages(
                "shared",
                name,
                &json!({"prompt":prompt}),
                is_error,
            ))
            .collect();
        snapshot.push(capture(id, 1, messages))?;
    }
    for id in ["failed worker", "successful worker"] {
        snapshot.push(capture(id, 2, vec![Message::text(Role::User, id)]))?;
    }
    let graph = MessageGraph::from_snapshot(snapshot);
    assert_eq!(graph.thread("failed worker")?.and_then(Thread::id), None);
    let worker = graph
        .thread("successful worker")?
        .expect("successful launch identifies the worker");
    let parent = graph
        .thread("successful")?
        .expect("successful launch identifies the parent");
    let link = worker.delegation().expect("worker has a resolved parent");
    assert_eq!(link.parent().id(), parent.id());
    assert_eq!(link.parent().tip(), "successful");
    Ok(())
}

#[test]
fn unanchored_subagent_branch_remains_a_top_level_trajectory() -> Result<()> {
    let mut snapshot = Snapshot::empty("conversation");
    for (sequence, id) in [(1, "main-a"), (2, "main-b"), (3, "worker")] {
        let call = record(
            id,
            sequence,
            request(vec![Message::text(Role::User, id)], None),
            CallOutcome::complete(response(id, "reply")),
        );
        let thread = if id == "worker" {
            codex_observation("worker", Some("conversation"))
        } else {
            codex_observation("conversation", None)
        };
        snapshot.push(with_thread(call, thread))?;
    }

    let documents = atif_branches(&MessageGraph::from_snapshot(snapshot))?;
    let ids: Vec<_> = documents
        .iter()
        .filter_map(|document| document["trajectory_id"].as_str())
        .collect();
    assert_eq!(ids, ["worker", "main-b", "main-a"]);
    Ok(())
}

#[test]
fn thread_metadata_worker_embeds_when_the_parent_has_several_tips() -> Result<()> {
    let mut snapshot = Snapshot::empty("conversation");
    let mut parent = record(
        "parent",
        1,
        request(vec![Message::text(Role::User, "parent prompt")], None),
        CallOutcome::complete(response("launch", "parent answer")),
    );
    parent.thread = Some(codex_observation("conversation", None));
    snapshot.push(parent)?;

    // Two sibling tips on the parent thread: the worker can no longer be
    // tied to a unique parent history by position alone.
    for (sequence, id) in [(2, "parent-left"), (3, "parent-right")] {
        let mut sibling = record(
            id,
            sequence,
            request(Vec::new(), Some("launch")),
            CallOutcome::complete(response(id, id)),
        );
        sibling.thread = Some(codex_observation("conversation", None));
        snapshot.push(sibling)?;
    }

    let child = record(
        "worker",
        4,
        request(vec![Message::text(Role::User, "child task")], None),
        CallOutcome::complete(response("worker-reply", "worker answer")),
    );
    let child = with_thread(child, codex_observation("worker", Some("conversation")));
    snapshot.push(child)?;

    let graph = MessageGraph::from_snapshot(snapshot);
    let worker = graph.thread("worker")?.unwrap();
    let ThreadLink::Delegation { parent, launches } = worker.delegation().unwrap() else {
        panic!("expected delegation link");
    };
    assert_eq!(parent.tip(), "parent-right");
    assert_eq!(launches, []);

    let documents = atif_branches(&graph)?;
    let anchored: Vec<_> = documents
        .iter()
        .filter(|document| document.get("subagent_trajectories").is_some())
        .collect();
    assert_eq!(anchored.len(), 1);
    assert_eq!(anchored[0]["trajectory_id"], "parent-right");
    assert_eq!(
        anchored[0]["subagent_trajectories"][0]["trajectory_id"],
        "worker"
    );
    Ok(())
}

#[test]
fn combines_thread_metadata_with_launches_across_tool_formats() -> Result<()> {
    let mut snapshot = Snapshot::empty("conversation");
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
        let mut call = record(
            id,
            sequence,
            request(messages, None),
            CallOutcome::complete(response(id, "reply")),
        );
        call.thread = match id {
            "main" => Some(codex_observation("conversation", None)),
            "worker-c" | "explicit" => Some(codex_observation(id, Some("conversation"))),
            _ => None,
        };
        snapshot.push(call)?;
    }
    let graph = MessageGraph::from_snapshot(snapshot);
    assert!(
        graph
            .thread("ordinary-task")?
            .and_then(Thread::id)
            .is_none()
    );
    let main = graph.thread("main")?.unwrap();
    for id in ["worker-a", "worker-b", "worker-c", "explicit"] {
        let worker = graph.thread(id)?.unwrap();
        assert_eq!(
            worker.delegation().and_then(|link| link.parent().id()),
            main.id()
        );
    }
    let roots = atif_branches(&graph)?;
    assert_eq!(roots.len(), 2);
    let main = &roots[1];
    assert_eq!(main["trajectory_id"], "main");
    let workers = main["subagent_trajectories"].as_array().unwrap();
    assert_eq!(workers.len(), 4);
    let worker = workers
        .iter()
        .find(|doc| doc["trajectory_id"] == "worker-c")
        .unwrap();
    let direct = crate::trace::atif::at_tip(&graph, "worker-c")?;
    assert_eq!(&direct, worker);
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
fn claude_forked_skill_links_to_the_main_history_that_records_the_launch() -> Result<()> {
    let mut snapshot = Snapshot::empty("conversation");
    let launch = concat!(
        "<local-command-stdout>Running in the background as @review</local-command-stdout>\n",
        r#"<forked-skill-launch>{"agentId":"worker","skillName":"review"}</forked-skill-launch>"#,
    );
    let prompt = Message::text(Role::User, "/review");
    let worker = Message::text(Role::User, "Review the changes");
    let classifier = Message::text(Role::User, format!("<transcript>{launch}</transcript>"));
    let reply = "Reply";
    for (i, (id, messages, agent_id)) in [
        ("title", vec![Message::text(Role::User, "Title")], None),
        (
            "main",
            vec![prompt.clone(), Message::text(Role::User, launch)],
            None,
        ),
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
        ("classifier", vec![classifier], None),
    ]
    .into_iter()
    .enumerate()
    {
        let mut call = record(
            id,
            i as u64,
            request(messages, None),
            CallOutcome::complete(response(id, reply)),
        );
        if let Some(agent_id) = agent_id {
            call.thread = Some(ThreadMetadata::new(format!("claude:{agent_id}")));
        }
        snapshot.push(call)?;
    }
    let graph = MessageGraph::from_snapshot(snapshot.clone());
    let worker = graph.thread("worker-start")?.unwrap();
    let worker_end = graph.thread("worker-end")?.unwrap();
    assert_eq!(worker_end.id(), worker.id());
    assert_eq!(worker_end.label(), worker.label());
    let ThreadLink::Delegation { parent, launches } = worker.delegation().unwrap() else {
        panic!("expected the worker's launch");
    };
    let ThreadLink::Delegation {
        launches: end_launches,
        ..
    } = worker_end.delegation().unwrap()
    else {
        panic!("expected the worker's launch on its continuation");
    };
    assert_eq!(end_launches, launches);
    assert_eq!(parent.id(), graph.thread("main")?.and_then(Thread::id));
    assert_eq!(worker.label(), Some("review"));
    assert!(graph.thread("classifier")?.and_then(Thread::id).is_none());

    snapshot.push(record(
        "other-main-branch",
        5,
        request(vec![prompt], None),
        CallOutcome::complete(response("other-main-branch", reply)),
    ))?;
    let graph = MessageGraph::from_snapshot(snapshot);
    let parent = graph
        .thread("worker-end")?
        .unwrap()
        .delegation()
        .unwrap()
        .parent();
    assert_eq!(parent.tip(), "main");
    assert_eq!(
        parent.tips().map(Thread::tip).collect::<Vec<_>>(),
        ["other-main-branch", "main"]
    );
    let documents = atif_branches(&graph)?;
    assert_eq!(documents.len(), 4);
    let main = documents
        .iter()
        .find(|doc| doc["trajectory_id"] == "main")
        .unwrap();
    let children = main["subagent_trajectories"].as_array().unwrap();
    assert_eq!(children.len(), 1);
    assert_eq!(children[0]["trajectory_id"], "worker-end");
    assert!(children[0].get("extra").is_none());
    Ok(())
}

fn trajectory_reply_models(trajectory: &Value) -> Vec<&str> {
    trajectory_replies(trajectory)
        .map(|step| {
            step["model_name"]
                .as_str()
                .or_else(|| trajectory["agent"]["model_name"].as_str())
                .unwrap()
        })
        .collect()
}

#[test]
fn atif_restricts_replays_and_response_continuations_to_their_threads() -> Result<()> {
    let mut snapshot = Snapshot::empty("conversation");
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
        let mut reply = response(reply_id, "Reply");
        reply.model = id.to_owned();
        let mut call = record(
            id,
            sequence,
            request(messages.to_vec(), previous),
            CallOutcome::complete(reply),
        );
        call.thread = match id {
            "main" | "main-latest" => Some(codex_observation("conversation", None)),
            "worker" | "worker-latest" => Some(codex_observation("worker", Some("conversation"))),
            "nested" => Some(codex_observation("nested", Some("worker"))),
            _ => None,
        };
        snapshot.push(call)?;
    }
    let documents = atif_branches(&MessageGraph::from_snapshot(snapshot))?;
    assert_eq!(documents.len(), 4);
    assert_eq!(trajectory_reply_models(&documents[0]), ["ambiguous"]);
    assert_eq!(trajectory_reply_models(&documents[1]), ["unknown"]);
    let nested = &documents[2];
    assert_eq!(trajectory_reply_models(nested), ["nested"]);
    assert!(nested.get("extra").is_none());
    let main = &documents[3];
    assert_eq!(trajectory_reply_models(main), ["main", "main-latest"]);
    let workers = main["subagent_trajectories"].as_array().unwrap();
    assert_eq!(workers.len(), 2);
    assert_eq!(trajectory_reply_models(&workers[0]), ["worker-latest"]);
    assert_eq!(trajectory_reply_models(&workers[1]), ["worker"]);
    Ok(())
}

#[test]
fn atif_infers_worker_for_headerless_continuations() -> Result<()> {
    let mut snapshot = Snapshot::empty("conversation");
    for (sequence, (id, previous)) in (1..).zip([
        ("main", None),
        ("worker-start", None),
        ("worker", Some("worker-start")),
        ("worker-follow-up", Some("worker")),
        ("worker-end", Some("worker-follow-up")),
    ]) {
        let mut call = record(
            id,
            sequence,
            request(vec![Message::text(Role::User, id)], previous),
            CallOutcome::complete(response(id, id)),
        );
        call.thread = match id {
            "main" => Some(codex_observation("conversation", None)),
            "worker" => Some(codex_observation("worker", Some("conversation"))),
            _ => None,
        };
        snapshot.push(call)?;
    }

    let documents = atif_branches(&MessageGraph::from_snapshot(snapshot))?;
    assert_eq!(documents.len(), 1);
    assert_eq!(documents[0]["trajectory_id"], "main");
    let workers = documents[0]["subagent_trajectories"].as_array().unwrap();
    assert_eq!(workers.len(), 1);
    let worker = &workers[0];
    assert_eq!(worker["trajectory_id"], "worker-end");
    assert!(worker.get("extra").is_none());
    assert_eq!(
        trajectory_reply_texts(worker),
        ["worker-start", "worker", "worker-follow-up", "worker-end"]
    );
    Ok(())
}

#[test]
fn streamed_atif_follows_the_main_branch_to_its_tip() -> Result<()> {
    let mut snapshot = Snapshot::empty("conversation");
    let main = codex_observation("conversation", None);
    let worker = codex_observation("worker", Some("conversation"));
    for (sequence, (id, previous, observation)) in (1..).zip([
        ("parent-call", None, main.clone()),
        ("worker-call", None, worker),
        ("child-call", Some("parent-call"), main),
    ]) {
        snapshot.push(with_thread(
            record(
                id,
                sequence,
                request(vec![], previous),
                CallOutcome::complete(response(id, id)),
            ),
            observation,
        ))?;
    }
    let documents = atif_branches(&MessageGraph::from_snapshot(snapshot))?;
    assert_eq!(documents.len(), 1);
    let document = &documents[0];
    assert_eq!(document["trajectory_id"], "child-call");
    assert_eq!(
        trajectory_reply_texts(document),
        ["parent-call", "child-call"]
    );
    assert_eq!(
        document["subagent_trajectories"][0]["trajectory_id"],
        "worker-call"
    );
    Ok(())
}

#[test]
fn a_late_tool_result_can_confirm_an_earlier_launch_but_a_late_launch_cannot() -> Result<()> {
    let root = Message::text(Role::User, "parent request");
    let [tool, result] =
        launch_messages("spawn", "Agent", &json!({"prompt": "worker prompt"}), false);
    for earlier_reply in [true, false] {
        let parent_response = if earlier_reply {
            Some(CallOutcome::complete(
                mpx_protocol::ModelResponse::builder()
                    .id("parent")
                    .model("model")
                    .content(tool.content.clone())
                    .build(),
            ))
        } else {
            None
        };
        let snapshot = Snapshot::from_calls(
            "conversation",
            [
                record(
                    "parent",
                    1,
                    request(vec![root.clone()], None),
                    parent_response.unwrap_or_else(|| {
                        CallOutcome::complete(response("parent", "before launch"))
                    }),
                ),
                record(
                    "worker",
                    2,
                    request(vec![Message::text(Role::User, "worker prompt")], None),
                    CallOutcome::complete(response("worker", "done")),
                ),
                record(
                    "parent-result",
                    3,
                    request(vec![root.clone(), tool.clone(), result.clone()], None),
                    CallOutcome::complete(response("parent-result", "done")),
                ),
            ],
        )?;
        assert_eq!(
            MessageGraph::from_snapshot(snapshot)
                .thread("worker")?
                .and_then(Thread::delegation)
                .is_some(),
            earlier_reply
        );
    }
    Ok(())
}
