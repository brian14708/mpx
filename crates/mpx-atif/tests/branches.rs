//! Branch identity and call provenance across graph and event projections.
use mpx_atif::v2::{
    AtifEventsDocument, AtifTrajectoriesDocument, ConsolidateOptions, ContentPart, DocumentMeta,
    DocumentType, EventBranch, EventRecord, EventsOptions, MPX_EVIDENCE_NAMESPACE, ProjectOptions,
    SessionInput, Step, TrajectoryEvent, TrajectoryWithSteps, consolidate_events,
    project_session_events, project_sessions, read_events_jsonl, write_events_jsonl,
};
use mpx_codec::Transcoder;
use mpx_graph::{CallOutcome, CallRecord, MessageGraph, ThreadMetadata, ThreadRole};
use mpx_model::{
    ApiError, ApiErrorKind, Block, Message, ModelRequest, ModelResponse, Protocol, Role,
    ToolArguments, ToolName, ToolOutput, ToolResultBlock, ToolResultStatus, Usage,
};
use serde_json::json;

fn call(id: &str, sequence: u64, input: impl Into<Vec<Message>>, output: Block) -> CallRecord {
    CallRecord::builder()
        .id(id)
        .sequence(sequence)
        .thread(ThreadMetadata::new("main"))
        .request(ModelRequest::new("test", input))
        .outcome(CallOutcome::complete(
            ModelResponse::builder()
                .id(id)
                .model("test")
                .usage(Usage::builder().input_tokens(10).output_tokens(2).build())
                .content([output])
                .build(),
        ))
        .build()
}

fn continuation(mut call: CallRecord, previous: &str) -> CallRecord {
    call.request.previous_response_id = Some(previous.into());
    call
}

fn worker_launch() -> Block {
    Block::tool_call("a", "spawn_agent", r#"{"message":"please check"}"#)
}

fn worker(id: &str, sequence: u64, prompt: &str, reply: &str) -> CallRecord {
    let mut call = call(id, sequence, [Message::user(prompt)], Block::text(reply));
    call.thread = Some(ThreadMetadata {
        role: ThreadRole::Delegated {
            parent: "main".into(),
        },
        ..ThreadMetadata::new("worker")
    });
    call
}

fn checkpoint() -> Block {
    Block::native(
        Protocol::Responses,
        json!({"type":"compaction","id":"a","encrypted_content":"opaque"}),
        vec![],
    )
}

fn trajectory<'a>(doc: &'a AtifTrajectoriesDocument, id: &str) -> &'a TrajectoryWithSteps {
    doc.trajectories
        .iter()
        .find(|t| t.trajectory_id == id)
        .unwrap()
}

// Check both forms of branch serialization. Evidence-free exports must retain
// the same graph topology and aggregate usage without exposing capture IDs.
fn check_projections(
    calls: impl IntoIterator<Item = CallRecord>,
    check: impl Fn(&AtifTrajectoriesDocument),
) {
    let graph = MessageGraph::from_calls("session", calls).unwrap();
    let inputs = [SessionInput {
        graph: &graph,
        extensions: &[],
    }];
    for evidence in [true, false] {
        let events = project_session_events(
            &inputs,
            &EventsOptions::builder()
                .include_evidence_extensions(evidence)
                .build(),
        )
        .unwrap();
        let mut bytes = Vec::new();
        write_events_jsonl(&events, &mut bytes).unwrap();
        if !evidence {
            assert!(
                !std::str::from_utf8(&bytes)
                    .unwrap()
                    .contains(MPX_EVIDENCE_NAMESPACE)
            );
        }
        let decoded = read_events_jsonl(bytes.as_slice()).unwrap();
        for (index, record) in decoded.events.iter().enumerate() {
            assert_eq!(record.event.seq, Some(index as u64 + 1));
            if let Some(patch) = &record.event.trajectory
                && let Some(id) = &patch.parent_action_id
            {
                let event_id = patch.parent_event_id.as_ref().unwrap();
                assert!(
                    decoded.events.iter().any(|r| {
                        r.trajectory_id == patch.parent_trajectory_id
                            && r.event.event_id == *event_id
                            && r.event.step.as_ref().is_some_and(|step| {
                                step.actions.iter().any(|action| action.action_id == *id)
                            })
                    }),
                    "no launch event for {id}"
                );
            }
        }
        for delta in [true, false] {
            let options = ProjectOptions::builder()
                .delta_mode(delta)
                .include_evidence_extensions(evidence)
                .build();
            let (mut direct, _) = project_sessions(&inputs, &options).unwrap();
            let options = ConsolidateOptions::builder().delta_mode(delta).build();
            let (mut rebuilt, _) = consolidate_events(&decoded, &options).unwrap();
            check(&direct);
            for record in &mut rebuilt.sessions {
                let session = &mut record.session;
                omit_epoch_bounds(
                    &mut session.start_time,
                    &mut session.end_time,
                    session.final_metrics.as_mut(),
                );
            }
            assert_eq!(direct.sessions, rebuilt.sessions);

            // Direct projection visits branches by recency, events by fork position.
            for doc in [&mut direct, &mut rebuilt] {
                doc.trajectories
                    .sort_unstable_by(|a, b| a.trajectory_id.cmp(&b.trajectory_id));
            }
            assert_eq!(direct.trajectories.len(), rebuilt.trajectories.len());
            for (mut expected, mut branch) in
                direct.trajectories.into_iter().zip(rebuilt.trajectories)
            {
                normalize_event_projection(&mut expected, &mut branch);
                assert_eq!(expected, branch, "evidence={evidence}, delta={delta}");
            }
        }
    }
}

fn normalize_event_projection(
    expected: &mut TrajectoryWithSteps,
    branch: &mut TrajectoryWithSteps,
) {
    expected.trajectory.child_trajectory_ids.sort_unstable();
    branch.trajectory.child_trajectory_ids.sort_unstable();
    // Only the event export carries references to its source events.
    branch.trajectory.parent_event_id = None;
    omit_epoch_bounds(
        &mut branch.trajectory.start_time,
        &mut branch.trajectory.end_time,
        branch.trajectory.final_metrics.as_mut(),
    );
    for (step, direct_step) in branch.steps.iter_mut().zip(&mut expected.steps) {
        omit_epoch_bounds(&mut step.start_time, &mut step.end_time, None);
        if let Some(metrics) = &mut step.metrics
            && metrics
                .response_id
                .as_deref()
                .is_some_and(|id| id.starts_with("mpx-turn:"))
        {
            metrics.response_id = None;
        }
        step.extensions.remove_namespace("mpx.event");
        step.event_ids.clear();
        for (action, direct_action) in step.actions.iter_mut().zip(&mut direct_step.actions) {
            action.event_ids.clear();
            if action.end_time.as_deref() == Some(EPOCH) {
                action.end_time = None;
            }
            fold_plain_text(
                &mut direct_action.output,
                |part| part.modified_fields.is_empty() && part.extensions.is_empty(),
                |part| &mut part.text,
            );
        }
        if step.source == "agent" {
            fold_plain_text(
                &mut direct_step.content,
                |part| part.modified_fields.is_empty() && part.extensions.is_empty(),
                |part| &mut part.text,
            );
        }
        if let Some(compaction) = &mut step.compaction {
            compaction.event_id_start = None;
            compaction.event_id_end = None;
        }
    }
}

const EPOCH: &str = "1970-01-01T00:00:00Z";

fn omit_epoch_bounds(
    start: &mut Option<String>,
    end: &mut Option<String>,
    metrics: Option<&mut mpx_atif::v2::FinalMetrics>,
) {
    if start.as_deref() == Some(EPOCH)
        && end.as_deref() == Some(EPOCH)
        && let Some(metrics) = metrics
    {
        metrics.total_duration_ms = None;
    }
    if start.as_deref() == Some(EPOCH) {
        *start = None;
    }
    if end.as_deref() == Some(EPOCH) {
        *end = None;
    }
}

fn fold_plain_text<T>(
    parts: &mut Vec<T>,
    eligible: impl Fn(&T) -> bool,
    text: impl Fn(&mut T) -> &mut Option<String>,
) {
    let mut folded: Vec<T> = Vec::with_capacity(parts.len());
    for mut part in parts.drain(..) {
        if let Some(previous) = folded.last_mut()
            && eligible(previous)
            && eligible(&part)
            && let (Some(previous), Some(next)) =
                (text(previous).as_mut(), text(&mut part).as_deref())
        {
            previous.push_str(next);
        } else {
            folded.push(part);
        }
    }
    *parts = folded;
}

#[test]
fn effort_is_exported_as_a_label_across_atif_versions() {
    for (effort, edit, expected) in [
        (json!("low"), false, Some("low")),
        (json!("future_level"), false, Some("future_level")),
        (json!("future_level"), true, Some("high")),
        (json!({"future": true}), false, None),
    ] {
        let input = json!({"model":"client-model", "input":"hi", "reasoning":{"effort":effort}});
        let wire = http::Request::post("/v1/responses")
            .body(serde_json::value::to_raw_value(&input).unwrap())
            .unwrap();
        let mut record = call("one", 1, [], Block::text("answer"));
        record.request = Transcoder::default()
            .decode_request(wire)
            .unwrap()
            .into_body();
        if edit {
            record
                .request
                .set_reasoning_effort(mpx_model::ReasoningEffort::High);
        }

        let graph = MessageGraph::from_calls("session", [record.clone()]).unwrap();
        let v1 = mpx_atif::v1::at_tip(&graph, "one").unwrap();
        let agent = v1["steps"].as_array().unwrap().last().unwrap();
        assert_eq!(
            agent.get("reasoning_effort"),
            expected.map(|s| json!(s)).as_ref()
        );
        check_projections([record], |doc| {
            let step = trajectory(doc, "main").steps.last().unwrap();
            let label = step
                .model
                .as_ref()
                .and_then(|m| m.reasoning_effort.as_deref());
            assert_eq!(label, expected);
        });
    }
}

#[test]
fn tool_discovery_keeps_the_result_and_each_namespaced_definition() {
    let search = |id, n, namespaces: &[&str]| {
        let tools = namespaces
            .iter()
            .map(|name| {
                json!({
                    "type":"namespace", "name":name,
                    "tools":[{"type":"function","name":"read","parameters":{"type":"object"}}]
                })
            })
            .collect::<Vec<_>>();
        let request = json!({
            "model":"test", "input":[
                {"role":"user","content":"find tools"},
                {"type":"tool_search_call","call_id":"search","execution":"client","arguments":{}},
                {"type":"tool_search_output","call_id":"search","execution":"client","tools":tools}
            ]
        });
        let wire = http::Request::post("/v1/responses")
            .body(serde_json::value::to_raw_value(&request).unwrap())
            .unwrap();
        let mut c = call(id, n, [], Block::text("answer"));
        c.request = Transcoder::default()
            .decode_request(wire)
            .unwrap()
            .into_body();
        c
    };
    check_projections(
        [
            search("one", 1, &[]),
            search("two", 2, &["files", "devices"]),
        ],
        |doc| {
            let main = trajectory(doc, "main");
            let tools = &main.trajectory.agent.as_ref().unwrap().tools;
            assert_eq!(
                tools
                    .iter()
                    .flatten()
                    .map(|t| t.name.as_str())
                    .collect::<Vec<_>>(),
                ["devices.read", "files.read"]
            );
            for (id, count) in [("main", 2), ("main#rewind-1", 0)] {
                let t = trajectory(doc, id);
                let action = t.steps.iter().flat_map(|s| &s.actions).next().unwrap();
                assert_eq!(action.action_id, "search");
                assert_eq!(
                    action.output[0].data.as_ref().unwrap()["tools"]
                        .as_array()
                        .unwrap()
                        .len(),
                    count
                );
                assert!(t.steps.iter().all(|s| s.source != "system"));
            }
        },
    );
}

#[test]
fn submitted_tools_preserve_namespaces_and_free_form_inputs() {
    let invoke = |id, n, namespace, input| {
        let tool = Block::tool_call(
            "a",
            ToolName::namespaced(namespace, "read"),
            ToolArguments::text(input),
        );
        call(
            id,
            n,
            [
                Message::user("check"),
                Message::new(Role::Assistant, [tool]),
            ],
            Block::text("done"),
        )
    };
    for input in ["", r#"{ "path": "example" }"#] {
        check_projections(
            [
                invoke("one", 1, "files", input),
                invoke("two", 2, "devices", input),
            ],
            |doc| {
                for (id, name) in [("main", "devices.read"), ("main#rewind-1", "files.read")] {
                    let t = trajectory(doc, id);
                    let action = t.steps.iter().flat_map(|s| &s.actions).next().unwrap();
                    assert_eq!(action.name.as_deref(), Some(name));
                    assert_eq!(action.arguments.as_ref().unwrap()["input"], input);
                }
            },
        );
    }
}

#[test]
fn alternate_tool_results_remain_on_their_own_branches() {
    let invoke = call(
        "invoke",
        1,
        [Message::user("check")],
        Block::tool_call("t", "lookup", "{}"),
    );
    let answer = |id: &str, n, result: &str| {
        let tool = Message::new(
            Role::Tool,
            [Block::tool_result("t", ToolOutput::text(result))],
        );
        continuation(call(id, n, [tool], Block::text(result)), "invoke")
    };
    check_projections(
        [
            invoke,
            answer("one", 2, "A"),
            answer("two", 3, "B"),
            answer("three", 4, "C"),
        ],
        |doc| {
            assert_eq!(doc.trajectories.len(), 3);
            for (id, expected) in [
                ("main", "C"),
                ("main#rewind-1", "B"),
                ("main#rewind-2", "A"),
            ] {
                let t = trajectory(doc, id);
                let action = t.steps.iter().flat_map(|s| &s.actions).next().unwrap();
                assert_eq!(action.output.len(), 1);
                assert_eq!(action.output[0].text.as_deref(), Some(expected));
            }
            let metrics = doc.sessions[0].session.final_metrics.as_ref().unwrap();
            assert_eq!(metrics.total_llm_calls, Some(4));
            assert_eq!(metrics.total_input_tokens, Some(40));
        },
    );
}

#[test]
fn retry_after_compaction_keeps_its_own_marker_turn_and_agent() {
    let before = call("before", 1, [Message::user("task")], checkpoint());
    let retry = |id: &str, n| {
        let mut c = call(
            id,
            n,
            [Message::new(Role::Assistant, [checkpoint()])],
            Block::text(id),
        );
        c.links.turn_id = Some(format!("turn-{id}"));
        c.user_agent = Some(format!("client/{id}"));
        c
    };
    check_projections([before, retry("one", 2), retry("two", 3)], |doc| {
        let b = trajectory(doc, "main#retry-1");
        assert_eq!(b.trajectory.parent_reason.as_deref(), Some("retry"));
        assert_eq!(b.trajectory.parent_step_id, Some(2));
        let marker = b.steps.iter().find(|s| s.compaction.is_some()).unwrap();
        let compaction = marker.compaction.as_ref().unwrap();
        assert_eq!(
            (compaction.step_id_start, compaction.step_id_end),
            (Some(1), Some(2))
        );
        if let Some(fields) = b.trajectory.extensions.namespace(MPX_EVIDENCE_NAMESPACE) {
            assert_eq!(fields["tip_call_id"], "one");
            assert_eq!(
                marker.extensions.namespace(MPX_EVIDENCE_NAMESPACE).unwrap()["call_id"],
                "one"
            );
        }
        assert_eq!(
            b.trajectory.extensions.namespace("mpx.turn").unwrap()["turns"],
            json!({"turn-one":{}})
        );
        assert_eq!(
            b.trajectory.agent.as_ref().unwrap().version.as_deref(),
            Some("one")
        );
    });
}

#[test]
fn extracted_branch_compaction_resolves_inherited_pre_step_events() {
    let stream = r#"{"type":"meta","meta":{"schema_version":"ATIF-v2.0","document_type":"events"}}
{"type":"event","trajectory_id":"main","event":{"event_id":"header","timestamp":"2026-01-01T00:00:00Z","trajectory":{"agent":{"name":"agent"}}}}
{"type":"event","trajectory_id":"main","event":{"event_id":"u","timestamp":"2026-01-01T00:00:01Z","step":{"source":"user","content":[{"text":"task"}]}}}
{"type":"event","trajectory_id":"main","event":{"event_id":"a","timestamp":"2026-01-01T00:00:02Z","branch":{"after_event_id":"u"},"step":{"source":"agent","content":[{"text":"old"}]}}}
{"type":"event","trajectory_id":"main","event":{"event_id":"c","timestamp":"2026-01-01T00:00:03Z","step":{"source":"system","compaction":{"trigger":"manual","boundary":"replace","event_id_start":"header","event_id_end":"header","summary":"summary"}}}}
{"type":"event","trajectory_id":"main","event":{"event_id":"b","timestamp":"2026-01-01T00:00:04Z","branch":{"after_event_id":"u","reason":"rewind"},"step":{"source":"agent","content":[{"text":"new"}]}}}
"#;
    let events = read_events_jsonl(stream.as_bytes()).unwrap();
    for delta_mode in [false, true] {
        let options = ConsolidateOptions::builder().delta_mode(delta_mode).build();
        let (doc, _) = consolidate_events(&events, &options).unwrap();
        let branch = trajectory(&doc, "main#rewind-1");
        let marker = branch
            .steps
            .iter()
            .find(|step| step.compaction.is_some())
            .unwrap();
        let compaction = marker.compaction.as_ref().unwrap();
        assert_eq!(
            (compaction.step_id_start, compaction.step_id_end),
            (Some(1), Some(1)),
            "delta_mode={delta_mode}"
        );
    }
}

#[test]
fn worker_follows_its_launch_through_compaction_and_rewind() {
    let launch = worker_launch();
    let lookup = Block::tool_call("b", "lookup", "{}");
    let task = Message::user("task");
    let marker = Message::new(Role::Assistant, [checkpoint()]);
    let result = Message::new(
        Role::Tool,
        [
            Block::tool_result("a", ToolOutput::text("ok")),
            Block::tool_result("b", ToolOutput::text("unrelated")),
        ],
    );
    let mut start = call("launch", 3, [task.clone(), marker.clone()], launch.clone());
    if let CallOutcome::Complete { response, .. } = &mut start.outcome {
        response.content.push(lookup.clone());
    }
    let calls = [
        call("before", 1, [task.clone()], checkpoint()),
        call(
            "old",
            2,
            [Message::user("different task")],
            Block::text("unrelated"),
        ),
        start,
        worker("worker-call", 4, "please check", "ok"),
        call(
            "finished",
            5,
            [
                task.clone(),
                marker.clone(),
                Message::new(Role::Assistant, [launch, lookup]),
                result,
            ],
            Block::text("finished"),
        ),
        call("alternative", 6, [task, marker], Block::text("alternative")),
    ];
    check_projections(calls, |doc| {
        // The older rewind diverges first in the event stream.
        let parent = trajectory(doc, "main#rewind-1");
        let child = &trajectory(doc, "worker").trajectory;
        let step = parent
            .steps
            .iter()
            .find(|step| !step.actions.is_empty())
            .unwrap();
        assert_eq!(
            child.parent_trajectory_id.as_ref(),
            Some(&parent.trajectory_id)
        );
        assert_eq!(child.parent_step_id, step.step_id);
        assert_eq!(child.parent_action_id.as_deref(), Some("a"));
        assert_eq!(child.trajectory_depth, Some(2));
        let canonical = step.actions[0].canonical.as_ref().unwrap();
        assert_eq!(
            canonical
                .subagent
                .as_ref()
                .unwrap()
                .trajectory_id
                .as_deref(),
            Some("worker")
        );
        assert_eq!(parent.trajectory.child_trajectory_ids, ["worker"]);
    });
}

#[test]
fn multi_session_exports_keep_extension_targets_with_their_original_threads() {
    use mpx_atif::v2::{ExtensionPayload, ExtensionRecord};

    let graph = |session| {
        let attempts = ["first", "last"]
            .into_iter()
            .zip(1..)
            .map(|(id, seq)| call(id, seq, [Message::user("hi")], Block::text(id)));
        MessageGraph::from_calls(session, attempts).unwrap()
    };
    let first = graph("a");
    let second = graph("b");
    let rows = ["main", "main#retry-1"].map(|id| {
        ExtensionRecord::builder()
            .session_id("b")
            .trajectory_id(id)
            .extension(
                ExtensionPayload::builder()
                    .namespace("example.note")
                    .build(),
            )
            .build()
    });
    let inputs = [
        SessionInput {
            graph: &first,
            extensions: &[],
        },
        SessionInput {
            graph: &second,
            extensions: &rows,
        },
    ];
    let (direct, _) = project_sessions(&inputs, &ProjectOptions::default()).unwrap();
    let events = project_session_events(&inputs, &EventsOptions::default()).unwrap();
    let (rebuilt, _) = consolidate_events(&events, &ConsolidateOptions::default()).unwrap();
    for doc in [direct, rebuilt] {
        assert_eq!(doc.extensions.len(), 2);
        for (row, reason) in doc.extensions.iter().zip([None, Some("retry")]) {
            let target = trajectory(&doc, row.trajectory_id.as_deref().unwrap());
            assert_eq!(target.session_id.as_deref(), Some("b"));
            assert_eq!(target.trajectory.parent_reason.as_deref(), reason);
        }
    }
}

#[test]
fn interrupted_attempt_is_exported_once_and_navigation_keeps_the_previous_turn() {
    for prior in [false, true] {
        for partial in [false, true] {
            let mut calls = Vec::new();
            let mut last = call("last", 2, [Message::user("more")], Block::text(""));
            last.outcome = CallOutcome::Interrupted {
                partial: partial.then(|| ModelResponse::text("until disconnect")),
                error: None,
            };
            if prior {
                calls.push(call(
                    "first",
                    1,
                    [Message::user("hello")],
                    Block::text("hi"),
                ));
                last = continuation(last, "first");
            }
            calls.push(last);
            let graph = MessageGraph::from_calls("session", calls.clone()).unwrap();
            assert_eq!(
                graph.tips().next().map(mpx_graph::Thread::tip_id),
                prior.then_some("first")
            );
            let input = [SessionInput {
                graph: &graph,
                extensions: &[],
            }];
            let options = ProjectOptions::builder()
                .tip_policy(mpx_graph::TipPolicy::Conversation)
                .build();
            let (navigation, _) = project_sessions(&input, &options).unwrap();
            assert_eq!(navigation.trajectories.len(), usize::from(prior));
            check_projections(calls, |doc| {
                assert_eq!(doc.trajectories.len(), 1);
                let thread = trajectory(doc, "main");
                assert_eq!(thread.steps.len(), if prior { 4 } else { 2 });
                assert_eq!(thread.trajectory.status.as_deref(), Some("cancelled"));
                let end = thread.steps.last().unwrap();
                assert_eq!(end.stop_reason.as_deref(), Some("cancelled"));
                assert_eq!(
                    end.content.first().and_then(|p| p.text.as_deref()),
                    partial.then_some("until disconnect")
                );
            });
        }
    }
}

#[test]
fn delegated_worker_keeps_an_interrupted_parent() {
    let mut parent = call("parent", 1, [Message::user("task")], Block::text(""));
    parent.outcome = CallOutcome::interrupted(None);
    let child = worker("child", 2, "work", "done");
    check_projections([parent, child], |doc| {
        assert_eq!(doc.trajectories.len(), 2);
        let parent = trajectory(doc, "main");
        assert_eq!(parent.trajectory.status.as_deref(), Some("cancelled"));
        let child = trajectory(doc, "worker");
        assert_eq!(
            child.trajectory.parent_trajectory_id.as_deref(),
            Some("main")
        );
        assert_eq!(child.trajectory.trajectory_depth, Some(1));
    });
}

#[test]
fn worker_without_an_exported_parent_remains_a_root() {
    let mut parent = call("parent", 1, [Message::user("task")], Block::text(""));
    parent.kind = mpx_graph::CallKind::Auxiliary;
    let child = worker("child", 2, "work", "done");
    check_projections([parent, child], |doc| {
        assert_eq!(doc.trajectories.len(), 1);
        let worker = trajectory(doc, "worker");
        assert_eq!(worker.trajectory.parent_trajectory_id, None);
        assert_eq!(worker.trajectory.trajectory_depth, Some(0));
    });
}

#[test]
fn anonymous_root_id_is_independent_of_thread_id() {
    let mut anonymous = call("main", 1, [Message::user("one")], Block::text("A"));
    anonymous.thread = None;
    let identified = call("two", 2, [Message::user("two")], Block::text("B"));
    check_projections([anonymous, identified], |doc| {
        assert_eq!(doc.trajectories.len(), 2);
        assert!(
            doc.trajectories
                .iter()
                .all(|t| t.trajectory.parent_trajectory_id.is_none())
        );
    });
}

#[test]
fn error_under_a_different_external_parent_remains_a_failed_history() {
    let question = [Message::user("continue")];
    let mut failed = continuation(
        call("err", 1, question.clone(), Block::text("")),
        "external-a",
    );
    failed.links.turn_id = Some("turn-err".into());
    failed.outcome = CallOutcome::Error {
        error: ApiError::new(ApiErrorKind::BadResponse, "unavailable").with_code(Some("busy")),
    };
    failed.request.protocol = Some(Protocol::Responses);
    failed.links.response_scope = Some("one".into());
    for (id, protocol, scope) in [
        ("external-b", Protocol::Responses, "one"),
        ("external-a", Protocol::Interactions, "one"),
        ("external-a", Protocol::Responses, "two"),
    ] {
        let mut success = continuation(call("ok", 2, question.clone(), Block::text("done")), id);
        success.request.protocol = Some(protocol);
        success.links.response_scope = Some(scope.into());
        check_projections([failed.clone(), success], |doc| {
            let branch = trajectory(doc, "main#rewind-1");
            assert!(branch.trajectory.parent_step_id.is_none());
            assert_eq!(branch.trajectory.status.as_deref(), Some("failed"));
            let last = branch.steps.last().unwrap();
            assert_eq!(last.source, "agent");
            assert_eq!(last.stop_reason.as_deref(), Some("errored"));
            assert_eq!(
                last.extensions.namespace("mpx.turn").unwrap()["id"],
                "turn-err"
            );
            let err = last.error.as_ref().unwrap();
            assert_eq!(err.code.as_deref(), Some("busy"));
            assert_eq!(err.message.as_deref(), Some("unavailable"));
        });
    }
}

#[test]
fn complete_steps_preserve_adjacent_blocks_and_unknown_times() {
    let mut first = call("first", 1, [Message::user("check")], Block::text(""));
    first.outcome = CallOutcome::complete(
        ModelResponse::builder()
            .id("first")
            .content([
                Block::text("one"),
                Block::text("two"),
                Block::tool_call("t", "lookup", "{}"),
            ])
            .build(),
    );
    let result = ToolOutput::content(vec![Block::text("A"), Block::text("B")]).unwrap();
    let second = continuation(
        call(
            "second",
            2,
            [Message::new(Role::Tool, [Block::tool_result("t", result)])],
            Block::text("done"),
        ),
        "first",
    );
    check_projections([first, second], |doc| {
        let steps = &trajectory(doc, "main").steps;
        assert!(
            steps
                .iter()
                .all(|s| s.start_time.is_none() && s.end_time.is_none())
        );
        assert_eq!(steps[1].content.len(), 3);
        assert_eq!(steps[1].actions[0].output.len(), 2);
        assert!(steps[1].actions[0].end_time.is_none());
    });
}

#[test]
fn late_result_follows_a_displaced_invocation_through_an_alias() {
    let stream = r#"{"type":"meta","meta":{"schema_version":"ATIF-v2.0","document_type":"events"}}
{"type":"event","trajectory_id":"main","event":{"event_id":"u","timestamp":"2026-01-01T00:00:00Z","step":{"source":"user","content":[{"text":"task"}]}}}
{"type":"event","trajectory_id":"main","event":{"event_id":"a","timestamp":"2026-01-01T00:00:01Z","step":{"source":"agent","actions":[{"action_id":"old","name":"lookup"}]}}}
{"type":"event","trajectory_id":"main","event":{"event_id":"j","timestamp":"2026-01-01T00:00:02Z","branch":{"after_event_id":"u"}}}
{"type":"event","trajectory_id":"main","event":{"event_id":"b","timestamp":"2026-01-01T00:00:03Z","step":{"source":"agent","content":[{"text":"other"}]}}}
{"type":"event","trajectory_id":"main","event":{"event_id":"c","timestamp":"2026-01-01T00:00:04Z","branch":{"after_event_id":"j"},"step":{"source":"agent","content":[{"text":"winner"}]}}}
{"type":"event","trajectory_id":"main","event":{"event_id":"r","timestamp":"2026-01-01T00:00:05Z","action":{"action_id":"old","output":[{"text":"late"}]}}}
"#;
    let events = read_events_jsonl(stream.as_bytes()).unwrap();
    let (doc, _) = consolidate_events(&events, &ConsolidateOptions::default()).unwrap();
    assert_eq!(doc.trajectories.len(), 3);
    let trunk = trajectory(&doc, "main");
    assert_eq!(trunk.steps.len(), 2);
    assert_eq!(trunk.steps[1].content[0].text.as_deref(), Some("winner"));
    let old = trajectory(&doc, "main#retry-1");
    assert_eq!(old.trajectory.parent_step_id, Some(1));
    assert_eq!(
        old.steps[0].actions[0].output[0].text.as_deref(),
        Some("late")
    );
    assert_eq!(
        old.steps[0].end_time.as_deref(),
        Some("2026-01-01T00:00:05Z")
    );
    assert_eq!(
        trajectory(&doc, "main#retry-2").trajectory.parent_step_id,
        Some(1)
    );
}

fn launch_history(status: ToolResultStatus) -> [Message; 3] {
    let result = ToolResultBlock::new("a", ToolOutput::text("result")).with_status(status);
    [
        Message::user("task"),
        Message::new(Role::Assistant, [worker_launch()]),
        Message::new(Role::Tool, [Block::ToolResult(result)]),
    ]
}

#[test]
fn submitted_launch_in_a_shared_prefix_remains_linked() {
    let history = launch_history(ToolResultStatus::Unknown);
    check_projections(
        [
            call("first", 1, history.clone(), Block::text("one")),
            worker("child", 2, "please check", "ok"),
            call("second", 3, history, Block::text("two")),
        ],
        |doc| {
            let child = &trajectory(doc, "worker").trajectory;
            assert_eq!(child.parent_trajectory_id.as_deref(), Some("main"));
            assert_eq!(child.parent_step_id, Some(2));
            assert_eq!(child.parent_action_id.as_deref(), Some("a"));
            assert_eq!(
                trajectory(doc, "main#retry-1").trajectory.parent_step_id,
                Some(2)
            );
            let metrics = doc.sessions[0].session.final_metrics.as_ref().unwrap();
            assert_eq!(metrics.total_llm_calls, Some(3));
        },
    );
}

#[test]
fn additional_user_input_and_changed_instruction_roles_are_rewinds() {
    let developer = Message::text(
        mpx_model::EnumToken::with_text(Role::System, "developer"),
        "rules",
    );
    let system = Message::system("rules");
    let question = Message::user("question");
    let calls = [
        call(
            "one",
            1,
            [developer, question.clone()],
            Block::text("first"),
        ),
        call(
            "two",
            2,
            [system.clone(), question.clone()],
            Block::text("second"),
        ),
        call(
            "three",
            3,
            [system, question, Message::user("extra")],
            Block::text("third"),
        ),
    ];
    check_projections(calls, |doc| {
        let added = trajectory(doc, "main#rewind-1");
        assert_eq!(added.trajectory.parent_step_id, Some(2));
        let changed = trajectory(doc, "main#rewind-2");
        assert_eq!(changed.trajectory.parent_step_id, None);
        assert_eq!(
            changed.steps[0]
                .extensions
                .namespace("mpx.context")
                .unwrap()["role"],
            "developer"
        );
    });
}

#[test]
fn interrupted_attempt_before_new_user_input_is_not_a_rewind() {
    let task = Message::user("task");
    let working = Message::new(Role::Assistant, [Block::text("working")]);
    let first = call("first", 1, [task.clone()], Block::text("working"));
    let mut interrupted = call(
        "interrupted",
        2,
        [task.clone(), working.clone()],
        Block::text(""),
    );
    interrupted.outcome = CallOutcome::Interrupted {
        partial: Some(
            ModelResponse::builder()
                .id("interrupted")
                .model("test")
                .content([Block::text("We")])
                .build(),
        ),
        error: None,
    };
    let done = call(
        "done",
        3,
        [task, working, Message::user("change direction")],
        Block::text("finished"),
    );

    check_projections([first, interrupted, done], |doc| {
        let branch = trajectory(doc, "main#interrupted-1");
        assert_eq!(
            branch.trajectory.parent_reason.as_deref(),
            Some("interrupted")
        );
        assert_eq!(branch.trajectory.parent_step_id, Some(2));
        assert_eq!(branch.trajectory.status.as_deref(), Some("cancelled"));
        let last = branch.steps.last().unwrap();
        assert_eq!(last.step_id, Some(3));
        assert_eq!(last.source, "agent");
        assert_eq!(last.stop_reason.as_deref(), Some("cancelled"));
    });
}

#[test]
fn worker_follows_the_successful_launch_when_results_differ() {
    use ToolResultStatus::{Error, Success};

    for (first, second, parent) in [(Success, Error, "main#rewind-1"), (Error, Success, "main")] {
        check_projections(
            [
                call("first", 1, launch_history(first), Block::text("answer")),
                call("second", 2, launch_history(second), Block::text("answer")),
                worker("child", 3, "please check", "ready"),
            ],
            |doc| {
                let worker = trajectory(doc, "worker");
                assert_eq!(
                    worker.trajectory.parent_trajectory_id.as_deref(),
                    Some(parent)
                );
                assert_eq!(worker.trajectory.parent_action_id.as_deref(), Some("a"));
            },
        );
    }
}

#[test]
fn retry_detection_uses_the_original_input_before_export() {
    use mpx_model::{Extensions, ImageBlock, ImageDetail, MediaSource};

    let image = |detail: ImageDetail| {
        Message::new(
            Role::User,
            [Block::Image(ImageBlock {
                source: MediaSource::Url {
                    url: "https://example.com/image.png".into(),
                    media_type: None,
                },
                detail: Some(detail.into()),
                extensions: Extensions::new(),
            })],
        )
    };
    let data = Message::new(Role::User, [Block::json(json!(123))]);
    let tool = |arguments| {
        Message::new(
            Role::Assistant,
            [Block::tool_call("tool", "edit", arguments)],
        )
    };
    // These pairs have the same visible representation in ATIF.
    for [a, b] in [
        [image(ImageDetail::Low), image(ImageDetail::High)],
        [data, Message::user("123")],
        [
            tool(ToolArguments::text("a")),
            tool(ToolArguments::json(r#"{"input":"a"}"#)),
        ],
    ] {
        check_projections(
            [
                call("old", 1, [a], Block::text("answer")),
                call("new", 2, [b], Block::text("answer")),
            ],
            |doc| {
                let branch = trajectory(doc, "main#rewind-1");
                assert_eq!(branch.trajectory.parent_step_id, None);
                assert_eq!(branch.steps.len(), 2);
            },
        );
    }
}

#[test]
fn many_shared_prefix_branches_keep_only_local_deltas() {
    const BRANCH_COUNT: usize = 256;
    let mut events = Vec::with_capacity(2 * BRANCH_COUNT);
    for index in 0..BRANCH_COUNT {
        events.push(
            EventRecord::builder()
                .trajectory_id("main")
                .event(
                    TrajectoryEvent::builder()
                        .event_id(format!("u{index}"))
                        .timestamp("2026-01-01T00:00:00Z")
                        .step(Step::builder().source("user").build())
                        .build(),
                )
                .build(),
        );
    }
    for index in 0..BRANCH_COUNT {
        events.push(
            EventRecord::builder()
                .trajectory_id("main")
                .event(
                    TrajectoryEvent::builder()
                        .event_id(format!("b{index}"))
                        .timestamp("2026-01-01T00:00:01Z")
                        .branch(
                            EventBranch::builder()
                                .after_event_id(format!("u{index}"))
                                .build(),
                        )
                        .step(
                            Step::builder()
                                .source("agent")
                                .content(vec![ContentPart::text(format!("answer-{index}"))])
                                .stop_reason("completed")
                                .build(),
                        )
                        .build(),
                )
                .build(),
        );
    }
    let events = AtifEventsDocument::builder()
        .meta(
            DocumentMeta::builder()
                .document_type(DocumentType::Events)
                .build(),
        )
        .events(events)
        .build();
    let (doc, _) = consolidate_events(
        &events,
        &ConsolidateOptions::builder()
            .synthesize_sessions(false)
            .build(),
    )
    .unwrap();

    assert_eq!(doc.trajectories.len(), BRANCH_COUNT);
    let trunk = trajectory(&doc, "main");
    assert_eq!(trunk.steps.len(), BRANCH_COUNT + 1);
    assert_eq!(trunk.steps.last().unwrap().event_ids, ["b255"]);
    let branch_step_count: usize = doc
        .trajectories
        .iter()
        .filter(|trajectory| trajectory.trajectory.parent_trajectory_id.is_some())
        .map(|trajectory| trajectory.steps.len())
        .sum();
    assert_eq!(branch_step_count, BRANCH_COUNT - 1);

    for trajectory in doc
        .trajectories
        .iter()
        .filter(|trajectory| trajectory.trajectory.parent_trajectory_id.is_some())
    {
        assert_eq!(
            trajectory.trajectory.parent_reason.as_deref(),
            Some("retry")
        );
        assert_eq!(trajectory.trajectory.parent_steps_excluded, Some(true));
        let [step] = trajectory.steps.as_slice() else {
            panic!("delta branch should contain only its divergent step");
        };
        let index: usize = step.event_ids[0][1..].parse().unwrap();
        assert_eq!(step.step_id, Some(index + 2));
        assert_eq!(trajectory.trajectory.parent_step_id, Some(index + 1));
    }
}
