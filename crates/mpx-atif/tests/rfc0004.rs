//! Integration tests verifying RFC 0004 (ATIF-v2.0) compliance across consolidation,
//! `MessageGraph` projection, Delta/Self-Contained branching, truncation, and `.atif.tar.zst` I/O.

use std::{
    collections::BTreeMap,
    io::{Cursor, Write as _},
};

use mpx_atif::v2::{
    AtifEventsDocument, ConsolidateOptions, DocumentMeta, DocumentType, EventsOptions,
    ProjectOptions, SCHEMA_VERSION, SessionInput, TruncationConfig, TruncationInfo,
    TruncationStrategy, consolidate_events, project_call_record_events, project_session_events,
    project_sessions, read_archive_tar_zst, read_events_jsonl, read_trajectories_jsonl,
    write_archive_tar_zst, write_events_jsonl, write_trajectories_jsonl,
};
use mpx_graph::{CallMetrics, CallOutcome, CallRecord, MessageGraph, ThreadMetadata, ThreadRole};
use mpx_protocol::{
    ContentBlock, Extensions, Message, ModelRequest, ModelResponse, Role, Tool, ToolMetadata, Usage,
};
use serde_json::json;

#[test]
fn archive_reader_checks_effective_pax_paths_and_entry_types() {
    fn archive(path: &str, kind: tar::EntryType) -> Vec<u8> {
        let mut tar = tar::Builder::new(Vec::new());
        tar.append_pax_extensions([("path", path.as_bytes())])
            .unwrap();
        let data = br#"{"type":"meta","meta":{"schema_version":"ATIF-v2.0","document_type":"trajectories"}}"#;
        let mut header = tar::Header::new_ustar();
        header.set_entry_type(kind);
        header.set_size(data.len() as u64);
        tar.append_data(&mut header, "placeholder", &data[..])
            .unwrap();
        zstd::encode_all(tar.into_inner().unwrap().as_slice(), 1).unwrap()
    }

    let valid = archive("atif.jsonl", tar::EntryType::Regular);
    read_archive_tar_zst(valid.as_slice()).unwrap();
    for (path, kind) in [
        ("atif-e.jsonl", tar::EntryType::Regular),
        ("../atif.jsonl", tar::EntryType::Regular),
        ("atif.jsonl", tar::EntryType::Symlink),
        ("atif.jsonl", tar::EntryType::Link),
    ] {
        assert!(read_archive_tar_zst(archive(path, kind).as_slice()).is_err());
    }
}

#[test]
fn protojson_integer_strings_serialize_as_numbers() {
    use mpx_atif::v2::{CanonicalShellCommand, Step};
    use mpx_protocol::BlobReference;

    let step: Step = serde_json::from_value(json!({
        "source": "agent",
        "step_id": "1",
        "metrics": {
            "input_tokens": "18446744073709551615",
            "output_tokens": null,
            "prompt_token_ids": ["10", 20, "30"],
            "completion_token_ids": ["-1", "42"]
        }
    }))
    .unwrap();
    let serialized = serde_json::to_value(step).unwrap();
    assert_eq!(serialized["step_id"], 1);
    assert_eq!(serialized["metrics"]["input_tokens"], u64::MAX);
    assert!(serialized["metrics"].get("output_tokens").is_none());
    assert_eq!(
        serialized["metrics"]["prompt_token_ids"],
        json!([10, 20, 30])
    );
    assert_eq!(
        serialized["metrics"]["completion_token_ids"],
        json!([-1, 42])
    );

    let blob: BlobReference = serde_json::from_value(json!({
        "uri": "blobs/sha256/ab/abcd",
        "media_type": "text/plain",
        "size_bytes": "4096"
    }))
    .unwrap();
    assert_eq!(serde_json::to_value(&blob).unwrap()["size_bytes"], 4096);

    let trunc: TruncationInfo = serde_json::from_value(json!({
        "original_bytes": "65536",
        "strategy": "head",
        "blob": { "uri": "blobs/sha256/ab/abcd", "media_type": "text/plain", "size_bytes": "65536" }
    }))
    .unwrap();
    assert_eq!(
        serde_json::to_value(&trunc).unwrap()["original_bytes"],
        65536
    );

    let shell: CanonicalShellCommand = serde_json::from_value(json!({"exit_code": "-1"})).unwrap();
    assert_eq!(serde_json::to_value(shell).unwrap()["exit_code"], -1);
    for invalid in [json!("18446744073709551616"), json!(-1), json!(1.5)] {
        assert!(
            serde_json::from_value::<Step>(json!({
                "source": "agent", "metrics": {"input_tokens": invalid}
            }))
            .is_err()
        );
    }
}

#[test]
fn readers_skip_unknown_rows_but_reject_malformed_known_rows() {
    for document_type in ["events", "trajectories"] {
        let read = |input: &str| match document_type {
            "events" => read_events_jsonl(input.as_bytes()).map(|_| ()),
            _ => read_trajectories_jsonl(input.as_bytes()).map(|_| ()),
        };
        let header = json!({"type": "meta", "meta": {
            "schema_version": SCHEMA_VERSION, "document_type": document_type
        }});
        let unknown = json!({"type": "future", "payload": [1, 2]});
        assert!(read(&format!("{header}\n{unknown}\n")).is_ok());
        let malformed = json!({"type": if document_type == "events" { "event" } else { "step" }});
        for invalid in [malformed, json!({}), json!({"type": 42})] {
            assert!(read(&format!("{header}\n{invalid}\n{unknown}\n")).is_err());
        }
    }

    // Line-1 `meta` enforcement and unique `trajectory_id` invariant in `trajectories`.
    let meta_after_body = concat!(
        r#"{"type":"trajectory","trajectory_id":"t1","trajectory":{}}"#,
        "\n",
        r#"{"type":"meta","meta":{"schema_version":"ATIF-v2.0","document_type":"trajectories"}}"#,
        "\n"
    );
    assert!(read_trajectories_jsonl(Cursor::new(meta_after_body)).is_err());

    let dup_traj = concat!(
        r#"{"type":"meta","meta":{"schema_version":"ATIF-v2.0","document_type":"trajectories"}}"#,
        "\n",
        r#"{"type":"trajectory","trajectory_id":"t1","trajectory":{}}"#,
        "\n",
        r#"{"type":"trajectory","trajectory_id":"t1","trajectory":{}}"#,
        "\n"
    );
    assert!(read_trajectories_jsonl(Cursor::new(dup_traj)).is_err());
}

const RFC0004B_SESSION_EVENTS: &str = r#"{"type":"meta","meta":{"schema_version":"ATIF-v2.0","document_type":"events","create_time":"2026-10-30T18:00:00Z"}}
{"type":"event","session_id":"sess-1","trajectory_id":"traj-1","event":{"event_id":"ev-0","timestamp":"2026-10-30T18:00:00Z","trajectory":{"agent":{"name":"claude-code","version":"2.0.15","model":{"name":"claude-sonnet-4-5","provider":"anthropic"}},"environments":[{"os":"linux","cwd":"/workspace"}]}}}
{"type":"event","session_id":"sess-1","trajectory_id":"traj-1","event":{"event_id":"ev-1","timestamp":"2026-10-30T18:00:01Z","step":{"source":"user","content":[{"text":"Run pytest on auth."}]}}}
{"type":"event","session_id":"sess-1","trajectory_id":"traj-1","event":{"event_id":"ev-2","timestamp":"2026-10-30T18:00:02Z","response_id":"msg_01","step":{"source":"agent","content":[{"reasoning":{"text":"I'll run pytest on test_auth.py."}}],"metrics":{"input_tokens":1200,"output_tokens":0,"cache_read_tokens":1000}}}}
{"type":"event","session_id":"sess-1","trajectory_id":"traj-1","event":{"event_id":"ev-3","timestamp":"2026-10-30T18:00:03Z","response_id":"msg_01","step":{"source":"agent","content":[{"text":"Running pytest now."},{"action_id":"toolu_01"}],"actions":[{"action_id":"toolu_01","type":"tool","name":"Bash","arguments":{"command":"pytest test_auth.py"},"canonical":{"shell_command":{"cwd":"/workspace","command":"pytest test_auth.py"}}}],"stop_reason":"tools","metrics":{"input_tokens":1200,"output_tokens":45,"cache_read_tokens":1000,"cost_usd":0.0015,"cost_source":"reported"}}}}
{"type":"event","session_id":"sess-1","trajectory_id":"traj-1","event":{"event_id":"ev-4","timestamp":"2026-10-30T18:00:04Z","action":{"action_id":"toolu_01","output":[{"text":"1 passed in 0.12s"}],"canonical":{"shell_command":{"exit_code":0}},"end_time":"2026-10-30T18:00:04Z"}}}
{"type":"event","session_id":"sess-1","trajectory_id":"traj-1","event":{"event_id":"ev-5","timestamp":"2026-10-30T18:00:05Z","response_id":"msg_bad","step":{"source":"agent","content":[{"text":" accidental extra edit..."}],"stop_reason":"cancelled","metrics":{"input_tokens":1300,"output_tokens":10,"cache_read_tokens":1200}}}}
{"type":"event","session_id":"sess-1","trajectory_id":"traj-1","event":{"event_id":"ev-6","branch":{"after_event_id":"ev-4"},"timestamp":"2026-10-30T18:00:06Z","response_id":"msg_02","step":{"source":"agent","content":[{"text":"All auth tests pass."}],"stop_reason":"completed","metrics":{"input_tokens":1300,"output_tokens":20,"cache_read_tokens":1200,"cost_usd":0.0008,"cost_source":"reported"}}}}
{"type":"event","session_id":"sess-1","trajectory_id":"traj-1","event":{"event_id":"ev-7","timestamp":"2026-10-30T18:00:06Z","trajectory":{"status":"completed"}}}
{"type":"extension","session_id":"sess-1","trajectory_id":"traj-1","extension":{"namespace":"com.example.annotation","data":{"id":"ann-1","step_id":3,"key":"accuracy","verdict":"POSITIVE","score":1.0}}}
"#;

#[test]
fn consolidates_rfc0004b_reference_fixture() {
    let events = read_events_jsonl(Cursor::new(RFC0004B_SESSION_EVENTS)).unwrap();
    assert_eq!(events.meta.schema_version, SCHEMA_VERSION);
    assert_eq!(events.meta.document_type, DocumentType::Events);
    assert_eq!(events.events.len(), 8);
    assert_eq!(events.extensions.len(), 1);

    let (doc, blobs) = consolidate_events(
        &events,
        &ConsolidateOptions::builder()
            .create_time("2026-10-30T18:00:07Z")
            .build(),
    )
    .unwrap();
    assert_eq!(blobs.len(), 0);

    assert_reference_rollup(&doc);
    assert_reference_trajectories(&doc);
}

fn assert_reference_rollup(doc: &mpx_atif::v2::AtifTrajectoriesDocument) {
    // Line-1 meta + manifest.
    assert_eq!(doc.meta.document_type, DocumentType::Trajectories);
    let manifest = doc.meta.manifest.as_ref().expect("manifest populated");
    assert_eq!(manifest.sessions.len(), 1);
    assert_eq!(manifest.trajectories.len(), 2);

    // Session rollup across native steps (all 4 steps across trunk + retry branch).
    assert_eq!(doc.sessions.len(), 1);
    let sess = &doc.sessions[0];
    assert_eq!(sess.session_id, "sess-1");
    assert_eq!(
        sess.session.start_time.as_deref(),
        Some("2026-10-30T18:00:01Z")
    );
    assert_eq!(
        sess.session.end_time.as_deref(),
        Some("2026-10-30T18:00:06Z")
    );
    let sess_metrics = sess.session.final_metrics.as_ref().unwrap();
    assert_eq!(sess_metrics.total_input_tokens, Some(3800));
    assert_eq!(sess_metrics.total_output_tokens, Some(75));
    assert_eq!(sess_metrics.total_cache_read_tokens, Some(3400));
    assert_eq!(sess_metrics.total_steps, Some(4));
    assert_eq!(sess_metrics.total_llm_calls, Some(3));
    assert_eq!(sess_metrics.total_duration_ms, Some(5000.0));
    // All-or-nothing cost rule: ev-5 omitted cost_usd so session total_cost_usd MUST be None.
    assert_eq!(sess_metrics.total_cost_usd, None);
}

fn assert_reference_trajectories(doc: &mpx_atif::v2::AtifTrajectoriesDocument) {
    // Trunk trajectory `traj-1`.
    assert_eq!(doc.trajectories.len(), 2);
    let trunk = &doc.trajectories[0];
    assert_eq!(trunk.trajectory_id, "traj-1");
    assert_eq!(trunk.trajectory.ancestor_trajectory_ids, Some(Vec::new()));
    assert_eq!(
        trunk.trajectory.child_trajectory_ids,
        vec!["traj-1#retry-1"]
    );
    assert_eq!(trunk.trajectory.trajectory_depth, Some(0));
    assert_eq!(trunk.trajectory.status.as_deref(), Some("completed"));
    assert_eq!(trunk.trajectory.step_count, Some(3));
    assert_eq!(trunk.trajectory.first_step_id, Some(1));
    let trunk_metrics = trunk.trajectory.final_metrics.as_ref().unwrap();
    assert_eq!(trunk_metrics.total_input_tokens, Some(2500));
    assert_eq!(trunk_metrics.total_output_tokens, Some(65));
    assert_eq!(trunk_metrics.total_cache_read_tokens, Some(2200));
    assert!((trunk_metrics.total_cost_usd.unwrap() - 0.0023).abs() < 1e-9);
    assert_eq!(trunk_metrics.cost_source.as_deref(), Some("reported"));
    assert_eq!(trunk_metrics.total_llm_calls, Some(2));
    assert_eq!(trunk_metrics.total_duration_ms, Some(5000.0));

    // Step 2: interleaved reasoning + text + action marker, colocated action output & exit_code.
    let step2 = &trunk.steps[1];
    assert_eq!(step2.step_id, Some(2));
    assert_eq!(step2.event_ids, vec!["ev-2", "ev-3"]);
    assert_eq!(step2.content.len(), 3);
    assert_eq!(step2.content[0].part_type.as_deref(), Some("reasoning"));
    assert_eq!(step2.content[1].part_type.as_deref(), Some("text"));
    assert_eq!(step2.content[2].part_type.as_deref(), Some("action"));
    assert_eq!(step2.content[2].action_id.as_deref(), Some("toolu_01"));
    assert_eq!(step2.actions.len(), 1);
    let act = &step2.actions[0];
    assert_eq!(act.event_ids, vec!["ev-3", "ev-4"]);
    assert_eq!(act.output.len(), 1);
    assert_eq!(act.output[0].part_type.as_deref(), Some("text"));
    assert_eq!(act.output[0].text.as_deref(), Some("1 passed in 0.12s"));
    let canonical = act.canonical.as_ref().unwrap();
    assert_eq!(canonical.action_type.as_deref(), Some("shell_command"));
    let sc = canonical.shell_command.as_ref().unwrap();
    assert_eq!(sc.cwd.as_deref(), Some("/workspace"));
    assert_eq!(sc.command.as_deref(), Some("pytest test_auth.py"));
    assert_eq!(sc.exit_code, Some(0));
    assert_eq!(step2.metrics.as_ref().unwrap().output_tokens, Some(45));
    assert_eq!(
        step2.metrics.as_ref().unwrap().response_id.as_deref(),
        Some("msg_01")
    );

    // Off-trunk Delta branch `traj-1#retry-1`.
    let retry = &doc.trajectories[1];
    assert_eq!(retry.trajectory_id, "traj-1#retry-1");
    assert_eq!(
        retry.trajectory.parent_trajectory_id.as_deref(),
        Some("traj-1")
    );
    assert_eq!(retry.trajectory.parent_reason.as_deref(), Some("retry"));
    assert_eq!(retry.trajectory.parent_event_id.as_deref(), Some("ev-4"));
    assert_eq!(retry.trajectory.parent_step_id, Some(2));
    assert_eq!(retry.trajectory.parent_steps_excluded, Some(true));
    assert_eq!(
        retry.trajectory.ancestor_trajectory_ids,
        Some(vec!["traj-1".to_owned()])
    );
    assert_eq!(retry.trajectory.trajectory_depth, Some(1));
    assert_eq!(retry.trajectory.status.as_deref(), Some("cancelled"));
    assert_eq!(retry.trajectory.step_count, Some(1));
    assert_eq!(retry.trajectory.first_step_id, Some(3));
    assert_eq!(retry.steps.len(), 1);
    assert_eq!(retry.steps[0].step_id, Some(3));
    assert_eq!(retry.steps[0].event_ids, vec!["ev-5"]);

    // Pass-through extension row.
    assert_eq!(doc.extensions.len(), 1);
    assert_eq!(
        doc.extensions[0].extension.namespace,
        "com.example.annotation"
    );

    // NDJSON round-trip.
    let mut encoded = Vec::new();
    write_trajectories_jsonl(doc, &mut encoded).unwrap();
    let decoded = read_trajectories_jsonl(Cursor::new(&encoded)).unwrap();
    assert_eq!(decoded.trajectories.len(), 2);
    assert_eq!(decoded.sessions.len(), 1);
    assert_eq!(decoded.extensions.len(), 1);
}

#[test]
fn consolidates_unkeyed_codex_stream_with_synthesized_action_marker() {
    let codex_events = r#"{"type":"meta","meta":{"schema_version":"ATIF-v2.0","document_type":"events"}}
{"type":"event","trajectory_id":"traj-cx","event":{"event_id":"cx-1","timestamp":"2026-10-30T11:00:01Z","step":{"source":"agent","content":[{"reasoning":{"text":"Inspect src/main.rs","summarized":true,"signature":"gAAAAAB..."}}]}}}
{"type":"event","trajectory_id":"traj-cx","event":{"event_id":"cx-2","timestamp":"2026-10-30T11:00:02Z","action":{"action_id":"call_99","type":"tool","name":"exec_command","arguments":{"cmd":"cargo test","workdir":"/app"},"canonical":{"shell_command":{"cwd":"/app","command":"cargo test"}}}}}
{"type":"event","trajectory_id":"traj-cx","event":{"event_id":"cx-3","timestamp":"2026-10-30T11:00:03Z","step":{"source":"agent","metrics":{"input_tokens":"2000","output_tokens":"60","cache_read_tokens":"1500","reasoning_tokens":"35"}}}}
{"type":"event","trajectory_id":"traj-cx","event":{"event_id":"cx-4","timestamp":"2026-10-30T11:00:05Z","action":{"action_id":"call_99","output":[{"text":"ok. 4 passed"}],"canonical":{"shell_command":{"exit_code":"0"}},"end_time":"2026-10-30T11:00:05Z"}}}
{"type":"unknown_future_record","payload":{"ignored":true}}
{"type":"event","trajectory_id":"traj-cx","event":{"event_id":"partial-crash-write
"#;

    // Also verifies lenient protojson string integers, unknown record skipping, and crash-tolerant final line.
    let events = read_events_jsonl(Cursor::new(codex_events)).unwrap();
    let (doc, _) = consolidate_events(&events, &ConsolidateOptions::default()).unwrap();
    assert_eq!(doc.trajectories.len(), 1);
    let step = &doc.trajectories[0].steps[0];
    assert_eq!(step.content.len(), 2);
    assert_eq!(step.content[0].part_type.as_deref(), Some("reasoning"));
    assert_eq!(step.content[1].part_type.as_deref(), Some("action"));
    assert_eq!(step.content[1].action_id.as_deref(), Some("call_99"));
    assert_eq!(
        step.actions[0]
            .canonical
            .as_ref()
            .unwrap()
            .shell_command
            .as_ref()
            .unwrap()
            .exit_code,
        Some(0)
    );
    let m = step.metrics.as_ref().unwrap();
    assert_eq!(m.input_tokens, Some(2000));
    assert_eq!(m.output_tokens, Some(60));
    assert_eq!(m.reasoning_tokens, Some(35));
}

#[test]
#[allow(clippy::too_many_lines)]
fn projects_graph_with_delegation_enrichment_truncation_and_tar_zst_archive() {
    let long_output = "x".repeat(4096);
    let user_msg = Message::text(Role::User, "Run build and delegate");
    let tool = Tool::Function {
        name: "Bash".to_owned(),
        description: Some("Run a shell command".to_owned()),
        parameters: json!({"type": "object", "properties": {"command": {"type": "string"}}}),
        strict: None,
        defer_loading: None,
        metadata: Some(Box::new(
            ToolMetadata::builder()
                .title("Shell")
                .mcp_server("local")
                .build(),
        )),
        extensions: Extensions::new(),
    };
    let reply_1 = ModelResponse::builder()
        .id("resp_1")
        .model("claude-sonnet-4-5")
        .usage(
            Usage::builder()
                .input_tokens(100)
                .cached_input_tokens(900)
                .output_tokens(50)
                .reasoning_tokens(20)
                .build(),
        )
        .content(vec![
            ContentBlock::text("Running build."),
            ContentBlock::tool_call("call_1", "Bash", r#"{"command":"cargo build"}"#),
        ])
        .build();
    let tool_res = Message::builder()
        .role(Role::Tool)
        .content(vec![ContentBlock::ToolResult {
            call_id: "call_1".into(),
            name: Some("Bash".to_owned()),
            content: vec![ContentBlock::text(long_output.clone())],
            discovered_tools: None,
            is_error: Some(false),
            extensions: Extensions::new(),
        }])
        .build();
    let reply_2 = ModelResponse::builder()
        .id("resp_2")
        .model("claude-sonnet-4-5")
        .usage(Usage::builder().input_tokens(500).output_tokens(25).build())
        .content(vec![ContentBlock::text("Done.")])
        .build();

    let c1 = CallRecord::builder()
        .id("c1")
        .sequence(1)
        .user_agent("claude-code/2.0.15")
        .thread(ThreadMetadata {
            id: "main".to_owned(),
            role: ThreadRole::User {
                matches_session: true,
            },
            labels: BTreeMap::new(),
            extensions: Extensions::new(),
        })
        .request(
            ModelRequest::builder()
                .model("claude-sonnet-4-5")
                .messages(vec![user_msg.clone()])
                .tools(vec![tool])
                .build(),
        )
        .outcome(CallOutcome::complete(reply_1.clone()))
        .build();
    let c2 = CallRecord::builder()
        .id("c2")
        .sequence(2)
        .user_agent("claude-code/2.0.15")
        .thread(ThreadMetadata {
            id: "main".to_owned(),
            role: ThreadRole::User {
                matches_session: true,
            },
            labels: BTreeMap::new(),
            extensions: Extensions::new(),
        })
        .request(
            ModelRequest::builder()
                .model("claude-sonnet-4-5")
                .messages(vec![user_msg, reply_1.to_message(), tool_res])
                .build(),
        )
        .outcome(CallOutcome::complete(reply_2))
        .build();
    let worker = CallRecord::builder()
        .id("w1")
        .sequence(3)
        .thread(ThreadMetadata {
            id: "worker-1".to_owned(),
            role: ThreadRole::Delegated {
                parent: "main".to_owned(),
            },
            labels: BTreeMap::new(),
            extensions: Extensions::new(),
        })
        .request(
            ModelRequest::builder()
                .model("claude-sonnet-4-5")
                .messages(vec![Message::text(Role::User, "subtask")])
                .build(),
        )
        .outcome(CallOutcome::complete(
            ModelResponse::builder()
                .id("resp_w1")
                .model("claude-sonnet-4-5")
                .content(vec![ContentBlock::text("subtask done")])
                .build(),
        ))
        .build();

    let graph = MessageGraph::from_calls("sess-proj", [c1, c2, worker]).unwrap();
    let mut enrichment = BTreeMap::new();
    enrichment.insert(
        "c1".to_owned(),
        CallMetrics::builder()
            .started_at_ns(1_761_825_601_000_000_000)
            .observed_at_ns(1_761_825_602_000_000_000)
            .duration_ns(1_000_000_000)
            .time_to_first_token_ns(250_000_000)
            .provider("anthropic")
            .cost_usd(0.001)
            .cost_source("estimated")
            .request_id("c1")
            .build(),
    );
    enrichment.insert(
        "c2".to_owned(),
        CallMetrics::builder()
            .started_at_ns(1_761_825_603_000_000_000)
            .observed_at_ns(1_761_825_604_000_000_000)
            .duration_ns(1_000_000_000)
            .provider("anthropic")
            .cost_usd(0.0005)
            .cost_source("estimated")
            .request_id("c2")
            .build(),
    );

    let options = ProjectOptions::builder()
        .truncation(TruncationConfig {
            max_inline_bytes: Some(256),
            strategy: TruncationStrategy::Head,
            offload_blobs: true,
        })
        .build();
    let graph = graph.with_call_metrics(enrichment);
    let input = [SessionInput {
        graph: &graph,
        extensions: &[],
    }];
    let (doc, blobs) = project_sessions(&input, &options).unwrap();

    // Two sibling trajectories: root `main` and delegated `worker-1`.
    assert_eq!(doc.trajectories.len(), 2);
    let main = &doc.trajectories[0];
    let sub = &doc.trajectories[1];
    assert_eq!(main.trajectory_id, "main");
    assert_eq!(main.trajectory.child_trajectory_ids, vec!["worker-1"]);
    assert_eq!(sub.trajectory_id, "worker-1");
    assert_eq!(sub.trajectory.parent_trajectory_id.as_deref(), Some("main"));
    assert_eq!(sub.trajectory.parent_reason.as_deref(), Some("subagent"));
    assert_eq!(sub.trajectory.trajectory_depth, Some(1));

    for extensions in [
        &main.steps[1].extensions,
        &main.steps[1].actions[0].extensions,
    ] {
        let evidence = extensions
            .namespace(mpx_atif::v2::MPX_EVIDENCE_NAMESPACE)
            .unwrap();
        assert_eq!(evidence["provenance"], "observed");
    }

    // Verify inclusive token accounting on step 2 (c1): 100 uncached + 900 cached = 1000 input_tokens.
    let step2_metrics = main.steps[1].metrics.as_ref().unwrap();
    assert_eq!(step2_metrics.input_tokens, Some(1000));
    assert_eq!(step2_metrics.cache_read_tokens, Some(900));
    assert_eq!(step2_metrics.output_tokens, Some(50));
    assert_eq!(step2_metrics.reasoning_tokens, Some(20));
    assert_eq!(step2_metrics.time_to_first_token_ms, Some(250.0));

    // Verify oversized tool output was truncated and offloaded as a content-addressed blob.
    let out_part = &main.steps[1].actions[0].output[0];
    assert_eq!(out_part.text.as_deref().map(str::len), Some(256));
    let trunc = out_part
        .truncated_fields
        .get("text")
        .expect("truncated_fields['text']");
    assert_eq!(trunc.original_bytes, Some(4096));
    let blob_ref = trunc.blob.as_ref().expect("blob reference");
    assert!(
        blob_ref
            .digest
            .as_deref()
            .unwrap()
            .starts_with("urn:sha256:")
    );
    assert_eq!(blobs.len(), 1);
    assert_eq!(blobs[0].bytes, long_output.as_bytes());

    // Round-trip through `.atif.tar.zst` archive.
    let mut archive_bytes = Vec::new();
    write_archive_tar_zst(&doc, &blobs, None, &mut archive_bytes).unwrap();
    let extracted = read_archive_tar_zst(Cursor::new(&archive_bytes)).unwrap();
    assert_eq!(extracted.trajectories.trajectories.len(), 2);
    assert_eq!(
        extracted
            .blobs
            .get(&blobs[0].archive_path)
            .map(Vec::as_slice),
        Some(long_output.as_bytes())
    );
}

#[test]
fn transparent_zstd_and_gzip_ndjson_decompression() {
    let events = read_events_jsonl(Cursor::new(RFC0004B_SESSION_EVENTS)).unwrap();
    let (doc, _) = consolidate_events(&events, &ConsolidateOptions::default()).unwrap();
    let mut plain = Vec::new();
    write_trajectories_jsonl(&doc, &mut plain).unwrap();

    // Zstd compressed NDJSON.
    let zst = zstd::stream::encode_all(Cursor::new(&plain), 1).unwrap();
    let from_zst = read_trajectories_jsonl(Cursor::new(&zst)).unwrap();
    assert_eq!(from_zst.trajectories.len(), 2);

    // Gzip compressed NDJSON.
    let mut gz_enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    gz_enc.write_all(&plain).unwrap();
    let gz = gz_enc.finish().unwrap();
    let from_gz = read_trajectories_jsonl(Cursor::new(&gz)).unwrap();
    assert_eq!(from_gz.trajectories.len(), 2);

    let mut members = Vec::new();
    for line in plain.split_inclusive(|byte| *byte == b'\n') {
        let mut encoder = flate2::write::GzEncoder::new(&mut members, flate2::Compression::fast());
        encoder.write_all(line).unwrap();
        encoder.finish().unwrap();
    }
    assert_eq!(
        read_trajectories_jsonl(members.as_slice()).unwrap(),
        from_gz
    );
}

#[test]
fn step_session_must_match_parent_when_specified() {
    let input = r#"{"type":"meta","meta":{"schema_version":"ATIF-v2.0","document_type":"trajectories"}}
{"type":"trajectory","session_id":"a","trajectory_id":"t","trajectory":{}}
{"type":"step","session_id":"b","trajectory_id":"t","step":{"step_id":1,"source":"user"}}"#;
    let err = read_trajectories_jsonl(input.as_bytes()).unwrap_err();
    assert!(err.to_string().contains("step session_id"));
    let inherited = input.replace(r#""session_id":"b","#, "");
    let doc = read_trajectories_jsonl(inherited.as_bytes()).unwrap();
    assert_eq!(doc.trajectories[0].steps.len(), 1);
}

#[test]
#[allow(clippy::too_many_lines)]
fn consolidate_merges_catalogs_compaction_mcp_and_nested_branches() {
    // 1. Orthogonal MCP enrichment, explicit Step.start_time, catalog field-merge, compaction coalescing.
    let stream = r#"{"type":"meta","meta":{"schema_version":"ATIF-v2.0","document_type":"events"}}
{"type":"event","trajectory_id":"t1","event":{"event_id":"e0","timestamp":"2026-10-30T18:00:00Z","trajectory":{"agent":{"name":"agent","tools":[{"name":"Bash","description":"Run shell"}]},"environments":[{"name":"dev","os":"linux","cwd":"/repo","sandbox":{"type":"docker","network_restricted":true}}]}}}
{"type":"event","trajectory_id":"t1","event":{"event_id":"e1","timestamp":"2026-10-30T18:00:01Z","trajectory":{"agent":{"tools":[{"name":"Bash","executor":"environment"}]},"environments":[{"name":"dev","sandbox":{"image":"rust:1.88"}}]}}}
{"type":"event","trajectory_id":"t1","event":{"event_id":"e2","timestamp":"2026-10-30T18:00:05Z","step":{"source":"agent","start_time":"2026-10-30T18:00:02Z","content":[{"action_id":"a1"}],"actions":[{"action_id":"a1","type":"tool","name":"mcp__fs__read","canonical":{"file_read":{"path":"/etc/hosts"}}}]}}}
{"type":"event","trajectory_id":"t1","event":{"event_id":"e2b","timestamp":"2026-10-30T18:00:06Z","action":{"action_id":"a1","canonical":{"mcp":{"server":"fs","tool":"read"}}}}}
{"type":"event","trajectory_id":"t1","event":{"event_id":"e3","timestamp":"2026-10-30T18:00:07Z","step":{"source":"system","compaction":{"trigger":"limit","boundary":"replace","event_id_start":"e2","event_id_end":"e2","tokens_before":10000}}}}
{"type":"event","trajectory_id":"t1","event":{"event_id":"e4","timestamp":"2026-10-30T18:00:08Z","step":{"source":"system","compaction":{"summary":"Compacted summary","tokens_after":500}}}}
"#;
    let events = read_events_jsonl(Cursor::new(stream)).unwrap();
    let (doc, _) = consolidate_events(&events, &ConsolidateOptions::default()).unwrap();
    let traj = &doc.trajectories[0];

    let bash = &traj.trajectory.agent.as_ref().unwrap().tools[0];
    assert_eq!(bash.description.as_deref(), Some("Run shell"));
    assert_eq!(bash.executor.as_deref(), Some("environment"));
    let sandbox = traj.trajectory.environments[0].sandbox.as_ref().unwrap();
    assert_eq!(sandbox.sandbox_type.as_deref(), Some("docker"));
    assert_eq!(sandbox.image.as_deref(), Some("rust:1.88"));

    assert_eq!(traj.steps.len(), 2);
    assert_eq!(
        traj.steps[0].start_time.as_deref(),
        Some("2026-10-30T18:00:02Z")
    );
    let canonical = traj.steps[0].actions[0].canonical.as_ref().unwrap();
    assert_eq!(canonical.action_type.as_deref(), Some("file_read"));
    assert_eq!(
        canonical.file_read.as_ref().and_then(|f| f.path.as_deref()),
        Some("/etc/hosts")
    );
    assert_eq!(
        canonical.mcp.as_ref().and_then(|m| m.server.as_deref()),
        Some("fs")
    );

    let comp_step = &traj.steps[1];
    assert_eq!(comp_step.event_ids, vec!["e3", "e4"]);
    let comp = comp_step.compaction.as_ref().unwrap();
    assert_eq!(comp.step_id_start, Some(1));
    assert_eq!(comp.summary.as_deref(), Some("Compacted summary"));
    assert_eq!(comp.tokens_after, Some(500));

    // 2. Nested off-trunk branches and external child re-parenting.
    let nested = r#"{"type":"meta","meta":{"schema_version":"ATIF-v2.0","document_type":"events"}}
{"type":"event","session_id":"s1","trajectory_id":"root","event":{"event_id":"e1","timestamp":"2026-10-30T18:00:01Z","step":{"source":"user","content":[{"text":"start"}]}}}
{"type":"event","session_id":"s1","trajectory_id":"root","event":{"event_id":"e2","timestamp":"2026-10-30T18:00:02Z","step":{"source":"agent","content":[{"text":"b1-s2"}],"stop_reason":"completed"}}}
{"type":"event","session_id":"s1","trajectory_id":"root","event":{"event_id":"e3","timestamp":"2026-10-30T18:00:03Z","step":{"source":"user","content":[{"text":"b1-s3"}]}}}
{"type":"event","session_id":"s1","trajectory_id":"root","event":{"event_id":"e4","branch":{"after_event_id":"e2"},"timestamp":"2026-10-30T18:00:04Z","step":{"source":"agent","content":[{"text":"b2-off-e2"}],"stop_reason":"completed"}}}
{"type":"event","session_id":"s1","trajectory_id":"root","event":{"event_id":"e5","branch":{"after_event_id":"e1"},"timestamp":"2026-10-30T18:00:05Z","step":{"source":"agent","content":[{"text":"trunk"}],"stop_reason":"completed"}}}
{"type":"event","session_id":"s1","trajectory_id":"sub-1","event":{"event_id":"s-0","timestamp":"2026-10-30T18:00:02Z","trajectory":{"parent_trajectory_id":"root","parent_reason":"subagent","parent_event_id":"e2"}}}
{"type":"event","session_id":"s1","trajectory_id":"sub-1","event":{"event_id":"s-1","timestamp":"2026-10-30T18:00:02Z","step":{"source":"user","content":[{"text":"child"}]}}}
"#;
    let nested_events = read_events_jsonl(Cursor::new(nested)).unwrap();
    let (nested_doc, _) =
        consolidate_events(&nested_events, &ConsolidateOptions::default()).unwrap();
    let b1 = nested_doc
        .trajectories
        .iter()
        .find(|t| {
            t.steps
                .iter()
                .any(|s| s.event_ids.contains(&"e2".to_owned()))
        })
        .expect("branch 1");
    let b2 = nested_doc
        .trajectories
        .iter()
        .find(|t| {
            t.steps
                .iter()
                .any(|s| s.event_ids.contains(&"e4".to_owned()))
        })
        .expect("branch 2");
    assert_eq!(
        b2.trajectory.parent_trajectory_id.as_deref(),
        Some(b1.trajectory_id.as_str())
    );
    assert_eq!(b2.trajectory.parent_step_id, Some(2));
    assert_eq!(b2.trajectory.first_step_id, Some(3));
    let sub = nested_doc
        .trajectories
        .iter()
        .find(|t| t.trajectory_id == "sub-1")
        .expect("sub-1");
    assert_eq!(
        sub.trajectory.parent_trajectory_id.as_deref(),
        Some(b1.trajectory_id.as_str())
    );
    assert_eq!(sub.trajectory.parent_step_id, Some(2));
}

#[test]
#[allow(clippy::too_many_lines)]
fn project_delta_rollups_multi_session_uniqueness_and_json_truncation() {
    use mpx_atif::v2::{
        Action, AgentMetadata, AtifTrajectoriesDocument, ContentPart, DocumentMeta, Step,
        SubagentDefinition, Trajectory, TrajectoryWithSteps, apply_truncation,
    };

    let user_msg = Message::text(Role::User, "Hello");
    let reply_a = ModelResponse::builder()
        .id("resp_a")
        .model("claude-sonnet-4-5")
        .usage(Usage::builder().input_tokens(100).output_tokens(10).build())
        .content(vec![ContentBlock::text("Attempt A")])
        .build();
    let reply_b = ModelResponse::builder()
        .id("resp_b")
        .model("claude-sonnet-4-5")
        .usage(Usage::builder().input_tokens(200).output_tokens(20).build())
        .content(vec![ContentBlock::text("Attempt B")])
        .build();

    let mk_call = |id: &str, seq: u64, reply: ModelResponse| {
        CallRecord::builder()
            .id(id)
            .sequence(seq)
            .thread(ThreadMetadata {
                id: "main".to_owned(),
                role: ThreadRole::User {
                    matches_session: true,
                },
                labels: BTreeMap::new(),
                extensions: Extensions::new(),
            })
            .request(
                ModelRequest::builder()
                    .model("claude-sonnet-4-5")
                    .messages(vec![user_msg.clone()])
                    .build(),
            )
            .outcome(CallOutcome::complete(reply))
            .build()
    };

    let c1 = mk_call("c1", 1, reply_a);
    let c2 = mk_call("c2", 2, reply_b);
    let graph1 = MessageGraph::from_calls("sess-a", [c1, c2.clone()]).unwrap();
    let graph2 = MessageGraph::from_calls("sess-b", [c2]).unwrap();

    let options = ProjectOptions::builder()
        .include_evidence_extensions(false)
        .build();
    let (doc, _) = project_sessions(
        &[
            SessionInput {
                graph: &graph1,
                extensions: &[],
            },
            SessionInput {
                graph: &graph2,
                extensions: &[],
            },
        ],
        &options,
    )
    .unwrap();

    let ids: std::collections::HashSet<&str> = doc
        .trajectories
        .iter()
        .map(|t| t.trajectory_id.as_str())
        .collect();
    assert_eq!(ids.len(), doc.trajectories.len());

    let retry = doc
        .trajectories
        .iter()
        .find(|t| t.trajectory.parent_reason.as_deref() == Some("retry"))
        .expect("retry branch");
    assert!(retry.trajectory_id.ends_with("#retry-1"));
    assert_eq!(retry.trajectory.parent_steps_excluded, Some(true));
    let fm = retry.trajectory.final_metrics.as_ref().unwrap();
    assert_eq!(fm.total_steps, Some(1));
    assert_eq!(fm.total_input_tokens, Some(100));
    assert!(
        doc.meta
            .manifest
            .as_ref()
            .unwrap()
            .trajectories
            .iter()
            .all(|t| t.trajectory.final_metrics.is_some())
    );

    // Subagent system_instructions and structured JSON array truncation.
    let big_items: Vec<serde_json::Value> =
        (0..50).map(|i| json!(format!("item-{i:04}"))).collect();
    let mut data_map = serde_json::Map::new();
    data_map.insert(
        "rows".to_owned(),
        serde_json::Value::Array(big_items.clone()),
    );
    let mut args_map = serde_json::Map::new();
    args_map.insert("payload".to_owned(), serde_json::Value::Array(big_items));
    let mut trunc_doc = AtifTrajectoriesDocument::builder()
        .meta(
            DocumentMeta::builder()
                .document_type(DocumentType::Trajectories)
                .build(),
        )
        .trajectories(vec![
            TrajectoryWithSteps::builder()
                .trajectory_id("t1")
                .trajectory(
                    Trajectory::builder()
                        .agent(
                            AgentMetadata::builder()
                                .name("test")
                                .subagents(vec![
                                    SubagentDefinition::builder()
                                        .name("worker")
                                        .system_instructions("s".repeat(512))
                                        .build(),
                                ])
                                .build(),
                        )
                        .build(),
                )
                .steps(vec![
                    Step::builder()
                        .step_id(1)
                        .source("agent")
                        .content(vec![ContentPart::data(data_map)])
                        .actions(vec![
                            Action::builder()
                                .action_id("a1")
                                .name("batch")
                                .arguments(args_map)
                                .build(),
                        ])
                        .build(),
                ])
                .build(),
        ])
        .build();
    let blobs = apply_truncation(
        &mut trunc_doc,
        &TruncationConfig {
            max_inline_bytes: Some(64),
            strategy: TruncationStrategy::Head,
            offload_blobs: true,
        },
    );
    let sub = &trunc_doc.trajectories[0]
        .trajectory
        .agent
        .as_ref()
        .unwrap()
        .subagents[0];
    assert!(sub.truncated_fields.contains_key("system_instructions"));
    let part = &trunc_doc.trajectories[0].steps[0].content[0];
    assert_eq!(
        part.truncated_fields["data.rows"]
            .blob
            .as_ref()
            .map(|b| b.media_type.as_str()),
        Some("application/json")
    );
    assert!(part.data.as_ref().unwrap()["rows"].is_array());
    assert!(
        trunc_doc.trajectories[0].steps[0].actions[0]
            .truncated_fields
            .contains_key("arguments.payload")
    );
    assert_eq!(blobs.len(), 2);
}

#[test]
#[allow(clippy::too_many_lines)]
fn projects_call_record_and_session_events_round_trip_through_consolidation() {
    let user_msg = Message::text(Role::User, "Run tests");
    let reply_a = ModelResponse::builder()
        .id("resp_a")
        .model("claude-sonnet-4-5")
        .usage(Usage::builder().input_tokens(100).output_tokens(10).build())
        .content(vec![ContentBlock::text("Old attempt")])
        .build();
    let reply_b = ModelResponse::builder()
        .id("resp_b")
        .model("claude-sonnet-4-5")
        .usage(Usage::builder().input_tokens(150).output_tokens(20).build())
        .content(vec![ContentBlock::tool_call(
            "call_1",
            "Bash",
            r#"{"command":"cargo test"}"#,
        )])
        .build();
    let tool_res = Message::builder()
        .role(Role::Tool)
        .content(vec![ContentBlock::ToolResult {
            call_id: "call_1".into(),
            name: Some("Bash".to_owned()),
            content: vec![ContentBlock::text("ok")],
            discovered_tools: None,
            is_error: Some(false),
            extensions: Extensions::new(),
        }])
        .build();
    let reply_c = ModelResponse::builder()
        .id("resp_c")
        .model("claude-sonnet-4-5")
        .usage(Usage::builder().input_tokens(200).output_tokens(15).build())
        .content(vec![ContentBlock::text("All passed")])
        .build();

    let c1 = CallRecord::builder()
        .id("c1")
        .sequence(1)
        .user_agent("claude-code/2.0.15")
        .thread(ThreadMetadata {
            id: "main".to_owned(),
            role: ThreadRole::User {
                matches_session: true,
            },
            labels: BTreeMap::new(),
            extensions: Extensions::new(),
        })
        .request(
            ModelRequest::builder()
                .model("claude-sonnet-4-5")
                .messages(vec![user_msg.clone()])
                .build(),
        )
        .outcome(CallOutcome::complete(reply_a))
        .build();
    let c2 = CallRecord::builder()
        .id("c2")
        .sequence(2)
        .user_agent("claude-code/2.0.15")
        .thread(ThreadMetadata {
            id: "main".to_owned(),
            role: ThreadRole::User {
                matches_session: true,
            },
            labels: BTreeMap::new(),
            extensions: Extensions::new(),
        })
        .request(
            ModelRequest::builder()
                .model("claude-sonnet-4-5")
                .messages(vec![user_msg.clone()])
                .build(),
        )
        .outcome(CallOutcome::complete(reply_b.clone()))
        .build();
    let c3 = CallRecord::builder()
        .id("c3")
        .sequence(3)
        .user_agent("claude-code/2.0.15")
        .thread(ThreadMetadata {
            id: "main".to_owned(),
            role: ThreadRole::User {
                matches_session: true,
            },
            labels: BTreeMap::new(),
            extensions: Extensions::new(),
        })
        .request(
            ModelRequest::builder()
                .model("claude-sonnet-4-5")
                .messages(vec![user_msg, reply_b.to_message(), tool_res])
                .build(),
        )
        .outcome(CallOutcome::complete(reply_c))
        .build();

    // 1. Standalone CallRecord -> EventRecords -> NDJSON -> consolidate_events.
    let single_events = project_call_record_events(
        Some("sess-ev"),
        "main",
        &c3,
        None,
        &EventsOptions::default(),
    )
    .unwrap();
    assert_eq!(single_events.last().unwrap().event.event_id, "c3");
    let single_doc = AtifEventsDocument::builder()
        .meta(
            DocumentMeta::builder()
                .document_type(DocumentType::Events)
                .build(),
        )
        .events(single_events)
        .build();
    let mut single_buf = Vec::new();
    write_events_jsonl(&single_doc, &mut single_buf).unwrap();
    let parsed_single = read_events_jsonl(Cursor::new(&single_buf)).unwrap();
    let (single_cons, _) =
        consolidate_events(&parsed_single, &ConsolidateOptions::default()).unwrap();
    assert_eq!(single_cons.trajectories.len(), 1);
    assert_eq!(single_cons.trajectories[0].steps.len(), 3);
    assert_eq!(
        single_cons.trajectories[0].steps[1].actions[0].errored,
        Some(false)
    );
    assert_eq!(
        single_cons.trajectories[0].steps[1].actions[0].output[0]
            .text
            .as_deref(),
        Some("ok")
    );

    // 2. MessageGraph session (with retry branch) -> events -> consolidate_events.
    let mut graph = MessageGraph::from_calls("sess-ev", [c1, c2, c3]).unwrap();
    graph
        .push_event(
            mpx_graph::Event::builder()
                .id("mpx.action")
                .timestamp_ns(1_800_000_000)
                .duration_ns(2_000_000)
                .name("tool.execution")
                .signal(mpx_graph::Signal::Interval)
                .attributes(BTreeMap::from([
                    ("mpx.call_id".into(), serde_json::json!("c2")),
                    ("tool_call_id".into(), serde_json::json!("call_1")),
                    ("turn_id".into(), serde_json::json!("turn-1")),
                ]))
                .build(),
        )
        .unwrap();
    graph
        .push_event(
            mpx_graph::Event::builder()
                .id("mpx.approval")
                .timestamp_ns(1_800_000_000)
                .duration_ns(2_000_000)
                .name("tool.decision")
                .signal(mpx_graph::Signal::Instant)
                .attributes(BTreeMap::from([
                    ("mpx.call_id".into(), serde_json::json!("c2")),
                    ("tool_call_id".into(), serde_json::json!("call_1")),
                    ("turn_id".into(), serde_json::json!("turn-1")),
                    ("decision".into(), serde_json::json!("approved")),
                    ("source".into(), serde_json::json!("user")),
                ]))
                .build(),
        )
        .unwrap();

    let events_doc = project_session_events(
        &[SessionInput {
            graph: &graph,
            extensions: &[],
        }],
        &EventsOptions::default(),
    )
    .unwrap();
    let mut buf = Vec::new();
    write_events_jsonl(&events_doc, &mut buf).unwrap();
    let decoded = read_events_jsonl(Cursor::new(&buf)).unwrap();
    let (consolidated, _) = consolidate_events(&decoded, &ConsolidateOptions::default()).unwrap();

    assert_eq!(consolidated.trajectories.len(), 2);
    let trunk = &consolidated.trajectories[0];
    assert_eq!(trunk.trajectory_id, "main");
    assert_eq!(trunk.steps.len(), 3);
    let action = &trunk.steps[1].actions[0];
    assert_eq!(action.errored, Some(false));
    assert_eq!(action.metrics.as_ref().unwrap().duration_ms, Some(2.0));
    assert_eq!(action.approval.as_ref().unwrap().decision, "approved");
    assert_eq!(action.end_time.as_deref(), Some("1970-01-01T00:00:01.802Z"));
    assert!(trunk.steps[1].extensions.namespace("mpx.turn").is_some());
    assert_eq!(
        trunk.steps[1].actions[0].output[0].text.as_deref(),
        Some("ok")
    );
    let retry = &consolidated.trajectories[1];
    assert_eq!(
        retry.trajectory.parent_trajectory_id.as_deref(),
        Some("main")
    );
    assert_eq!(retry.trajectory.parent_reason.as_deref(), Some("retry"));
    assert_eq!(retry.trajectory.parent_steps_excluded, Some(true));
    assert_eq!(retry.steps.len(), 1);
    assert_eq!(
        retry.steps[0].content[0].text.as_deref(),
        Some("Old attempt")
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn linked_events_export_their_attributes_and_preserve_timing_rollups() {
    use mpx_graph::{Event, Signal, TraceContext};
    use std::collections::BTreeMap;

    let reply = ModelResponse::builder()
        .id("resp-1")
        .model("gemini-2.5-pro")
        .content(vec![
            ContentBlock::text("Starting"),
            ContentBlock::tool_call("other", "noop", "{}"),
            ContentBlock::tool_call("call_1", "shell", r#"{"cmd":"ls"}"#),
        ])
        .usage(Usage::builder().input_tokens(10).output_tokens(5).build())
        .build();
    let mut c1 = CallRecord::builder()
        .id("c1")
        .sequence(1)
        .thread(ThreadMetadata {
            id: "main".to_owned(),
            role: ThreadRole::User {
                matches_session: true,
            },
            labels: BTreeMap::new(),
            extensions: Extensions::new(),
        })
        .request(
            ModelRequest::builder()
                .model("gemini-2.5-pro")
                .messages(vec![Message::text(Role::User, "run")])
                .build(),
        )
        .outcome(CallOutcome::complete(reply))
        .build();
    let trace_id = [
        0x4b, 0xf9, 0x2f, 0x35, 0x77, 0xb3, 0x4d, 0xa6, 0xa3, 0xce, 0x92, 0x9d, 0x0e, 0x0e, 0x47,
        0x36,
    ];
    let span_id = [0xb7, 0xad, 0x6b, 0x71, 0x69, 0x20, 0x33, 0x31];
    let parent_id = [0x00, 0xf0, 0x67, 0xaa, 0x0b, 0xa9, 0x02, 0xb7];
    c1.links.trace = Some(TraceContext {
        trace_id,
        span_id: None,
        parent_span_id: Some(span_id),
        flags: 1,
    });

    let mut snapshot = MessageGraph::from_calls("sess-otel", [c1]).unwrap();
    snapshot
        .push_event(
            Event::builder()
                .id("span-1")
                .timestamp_ns(1_234_567_891)
                .duration_ns(4_441_125_000)
                .trace(TraceContext {
                    trace_id,
                    span_id: Some(span_id),
                    parent_span_id: Some(parent_id),
                    flags: 1,
                })
                .source("antigravity")
                .name("antigravity.gen_ai.usage")
                .signal(Signal::Interval)
                .attributes(BTreeMap::from([(
                    "antigravity.execution_id".into(),
                    serde_json::json!("exec-1"),
                )]))
                .build(),
        )
        .unwrap();
    snapshot
        .push_event(
            Event::builder()
                .id("log-1")
                .timestamp_ns(5_441_000_000)
                .trace(TraceContext {
                    trace_id,
                    span_id: Some(span_id),
                    parent_span_id: None,
                    flags: 0,
                })
                .source("antigravity")
                .name("antigravity.step.completed")
                .signal(Signal::Instant)
                .attributes(BTreeMap::from([
                    ("turn.id".into(), serde_json::json!("exec-1")),
                    ("turn_id".into(), serde_json::json!("exec-1")),
                    ("antigravity.step.index".into(), serde_json::json!(1)),
                    (
                        "antigravity.step.type".into(),
                        serde_json::json!("PLANNER_RESPONSE"),
                    ),
                ]))
                .build(),
        )
        .unwrap();
    snapshot
        .push_event(
            Event::builder()
                .id("tool-1")
                .timestamp_ns(2_000_000_000)
                .duration_ns(5_000_000)
                .name("tool.execution")
                .signal(Signal::Interval)
                .attributes(BTreeMap::from([
                    ("mpx.call_id".into(), serde_json::json!("c1")),
                    ("tool_call_id".into(), serde_json::json!("call_1")),
                ]))
                .build(),
        )
        .unwrap();

    let mut metrics = BTreeMap::new();
    metrics.insert(
        "c1".to_owned(),
        CallMetrics::builder()
            .cost_usd(0.0125)
            .cost_source("estimated")
            .build(),
    );
    let graph = snapshot.with_call_metrics(metrics);
    let (doc, _) = project_sessions(
        &[SessionInput {
            graph: &graph,
            extensions: &[],
        }],
        &ProjectOptions::default(),
    )
    .unwrap();

    let traj = &doc.trajectories[0];
    let agent_step = &traj.steps[1];
    assert_eq!(
        agent_step.extensions.namespace("mpx.turn").unwrap()["id"],
        "exec-1"
    );
    let wire_step = serde_json::to_value(agent_step).unwrap();
    assert_eq!(
        serde_json::from_value::<mpx_atif::v2::Step>(wire_step.clone()).unwrap(),
        *agent_step
    );
    let events = &wire_step["extensions"]["mpx.events"];
    assert_eq!(events.as_array().unwrap().len(), 2);
    assert_eq!(
        events[0],
        json!({
            "id": "span-1",
            "trace": {
                "trace_id": "4bf92f3577b34da6a3ce929d0e0e4736",
                "span_id": "b7ad6b7169203331",
                "parent_span_id": "00f067aa0ba902b7",
                "flags": 1
            },
            "source": "antigravity",
            "timestamp": "1970-01-01T00:00:01.234567891Z",
            "duration_ms": 4441.125,
            "name": "antigravity.gen_ai.usage",
            "kind": "interval",
            "attributes": {"antigravity.execution_id": "exec-1"}
        })
    );
    assert_eq!(events[1]["timestamp"], "1970-01-01T00:00:05.441Z");
    assert_eq!(
        events[1]["trace"],
        json!({
            "trace_id": "4bf92f3577b34da6a3ce929d0e0e4736",
            "span_id": "b7ad6b7169203331"
        })
    );
    assert_eq!(events[1]["kind"], "instant");
    assert!(events[1].get("duration_ms").is_none());
    assert_eq!(
        events[1]["attributes"]["antigravity.step.type"],
        "PLANNER_RESPONSE"
    );

    let v1 = mpx_atif::v1::at_tip(&graph, "c1").unwrap();
    let step = &v1["steps"][1];
    assert_eq!(&step["extra"]["mpx.events"], events);
    assert!(v1["steps"][0].get("extra").is_none());
    assert!(step["tool_calls"][0].get("extra").is_none());
    let tool = &step["tool_calls"][1];
    assert_eq!(tool["tool_call_id"], "call_1");
    let action_events = &wire_step["actions"][1]["extensions"]["mpx.events"];
    assert_eq!(&tool["extra"]["mpx.events"], action_events);
    assert_eq!(action_events[0]["name"], "tool.execution");
    assert_eq!(action_events[0]["duration_ms"], 5);
    assert_eq!(action_events[0]["id"], "tool-1");
    assert!(action_events[0].get("sequence").is_none());
    assert!(action_events[0].get("trace").is_none());
    assert!(action_events[0].get("source").is_none());
    let empty = json!({"step_id": 1, "source": "user", "extensions": {"mpx.events": []}});
    let decoded: mpx_atif::v2::Step = serde_json::from_value(empty).unwrap();
    assert_eq!(
        serde_json::to_value(decoded).unwrap()["extensions"]["mpx.events"],
        json!([])
    );

    // Timed tool action must not inflate total_llm_calls or clear total_cost_usd.
    let fm = traj.trajectory.final_metrics.as_ref().unwrap();
    assert_eq!(fm.total_llm_calls, Some(1));
    assert_eq!(fm.total_cost_usd, Some(0.0125));
}
