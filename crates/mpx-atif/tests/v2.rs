//! Integration tests for final ATIF v2.0 across consolidation,
//! `MessageGraph` projection, Delta/Self-Contained branching, truncation, and `.atif.tar.zst` I/O.

use std::{
    collections::BTreeMap,
    io::{Cursor, Write as _},
};

use mpx_atif::v2::{
    AtifEventsDocument, ConsolidateOptions, DocumentMeta, DocumentType, EventsOptions,
    ProjectOptions, SCHEMA_VERSION, SessionInput, TruncationConfig, TruncationInfo,
    TruncationStrategy, consolidate_events, project_call_record_events, project_session_events,
    project_sessions, read_archive_tar_zst, read_events_jsonl, read_events_jsonl_strict,
    read_trajectories_jsonl, write_archive_tar_zst, write_events_jsonl, write_trajectories_jsonl,
};
use mpx_graph::{CallMetrics, CallOutcome, CallRecord, MessageGraph, ThreadMetadata, ThreadRole};
use mpx_model::{
    Block, Extensions, Message, ModelRequest, ModelResponse, Role, Tool, ToolMetadata,
    ToolResultBlock, Usage,
};
use serde_json::json;

#[test]
fn compaction_links_survive_trajectory_and_event_exports() {
    let checkpoint = Block::native(
        mpx_model::Protocol::Messages,
        json!({"type": "compaction", "content": "Progress"}),
        vec![],
    );
    let call = |id: &str, sequence, messages: Vec<Message>, output| {
        let response = ModelResponse::builder()
            .id(id)
            .content([output])
            .usage(Usage::builder().output_tokens(5).build())
            .build();
        CallRecord::new(id, sequence, ModelRequest::new("test", messages), response)
    };
    let prompt = Message::user("continue");
    let marker = Message::new(Role::Assistant, [checkpoint.clone()]);
    let before = call("before", 1, vec![prompt.clone()], checkpoint);
    let after = call("after", 2, vec![prompt, marker], Block::text("done"));
    let graph = MessageGraph::from_calls("session", [before, after]).unwrap();
    let inputs = [SessionInput {
        graph: &graph,
        extensions: &[],
    }];

    let (doc, _) = project_sessions(&inputs, &ProjectOptions::default()).unwrap();
    let mut bytes = Vec::new();
    write_trajectories_jsonl(&doc, &mut bytes).unwrap();
    let decoded = read_trajectories_jsonl(Cursor::new(bytes)).unwrap();
    let events = project_session_events(&inputs, &EventsOptions::default()).unwrap();
    let (consolidated, _) = consolidate_events(&events, &ConsolidateOptions::default()).unwrap();

    for doc in [decoded, consolidated] {
        let steps = &doc.trajectories[0].steps;
        let compact = steps[2].compaction.as_ref().unwrap();
        assert_eq!(compact.replayed_step_ids().collect::<Vec<_>>(), [1]);
        assert_eq!(compact.summary.as_deref(), Some("Progress"));
        assert_eq!(
            (compact.step_id_start, compact.step_id_end),
            (Some(1), Some(2))
        );
        assert!(steps[2].metrics.is_none());
        assert_eq!(steps[3].metrics.as_ref().unwrap().output_tokens, Some(5));
    }
}

#[test]
fn local_media_requires_verified_bytes_once_across_both_documents() {
    use mpx_atif::v2::write_archive_tar_zst_with_resolver;
    use mpx_model::{BlobReference, ImageBlock, MediaSource};
    use sha2::{Digest as _, Sha256};

    let bytes = b"stored image";
    let urn = BlobReference::sha256_urn(&Sha256::digest(bytes).into());
    let reference = BlobReference::builder()
        .digest(&urn)
        .size_bytes(bytes.len() as u64)
        .media_type("image/png")
        .filename("original.png")
        .build();
    let image = Block::Image(ImageBlock::new(MediaSource::blob(reference)));
    let external = BlobReference::builder()
        .uri("https://example.org/picture")
        .media_type("image/png")
        .build();
    let remote = Block::Image(ImageBlock::new(MediaSource::blob(external)));
    let call = CallRecord::new(
        "call",
        1,
        ModelRequest::new(
            "model",
            [Message::new(Role::User, [image.clone(), image, remote])],
        ),
        ModelResponse::text("done"),
    );
    let graph = MessageGraph::from_calls("session", [call]).unwrap();
    let input = [SessionInput {
        graph: &graph,
        extensions: &[],
    }];
    let options = ProjectOptions::builder()
        .truncation(TruncationConfig {
            offload_blobs: true,
            ..Default::default()
        })
        .build();
    let (mut doc, blobs) = project_sessions(&input, &options).unwrap();
    let events = project_session_events(&input, &EventsOptions::default()).unwrap();
    assert_eq!(blobs, []);
    assert!(write_archive_tar_zst(&doc, &blobs, None, Vec::new()).is_err());
    for wrong in [vec![0; bytes.len()], vec![0]] {
        assert!(
            write_archive_tar_zst_with_resolver(&doc, &[], None, Vec::new(), |_| Ok(Some(
                wrong.clone()
            )))
            .is_err()
        );
    }
    let mut calls = Vec::new();
    let mut encoded = Vec::new();
    write_archive_tar_zst_with_resolver(&doc, &[], Some(&events), &mut encoded, |digest| {
        calls.push(digest.to_owned());
        Ok(Some(bytes.to_vec()))
    })
    .unwrap();
    assert_eq!(calls, std::slice::from_ref(&urn));
    let decoded = read_archive_tar_zst(encoded.as_slice()).unwrap();
    assert_eq!(decoded.blobs.len(), 1);
    let hex = urn.strip_prefix("urn:sha256:").unwrap();
    let path = format!("blobs/sha256/{}/{hex}", &hex[..2]);
    assert_eq!(&decoded.blobs[&path], bytes);
    assert_eq!(decoded.trajectories, doc);
    assert_eq!(decoded.events.as_ref(), Some(&events));
    let mut json = Vec::new();
    write_trajectories_jsonl(&doc, &mut json).unwrap();
    // Construct archives without the writer's validation to exercise the reader.
    for payload in [None, Some(b"wrong".as_slice())] {
        let mut tar = tar::Builder::new(Vec::new());
        for (name, data) in std::iter::once(("atif.jsonl", json.as_slice()))
            .chain(payload.map(|data| (path.as_str(), data)))
        {
            let mut header = tar::Header::new_ustar();
            header.set_size(data.len() as u64);
            tar.append_data(&mut header, name, data).unwrap();
        }
        let invalid = zstd::encode_all(tar.into_inner().unwrap().as_slice(), 1).unwrap();
        assert!(read_archive_tar_zst(invalid.as_slice()).is_err());
    }
    doc.trajectories[0].steps[0].content[0]
        .source
        .as_mut()
        .unwrap()
        .blob
        .size_bytes = Some(0);
    assert!(
        write_archive_tar_zst_with_resolver(&doc, &[], None, Vec::new(), |_| Ok(Some(
            bytes.to_vec()
        )))
        .is_err()
    );
    doc.trajectories.clear();
    assert!(write_archive_tar_zst(&doc, &[], Some(&events), Vec::new()).is_err());
}

#[test]
fn media_and_modified_fields_share_bytes_but_keep_their_own_media_types() {
    let image = Block::Image(mpx_model::ImageBlock::new(mpx_model::MediaSource::Base64 {
        media_type: "image/png".into(),
        data: "aGVsbG8=".into(),
    }));
    let call = CallRecord::new(
        "call",
        1,
        ModelRequest::new("test", [Message::new(Role::User, [image])]),
        ModelResponse::text("hello"),
    );
    let graph = MessageGraph::from_calls("s", [call]).unwrap();
    let inputs = [SessionInput {
        graph: &graph,
        extensions: &[],
    }];
    for limit in [None, Some(2)] {
        let opts = ProjectOptions::builder()
            .truncation(TruncationConfig {
                max_inline_bytes: limit,
                offload_blobs: true,
                ..Default::default()
            })
            .build();
        let (doc, blobs) = project_sessions(&inputs, &opts).unwrap();
        assert_eq!(blobs.len(), 1);
        assert_eq!(blobs[0].bytes, b"hello");
        let steps = &doc.trajectories[0].steps;
        let media = &steps[0].content[0].source.as_ref().unwrap().blob;
        assert_eq!(media.media_type, "image/png");
        if limit.is_some() {
            let text = steps[1].content[0].modified_fields["text"]
                .truncation
                .as_ref()
                .unwrap()
                .blob
                .as_ref()
                .unwrap();
            assert_eq!(text.media_type, "text/plain");
            assert_eq!(text.digest, media.digest);
        }
        let mut encoded = Vec::new();
        write_archive_tar_zst(&doc, &blobs, None, &mut encoded).unwrap();
        let decoded = read_archive_tar_zst(encoded.as_slice()).unwrap();
        assert_eq!(decoded.blobs.len(), 1);
        assert_eq!(decoded.trajectories, doc);
    }
}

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
    use mpx_model::BlobReference;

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
fn trajectory_ownership_is_checked_before_deduplicating_events() {
    let event = |id: &str, session: Option<&str>| {
        json!({
            "type": "event", "session_id":session, "trajectory_id":"t",
            "event":{"event_id":id,"timestamp":"2026-10-30T18:00:01Z",
                     "step":{"source":"user","content":[{"text":"hello"}]}}
        })
    };
    let project = |first, second| {
        let rows = format!("{first}\n{second}\n");
        let events = read_events_jsonl(rows.as_bytes()).unwrap();
        consolidate_events(&events, &ConsolidateOptions::default())
    };
    for id in ["a", "b"] {
        let err = project(event("a", Some("s1")), event(id, Some("s2"))).unwrap_err();
        assert!(err.to_string().contains("session_id"));
    }
    for session in [None, Some(""), Some("s1")] {
        let (doc, _) = project(event("a", session), event("a", Some("s1"))).unwrap();
        assert_eq!(doc.trajectories.len(), 1);
        assert_eq!(doc.trajectories[0].session_id.as_deref(), Some("s1"));
        assert_eq!(doc.trajectories[0].steps.len(), 1);
    }
}

#[test]
fn extension_ownership_must_agree_with_the_target_trajectory() {
    let mut events = read_events_jsonl(REFERENCE_SESSION_EVENTS.as_bytes()).unwrap();
    let (mut doc, _) = consolidate_events(&events, &ConsolidateOptions::default()).unwrap();
    events.extensions[0].session_id = Some("other".into());
    assert!(consolidate_events(&events, &ConsolidateOptions::default()).is_err());
    assert!(write_archive_tar_zst(&doc, &[], Some(&events), Vec::new()).is_err());
    doc.extensions.clone_from(&events.extensions);
    assert!(write_archive_tar_zst(&doc, &[], None, Vec::new()).is_err());
    events.extensions[0].trajectory_id = None;
    assert!(consolidate_events(&events, &ConsolidateOptions::default()).is_ok());
}

#[test]
fn archive_rejects_inconsistent_trajectory_ownership_across_documents() {
    let row = br#"{"type":"event","session_id":"s1","trajectory_id":"t","event":{"event_id":"a","timestamp":"2026-10-30T18:00:01Z","step":{"source":"user"}}}"#;
    let mut events = read_events_jsonl(row.as_slice()).unwrap();
    let (doc, _) = consolidate_events(&events, &ConsolidateOptions::default()).unwrap();
    events.events[0].session_id = Some("s2".into());
    let error = write_archive_tar_zst(&doc, &[], Some(&events), Vec::new()).unwrap_err();
    assert!(error.to_string().contains("session_id"));
}

#[test]
fn consolidation_preserves_deep_ancestry_and_rejects_cycles() {
    let mut rows = String::new();
    for index in 1..=80 {
        let row = json!({"type":"event","session_id":"s","trajectory_id":index.to_string(),
        "event":{"event_id":"a","timestamp":"2026-10-30T18:00:01Z","trajectory":{
            "parent_trajectory_id": (index > 1).then(|| (index - 1).to_string())
        }}});
        rows.push_str(&row.to_string());
        rows.push('\n');
    }
    let mut events = read_events_jsonl(rows.as_bytes()).unwrap();
    let opts = ConsolidateOptions::default();
    let (doc, _) = consolidate_events(&events, &opts).unwrap();
    let last = &doc.trajectories.last().unwrap().trajectory;
    assert_eq!(last.trajectory_depth, Some(79));
    let expected: Vec<_> = (1..80).map(|id| id.to_string()).collect();
    assert_eq!(last.ancestor_trajectory_ids.as_ref().unwrap(), &expected);
    events.events[0]
        .event
        .trajectory
        .as_mut()
        .unwrap()
        .parent_trajectory_id = Some("80".into());
    let err = consolidate_events(&events, &opts).unwrap_err();
    assert!(err.to_string().contains("cycle"));
}

#[test]
fn crash_recovery_accepts_only_torn_final_utf8() {
    let first = br#"{"type":"event","trajectory_id":"t","event":{"timestamp":"2026-10-30T18:00:01Z","event_id":"one","step":{"source":"user"}}}
"#;
    let second = br#"{"type":"event","trajectory_id":"t","event":{"event_id":"two","step":{"source":"user","content":[{"text":""#;
    for split in 1..4 {
        let torn = [&first[..], second, &"🌍".as_bytes()[..split]].concat();
        let recovered = read_events_jsonl(&torn[..]).unwrap();
        assert_eq!(recovered.events.len(), 1);
        assert_eq!(recovered.events[0].event.event_id, "one");
        assert!(read_events_jsonl_strict(&torn[..]).is_err());
        let middle = [&torn[..], b"\n", first].concat();
        assert!(read_events_jsonl(&middle[..]).is_err());
    }
    let invalid = [&first[..], second, b"\xff"].concat();
    assert!(read_events_jsonl(&invalid[..]).is_err());
}

#[test]
fn repeated_event_headers_cannot_change_schema_mid_stream() {
    let current =
        r#"{"type":"meta","meta":{"schema_version":"ATIF-v2.0","document_type":"events"}}"#;
    let future = current.replace("v2.0", "v2.1");
    let event = r#"{"type":"event","trajectory_id":"t","event":{"timestamp":"2026-10-30T18:00:01Z","event_id":"one","step":{"source":"user"}}}"#;
    let next = event.replace("one", "two");
    for (a, b) in [
        (current, future.as_str()),
        (&future, current),
        ("", &future),
    ] {
        let mixed = format!("{a}\n{event}\n{b}\n{next}\n");
        assert!(read_events_jsonl(mixed.as_bytes()).is_err());
        assert!(read_events_jsonl_strict(mixed.as_bytes()).is_err());
    }
    for header in [current, &future] {
        let input = format!("{header}\n{event}\n{header}\n{next}\n");
        let doc = read_events_jsonl_strict(input.as_bytes()).unwrap();
        let mut out = Vec::new();
        write_events_jsonl(&doc, &mut out).unwrap();
        let reread = read_events_jsonl_strict(&out[..]).unwrap();
        assert_eq!(reread.events.len(), 2);
        assert_eq!(reread.events, doc.events);
    }
}

#[test]
fn finalized_events_require_complete_values_but_no_trailing_newline() {
    let valid = br#"{"type":"meta","meta":{"schema_version":"ATIF-v2.0","document_type":"events"}}
{"type":"event","trajectory_id":"t","event":{"timestamp":"2026-10-30T18:00:01Z","event_id":"one","step":{"source":"user"}}}"#;
    let complete = read_events_jsonl_strict(valid.as_slice()).unwrap();
    assert_eq!(complete.events.len(), 1);
    let truncated = &valid[..valid.len() - 1];
    assert!(read_events_jsonl_strict(truncated).is_err());
    assert_eq!(read_events_jsonl(truncated).unwrap().events.len(), 0);
    let broken_middle = [truncated, b"\n", valid].concat();
    assert!(read_events_jsonl(broken_middle.as_slice()).is_err());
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
            assert!(read(&format!("{header}\n{invalid}\n")).is_err());
            assert!(read(&format!("{header}\n{invalid}")).is_err());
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

const REFERENCE_SESSION_EVENTS: &str = r#"{"type":"meta","meta":{"schema_version":"ATIF-v2.0","document_type":"events","create_time":"2026-10-30T18:00:00Z"}}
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
fn consolidates_reference_session() {
    let events = read_events_jsonl(Cursor::new(REFERENCE_SESSION_EVENTS)).unwrap();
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

#[test]
fn final_field_modifications_survive_consolidation_and_offloading() {
    let input = br#"{"type":"meta","meta":{"schema_version":"ATIF-v2.0","document_type":"events"}}
{"type":"event","trajectory_id":"t1","event":{"event_id":"e0","timestamp":"2026-10-30T18:00:00Z","trajectory":{"agent":{"name":"fixture"}}}}
{"type":"event","trajectory_id":"t1","event":{"event_id":"e1","timestamp":"2026-10-30T18:00:01Z","step":{"source":"user","content":[{"text":"before"},{"text":"[masked] work item","modified_fields":{"text":{"redactions":[{"strategy":"masked","reason":"secret","count":1},{}],"extensions":{"com.example.review":{"source":"fixture"}}}}}]}}}
"#;
    let events = read_events_jsonl(input.as_slice()).unwrap();
    let options = ConsolidateOptions::builder()
        .truncation(TruncationConfig {
            max_inline_bytes: Some(8),
            offload_blobs: true,
            ..TruncationConfig::default()
        })
        .build();
    let (doc, blobs) = consolidate_events(&events, &options).unwrap();
    let content = &doc.trajectories[0].steps[0].content;
    assert_eq!(content.len(), 2);
    assert_eq!(content[0].text.as_deref(), Some("before"));
    assert_eq!(content[1].text.as_deref(), Some("[masked]"));

    let field = &content[1].modified_fields["text"];
    let original =
        &events.events[1].event.step.as_ref().unwrap().content[1].modified_fields["text"];
    assert_eq!(field.redactions, original.redactions);
    assert_eq!(field.extensions, original.extensions);
    let blob = field.truncation.as_ref().unwrap().blob.as_ref().unwrap();
    assert_eq!(blobs.len(), 1);
    assert_eq!(blobs[0].bytes, b"[masked] work item");

    let mut archive = Vec::new();
    write_archive_tar_zst(&doc, &blobs, Some(&events), &mut archive).unwrap();
    let decoded = read_archive_tar_zst(archive.as_slice()).unwrap();
    assert_eq!(decoded.trajectories, doc);
    assert_eq!(decoded.events.as_ref(), Some(&events));
    assert_eq!(decoded.blobs[blob.uri.as_ref().unwrap()], blobs[0].bytes);
}

#[test]
fn final_canonical_action_fields_survive_event_updates() {
    let input = br#"{"type":"meta","meta":{"schema_version":"ATIF-v2.0","document_type":"events"}}
{"type":"event","trajectory_id":"t1","event":{"event_id":"e0","timestamp":"2026-10-30T18:00:00Z","trajectory":{"agent":{"name":"fixture"}}}}
{"type":"event","trajectory_id":"t1","event":{"event_id":"e1","timestamp":"2026-10-30T18:00:01Z","action":{"action_id":"a1","name":"Read","canonical":{"reason":"Check the configuration","mcp":{"server_name":"filesystem","tool_name":"read"},"file_read":{"path":"settings.toml","line_start":1}}}}}
{"type":"event","trajectory_id":"t1","event":{"event_id":"e2","timestamp":"2026-10-30T18:00:02Z","action":{"action_id":"a1","canonical":{"file_read":{"line_end":10}}}}}
"#;
    let events = read_events_jsonl(input.as_slice()).unwrap();
    let (doc, _) = consolidate_events(&events, &ConsolidateOptions::default()).unwrap();
    let canonical = &doc.trajectories[0].steps[0].actions[0].canonical;
    assert_eq!(
        serde_json::to_value(canonical).unwrap(),
        json!({
            "type": "file_read",
            "reason": "Check the configuration",
            "mcp": {"server_name": "filesystem", "tool_name": "read"},
            "file_read": {"path": "settings.toml", "line_start": 1, "line_end": 10}
        })
    );
}

#[test]
fn incomplete_trajectory_snapshots_can_be_written() {
    let input = br#"{"type":"meta","meta":{"schema_version":"ATIF-v2.0","document_type":"events"}}
{"type":"event","trajectory_id":"t1","event":{"event_id":"e0","timestamp":"2026-10-30T18:00:00Z","action":{"action_id":"a1"}}}
"#;
    let events = read_events_jsonl(input.as_slice()).unwrap();
    let (doc, _) = consolidate_events(&events, &ConsolidateOptions::default()).unwrap();
    let mut bytes = Vec::new();
    write_trajectories_jsonl(&doc, &mut bytes).unwrap();
    assert_eq!(read_trajectories_jsonl(bytes.as_slice()).unwrap(), doc);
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
    assert!(read_events_jsonl_strict(Cursor::new(codex_events)).is_err());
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

const CLAUDE_MODEL: &str = "claude-sonnet-4-5";

fn main_call(
    id: &str,
    sequence: u64,
    messages: impl Into<Vec<Message>>,
    reply: ModelResponse,
) -> CallRecord {
    CallRecord::builder()
        .id(id)
        .sequence(sequence)
        .user_agent("claude-code/2.0.15")
        .thread(ThreadMetadata {
            role: ThreadRole::User {
                matches_session: true,
            },
            ..ThreadMetadata::new("main")
        })
        .request(ModelRequest::new(CLAUDE_MODEL, messages))
        .outcome(CallOutcome::complete(reply))
        .build()
}

fn bash_result(output: &str) -> Message {
    let mut result = ToolResultBlock::success("call_1", output);
    result.name = Some("Bash".into());
    Message::new(Role::Tool, [Block::ToolResult(result)])
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "the test verifies projection, enrichment, truncation, and archive output as one workflow"
)]
fn projects_graph_with_delegation_enrichment_truncation_and_tar_zst_archive() {
    let long_output = "x".repeat(4096);
    let user_msg = Message::user("Run build and delegate");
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
        .model(CLAUDE_MODEL)
        .usage(
            Usage::builder()
                .input_tokens(100)
                .cached_input_tokens(900)
                .output_tokens(50)
                .reasoning_tokens(20)
                .build(),
        )
        .content(vec![
            Block::text("Running build."),
            Block::tool_call("call_1", "Bash", r#"{"command":"cargo build"}"#),
        ])
        .build();
    let reply_2 = ModelResponse::builder()
        .id("resp_2")
        .model(CLAUDE_MODEL)
        .usage(Usage::builder().input_tokens(500).output_tokens(25).build())
        .content(vec![Block::text("Done.")])
        .build();

    let history = [
        user_msg.clone(),
        reply_1.to_message(),
        bash_result(&long_output),
    ];
    let mut c1 = main_call("c1", 1, [user_msg], reply_1);
    c1.request.tools.push(tool);
    let c2 = main_call("c2", 2, history, reply_2);
    let worker = CallRecord::builder()
        .id("w1")
        .sequence(3)
        .thread(ThreadMetadata {
            role: ThreadRole::Delegated {
                parent: "main".to_owned(),
            },
            ..ThreadMetadata::new("worker-1")
        })
        .request(ModelRequest::new(CLAUDE_MODEL, [Message::user("subtask")]))
        .outcome(CallOutcome::complete(
            ModelResponse::builder()
                .id("resp_w1")
                .model(CLAUDE_MODEL)
                .content(vec![Block::text("subtask done")])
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
        .modified_fields
        .get("text")
        .and_then(|field| field.truncation.as_ref())
        .expect("text truncation");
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
    let events = read_events_jsonl(Cursor::new(REFERENCE_SESSION_EVENTS)).unwrap();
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
fn consolidate_merges_catalogs_compaction_mcp_and_nested_branches() {
    // 1. Orthogonal MCP enrichment, explicit Step.start_time, catalog field-merge, compaction coalescing.
    let stream = r#"{"type":"meta","meta":{"schema_version":"ATIF-v2.0","document_type":"events"}}
{"type":"event","trajectory_id":"t1","event":{"event_id":"e0","timestamp":"2026-10-30T18:00:00Z","trajectory":{"agent":{"name":"agent","tools":[{"name":"Bash","description":"Run shell"}]},"environments":[{"name":"dev","os":"linux","cwd":"/repo","sandbox":{"type":"docker","network_restricted":true}}]}}}
{"type":"event","trajectory_id":"t1","event":{"event_id":"e1","timestamp":"2026-10-30T18:00:01Z","trajectory":{"agent":{"tools":[{"name":"Bash","executor":"environment"}]},"environments":[{"name":"dev","sandbox":{"image":"rust:1.88"}}]}}}
{"type":"event","trajectory_id":"t1","event":{"event_id":"e2","timestamp":"2026-10-30T18:00:05Z","step":{"source":"agent","start_time":"2026-10-30T18:00:02Z","content":[{"action_id":"a1"}],"actions":[{"action_id":"a1","type":"tool","name":"mcp__fs__read","canonical":{"file_read":{"path":"/etc/hosts"}}}]}}}
{"type":"event","trajectory_id":"t1","event":{"event_id":"e2b","timestamp":"2026-10-30T18:00:06Z","action":{"action_id":"a1","canonical":{"mcp":{"server_name":"fs","tool_name":"read"}}}}}
{"type":"event","trajectory_id":"t1","event":{"event_id":"e3","timestamp":"2026-10-30T18:00:07Z","step":{"source":"system","compaction":{"trigger":"limit","boundary":"replace","event_id_start":"e2","event_id_end":"e2","tokens_before":10000}}}}
{"type":"event","trajectory_id":"t1","event":{"event_id":"e4","timestamp":"2026-10-30T18:00:08Z","step":{"source":"system","compaction":{"summary":"Compacted summary","tokens_after":500}}}}
"#;
    let events = read_events_jsonl(Cursor::new(stream)).unwrap();
    let (doc, _) = consolidate_events(&events, &ConsolidateOptions::default()).unwrap();
    let traj = &doc.trajectories[0];

    let bash = &traj
        .trajectory
        .agent
        .as_ref()
        .unwrap()
        .tools
        .as_ref()
        .unwrap()[0];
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
        canonical
            .mcp
            .as_ref()
            .and_then(|m| m.server_name.as_deref()),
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
#[expect(
    clippy::too_many_lines,
    reason = "the projection scenario verifies rollups, uniqueness, and truncation together"
)]
fn project_delta_rollups_multi_session_uniqueness_and_json_truncation() {
    use mpx_atif::v2::{
        Action, AgentMetadata, AtifTrajectoriesDocument, ContentPart, DocumentMeta, Step,
        SubagentDefinition, Trajectory, TrajectoryWithSteps, apply_truncation,
    };

    let user_msg = Message::user("Hello");
    let reply_a = ModelResponse::builder()
        .id("resp_a")
        .model(CLAUDE_MODEL)
        .usage(Usage::builder().input_tokens(100).output_tokens(10).build())
        .content(vec![Block::text("Attempt A")])
        .build();
    let reply_b = ModelResponse::builder()
        .id("resp_b")
        .model(CLAUDE_MODEL)
        .usage(Usage::builder().input_tokens(200).output_tokens(20).build())
        .content(vec![Block::text("Attempt B")])
        .build();

    let c1 = main_call("c1", 1, [user_msg.clone()], reply_a);
    let c2 = main_call("c2", 2, [user_msg], reply_b);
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
        .subagents
        .as_ref()
        .unwrap()[0];
    assert!(sub.modified_fields.contains_key("system_instructions"));
    let part = &trunc_doc.trajectories[0].steps[0].content[0];
    assert_eq!(
        part.modified_fields["data.rows"]
            .truncation
            .as_ref()
            .unwrap()
            .blob
            .as_ref()
            .map(|b| b.media_type.as_str()),
        Some("application/json")
    );
    assert!(part.data.as_ref().unwrap()["rows"].is_array());
    assert!(
        trunc_doc.trajectories[0].steps[0].actions[0]
            .modified_fields
            .contains_key("arguments.payload")
    );
    assert_eq!(blobs.len(), 2);
}

#[test]
fn explicit_turn_ids_take_precedence_over_provider_ids() {
    let input = br#"{"type":"event","trajectory_id":"t","event":{"event_id":"a","timestamp":"2026-10-30T18:00:01Z","response_id":"mpx-turn:1","step":{"source":"agent","content":[{"text":"first"}],"metrics":{"response_id":"mpx-turn:2"}}}}
{"type":"event","trajectory_id":"t","event":{"event_id":"b","timestamp":"2026-10-30T18:00:02Z","response_id":"mpx-turn:2","step":{"source":"agent","content":[{"text":"second"}]}}}"#;
    let events = read_events_jsonl_strict(&input[..]).unwrap();
    let (doc, _) = consolidate_events(&events, &ConsolidateOptions::default()).unwrap();
    assert_eq!(doc.trajectories[0].steps.len(), 2);
}

#[test]
fn projected_turns_stay_distinct_when_provider_ids_repeat_or_are_missing() {
    for id in ["same", "", "mpx-turn:5"] {
        let reply = |text: &str| {
            ModelResponse::builder()
                .id(id)
                .model(CLAUDE_MODEL)
                .content([Block::text(text)])
                .usage(Usage::builder().input_tokens(10).output_tokens(2).build())
                .build()
        };
        let first = main_call("a", 1, [Message::user("start")], reply("first"));
        let mut second = main_call("b", 2, [Message::user("continue")], reply("second"));
        let mut standalone = Vec::new();
        for call in [&first, &second] {
            standalone.extend(
                project_call_record_events(
                    Some("s"),
                    "main",
                    call,
                    None,
                    &EventsOptions::default(),
                )
                .unwrap(),
            );
        }
        second.request.messages = vec![
            Message::user("start"),
            first.outcome.reply().unwrap().into_owned(),
            Message::user("continue"),
        ];
        let graph = MessageGraph::from_calls("s", [first, second]).unwrap();
        let session = project_session_events(
            &[SessionInput {
                graph: &graph,
                extensions: &[],
            }],
            &EventsOptions::default(),
        )
        .unwrap();
        let calls = AtifEventsDocument::builder()
            .meta(session.meta.clone())
            .events(standalone)
            .build();
        for events in [session, calls] {
            let (doc, _) = consolidate_events(&events, &ConsolidateOptions::default()).unwrap();
            let steps = &doc.trajectories[0].steps;
            assert_eq!(steps.len(), 4);
            for (step, expected) in [(&steps[1], "first"), (&steps[3], "second")] {
                assert_eq!(step.content[0].text.as_deref(), Some(expected));
                if !id.is_empty() {
                    assert_eq!(
                        step.metrics.as_ref().unwrap().response_id.as_deref(),
                        Some(id)
                    );
                }
            }
            let metrics = doc.sessions[0].session.final_metrics.as_ref().unwrap();
            assert_eq!(metrics.total_llm_calls, Some(2));
            assert_eq!(metrics.total_input_tokens, Some(20));
            assert_eq!(metrics.total_output_tokens, Some(4));
        }
    }
}

#[test]
fn standalone_events_keep_empty_and_interrupted_replies_and_count_only_the_new_call() {
    use mpx_atif::v2::MPX_EVIDENCE_NAMESPACE;
    use mpx_model::{ApiError, ApiErrorKind};

    let response = ModelResponse::builder().model("test").build();
    let interrupted = |partial| CallOutcome::Interrupted {
        partial,
        error: Some(ApiError::new(ApiErrorKind::BadResponse, "connection lost")),
    };
    let partial = ModelResponse::builder()
        .model("test")
        .content([Block::text("partial")])
        .build();
    let metrics = CallMetrics::builder()
        .started_at_ns(1_000_000_000)
        .observed_at_ns(2_000_000_000)
        .request_id("req")
        .build();
    for (outcome, cancelled, has_text) in [
        (CallOutcome::complete(response), false, false),
        (interrupted(None), true, false),
        (interrupted(Some(partial)), true, true),
    ] {
        let record = CallRecord::builder()
            .id("new")
            .sequence(1)
            .request(ModelRequest::new(
                "test",
                [
                    Message::user("start"),
                    Message::assistant("previous answer"),
                    Message::user("continue"),
                ],
            ))
            .outcome(outcome)
            .build();
        for evidence in [true, false] {
            let events = project_call_record_events(
                Some("s"),
                "t",
                &record,
                Some(&metrics),
                &EventsOptions::builder()
                    .include_evidence_extensions(evidence)
                    .build(),
            )
            .unwrap();
            assert!(events.iter().all(|record| record.event.seq.is_none()));
            assert_eq!(events[0].event.event_id, "new#1");
            let last = &events.last().unwrap().event;
            assert_eq!(last.event_id, "new");
            assert_eq!(last.timestamp, "1970-01-01T00:00:02Z");
            let events = AtifEventsDocument::builder()
                .meta(
                    DocumentMeta::builder()
                        .document_type(DocumentType::Events)
                        .build(),
                )
                .events(events)
                .build();
            let (doc, _) = consolidate_events(&events, &ConsolidateOptions::default()).unwrap();
            let t = &doc.trajectories[0];
            assert_eq!(t.steps.len(), 4);
            let step = &t.steps[3];
            assert_eq!(step.content.len(), usize::from(has_text));
            assert_eq!(step.error.is_some(), cancelled);
            if cancelled {
                assert_eq!(t.trajectory.status.as_deref(), Some("cancelled"));
                assert_eq!(
                    step.error.as_ref().unwrap().message.as_deref(),
                    Some("connection lost")
                );
            }
            let fields = step.extensions.namespace(MPX_EVIDENCE_NAMESPACE);
            assert_eq!(fields.is_some(), evidence);
            if let Some(fields) = fields {
                assert_eq!(fields["call_id"], "new");
                assert_eq!(fields["request_id"], "req");
            }
            assert_eq!(
                t.trajectory.final_metrics.as_ref().unwrap().total_llm_calls,
                Some(1)
            );
        }
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "the round-trip scenario keeps projection and consolidation assertions in one workflow"
)]
fn projects_call_record_and_session_events_round_trip_through_consolidation() {
    let user_msg = Message::user("Run tests");
    let reply_a = ModelResponse::builder()
        .id("resp_a")
        .model(CLAUDE_MODEL)
        .usage(Usage::builder().input_tokens(100).output_tokens(10).build())
        .content(vec![Block::text("Old attempt")])
        .build();
    let reply_b = ModelResponse::builder()
        .id("resp_b")
        .model(CLAUDE_MODEL)
        .usage(Usage::builder().input_tokens(150).output_tokens(20).build())
        .content(vec![Block::tool_call(
            "call_1",
            "Bash",
            r#"{"command":"cargo test"}"#,
        )])
        .build();
    let reply_c = ModelResponse::builder()
        .id("resp_c")
        .model(CLAUDE_MODEL)
        .usage(Usage::builder().input_tokens(200).output_tokens(15).build())
        .content(vec![Block::text("All passed")])
        .build();

    let history = [user_msg.clone(), reply_b.to_message(), bash_result("ok")];
    let c1 = main_call("c1", 1, [user_msg.clone()], reply_a);
    let c2 = main_call("c2", 2, [user_msg], reply_b);
    let c3 = main_call("c3", 3, history, reply_c);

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
    // R2 extends the consolidated step to the tool result.
    assert_eq!(
        trunk.steps[1].end_time.as_deref(),
        Some("1970-01-01T00:00:01.802Z")
    );
    let action = &trunk.steps[1].actions[0];
    assert_eq!(action.errored, Some(false));
    assert!(action.metrics.is_none());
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
#[expect(
    clippy::too_many_lines,
    reason = "the export scenario verifies linked attributes and timing rollups together"
)]
fn linked_events_export_their_attributes_and_preserve_timing_rollups() {
    use mpx_graph::{Event, Signal, TraceContext};

    let reply = ModelResponse::builder()
        .id("resp-1")
        .model("gemini-2.5-pro")
        .content(vec![
            Block::text("Starting"),
            Block::tool_call("other", "noop", "{}"),
            Block::tool_call("call_1", "shell", r#"{"cmd":"ls"}"#),
        ])
        .usage(Usage::builder().input_tokens(10).output_tokens(5).build())
        .build();
    let mut c1 = CallRecord::builder()
        .id("c1")
        .sequence(1)
        .thread(ThreadMetadata {
            role: ThreadRole::User {
                matches_session: true,
            },
            ..ThreadMetadata::new("main")
        })
        .request(ModelRequest::new("gemini-2.5-pro", [Message::user("run")]))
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
    let events = &wire_step["extensions"]["mpx.events"]["events"];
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
    let action_events = &wire_step["actions"][1]["extensions"]["mpx.events"]["events"];
    assert_eq!(&tool["extra"]["mpx.events"], action_events);
    assert_eq!(action_events[0]["name"], "tool.execution");
    assert_eq!(action_events[0]["duration_ms"], 5);
    assert_eq!(action_events[0]["id"], "tool-1");
    assert!(action_events[0].get("sequence").is_none());
    assert!(action_events[0].get("trace").is_none());
    assert!(action_events[0].get("source").is_none());
    let empty =
        json!({"step_id": 1, "source": "user", "extensions": {"mpx.events": {"events": []}}});
    let decoded: mpx_atif::v2::Step = serde_json::from_value(empty).unwrap();
    assert_eq!(
        serde_json::to_value(decoded).unwrap()["extensions"]["mpx.events"]["events"],
        json!([])
    );

    // Timed tool action must not inflate total_llm_calls or clear total_cost_usd.
    let fm = traj.trajectory.final_metrics.as_ref().unwrap();
    assert_eq!(fm.total_llm_calls, Some(1));
    assert_eq!(fm.total_cost_usd, Some(0.0125));
}

#[test]
fn provider_files_remain_external_and_other_archive_refs_require_bytes() {
    use mpx_model::{FileBlock, FileStore, MediaSource};

    let project = |media| {
        let graph = MessageGraph::from_calls(
            "session",
            [CallRecord::new(
                "call",
                1,
                ModelRequest::new(
                    "test",
                    vec![Message::new(
                        Role::User,
                        [Block::from(FileBlock::new(media))],
                    )],
                ),
                ModelResponse::builder()
                    .model("test")
                    .content([Block::text("Done")])
                    .build(),
            )],
        )
        .unwrap();
        project_sessions(
            &[SessionInput {
                graph: &graph,
                extensions: &[],
            }],
            &ProjectOptions::default(),
        )
        .unwrap()
    };

    let (doc, blobs) = project(MediaSource::file(FileStore::OpenAi, "file_1"));
    let mut archive = Vec::new();
    write_archive_tar_zst(&doc, &blobs, None, &mut archive).unwrap();
    let archive = read_archive_tar_zst(archive.as_slice()).unwrap();
    let blob = &archive.trajectories.trajectories[0].steps[0].content[0]
        .source
        .as_ref()
        .unwrap()
        .blob;
    assert_eq!(blob.uri.as_deref(), Some("mpx-file:openai/file%5F1"));
    assert!(archive.blobs.keys().next().is_none());

    let (doc, blobs) = project(MediaSource::blob(
        mpx_model::BlobReference::builder()
            .uri("media/input.pdf")
            .media_type("application/pdf")
            .build(),
    ));
    let error = write_archive_tar_zst(&doc, &blobs, None, Vec::new()).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("missing archive entry media/input.pdf")
    );
}

#[test]
fn a_tool_internal_llm_with_unknown_cost_makes_the_rollup_partial() {
    let input = br#"{"type":"meta","meta":{"schema_version":"ATIF-v2.0","document_type":"events"}}
{"type":"event","trajectory_id":"t","event":{"event_id":"header","timestamp":"2026-10-30T00:00:00Z","trajectory":{"agent":{"name":"agent"}}}}
{"type":"event","trajectory_id":"t","event":{"event_id":"turn","timestamp":"2026-10-30T00:00:01Z","step":{"source":"agent","content":[{"text":"Computing"}],"metrics":{"cost_usd":0.01},"actions":[{"action_id":"a","name":"internal_model","metrics":{"duration_ms":50}}]}}}
"#;
    let events = read_events_jsonl_strict(input.as_slice()).unwrap();
    let (doc, _) = consolidate_events(&events, &ConsolidateOptions::default()).unwrap();
    let metrics = doc.trajectories[0]
        .trajectory
        .final_metrics
        .as_ref()
        .unwrap();
    assert_eq!(metrics.total_llm_calls, Some(2));
    assert_eq!(metrics.total_cost_usd, None);
}

#[test]
fn future_minor_records_round_trip_with_opaque_payloads() {
    let header = r#"{"type":"meta","meta":{"schema_version":"ATIF-v2.1","document_type":"events","future_hint":true}}"#;
    let event = r#"{"type":"event","trajectory_id":"t","event":{"event_id":"e","timestamp":"2026-10-30T00:00:00Z","step":{"source":"agent","content":[{"type":"future","payload":{"value":1}}]}}}"#;
    let input = format!("{header}\n{{\"type\":\"unknown\"}}\n{event}\n");
    let mut document = read_events_jsonl_strict(input.as_bytes()).unwrap();
    let mut out = Vec::new();
    write_events_jsonl(&document, &mut out).unwrap();
    let rows: Vec<serde_json::Value> = std::str::from_utf8(&out)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(
        rows,
        [
            serde_json::from_str::<serde_json::Value>(header).unwrap(),
            serde_json::from_str(event).unwrap()
        ]
    );
    document.events.clear();
    assert!(write_events_jsonl(&document, &mut Vec::new()).is_err());
}
