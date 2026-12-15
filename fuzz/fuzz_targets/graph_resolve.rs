//! Exercises call capture, persisted graph validation, conversation resolution, and ATIF projection.
#![no_main]

use std::collections::BTreeSet;

use libfuzzer_sys::fuzz_target;
use mpx_atif::v2::{
    ConsolidateOptions, EventsOptions, ProjectOptions, SessionInput, consolidate_events,
    project_session_events, project_sessions, read_events_jsonl, read_trajectories_jsonl,
    write_events_jsonl, write_trajectories_jsonl,
};
use mpx_graph::{CallRecord, GraphParts, MessageGraph, TipPolicy};

const MAX_CALLS: usize = 64;
const MAX_PARTS_CALLS: usize = 64;
const MAX_PARTS_NODES: usize = 512;

fn exercise(graph: &MessageGraph) {
    let _ = graph.call_metrics();
    let _ = graph.annotation_stats();
    let _ = graph.unresolved_events().count();
    for path in graph.call_paths() {
        let id = &path.envelope.id;
        assert!(graph.call(id).is_some(), "captured call lost from graph");
        assert!(
            graph.thread(id).is_some(),
            "captured call has no thread view"
        );
    }
    for thread in graph.tips().take(8).chain(
        graph
            .tips_with_policy(TipPolicy::IncludeInterrupted)
            .take(8),
    ) {
        let calls = thread.calls();
        assert!(!calls.is_empty(), "visible tip has no calls");
        let _ = (
            thread.id(),
            thread.label(),
            thread.labels(),
            thread.is_main(),
        );
        let _ = thread.messages().len();
        let _ = thread.steps().len();
        let _ = thread.turns().len();
        if let Some(delegation) = thread.delegation() {
            let _ = delegation.launches.len();
            let _ = delegation.parent.messages().len();
        }
        for call in calls {
            let _ = call.submitted().len();
            let _ = call.input().count();
            let _ = call.compaction_summary();
            let _ = call.to_record();
        }
    }
    let _ = graph.main_or_latest().map(|thread| thread.messages().len());
}

fn roundtrip_parts(graph: &MessageGraph) {
    let parts = graph.clone().into_parts();
    let encoded = serde_json::to_vec(&parts).expect("graph parts serialize");
    let decoded = serde_json::from_slice::<GraphParts>(&encoded).expect("graph parts deserialize");
    assert_eq!(decoded, parts);
    let restored = MessageGraph::try_from(decoded).expect("exported graph parts validate");
    assert_eq!(&restored, graph);
}

fn project_v2(graph: &MessageGraph) {
    if graph.call_paths().len() > 16 {
        return;
    }
    let input = [SessionInput {
        graph,
        extensions: &[],
    }];
    for delta_mode in [false, true] {
        let options = ProjectOptions::builder().delta_mode(delta_mode).build();
        let (doc, _) = project_sessions(&input, &options).expect("graph projects to ATIF v2");
        let mut encoded = Vec::new();
        write_trajectories_jsonl(&doc, &mut encoded).expect("ATIF v2 trajectories serialize");
        assert_eq!(
            read_trajectories_jsonl(encoded.as_slice()).expect("written trajectories parse"),
            doc
        );

        let events = project_session_events(&input, &EventsOptions::default())
            .expect("graph projects to ATIF v2 events");
        let mut encoded = Vec::new();
        write_events_jsonl(&events, &mut encoded).expect("ATIF v2 events serialize");
        let events = read_events_jsonl(encoded.as_slice()).expect("written events parse");
        let (rebuilt, _) = consolidate_events(
            &events,
            &ConsolidateOptions::builder().delta_mode(delta_mode).build(),
        )
        .expect("valid v2 events consolidate");
        let direct_ids: BTreeSet<_> = doc
            .trajectories
            .iter()
            .map(|trajectory| trajectory.trajectory_id.as_str())
            .collect();
        let rebuilt_ids: BTreeSet<_> = rebuilt
            .trajectories
            .iter()
            .map(|trajectory| trajectory.trajectory_id.as_str())
            .collect();
        assert_eq!(direct_ids, rebuilt_ids);
    }
}

fn calls(payload: &[u8]) {
    let Ok(mut records) = serde_json::from_slice::<Vec<CallRecord>>(payload) else {
        return;
    };
    records.truncate(MAX_CALLS);
    let Ok(graph) = MessageGraph::from_calls("fuzz-session", records.clone()) else {
        return;
    };
    assert_eq!(graph.call_paths().len(), records.len());
    for record in &records {
        assert_eq!(
            graph.call(&record.id).as_ref(),
            Some(record),
            "compacted call did not reconstruct its input"
        );
    }
    exercise(&graph);
    roundtrip_parts(&graph);
    project_v2(&graph);
}

fn parts(payload: &[u8]) {
    let Ok(parts) = serde_json::from_slice::<GraphParts>(payload) else {
        return;
    };
    if parts.calls.len() > MAX_PARTS_CALLS || parts.nodes.len() > MAX_PARTS_NODES {
        return;
    }
    let Ok(graph) = MessageGraph::try_from(parts) else {
        return;
    };
    exercise(&graph);
    roundtrip_parts(&graph);
    project_v2(&graph);
}

fuzz_target!(|data: &[u8]| {
    let Some((&mode, payload)) = data.split_first() else {
        return;
    };
    if mode & 1 == 0 {
        calls(payload);
    } else {
        parts(payload);
    }
});
