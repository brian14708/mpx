//! Exercises ATIF v1.8 projection over arbitrary validated message graphs.
#![no_main]

use libfuzzer_sys::fuzz_target;
use mpx_atif::v1;
use mpx_graph::{CallRecord, MessageGraph};
use serde_json::Value;

const MAX_CALLS: usize = 64;

fn check_document(document: &Value) {
    assert_eq!(document["schema_version"], v1::SCHEMA_VERSION);
    assert!(
        document["steps"].is_array(),
        "ATIF v1 document has no steps"
    );
    serde_json::to_vec(document).expect("ATIF v1 document serializes");
}

fuzz_target!(|payload: &[u8]| {
    let Ok(mut records) = serde_json::from_slice::<Vec<CallRecord>>(payload) else {
        return;
    };
    records.truncate(MAX_CALLS);
    if records.is_empty() {
        return;
    }
    let Ok(graph) = MessageGraph::from_calls("fuzz-session", records) else {
        return;
    };

    for path in graph.call_paths() {
        let document =
            v1::at_tip(&graph, &path.envelope.id).expect("a captured call must project to ATIF v1");
        check_document(&document);
    }

    let mut visited = 0;
    v1::visit(&graph, None, |document| -> mpx_graph::Result<()> {
        check_document(&document);
        visited += 1;
        Ok(())
    })
    .expect("graph tips must project to ATIF v1");
    assert!(visited > 0, "a nonempty graph must expose a tip");

    let mut exported = 0;
    v1::visit_session(&graph, None, |document| -> mpx_graph::Result<()> {
        check_document(&document);
        exported += 1;
        Ok(())
    })
    .expect("session trajectories must project to ATIF v1");
    assert!(exported > 0, "a nonempty graph must export a trajectory");
});
