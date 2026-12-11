use mpx_graph::{CallKind, CallOutcome, MessageGraph, Result, snapshot::Snapshot};
use mpx_protocol::{Message, Role};

use super::support::{
    atif_branches, atif_session, codex_observation, record, request, response,
    trajectory_reply_texts, with_thread,
};

#[test]
fn branch_export_leaves_a_future_response_reference_external() -> Result<()> {
    let mut snapshot = Snapshot::empty("conversation");
    for (sequence, id, previous, reply_id) in [
        (1, "first", Some("duplicate"), "parent"),
        (2, "tail", Some("parent"), "duplicate"),
        (3, "other", None, "duplicate"),
    ] {
        let record = record(
            id,
            sequence,
            request(vec![], previous),
            CallOutcome::complete(response(reply_id, id)),
        );
        snapshot.push(record)?;
    }
    let graph = MessageGraph::from_snapshot(snapshot);
    let selected = graph.thread("tail").unwrap();
    assert_eq!(selected.external_parent(), Some("duplicate"));
    let atif = crate::trace::atif::at_tip(&graph, "tail")?;
    assert_eq!(trajectory_reply_texts(&atif), ["first", "tail"]);
    assert!(atif.get("extra").is_none());
    Ok(())
}

#[test]
fn side_request_class_excludes_housekeeping_from_trajectory_links() -> Result<()> {
    let mut transcript = Snapshot::empty("conversation");
    transcript.push(record(
        "main",
        1,
        request(vec![Message::text(Role::User, "Main request")], None),
        CallOutcome::complete(response("main-response", "reply")),
    ))?;
    let mut title = record(
        "title",
        2,
        request(
            vec![Message::text(Role::User, "Short side request")],
            Some("main-response"),
        ),
        CallOutcome::complete(response("title-response", "title")),
    );
    title.kind = CallKind::Auxiliary;
    transcript.push(title.clone())?;
    assert_eq!(transcript.call("title"), Some(title));

    let graph = MessageGraph::from_snapshot(transcript);
    assert_eq!(
        graph.tips().map(mpx_graph::Thread::tip).collect::<Vec<_>>(),
        ["main"]
    );
    let documents = atif_branches(&graph)?;
    assert_eq!(documents.len(), 1);
    assert_eq!(documents[0]["trajectory_id"], "main");
    assert_eq!(
        crate::trace::atif::at_tip(&graph, "title")?["trajectory_id"],
        "title"
    );
    Ok(())
}

#[test]
fn session_export_includes_both_main_branches_and_their_workers() -> Result<()> {
    let mut snapshot = Snapshot::empty("conversation");
    let main = codex_observation("conversation", None);
    snapshot.push(with_thread(
        record(
            "main",
            1,
            request(vec![], None),
            CallOutcome::complete(response("main", "root")),
        ),
        main.clone(),
    ))?;
    for (sequence, id) in [(2, "left"), (3, "right")] {
        snapshot.push(with_thread(
            record(
                id,
                sequence,
                request(vec![], Some("main")),
                CallOutcome::complete(response(id, id)),
            ),
            main.clone(),
        ))?;
    }
    snapshot.push(with_thread(
        record(
            "worker",
            4,
            request(vec![], None),
            CallOutcome::complete(response("worker", "worker")),
        ),
        codex_observation("worker", Some("conversation")),
    ))?;

    let graph = MessageGraph::from_snapshot(snapshot);
    assert_eq!(
        atif_branches(&graph)?
            .iter()
            .map(|document| document["trajectory_id"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["right", "left"]
    );
    let documents = atif_session(&graph)?;
    assert_eq!(documents.len(), 2);
    assert_eq!(documents[0]["trajectory_id"], "right");
    assert_eq!(
        documents[0]["subagent_trajectories"][0]["trajectory_id"],
        "worker"
    );
    assert_eq!(documents[1]["trajectory_id"], "left");
    assert!(documents[1].get("subagent_trajectories").is_none());
    Ok(())
}
