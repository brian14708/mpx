//! Tip selection policy for the conversation page.

use std::{
    cmp::Reverse,
    collections::{HashMap, HashSet},
};

use mpx_graph::{CallKind, CallOutcome, Error, MessageGraph, Result, Thread, snapshot::Snapshot};

use crate::trace::projection_offset;

struct History<'a> {
    order: (u64, &'a str),
    input_length: usize,
    output_length: usize,
    detached: bool,
    thread: Thread<'a>,
}

pub(super) fn primary(graph: &MessageGraph) -> Result<Option<Thread<'_>>> {
    let snapshot = graph.snapshot();
    let mut reported = HashMap::<_, bool>::new();
    for row in snapshot
        .calls()
        .filter(|row| row.envelope.kind != CallKind::Auxiliary)
    {
        if let Some(thread) = &row.envelope.thread {
            *reported.entry(thread.id.as_str()).or_insert(true) &=
                thread.user_thread_matches_session.is_none() && thread.parent_thread_id.is_none();
        }
    }

    let unlinked = |id: &str| reported.get(id) == Some(&true);
    let main = graph.main()?;
    let identified_main = main.and_then(Thread::id);
    if let Some(main) = main
        && identified_main.is_some_and(|id| !unlinked(id))
        && let Some(tip) = main.tips().find(|tip| tip.root().compaction.is_none())
    {
        return Ok(Some(tip));
    }

    let histories = histories(graph, snapshot)?;
    let parents: HashMap<_, _> = histories
        .values()
        .filter_map(|history| {
            let thread = history.thread;
            Some((
                thread.id()?,
                thread.delegation().and_then(|link| link.parent().id()),
            ))
        })
        .collect();

    let parent_threads: HashSet<_> = parents.values().filter_map(|parent| *parent).collect();
    let main = identified_main
        .or_else(|| fallback_thread(snapshot, &histories, &parents, &parent_threads))
        .filter(|id| !unlinked(id));
    if let Some(main) = main
        && parent_threads.contains(main)
        && let Some(history) = histories
            .values()
            .filter(|history| history.thread.id() == Some(main))
            .max_by_key(|history| history.order)
        && !history.detached
    {
        return Ok(Some(history.thread));
    }

    let mut unlinked_roots = HashSet::new();
    for &id in parents.keys() {
        let mut root = id;
        while let Some(Some(parent)) = parents.get(root) {
            root = parent;
        }
        if unlinked(root) {
            unlinked_roots.insert(id);
        }
    }
    Ok(histories
        .values()
        .max_by_key(|history| {
            let thread = history.thread.id();
            let eligible = main.map_or_else(
                || thread.is_none_or(|id| !unlinked_roots.contains(id)),
                |main| thread == Some(main),
            );
            (
                !history.detached && eligible,
                history.input_length,
                Reverse(history.order),
            )
        })
        .map(|history| history.thread))
}

fn fallback_thread<'a>(
    snapshot: &'a Snapshot,
    histories: &HashMap<&'a str, History<'a>>,
    parents: &HashMap<&str, Option<&str>>,
    parent_threads: &HashSet<&str>,
) -> Option<&'a str> {
    let reported = snapshot.calls().filter_map(|row| {
        let call = &row.envelope;
        if call.kind == CallKind::Auxiliary {
            return None;
        }
        let thread = call.thread.as_ref()?;
        let session_match = thread.user_thread_matches_session?;
        (parents.get(thread.id.as_str()) == Some(&None)).then_some((
            thread.id.as_str(),
            (session_match, call.sequence, call.id.as_str()),
        ))
    });
    reported
        .max_by_key(|(_, order)| *order)
        .map(|(id, _)| id)
        .or_else(|| {
            histories
                .values()
                .filter_map(|history| {
                    let id = history.thread.id()?;
                    (history.thread.delegation().is_none() && parent_threads.contains(id))
                        .then_some((id, history.order))
                })
                .max_by_key(|(_, order)| *order)
                .map(|(id, _)| id)
        })
}

fn histories<'a>(
    graph: &'a MessageGraph,
    snapshot: &Snapshot,
) -> Result<HashMap<&'a str, History<'a>>> {
    let mut histories = HashMap::new();
    for tip in graph.tips()? {
        let detached = tip.root().compaction.is_some();
        let mut output_length = 0_usize;
        for entry in tip.calls() {
            let history = match histories.entry(entry.id) {
                std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::hash_map::Entry::Vacant(slot) => {
                    let row = snapshot
                        .call_path(entry.id)
                        .ok_or(Error::Invalid("missing branch call"))?;
                    let submitted = row
                        .length
                        .checked_sub(projection_offset(&entry))
                        .ok_or(Error::Invalid("submitted path offset"))?;
                    let input_length = output_length.saturating_add(submitted);
                    slot.insert(History {
                        order: (row.envelope.sequence, entry.id),
                        input_length,
                        output_length: input_length.saturating_add(usize::from(matches!(
                            row.envelope.outcome,
                            CallOutcome::Complete { .. }
                        ))),
                        detached,
                        thread: graph
                            .thread(entry.id)?
                            .ok_or(Error::Invalid("missing transcript call"))?,
                    })
                }
            };
            output_length = history.output_length;
        }
    }
    Ok(histories)
}

#[cfg(test)]
mod tests {
    use mpx_graph::CallRecord;
    use mpx_protocol::{
        ApiError, ApiErrorKind, Continuation, Message, ModelRequest, ModelResponse, Role,
    };

    use super::*;

    #[test]
    fn primary_prefers_longer_history_and_breaks_ties_by_capture_order() -> Result<()> {
        let user = Message::text(Role::User, "question");
        let mut snapshot = Snapshot::empty("session");
        let record = |id, order, length, previous, outcome| {
            let mut request = ModelRequest::builder()
                .model("model")
                .messages(vec![user.clone(); length])
                .build();
            request.continuation = previous;
            CallRecord::builder()
                .id(id)
                .sequence(order)
                .request(request)
                .outcome(outcome)
                .build()
        };
        let reply = ModelResponse::builder()
            .id("response")
            .model("model")
            .build();
        snapshot.push(record("first", 1, 1, None, CallOutcome::complete(reply)))?;
        let previous = Continuation::builder()
            .previous_response_id("response".into())
            .build();
        snapshot.push(record(
            "continued",
            2,
            1,
            Some(previous),
            CallOutcome::Error {
                error: ApiError::new(ApiErrorKind::BadResponse, "failed"),
            },
        ))?;
        for (id, order, length, expected) in [
            ("short", 3, 1, "continued"),
            ("tie", 4, 3, "continued"),
            ("longer", 5, 4, "longer"),
        ] {
            snapshot.push(record(
                id,
                order,
                length,
                None,
                CallOutcome::Error {
                    error: ApiError::new(ApiErrorKind::BadResponse, "failed"),
                },
            ))?;
            let graph = MessageGraph::from_snapshot(snapshot.clone());
            assert_eq!(primary(&graph)?.map(Thread::tip), Some(expected));
        }
        Ok(())
    }
}
