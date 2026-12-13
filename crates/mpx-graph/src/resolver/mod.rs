use std::collections::{BTreeMap, HashSet};

mod compaction;
mod parents;
mod replay;
#[cfg(test)]
mod tests;

use crate::{
    CallKind, Error, ObservedCall, ObservedMessageNode, Result, ThreadRole,
    agents::{Builtin, resolve_agents},
    lineage::{Entry, Resolved},
};

/// Reconstruct one session from its observed calls.
pub(crate) fn resolve(
    session_id: &str,
    calls: &[ObservedCall<'_>],
    nodes: &BTreeMap<&str, ObservedMessageNode<'_>>,
) -> Result<Resolved> {
    let mut calls: Vec<_> = calls.iter().collect();
    calls.sort_unstable_by_key(|call| (call.kind == CallKind::Auxiliary, call.order()));
    let (ordered, auxiliary) =
        calls.split_at(calls.partition_point(|call| call.kind != CallKind::Auxiliary));
    let mut ids = HashSet::with_capacity(ordered.len());
    if !ordered.iter().all(|call| ids.insert(call.id)) {
        return Err(Error::Invalid("duplicate call ID"));
    }
    let paths = replay::index_paths(&calls, nodes)?;
    let mut agents = resolve_agents(session_id, ordered, nodes);
    let mut agent_ids: Vec<_> = ordered
        .iter()
        .map(|call| agents.thread_id_for_call(call.id))
        .collect();
    let mut parents = parents::resolve_continuations(ordered, &mut agent_ids);
    let mut offsets = replay::link_replays(ordered, &paths, &agent_ids, &mut parents)?;
    for (index, submitted_from) in inherited_history_offsets(ordered, nodes, &parents, &agent_ids) {
        offsets[index] = submitted_from;
        parents[index] = None;
    }
    let compactions = compaction::link(
        ordered,
        nodes,
        &paths,
        &mut parents,
        &mut offsets,
        &mut agent_ids,
    );
    let inherited: Vec<_> = ordered
        .iter()
        .zip(agent_ids)
        .filter_map(|(call, id)| {
            id.filter(|_| agents.thread_id_for_call(call.id).is_none())
                .map(|id| (*call, id.to_owned()))
        })
        .collect();
    for (call, agent_id) in inherited {
        agents.inherit(call, agent_id);
    }
    let mut entries: Vec<_> = ordered
        .iter()
        .zip(compactions)
        .enumerate()
        .map(|(index, (call, compaction))| Entry {
            id: call.id.to_owned(),
            submitted_from: offsets[index],
            request_instructions: replay::request_instructions(call.tip, &paths),
            compaction,
            kind: call.kind,
            parent: parents[index],
            previous_response_id: call.previous_response_id.map(str::to_owned),
            interrupted: call.interrupted,
        })
        .collect();
    entries.extend(auxiliary.iter().map(|call| Entry {
        id: call.id.to_owned(),
        submitted_from: 0,
        request_instructions: replay::request_instructions(call.tip, &paths),
        compaction: None,
        kind: call.kind,
        parent: None,
        previous_response_id: call.previous_response_id.map(str::to_owned),
        interrupted: call.interrupted,
    }));
    Ok(Resolved::new(agents, entries))
}

fn inherited_history_offsets(
    calls: &[&ObservedCall<'_>],
    nodes: &BTreeMap<&str, ObservedMessageNode<'_>>,
    parents: &[Option<usize>],
    agent_ids: &[Option<&str>],
) -> Vec<(usize, usize)> {
    let mut offsets = Vec::new();
    for (index, call) in calls.iter().enumerate() {
        // A continuation within the same thread keeps its own submitted path.
        if parents[index].is_some_and(|parent| agent_ids[index] == agent_ids[parent]) {
            continue;
        }
        let Some(thread) = &call.thread else {
            continue;
        };
        if !matches!(thread.role, ThreadRole::Delegated { .. }) {
            continue;
        }
        let Some(client) = Builtin::observed_client(Some(thread.id.as_str()), None) else {
            continue;
        };
        let Some(submitted_from) = inherited_history_offset(call.tip, call.length, nodes, client)
        else {
            continue;
        };
        offsets.push((index, submitted_from));
    }
    offsets
}

/// Index of the deepest inherited-history marker in the call's root-to-tip path.
fn inherited_history_offset<'a>(
    mut next: Option<&'a str>,
    length: usize,
    nodes: &BTreeMap<&'a str, ObservedMessageNode<'a>>,
    client: Builtin,
) -> Option<usize> {
    let mut steps = 0;
    let mut marker = None;
    while let Some(id) = next {
        let node = nodes.get(id)?;
        if marker.is_none() && client.inherited_history_start(&node.message) {
            marker = Some(steps);
        }
        steps += 1;
        next = node.parent;
    }
    let marker = marker?;
    (steps == length).then_some(length - 1 - marker)
}
