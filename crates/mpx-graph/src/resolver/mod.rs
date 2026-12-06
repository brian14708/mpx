use std::collections::{BTreeMap, HashSet};

mod compaction;
mod parents;
mod replay;
#[cfg(test)]
mod tests;

use crate::{
    CallKind, Error, ObservedCall, ObservedMessageNode, Result,
    agents::resolve_agents,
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
    let paths = replay::index_paths(ordered, nodes)?;
    let mut agents = resolve_agents(session_id, ordered, nodes);
    let mut agent_ids: Vec<_> = ordered
        .iter()
        .map(|call| agents.thread_id_for_call(call.id))
        .collect();
    let mut parents = parents::resolve_continuations(ordered, &mut agent_ids);
    let mut offsets = replay::link_replays(ordered, &paths, &agent_ids, &mut parents)?;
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
            compaction,
            kind: call.kind,
            parent: parents[index],
            previous_response_id: call.previous_response_id.map(str::to_owned),
        })
        .collect();
    entries.extend(auxiliary.iter().map(|call| Entry {
        id: call.id.to_owned(),
        submitted_from: 0,
        compaction: None,
        kind: call.kind,
        parent: None,
        previous_response_id: call.previous_response_id.map(str::to_owned),
    }));
    Ok(Resolved::new(agents, entries))
}
