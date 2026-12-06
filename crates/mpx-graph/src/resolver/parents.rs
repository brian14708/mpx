use std::collections::HashMap;

use crate::ObservedCall;

fn match_parents<Key: std::hash::Hash + Eq>(
    calls: impl IntoIterator<Item = (Option<Key>, Option<Key>)>,
) -> Vec<Option<usize>> {
    let mut responses = HashMap::new();
    calls
        .into_iter()
        .enumerate()
        .map(|(index, (previous, response))| {
            let parent = previous.and_then(|id| responses.get(&id).copied().flatten());
            if let Some(id) = response {
                responses
                    .entry(id)
                    .and_modify(|entry| *entry = None)
                    .or_insert(Some(index));
            }
            parent
        })
        .collect()
}

pub(super) fn resolve_continuations(
    calls: &[&ObservedCall<'_>],
    agent_ids: &mut [Option<&str>],
) -> Vec<Option<usize>> {
    let mut parents = match_parents(calls.iter().zip(agent_ids.iter()).map(|(call, &agent_id)| {
        (
            call.previous_response_id.map(|id| (agent_id, id)),
            call.response_id.map(|id| (agent_id, id)),
        )
    }));
    let identified = agent_ids.iter().flatten().count();
    let mixed = identified != 0 && identified != calls.len();
    if mixed {
        let unscoped = match_parents(
            calls
                .iter()
                .map(|call| (call.previous_response_id, call.response_id)),
        );
        for (index, (parent, fallback)) in parents.iter_mut().zip(unscoped).enumerate() {
            *parent = match agent_ids[index] {
                Some(_) => parent.or(fallback.filter(|&candidate| agent_ids[candidate].is_none())),
                None => fallback,
            };
        }
    }
    if mixed {
        inherit_agent_ids(agent_ids, &parents);
        for (index, parent) in parents.iter_mut().enumerate() {
            if parent.is_some_and(|parent| agent_ids[index] != agent_ids[parent]) {
                *parent = None;
            }
        }
    }
    parents
}

pub(super) fn inherit_agent_ids(agent_ids: &mut [Option<&str>], parents: &[Option<usize>]) {
    let mut roots: Vec<_> = parents
        .iter()
        .enumerate()
        .map(|(index, parent)| {
            parent
                .filter(|&parent| agent_ids[index].is_none() && agent_ids[parent].is_none())
                .unwrap_or(index)
        })
        .collect();
    for index in 0..roots.len() {
        let mut root = roots[index];
        while roots[root] != root {
            roots[root] = roots[roots[root]];
            root = roots[root];
        }
        roots[index] = root;
    }

    // Attach an unassigned component only when its known neighbors agree.
    let mut evidence = HashMap::new();
    for (index, &parent) in parents.iter().enumerate() {
        let Some(parent) = parent else { continue };
        let (unassigned, agent) = match (agent_ids[index], agent_ids[parent]) {
            (None, Some(agent)) => (index, agent),
            (Some(agent), None) => (parent, agent),
            _ => continue,
        };
        evidence
            .entry(roots[unassigned])
            .and_modify(|candidate| {
                if *candidate != Some(agent) {
                    *candidate = None;
                }
            })
            .or_insert(Some(agent));
    }
    for (agent, root) in agent_ids.iter_mut().zip(roots) {
        if agent.is_none() {
            *agent = evidence.get(&root).copied().flatten();
        }
    }
}
