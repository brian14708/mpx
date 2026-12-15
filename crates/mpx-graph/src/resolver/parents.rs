use std::collections::HashMap;

use crate::ObservedCall;

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
enum ProtocolKey {
    All,
    Exact(Option<mpx_model::Protocol>),
}

fn match_parents(
    calls: &[&ObservedCall<'_>],
    threads: Option<&[Option<&str>]>,
) -> Vec<Option<usize>> {
    // Unknown protocols can only match a unique compatible response. Track
    // ambiguity separately from absence, including before a thread is inferred.
    let mut responses = HashMap::new();
    calls
        .iter()
        .enumerate()
        .map(|(index, call)| {
            let thread = threads.and_then(|ids| ids[index]);
            let scope = call.links.response_scope.as_deref();
            let key = |id, protocol| (thread, scope, id, protocol);
            let exact = ProtocolKey::Exact(call.protocol);
            let parent = call.previous_response_id.and_then(|id| {
                if call.protocol.is_none() {
                    return responses.get(&key(id, ProtocolKey::All)).copied().flatten();
                }
                match (
                    responses.get(&key(id, exact)),
                    responses.get(&key(id, ProtocolKey::Exact(None))),
                ) {
                    (Some(known), None) | (None, Some(known)) => *known,
                    _ => None,
                }
            });
            if let Some(id) = call.response_id {
                for protocol in [exact, ProtocolKey::All] {
                    responses
                        .entry(key(id, protocol))
                        .and_modify(|entry| *entry = None)
                        .or_insert(Some(index));
                }
            }
            parent
        })
        .collect()
}

pub(super) fn resolve_continuations(
    calls: &[&ObservedCall<'_>],
    agent_ids: &mut [Option<&str>],
) -> Vec<Option<usize>> {
    let mut parents = match_parents(calls, Some(agent_ids));
    let identified = agent_ids.iter().flatten().count();
    let mixed = identified != 0 && identified != calls.len();
    if mixed {
        let unscoped = match_parents(calls, None);
        for (index, (parent, fallback)) in parents.iter_mut().zip(unscoped).enumerate() {
            *parent = match agent_ids[index] {
                Some(_) => parent.or(fallback.filter(|&candidate| agent_ids[candidate].is_none())),
                None => fallback,
            };
        }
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
