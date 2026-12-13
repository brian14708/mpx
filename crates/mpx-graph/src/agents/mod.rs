//! Agent membership and delegation reconstructed from captured conversations.

use std::collections::{BTreeMap, BTreeSet, btree_map::Entry};

use crate::{
    Locator, ObservedCall, ObservedMessageNode, THREAD_NAME_LABEL, ThreadLabels, ThreadMetadata,
    ThreadRole, lineage::Resolved,
};

mod antigravity;
mod builtin;
mod claude;
mod codex;
mod evidence;
mod prompt;

pub(crate) use evidence::{LaunchPrompt, LinkEvidence, ThreadParent};

pub(crate) use builtin::Builtin;
pub(crate) use builtin::{unique, user_text};
pub(crate) use codex::command_failed as codex_command_failed;

/// Captured calls and lineage for an identified agent.
#[derive(Debug)]
struct ResolvedThread {
    /// Labels from the latest request that supplied a nonempty map.
    labels: ThreadLabels,
    /// Order `(sequence, call_id)` of the request that supplied `labels`.
    labels_at: Option<(u64, String)>,
    /// Resolved direct parent, if any.
    parent: Option<ThreadParent>,
    /// Latest captured call by `(sequence, call_id)`.
    latest: (u64, String),
    /// Earliest captured call by `(sequence, call_id)`.
    first: (u64, String),
}

/// Resolved agent identities and relationships for one conversation.
#[derive(Debug)]
pub(crate) struct ThreadGraph {
    threads: BTreeMap<String, ResolvedThread>,
    by_call: BTreeMap<String, String>,
    main: Option<String>,
}

impl ThreadGraph {
    /// Resolved thread ID for a captured call.
    #[must_use]
    pub(crate) fn thread_id_for_call(&self, call_id: &str) -> Option<&str> {
        self.by_call.get(call_id).map(String::as_str)
    }

    /// Top-level ancestor of a thread, including the thread itself.
    #[must_use]
    #[cfg(test)]
    fn root_thread(&self, id: &str) -> Option<&str> {
        let (mut id, mut thread) = self.threads.get_key_value(id)?;
        while let Some(parent) = &thread.parent {
            (id, thread) = self.threads.get_key_value(&parent.thread_id)?;
        }
        Some(id)
    }

    /// Main thread ID, when one can be identified.
    #[must_use]
    pub(crate) fn main(&self) -> Option<&str> {
        self.main.as_deref()
    }

    pub(crate) fn latest_observed_call(&self, id: &str) -> Option<&str> {
        self.threads
            .get(id)
            .map(|thread| thread.latest.1.as_str())
    }

    pub(crate) fn inherit(&mut self, call: &ObservedCall<'_>, id: String) {
        self.by_call.insert(call.id.to_owned(), id);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ThreadInfo<'a> {
    pub(crate) id: &'a str,
    pub(crate) labels: &'a ThreadLabels,
    pub(crate) parent: Option<&'a ThreadParent>,
}

impl<'a> ThreadInfo<'a> {
    pub(crate) fn label(self) -> Option<&'a str> {
        self.labels.get(THREAD_NAME_LABEL).map(String::as_str)
    }
}

impl Resolved {
    /// Look up the resolved thread for a captured call.
    #[must_use]
    pub(crate) fn thread_for_call(&self, call_id: &str) -> Option<ThreadInfo<'_>> {
        let graph = self.thread_graph();
        let id = graph.thread_id_for_call(call_id)?;
        let thread = graph.threads.get(id)?;
        Some(ThreadInfo {
            id,
            labels: &thread.labels,
            parent: thread.parent.as_ref(),
        })
    }
}

pub(crate) fn resolve_agents(
    session_id: &str,
    calls: &[&ObservedCall<'_>],
    nodes: &BTreeMap<&str, ObservedMessageNode<'_>>,
) -> ThreadGraph {
    let mut observed = Observations::default();
    for call in calls {
        if let Some(thread) = &call.thread {
            observed.thread(call, thread);
        }
    }
    prompt::observe(session_id, calls, nodes, &mut observed);
    observed.resolve()
}

struct Claim {
    parent: String,
    evidence: LinkEvidence,
    launches: Vec<Locator>,
    label: Option<String>,
}

#[derive(Default)]
struct Observations {
    threads: BTreeMap<String, ResolvedThread>,
    by_call: BTreeMap<String, String>,
    claims: BTreeMap<String, Vec<Claim>>,
    identified: BTreeSet<String>,
    user_threads: BTreeMap<String, bool>,
    main_history: Option<String>,
}

impl Observations {
    fn call(&mut self, id: &str, call: &ObservedCall<'_>, request_labels: Option<&ThreadLabels>) {
        self.by_call.insert(call.id.to_owned(), id.to_owned());
        match self.threads.entry(id.to_owned()) {
            Entry::Vacant(entry) => {
                entry.insert(ResolvedThread {
                    labels: request_labels.cloned().unwrap_or_default(),
                    labels_at: request_labels.map(|_| (call.sequence, call.id.to_owned())),
                    parent: None,
                    latest: (call.sequence, call.id.to_owned()),
                    first: (call.sequence, call.id.to_owned()),
                });
            }
            Entry::Occupied(mut entry) => {
                let thread = entry.get_mut();
                if call.order() > (thread.latest.0, thread.latest.1.as_str()) {
                    thread.latest.0 = call.sequence;
                    call.id.clone_into(&mut thread.latest.1);
                }
                if call.order() < (thread.first.0, thread.first.1.as_str()) {
                    thread.first.0 = call.sequence;
                    call.id.clone_into(&mut thread.first.1);
                }
                if let Some(labels) = request_labels
                    && thread
                        .labels_at
                        .as_ref()
                        .is_none_or(|(seq, id)| call.order() > (*seq, id.as_str()))
                {
                    thread.labels = labels.clone();
                    thread.labels_at = Some((call.sequence, call.id.to_owned()));
                }
            }
        }
    }

    fn thread(&mut self, call: &ObservedCall<'_>, thread: &ThreadMetadata) {
        let ThreadMetadata { id, role, .. } = thread;
        let labels = (!thread.labels.is_empty()).then_some(&thread.labels);
        self.call(id, call, labels);
        match role {
            ThreadRole::Delegated { parent } => {
                self.parent(id, parent, LinkEvidence::ThreadMetadata, None, None);
            }
            ThreadRole::User { matches_session } => {
                *self.user_threads.entry(id.clone()).or_default() |= *matches_session;
            }
            ThreadRole::Unspecified => {}
        }
        self.identified.insert(id.clone());
    }

    fn parent(
        &mut self,
        child: &str,
        parent: &str,
        evidence: LinkEvidence,
        label: Option<String>,
        launch: Option<Locator>,
    ) {
        if child == parent
            || matches!(evidence, LinkEvidence::LaunchPrompt(_))
                && self.user_threads.contains_key(child)
        {
            return;
        }
        let claims = self.claims.entry(child.to_owned()).or_default();
        if let Some(claim) = claims
            .iter_mut()
            .find(|claim| claim.parent == parent && claim.evidence == evidence)
        {
            if let Some(launch) = launch
                && !claim.launches.contains(&launch)
            {
                claim.launches.push(launch);
            }
        } else {
            claims.push(Claim {
                parent: parent.to_owned(),
                evidence,
                launches: launch.into_iter().collect(),
                label,
            });
        }
    }

    fn resolve(mut self) -> ThreadGraph {
        let mut links = Vec::new();
        for (child, candidates) in self.claims {
            let Some(thread) = self.threads.get(&child) else {
                continue;
            };
            let earlier = |candidate: &&Claim| {
                self.threads
                    .get(&candidate.parent)
                    .is_some_and(|parent| parent.first < thread.first)
            };
            let Some(claim) = strongest(candidates.iter().filter(|candidate| {
                if candidate.evidence == LinkEvidence::ThreadMetadata {
                    self.threads.contains_key(&candidate.parent)
                } else {
                    earlier(candidate)
                }
            })) else {
                continue;
            };
            let launches = if claim.evidence == LinkEvidence::ThreadMetadata {
                strongest(candidates.iter().filter(earlier).filter(|candidate| {
                    candidate.parent == claim.parent
                        && candidate.evidence != LinkEvidence::ThreadMetadata
                }))
                .map_or_else(Vec::new, |launch| launch.launches.clone())
            } else {
                claim.launches.clone()
            };
            links.push((
                !earlier(&claim),
                child,
                ThreadParent {
                    thread_id: claim.parent.clone(),
                    launches,
                },
                claim.label.clone(),
            ));
        }
        // A client can report a parent whose first model call was captured after its worker's.
        // Add links to earlier parents first so they take precedence if metadata forms a cycle.
        links.sort_by_key(|(out_of_order, ..)| *out_of_order);
        let mut has_children = BTreeSet::new();
        for (out_of_order, child, parent, label) in links {
            if out_of_order
                && std::iter::successors(Some(parent.thread_id.as_str()), |id| {
                    Some(self.threads.get(*id)?.parent.as_ref()?.thread_id.as_str())
                })
                .any(|id| id == child)
            {
                continue;
            }
            let thread = self.threads.get_mut(&child).expect("observed child thread");
            if thread.labels.is_empty()
                && let Some(label) = label
            {
                thread.labels.insert(THREAD_NAME_LABEL.to_owned(), label);
            }
            self.identified.insert(child);
            self.identified.insert(parent.thread_id.clone());
            has_children.insert(parent.thread_id.clone());
            thread.parent = Some(parent);
        }
        let is_root = |id: &str| {
            self.threads
                .get(id)
                .is_some_and(|thread| thread.parent.is_none())
        };
        let reported = self.user_threads.iter().filter(|(id, _)| is_root(id));
        let strongest = reported
            .clone()
            .map(|(_, &session_match)| session_match)
            .max();
        let main = match strongest {
            Some(strength) => unique(
                reported
                    .filter(|(_, session_match)| **session_match == strength)
                    .map(|(id, _)| id.clone()),
            ),
            None => self
                .main_history
                .filter(|id| is_root(id))
                .or_else(|| unique(has_children.into_iter().filter(|id| is_root(id)))),
        };
        self.threads.retain(|id, _| self.identified.contains(id));
        self.by_call.retain(|_, id| self.identified.contains(id));
        ThreadGraph {
            threads: self.threads,
            by_call: self.by_call,
            main,
        }
    }
}

fn strongest<'a>(claims: impl Iterator<Item = &'a Claim> + Clone) -> Option<&'a Claim> {
    let priority = claims
        .clone()
        .map(|claim| claim.evidence.priority())
        .max()?;
    unique(claims.filter(|claim| claim.evidence.priority() == priority))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_parent_evidence_takes_precedence_and_cycles_are_ignored() {
        let calls = [
            call("early-worker", 0),
            call("first", 1),
            call("main", 2),
            call("child", 3),
            call("second", 4),
        ];
        let mut observations = Observations::default();
        for call in &calls {
            observations.call(call.id, call, None);
        }
        observations.parent(
            "child",
            "first",
            LinkEvidence::LaunchPrompt(LaunchPrompt::from_tool_call(
                "launch",
                "Agent",
                &serde_json::json!({"prompt":"task"}),
            )),
            None,
            None,
        );
        observations.parent("child", "main", LinkEvidence::ThreadMetadata, None, None);
        observations.parent(
            "early-worker",
            "main",
            LinkEvidence::ThreadMetadata,
            None,
            None,
        );
        observations.parent("first", "second", LinkEvidence::ThreadMetadata, None, None);
        observations.parent("second", "first", LinkEvidence::ThreadMetadata, None, None);
        let graph = observations.resolve();
        assert_eq!(graph.root_thread("child"), Some("main"));
        assert_eq!(graph.root_thread("early-worker"), Some("main"));
        assert_eq!(graph.root_thread("first"), Some("first"));
        assert_eq!(graph.root_thread("second"), Some("first"));
    }

    #[test]
    fn main_thread_requires_unique_evidence_at_the_strongest_level() {
        for (session_match, expected) in [(false, None), (true, Some("second"))] {
            let mut observations = Observations::default();
            for (call, session_match) in [
                (call("first", 1), false),
                (call("second", 2), session_match),
            ] {
                observations.thread(
                    &call,
                    &ThreadMetadata {
                        role: ThreadRole::User {
                            matches_session: session_match,
                        },
                        ..ThreadMetadata::new(call.id)
                    },
                );
            }
            assert_eq!(observations.resolve().main(), expected);
        }
    }

    #[test]
    fn latest_explicit_labels_win() {
        let main = call("main", 1);
        let earlier = call("earlier", 2);
        let final_call = call("final", 3);
        let missing = call("missing", 4);
        let mut observations = Observations::default();
        // Observe in out-of-order sequence: unlabeled latest call first, then earlier labeled calls.
        observations.call("codex:main", &main, None);
        observations.call("codex:worker", &missing, None);
        observations.call(
            "codex:worker",
            &earlier,
            Some(&BTreeMap::from([("name".into(), "Earlier label".into())])),
        );
        observations.call(
            "codex:worker",
            &final_call,
            Some(&BTreeMap::from([
                ("name".into(), "Final label".into()),
                ("team".into(), "platform".into()),
            ])),
        );
        observations.parent(
            "codex:worker",
            "codex:main",
            LinkEvidence::ClientLaunch,
            Some("Launch label".into()),
            None,
        );
        let graph = observations.resolve();
        assert_eq!(graph.threads["codex:worker"].labels["name"], "Final label");
        assert_eq!(graph.threads["codex:worker"].labels["team"], "platform");
    }

    #[test]
    fn client_launch_replays_agree_on_a_parent() {
        let calls = [call("main", 1), call("other", 2), call("worker", 3)];
        for (second_parent, expected) in [("main", Some("main")), ("other", None)] {
            let mut observed = Observations::default();
            for call in &calls {
                observed.call(call.id, call, None);
            }
            observed.identified.insert("worker".into());
            for (message, parent) in ["main", second_parent].into_iter().enumerate() {
                observed.parent(
                    "worker",
                    parent,
                    LinkEvidence::ClientLaunch,
                    None,
                    Some(Locator::Input {
                        call: parent.to_owned(),
                        message,
                        block: Some(0),
                    }),
                );
            }
            let graph = observed.resolve();
            assert_eq!(graph.main(), expected);
            let parent = graph.threads["worker"].parent.as_ref();
            assert_eq!(parent.map(|parent| parent.thread_id.as_str()), expected);
            if let Some(parent) = parent {
                assert_eq!(parent.launches.len(), 2);
            }
        }
    }

    const fn call(id: &str, sequence: u64) -> ObservedCall<'_> {
        ObservedCall {
            id,
            sequence,
            kind: crate::CallKind::Turn,
            agent: None,
            tip: None,
            length: 0,
            previous_response_id: None,
            response_id: None,
            reply: None,
            interrupted: false,
            user_agent: None,
            thread: None,
        }
    }
}
