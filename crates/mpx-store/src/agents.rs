//! Agent membership and delegation reconstructed from captured conversations.

use std::collections::{BTreeMap, BTreeSet, btree_map::Entry};

use serde_json::Value;
use sha2::{Digest as _, Sha256};

use crate::{
    CallHeader, ConversationKey, HttpHeader, MessageNode, conversation::remove_parent_cycles,
};

mod claude;
mod codex;
mod prompt;

/// Gateway request headers used by the agent detectors.
pub const REQUEST_HEADERS: &[&str] = &[
    claude::SESSION_ID,
    claude::AGENT_ID,
    codex::TURN_METADATA,
    codex::PARENT_THREAD,
];

/// Evidence supporting a delegation link.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParentEvidence {
    /// The client supplied its parent thread ID in captured request metadata.
    ThreadMetadata,
    /// A client launch record named the child agent in the parent's submitted history.
    #[non_exhaustive]
    ClientLaunch {
        /// Message nodes carrying the launch record across submitted histories.
        node_ids: BTreeSet<String>,
    },
    /// A successful launch matched a transcript's initial prompt.
    #[non_exhaustive]
    LaunchPrompt {
        /// ID of the tool call that launched the subagent.
        tool_call_id: String,
        /// Function name of the launch tool.
        tool_name: String,
        /// SHA-256 digest of the trimmed launch prompt.
        prompt_digest: [u8; 32],
    },
}

impl ParentEvidence {
    pub(crate) fn matches_launch(&self, id: &str, name: &str, arguments: &Value) -> bool {
        matches!(self, Self::LaunchPrompt { tool_call_id, tool_name, prompt_digest }
            if tool_call_id == id && tool_name == name && prompt::launch_prompt(name, arguments)
                .is_some_and(|prompt| *prompt_digest == launch_prompt_digest(prompt)))
    }

    const fn priority(&self) -> u8 {
        match self {
            Self::ThreadMetadata => 2,
            Self::ClientLaunch { .. } => 1,
            Self::LaunchPrompt { .. } => 0,
        }
    }
}

/// The direct parent of a captured agent.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentParent {
    /// Parent agent ID within this conversation.
    pub agent_id: String,
    /// Evidence used to resolve the parent.
    pub evidence: ParentEvidence,
}

/// Captured calls and lineage for an identified agent.
#[non_exhaustive]
#[derive(Debug)]
pub struct Agent<'a> {
    /// Optional client-supplied name or launch description.
    pub label: Option<String>,
    /// Resolved direct parent, if any.
    pub parent: Option<AgentParent>,
    /// Latest captured call by sequence and call ID.
    pub latest_call: &'a CallHeader,
}

/// Resolved agent identities and relationships for one conversation.
#[derive(Debug)]
pub struct AgentGraph<'a> {
    agents: BTreeMap<String, Agent<'a>>,
    by_call: BTreeMap<&'a str, String>,
    main: Option<String>,
    latest_call: Option<&'a CallHeader>,
}

impl<'a> AgentGraph<'a> {
    /// Agents keyed by ID within the input conversation.
    #[must_use]
    pub const fn agents(&self) -> &BTreeMap<String, Agent<'a>> {
        &self.agents
    }

    /// Resolved agent ID for a captured call.
    #[must_use]
    pub fn agent_for_call(&self, call_id: &str) -> Option<&str> {
        self.by_call.get(call_id).map(String::as_str)
    }

    /// Top-level ancestor of an identified agent, including the agent itself.
    #[must_use]
    pub fn root_agent(&self, id: &str) -> Option<&str> {
        let (mut id, mut agent) = self.agents.get_key_value(id)?;
        while let Some(parent) = &agent.parent {
            (id, agent) = self.agents.get_key_value(&parent.agent_id)?;
        }
        Some(id)
    }

    /// Main agent ID, when one can be identified.
    #[must_use]
    pub fn main(&self) -> Option<&str> {
        self.main.as_deref()
    }

    /// Latest call of the main agent, or the latest captured call when no main agent is known.
    #[must_use]
    pub fn default_call(&self) -> Option<&'a CallHeader> {
        self.main()
            .and_then(|id| self.agents.get(id))
            .map(|agent| agent.latest_call)
            .or(self.latest_call)
    }
}

/// Resolve agent identities from normalized paths and captured gateway request headers.
///
/// Supply calls, message nodes, and headers from the same authorized conversation.
/// Header data is optional. Calls with insufficient evidence stay unassigned.
pub fn resolve<'a>(
    key: &ConversationKey,
    calls: impl Iterator<Item = &'a CallHeader> + Clone,
    nodes: &BTreeMap<String, MessageNode>,
    headers: &BTreeMap<String, Vec<HttpHeader>>,
) -> AgentGraph<'a> {
    let mut observed = Observations::default();
    let mut latest_call = None;
    for call in calls.clone() {
        if latest_call.is_none_or(|latest| order(call) > order(latest)) {
            latest_call = Some(call);
        }
        if let Some(thread) = headers.get(&call.id).and_then(|headers| {
            codex::thread(key, headers).or_else(|| claude::thread(key, headers))
        }) {
            observed.thread(call, thread);
        }
    }
    prompt::observe(key, calls, nodes, &mut observed);
    observed.resolve(latest_call)
}

const fn order(call: &CallHeader) -> (u64, &str) {
    (call.sequence, call.id.as_str())
}

fn header<'a>(headers: &'a [HttpHeader], name: &str) -> Option<&'a str> {
    let mut values = headers
        .iter()
        .filter(|header| header.name.eq_ignore_ascii_case(name))
        .map(|header| header.value.trim());
    let value = values.next().filter(|value| !value.is_empty())?;
    values.all(|other| other == value).then_some(value)
}

fn launch_prompt_digest(prompt: &str) -> [u8; 32] {
    Sha256::digest(prompt.trim().as_bytes()).into()
}

struct Claim {
    link: AgentParent,
    label: Option<String>,
}

struct Thread {
    id: String,
    label: Option<String>,
    parent: Option<String>,
    /// An explicit main candidate, with `true` for an exact conversation ID match.
    main_candidate: Option<bool>,
}

#[derive(Default)]
struct Observations<'a> {
    agents: BTreeMap<String, Agent<'a>>,
    by_call: BTreeMap<&'a str, String>,
    claims: BTreeMap<String, Vec<Claim>>,
    identified: BTreeSet<String>,
    user_threads: BTreeMap<String, (bool, &'a CallHeader)>,
    main_history: Option<String>,
}

impl<'a> Observations<'a> {
    fn call(&mut self, id: &str, call: &'a CallHeader, label: Option<String>) {
        self.by_call.insert(&call.id, id.to_owned());
        match self.agents.entry(id.to_owned()) {
            Entry::Vacant(entry) => {
                entry.insert(Agent {
                    label,
                    parent: None,
                    latest_call: call,
                });
            }
            Entry::Occupied(mut entry) if order(call) > order(entry.get().latest_call) => {
                let agent = entry.get_mut();
                agent.latest_call = call;
                agent.label = label;
            }
            Entry::Occupied(_) => {}
        }
    }

    fn thread(&mut self, call: &'a CallHeader, thread: Thread) {
        let Thread {
            id,
            label,
            parent,
            main_candidate,
        } = thread;
        self.call(&id, call, label);
        if let Some(parent) = parent {
            self.parent(&id, &parent, ParentEvidence::ThreadMetadata, None);
        }
        if let Some(session_match) = main_candidate {
            let preference = self
                .user_threads
                .entry(id.clone())
                .or_insert((session_match, call));
            if (session_match, order(call)) > (preference.0, order(preference.1)) {
                *preference = (session_match, call);
            }
        }
        self.identified.insert(id);
    }

    fn parent(
        &mut self,
        child: &str,
        parent: &str,
        evidence: ParentEvidence,
        label: Option<String>,
    ) {
        if child == parent
            || matches!(evidence, ParentEvidence::LaunchPrompt { .. })
                && self.user_threads.contains_key(child)
        {
            return;
        }
        let claims = self.claims.entry(child.to_owned()).or_default();
        if !claims
            .iter()
            .any(|claim| claim.link.agent_id == parent && claim.link.evidence == evidence)
        {
            claims.push(Claim {
                link: AgentParent {
                    agent_id: parent.to_owned(),
                    evidence,
                },
                label,
            });
        }
    }

    fn resolve(mut self, latest_call: Option<&'a CallHeader>) -> AgentGraph<'a> {
        let indices: BTreeMap<_, _> = self
            .agents
            .keys()
            .enumerate()
            .map(|(i, id)| (id.as_str(), i))
            .collect();
        let mut claims: Vec<Option<Claim>> = (0..indices.len()).map(|_| None).collect();
        let mut parents = vec![None; indices.len()];
        for (child, candidates) in self.claims {
            let Some(claim) = strongest(candidates) else {
                continue;
            };
            if let (Some(&child), Some(&parent)) = (
                indices.get(child.as_str()),
                indices.get(claim.link.agent_id.as_str()),
            ) {
                parents[child] = Some(parent);
                claims[child] = Some(claim);
            }
        }
        remove_parent_cycles(&mut parents);
        let mut has_children = BTreeSet::new();
        for ((id, agent), (parent, claim)) in
            self.agents.iter_mut().zip(parents.into_iter().zip(claims))
        {
            if let (Some(_), Some(claim)) = (parent, claim) {
                self.identified.insert(id.clone());
                self.identified.insert(claim.link.agent_id.clone());
                has_children.insert(claim.link.agent_id.clone());
                if agent.label.is_none() {
                    agent.label = claim.label;
                }
                agent.parent = Some(claim.link);
            }
        }
        let main = self
            .user_threads
            .into_iter()
            .filter(|(id, _)| self.agents[id].parent.is_none())
            .max_by_key(|(_, (session_match, call))| (*session_match, order(call)))
            .map(|(id, _)| id)
            .or_else(|| {
                has_children
                    .into_iter()
                    .filter(|id| self.agents[id].parent.is_none())
                    .max_by_key(|id| order(self.agents[id].latest_call))
            })
            .or(self.main_history);
        self.agents.retain(|id, _| self.identified.contains(id));
        self.by_call.retain(|_, id| self.identified.contains(id));
        AgentGraph {
            agents: self.agents,
            by_call: self.by_call,
            main,
            latest_call,
        }
    }
}

fn strongest(claims: Vec<Claim>) -> Option<Claim> {
    let priority = claims
        .iter()
        .map(|claim| claim.link.evidence.priority())
        .max()?;
    let mut claims = claims
        .into_iter()
        .filter(|claim| claim.link.evidence.priority() == priority);
    let mut winner = claims.next()?;
    for claim in claims {
        match (&mut winner.link.evidence, claim.link.evidence) {
            (
                ParentEvidence::ClientLaunch { node_ids },
                ParentEvidence::ClientLaunch { node_ids: replayed },
            ) if winner.link.agent_id == claim.link.agent_id => node_ids.extend(replayed),
            _ => return None,
        }
    }
    Some(winner)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codex_keeps_thread_membership_when_parent_metadata_is_missing_or_conflicts() {
        let key = ConversationKey {
            owner: "owner".into(),
            conversation: "main".into(),
        };
        let calls = [
            call("main", 1),
            call("child", 2),
            call("child-later", 3),
            call("orphan", 4),
        ];
        let headers = BTreeMap::from([
            ("main".into(), headers("main", "user", None)),
            ("child".into(), headers("worker", "subagent", Some("main"))),
            (
                "child-later".into(),
                headers("worker", "subagent", Some("other")),
            ),
            ("orphan".into(), headers("orphan", "subagent", None)),
        ]);
        let graph = resolve(&key, calls.iter(), &BTreeMap::new(), &headers);
        assert_eq!(
            graph.default_call().map(|call| call.id.as_str()),
            Some("main")
        );
        let worker = graph.agent_for_call("child").unwrap();
        assert_eq!(graph.agent_for_call("child-later"), Some(worker));
        assert!(graph.agents()[worker].parent.is_none());
        assert!(
            graph.agents()[graph.agent_for_call("orphan").unwrap()]
                .parent
                .is_none()
        );
    }

    #[test]
    fn explicit_parent_evidence_takes_precedence_and_cycles_are_cleared() {
        let calls = [
            call("main", 1),
            call("child", 2),
            call("first", 3),
            call("second", 4),
        ];
        let mut observations = Observations::default();
        for call in &calls {
            observations.call(&call.id, call, None);
        }
        observations.parent(
            "child",
            "first",
            ParentEvidence::LaunchPrompt {
                tool_call_id: "launch".into(),
                tool_name: "Agent".into(),
                prompt_digest: launch_prompt_digest("task"),
            },
            None,
        );
        observations.parent("child", "main", ParentEvidence::ThreadMetadata, None);
        observations.parent("first", "second", ParentEvidence::ThreadMetadata, None);
        observations.parent("second", "first", ParentEvidence::ThreadMetadata, None);
        let graph = observations.resolve(calls.last());
        assert_eq!(graph.root_agent("child"), Some("main"));
        assert_eq!(
            graph.agents()["child"].parent.as_ref().unwrap().evidence,
            ParentEvidence::ThreadMetadata
        );
        assert!(graph.agent_for_call("first").is_none());
        assert!(graph.agent_for_call("second").is_none());
    }

    #[test]
    fn client_launch_replays_agree_on_a_parent() {
        let calls = [call("main", 1), call("worker", 2), call("other", 3)];
        for (second_parent, expected) in [("main", Some("main")), ("other", None)] {
            let mut observed = Observations::default();
            for call in &calls {
                observed.call(&call.id, call, None);
            }
            observed.identified.insert("worker".into());
            for (parent, node_id) in [("main", "launch"), (second_parent, "replay")] {
                observed.parent(
                    "worker",
                    parent,
                    ParentEvidence::ClientLaunch {
                        node_ids: [node_id.to_owned()].into(),
                    },
                    None,
                );
            }
            let graph = observed.resolve(calls.last());
            assert_eq!(graph.main(), expected);
            if let Some(parent) = &graph.agents()["worker"].parent {
                assert_eq!(
                    parent.evidence,
                    ParentEvidence::ClientLaunch {
                        node_ids: ["launch".into(), "replay".into()].into()
                    }
                );
            }
        }
    }

    fn call(id: &str, sequence: u64) -> CallHeader {
        CallHeader {
            id: id.into(),
            sequence,
            tip: None,
            length: 0,
            previous_response_id: None,
            response_id: None,
        }
    }

    fn headers(thread: &str, source: &str, parent: Option<&str>) -> Vec<HttpHeader> {
        let metadata = HttpHeader {
            name: codex::TURN_METADATA.into(),
            value: serde_json::json!({ "thread_id": thread, "thread_source": source }).to_string(),
        };
        std::iter::once(metadata)
            .chain(parent.map(|parent| HttpHeader {
                name: codex::PARENT_THREAD.into(),
                value: parent.into(),
            }))
            .collect()
    }
}
