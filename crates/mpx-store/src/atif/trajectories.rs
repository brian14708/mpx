use std::collections::{BTreeMap, BTreeSet, HashMap};

use mpx_protocol::ContentBlock;
use serde_json::{Value, json};

use crate::{
    CompactCall, Conversation, Error, HttpHeader, ReadLimits, Result,
    agents::{self, AgentGraph, AgentParent, ParentEvidence},
    conversation::{remove_parent_cycles, resolve_parents},
};

use super::{AtifMode, ProjectionSizes, consume_budget, replay_key};

impl Conversation {
    /// Export each captured branch as a Harbor ATIF trajectory, embedding resolved subagents.
    ///
    /// Uses explicit continuations and replays of earlier complete replies to join
    /// successive calls within each agent. Unambiguous continuations can identify
    /// the agent of a call that lacks metadata. The latest top-level branch comes first.
    /// Set `limits.bytes` to `usize::MAX` to skip byte counting.
    ///
    /// # Errors
    /// Returns an error if a captured path is invalid or the export exceeds the limits.
    pub fn atif_trajectories(&self, limits: ReadLimits) -> Result<Vec<Value>> {
        let mut documents = Vec::new();
        self.visit_atif_trajectories(limits, |document| {
            documents.push(document);
            Ok(())
        })?;
        Ok(documents)
    }

    /// Visit top-level trajectories in the same order and with the same limits as
    /// [`Self::atif_trajectories`].
    ///
    /// # Errors
    /// Returns an error for an invalid path, an exceeded limit, or a failed visitor.
    pub fn visit_atif_trajectories(
        &self,
        limits: ReadLimits,
        visit: impl FnMut(Value) -> Result<()>,
    ) -> Result<()> {
        self.visit_atif_trajectories_with_headers(limits, &BTreeMap::new(), visit)
    }

    /// Visit ATIF trajectories using launch evidence and captured request headers.
    ///
    /// Supply [`agents::REQUEST_HEADERS`] from the same conversation to identify
    /// threads whose membership is recorded in request metadata.
    ///
    /// # Errors
    /// Returns an error for an invalid path, an exceeded limit, or a failed visitor.
    pub fn visit_atif_trajectories_with_headers(
        &self,
        mut limits: ReadLimits,
        headers: &BTreeMap<String, Vec<HttpHeader>>,
        mut visit: impl FnMut(Value) -> Result<()>,
    ) -> Result<()> {
        self.check_row_limit(limits.rows)?;
        let graph = agents::resolve(
            &self.key,
            self.calls.values().map(|call| &call.header),
            &self.nodes,
            headers,
        );
        let branches = Branches::new(self, &graph, limits.rows)?;
        let delegations = Delegations::new(&branches);
        let mut sizes = ProjectionSizes::default();
        // Stage related branches so a launch can select the parent trajectory that contains it.
        let mut staged = HashMap::new();
        let mut staging_bytes = limits.bytes;
        let needs_staging = |tip: usize| {
            branches.agent_ids[tip].is_some_and(|id| delegations.tips_by_agent.contains_key(id))
        };
        for &tip in branches.tips.iter().filter(|&&tip| needs_staging(tip)) {
            let document = branches.project(tip, &mut limits, &mut sizes)?;
            consume_budget(&mut staging_bytes, &document)?;
            staged.insert(tip, document);
        }
        delegations.embed(&branches, &mut staged);
        for &tip in &branches.tips {
            let document = match staged.remove(&tip) {
                Some(document) => document,
                None if needs_staging(tip) => continue,
                None => branches.project(tip, &mut limits, &mut sizes)?,
            };
            consume_budget(&mut limits.bytes, &document)?;
            visit(document)?;
        }
        Ok(())
    }

    fn link_replayed_calls(
        &self,
        calls: &[&CompactCall],
        agent_ids: &[Option<&str>],
        parents: &mut [Option<usize>],
        mut rows: usize,
    ) -> Result<()> {
        let mut path_keys = HashMap::new();
        let mut pending = Vec::new();
        let mut replies = HashMap::new();
        for (index, call) in calls.iter().enumerate() {
            rows = rows
                .checked_sub(call.header.length)
                .ok_or(Error::Limit("ATIF history rows"))?;
            let agent_id = agent_ids[index];
            let prefix = self.index_replay_path(&call.header, &mut path_keys, &mut pending)?;
            if call.header.previous_response_id.is_none() {
                // The deepest matching reply is followed by the fewest new messages.
                let mut next = call.header.tip.as_deref();
                parents[index] = loop {
                    let Some(id) = next else { break None };
                    let node = &path_keys[id];
                    if let Some(&earlier) = replies.get(&(agent_id, node.key)) {
                        break Some(earlier);
                    }
                    next = node.parent;
                };
            }
            if let Some(reply) = call.envelope.outcome.reply()
                && reply
                    .content
                    .iter()
                    .any(|block| !matches!(block, ContentBlock::Reasoning { .. }))
            {
                replies.insert((agent_id, replay_key(prefix, &reply)?), index);
            }
        }
        Ok(())
    }
}

fn resolve_continuations(
    calls: &[&CompactCall],
    agent_ids: &mut [Option<&str>],
) -> Vec<Option<usize>> {
    let mut parents =
        resolve_parents(calls.iter().zip(agent_ids.iter()).map(|(call, &agent_id)| {
            let header = &call.header;
            (
                header
                    .previous_response_id
                    .as_deref()
                    .map(|id| (agent_id, id)),
                header.response_id.as_deref().map(|id| (agent_id, id)),
            )
        }));
    let identified = agent_ids.iter().flatten().count();
    if identified == 0 || identified == calls.len() {
        return parents;
    }

    // A missing agent ID requires a response ID that is unique across the session.
    let unscoped = resolve_parents(calls.iter().map(|call| {
        (
            call.header.previous_response_id.as_deref(),
            call.header.response_id.as_deref(),
        )
    }));
    for (index, (parent, fallback)) in parents.iter_mut().zip(unscoped).enumerate() {
        *parent = match agent_ids[index] {
            Some(_) => parent.or(fallback.filter(|&candidate| agent_ids[candidate].is_none())),
            None => fallback,
        };
    }
    remove_parent_cycles(&mut parents);
    inherit_agent_ids(agent_ids, &parents);
    for (index, parent) in parents.iter_mut().enumerate() {
        if parent.is_some_and(|parent| agent_ids[index] != agent_ids[parent]) {
            *parent = None;
        }
    }
    parents
}

fn inherit_agent_ids(agent_ids: &mut [Option<&str>], parents: &[Option<usize>]) {
    // Find each connected set of unassigned calls, following only links between them.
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

    // Assign a set only when all known agents linked to it agree.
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

struct Branches<'a> {
    conversation: &'a Conversation,
    graph: &'a AgentGraph<'a>,
    calls: Vec<&'a CompactCall>,
    agent_ids: Vec<Option<&'a str>>,
    parents: Vec<Option<usize>>,
    tips: Vec<usize>,
}

impl<'a> Branches<'a> {
    fn new(conversation: &'a Conversation, graph: &'a AgentGraph<'a>, rows: usize) -> Result<Self> {
        let mut calls: Vec<_> = conversation.calls.values().collect();
        calls.sort_unstable_by_key(|call| (call.header.sequence, call.header.id.as_str()));
        let mut agent_ids: Vec<_> = calls
            .iter()
            .map(|call| graph.agent_for_call(&call.header.id))
            .collect();
        let mut parents = resolve_continuations(&calls, &mut agent_ids);
        conversation.link_replayed_calls(&calls, &agent_ids, &mut parents, rows)?;
        remove_parent_cycles(&mut parents);
        let mut leaves = vec![true; calls.len()];
        for &parent in parents.iter().flatten() {
            leaves[parent] = false;
        }
        let tips = (0..calls.len())
            .rev()
            .filter(|&index| leaves[index])
            .collect();
        Ok(Self {
            conversation,
            graph,
            calls,
            agent_ids,
            parents,
            tips,
        })
    }

    fn contains_launch(&self, tip: usize, node_ids: &BTreeSet<String>) -> bool {
        let mut branch = Some(tip);
        while let Some(index) = branch {
            let header = &self.calls[index].header;
            let mut path = header.tip.as_deref();
            // Replay and continuation validation have already checked the paths.
            while let Some(id) = path {
                if node_ids.contains(id) {
                    return true;
                }
                path = self.conversation.nodes[id].parent.as_deref();
            }
            branch = self.parents[index];
        }
        false
    }

    fn project(
        &self,
        tip: usize,
        limits: &mut ReadLimits,
        sizes: &mut ProjectionSizes,
    ) -> Result<Value> {
        let mut branch = Vec::new();
        let mut position = tip;
        let external = loop {
            let call = self.calls[position];
            let previous_response_id = call.header.previous_response_id.as_deref();
            let parent = self.parents[position];
            // Without an explicit continuation, any parent came from replay matching.
            let replayed_prefix = parent
                .filter(|_| previous_response_id.is_none())
                .map(|parent| self.calls[parent].header.length + 1);
            branch.push((call, replayed_prefix));
            let Some(parent) = parent else {
                break previous_response_id;
            };
            position = parent;
        };
        let mut document = self.conversation.project_atif(
            branch.into_iter().rev(),
            &self.calls[tip].header.id,
            external,
            AtifMode::Branch,
            *limits,
            sizes,
        )?;
        if let Some(id) = self.agent_ids[tip] {
            let agent = &self.graph.agents()[id];
            let metadata = &mut document["extra"]["mpx"];
            metadata["agent_id"] = json!(id);
            if let Some(label) = &agent.label {
                metadata["agent_label"] = json!(label);
            }
            if let Some(parent) = &agent.parent {
                metadata["parent_agent_id"] = json!(parent.agent_id);
            }
        }
        limits.rows = limits
            .rows
            .checked_sub(document["steps"].as_array().map_or(0, Vec::len))
            .ok_or(Error::Limit("ATIF projected steps"))?;
        Ok(document)
    }
}

struct Delegations<'a> {
    tips_by_agent: HashMap<&'a str, Vec<usize>>,
    // Descendants precede parents so an entire child tree can be moved at once.
    links: Vec<(&'a str, &'a AgentParent)>,
}

impl<'a> Delegations<'a> {
    fn new(branches: &Branches<'a>) -> Self {
        let mut roots = Vec::new();
        let mut children_by_parent = HashMap::<_, Vec<_>>::new();
        let mut tips_by_agent = HashMap::<_, Vec<_>>::new();
        for (id, agent) in branches.graph.agents() {
            if let Some(parent) = &agent.parent {
                let parent_id = parent.agent_id.as_str();
                children_by_parent
                    .entry(parent_id)
                    .or_default()
                    .push((id.as_str(), parent));
                tips_by_agent.entry(id.as_str()).or_default();
                tips_by_agent.entry(parent_id).or_default();
            } else {
                roots.push(id.as_str());
            }
        }
        for &tip in &branches.tips {
            if let Some(tips) = branches.agent_ids[tip].and_then(|id| tips_by_agent.get_mut(id)) {
                tips.push(tip);
            }
        }
        let mut links: Vec<_> = roots
            .into_iter()
            .filter_map(|root| children_by_parent.remove(root))
            .flatten()
            .collect();
        let mut index = 0;
        while let Some(&(child, _)) = links.get(index) {
            links.extend(children_by_parent.remove(child).into_iter().flatten());
            index += 1;
        }
        links.reverse();
        Self {
            tips_by_agent,
            links,
        }
    }

    fn embed(&self, branches: &Branches<'_>, documents: &mut HashMap<usize, Value>) {
        for &(child, parent) in &self.links {
            let parent_tips = &self.tips_by_agent[parent.agent_id.as_str()];
            let Some(&latest) = parent_tips.first() else {
                continue;
            };
            let (parent_tip, observation) = match &parent.evidence {
                ParentEvidence::ThreadMetadata => (latest, None),
                ParentEvidence::ClientLaunch { node_ids } => {
                    let tip = parent_tips
                        .iter()
                        .copied()
                        .find(|&tip| branches.contains_launch(tip, node_ids))
                        .unwrap_or(latest);
                    (tip, None)
                }
                ParentEvidence::LaunchPrompt { .. } => parent_tips
                    .iter()
                    .find_map(|&tip| {
                        launch_observation(&documents[&tip], &parent.evidence)
                            .map(|observation| (tip, Some(observation)))
                    })
                    .unwrap_or((latest, None)),
            };
            let embedded: Vec<_> = self.tips_by_agent[child]
                .iter()
                .map(|tip| documents.remove(tip).expect("child trajectory was staged"))
                .collect();
            let document = documents
                .get_mut(&parent_tip)
                .expect("parent trajectory was staged");
            if let Some((step, result)) = observation {
                document["steps"][step]["observation"]["results"][result]["subagent_trajectory_ref"] =
                    Value::Array(
                        embedded
                            .iter()
                            .map(|child| json!({ "trajectory_id": child["trajectory_id"] }))
                            .collect(),
                    );
            }
            match &mut document["subagent_trajectories"] {
                Value::Array(children) => children.extend(embedded),
                children => *children = Value::Array(embedded),
            }
        }
    }
}

fn launch_observation(document: &Value, evidence: &ParentEvidence) -> Option<(usize, usize)> {
    let mut matching = None;
    for (step_index, step) in document["steps"].as_array()?.iter().enumerate() {
        let Some(results) = step
            .pointer("/observation/results")
            .and_then(Value::as_array)
        else {
            continue;
        };
        for tool in step["tool_calls"].as_array().into_iter().flatten() {
            let local = tool["tool_call_id"].as_str()?;
            let original = tool
                .pointer("/extra/mpx/original_tool_call_id")
                .and_then(Value::as_str)
                .unwrap_or(local);
            if !evidence.matches_launch(
                original,
                tool["function_name"].as_str().unwrap_or_default(),
                &tool["arguments"],
            ) {
                continue;
            }
            for (result_index, result) in results.iter().enumerate() {
                if result["source_call_id"].as_str() == Some(local)
                    && result
                        .pointer("/extra/mpx/is_error")
                        .and_then(Value::as_bool)
                        != Some(true)
                {
                    if matching.is_some() {
                        return None;
                    }
                    matching = Some((step_index, result_index));
                }
            }
        }
    }
    matching
}
