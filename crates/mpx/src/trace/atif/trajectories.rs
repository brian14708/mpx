use std::collections::{HashMap, HashSet};

use mpx_graph::{
    Error, Locator, Result, Thread, ThreadLink,
    snapshot::{MessageNode, Snapshot},
};
use serde_json::{Value, json};

use super::{
    AtifExporter,
    projection::{LaunchPrompt, ObservationIndex, ProjectedBranch},
};

impl AtifExporter<'_> {
    pub(super) fn visit_tips<E: From<Error>>(
        &self,
        mut visit: impl FnMut(Value) -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        let tips: Vec<_> = self.graph.tips()?.collect();
        let mut seen_threads = HashSet::new();
        let mut workers = HashMap::<&str, Vec<Worker<'_>>>::new();
        for &tip in &tips {
            let Some(ThreadLink::Delegation { parent, launches }) = tip.delegation() else {
                continue;
            };
            let Some(thread_id) = tip.id() else {
                continue;
            };
            if !seen_threads.insert(thread_id) {
                continue;
            }
            let Some(parent_id) = parent.id() else {
                continue;
            };
            workers.entry(parent_id).or_default().push(Worker {
                thread: tip,
                launches,
            });
        }
        for workers in workers.values_mut() {
            workers.sort_unstable_by_key(|worker| worker.thread.id());
        }

        // A worker can be captured before its parent thread's latest tip.
        let mut processing = tips.clone();
        processing.sort_by_key(|thread| delegation_depth(*thread));
        let mut embedded = HashSet::new();
        let mut documents = HashMap::new();
        for tip in processing {
            if embedded.contains(tip.tip()) {
                continue;
            }
            documents.insert(
                tip.tip(),
                self.project_tree(tip, &workers, &mut embedded)?.document,
            );
        }
        for tip in tips {
            if let Some(document) = documents.remove(tip.tip()) {
                visit(document)?;
            }
        }
        Ok(())
    }

    fn project_tree<'a>(
        &self,
        thread: Thread<'a>,
        workers: &HashMap<&'a str, Vec<Worker<'a>>>,
        embedded: &mut HashSet<&'a str>,
    ) -> Result<ProjectedBranch> {
        let mut branch = self.project_atif(thread)?;
        let Some(children) = thread.id().and_then(|id| workers.get(id)) else {
            return Ok(branch);
        };
        for worker in children {
            if embedded.contains(worker.thread.tip()) {
                continue;
            }
            let Some(observation) = self.anchor(thread, worker.launches, &branch)? else {
                continue;
            };
            let mut trajectories = Vec::new();
            for tip in worker.thread.tips() {
                if embedded.contains(tip.tip()) {
                    continue;
                }
                trajectories.push(self.project_tree(tip, workers, embedded)?.document);
                embedded.insert(tip.tip());
            }
            embed(&mut branch.document, trajectories, observation);
        }
        Ok(branch)
    }

    fn anchor(
        &self,
        parent: Thread<'_>,
        launches: &[Locator],
        branch: &ProjectedBranch,
    ) -> Result<Option<Anchor>> {
        if launches.is_empty() {
            return Ok((parent.tips().len() == 1).then_some(Anchor::Branch));
        }
        let input = self.graph.snapshot();
        let mut markers = Vec::new();
        let mut tools = Vec::new();
        let mut call_markers = Vec::new();
        for locator in launches {
            match locator {
                Locator::Call(call) | Locator::Reply { call, block: None } => {
                    call_markers.push(call.as_str());
                }
                Locator::Input {
                    call,
                    message,
                    block,
                } => {
                    let Some(node) = input.submitted(call, *message)?.first().copied() else {
                        continue;
                    };
                    if let Some(tool) = block
                        .and_then(|block| node.message.content.get(block))
                        .and_then(LaunchPrompt::from_block)
                    {
                        tools.push(tool);
                    } else {
                        markers.push(node);
                    }
                }
                Locator::Reply {
                    call,
                    block: Some(block),
                } => {
                    if let Some(reply) = input
                        .call_path(call)
                        .and_then(|path| path.envelope.outcome.reply())
                        && let Some(block) = reply.content.get(*block)
                    {
                        if let Some(tool) = LaunchPrompt::from_block(block) {
                            tools.push(tool);
                        } else {
                            call_markers.push(call.as_str());
                        }
                    }
                }
            }
        }
        for tool in &tools {
            if let Some(observation) = branch.launch_observation(tool) {
                return Ok(Some(Anchor::Observation(observation)));
            }
        }
        if (!markers.is_empty() || !call_markers.is_empty())
            && contains_marker(input, parent, &markers, &call_markers)?
        {
            return Ok(Some(Anchor::Branch));
        }
        Ok(None)
    }
}

#[derive(Clone, Copy)]
struct Worker<'a> {
    thread: Thread<'a>,
    launches: &'a [Locator],
}

#[derive(Clone, Copy)]
enum Anchor {
    Branch,
    Observation(ObservationIndex),
}

fn contains_marker(
    snapshot: &Snapshot,
    thread: Thread<'_>,
    markers: &[&MessageNode],
    calls: &[&str],
) -> Result<bool> {
    for call in thread.calls() {
        if calls.contains(&call.id) {
            return Ok(true);
        }
        if !markers.is_empty()
            && snapshot
                .submitted(call.id, 0)?
                .iter()
                .any(|message| markers.iter().any(|marker| marker.id == message.id))
        {
            return Ok(true);
        }
    }
    Ok(false)
}

fn delegation_depth(mut thread: Thread<'_>) -> usize {
    let mut depth = 0;
    while let Some(link) = thread.delegation() {
        depth += 1;
        thread = link.parent();
    }
    depth
}

fn embed(parent: &mut Value, children: Vec<Value>, anchor: Anchor) {
    if children.is_empty() {
        return;
    }
    if let Anchor::Observation(ObservationIndex { step, result }) = anchor {
        let results = &mut parent["steps"][step]["observation"]["results"][result];
        let references = &mut results["subagent_trajectory_ref"];
        let added = children
            .iter()
            .map(|child| json!({"trajectory_id": child["trajectory_id"]}));
        if let Some(references) = references.as_array_mut() {
            references.extend(added);
        } else {
            *references = Value::Array(added.collect());
        }
    }
    if let Some(previous) = parent["subagent_trajectories"].as_array_mut() {
        previous.extend(children);
    } else {
        parent["subagent_trajectories"] = Value::Array(children);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shared_tool_result_references_every_worker() {
        let mut parent = json!({"steps": [{"observation": {"results": [{}]}}]});
        let observation = Anchor::Observation(ObservationIndex { step: 0, result: 0 });
        let first = json!({"trajectory_id": "worker-a"});
        let second = json!({"trajectory_id": "worker-b"});

        embed(&mut parent, vec![first.clone()], observation);
        embed(&mut parent, vec![second.clone()], observation);

        assert_eq!(
            parent["steps"][0]["observation"]["results"][0]["subagent_trajectory_ref"],
            json!([first, second])
        );
        assert_eq!(parent["subagent_trajectories"], json!([first, second]));
    }
}
