use std::collections::{BTreeMap, HashMap};

use mpx_model::{Block, Message, Role};
use serde_json::Value;

use crate::{Locator, ObservedCall, ObservedMessageNode};

use super::{
    Agent, LaunchPrompt, LinkEvidence, Observations, antigravity,
    antigravity::Antigravity,
    claude::{self, Claude},
    unique,
};

// With no recorded namespace, the prompt itself can identify the client.
fn allows_antigravity(known: Option<&str>) -> bool {
    known.is_none_or(|id| id == Antigravity.namespace())
}

// These unwrapped launch conventions also occur in captures with no client metadata.
fn plain_launch<'a>(name: &str, arguments: &'a Value) -> Option<&'a str> {
    let prompt = arguments.get("prompt").or_else(|| arguments.get("Prompt"));
    let prompt = match name {
        "Agent" | "Task" | "subagent" => prompt,
        "task"
            if arguments
                .get("subagent_type")?
                .as_str()
                .is_some_and(|s| !s.trim().is_empty()) =>
        {
            prompt
        }
        "spawn_agent" => arguments.get("message").or(prompt),
        _ => None,
    }?
    .as_str()?
    .trim();
    (!prompt.is_empty()).then_some(prompt)
}

fn launch_label(arguments: &Value, prompt: &str) -> String {
    let mut words = ["description", "Role", "task_name"]
        .into_iter()
        .filter_map(|key| arguments.get(key).and_then(Value::as_str))
        .find(|text| !text.trim().is_empty())
        .unwrap_or(prompt)
        .split_whitespace();
    words
        .next()
        .into_iter()
        .flat_map(str::chars)
        .chain(words.flat_map(|word| std::iter::once(' ').chain(word.chars())))
        .take(100)
        .collect()
}

struct HistoryIndex<'a, 'nodes> {
    nodes: &'nodes BTreeMap<&'a str, ObservedMessageNode<'a>>,
    roots: HashMap<&'a str, &'a str>,
    latest: HashMap<&'a str, &'nodes ObservedCall<'a>>,
    groups: HashMap<&'a str, Option<String>>,
    first: HashMap<&'a str, (&'nodes ObservedCall<'a>, usize)>,
    reply_launches: HashMap<(&'a str, LaunchPrompt), Vec<(&'nodes ObservedCall<'a>, usize)>>,
    search_workers: HashMap<&'nodes str, Vec<(&'nodes ObservedCall<'a>, String)>>,
}

struct SuccessfulLaunch<'a> {
    node: &'a str,
    block: usize,
    result_order: (u64, &'a str),
}

pub(super) fn observe<'a>(
    session_id: &str,
    calls: &[&'a ObservedCall<'a>],
    nodes: &'a BTreeMap<&'a str, ObservedMessageNode<'a>>,
    observed: &mut Observations,
) {
    let mut roots = HashMap::new();
    let mut latest = HashMap::<&str, &ObservedCall<'_>>::new();
    let mut first = HashMap::new();
    let mut reply_launches = HashMap::new();
    let mut paths = Vec::new();
    for &call in calls {
        let Some(root) = call.tip.and_then(|tip| root_for(tip, nodes, &mut roots)) else {
            continue;
        };
        paths.push((call, root));
        let mut next = call.tip;
        for message_index in (0..call.length).rev() {
            let Some(id) = next else { break };
            let std::collections::hash_map::Entry::Vacant(entry) = first.entry(id) else {
                break;
            };
            entry.insert((call, message_index));
            next = nodes[id].parent;
        }
        if let Some(reply) = &call.reply {
            for (block, content) in reply.content.iter().enumerate() {
                if let Block::ToolCall(mpx_model::ToolCallBlock {
                    id,
                    name: mpx_model::ToolName { local: name, .. },
                    arguments,
                    ..
                }) = content
                    && let Ok(arguments) = arguments.value()
                {
                    let launch = LaunchPrompt::from_tool_call(id.as_str(), name, &arguments);
                    reply_launches
                        .entry((root, launch))
                        .or_insert_with(Vec::new)
                        .push((call, block));
                }
            }
        }
        let current = latest.entry(root).or_insert(call);
        if call.order() > current.order() {
            *current = call;
        }
    }
    let mut index = HistoryIndex {
        nodes,
        roots,
        latest,
        groups: HashMap::new(),
        first,
        reply_launches,
        search_workers: HashMap::new(),
    };
    index.observe_threads(session_id, paths, observed);
    index.observe_named_launches(observed);
    index.observe_launches(observed);
}

impl<'a, 'nodes> HistoryIndex<'a, 'nodes> {
    fn observe_threads(
        &mut self,
        session_id: &str,
        paths: Vec<(&'nodes ObservedCall<'a>, &'a str)>,
        observed: &mut Observations,
    ) {
        let nodes = self.nodes;
        let has_wrapped_worker = self.latest.iter().any(|(&root, call)| {
            let known = call.client_namespace(observed.by_call.get(call.id).map(String::as_str));
            allows_antigravity(known)
                && user_text_blocks(&nodes[root].message)
                    .any(|text| antigravity::wrapped_prompt(text).is_some())
        });
        for (call, root) in paths {
            let existing = observed.by_call.get(call.id);
            let known = call.client_namespace(existing.map(String::as_str));
            let allow_antigravity = allows_antigravity(known);
            let search_query = if call.length == 2
                && call.tip == Some(root)
                && call.previous_response_id.is_none()
                && allow_antigravity
            {
                nodes[root].parent.and_then(|system| {
                    antigravity::search_worker_query(&nodes[system].message, &nodes[root].message)
                })
            } else {
                None
            };
            if let Some(query) = search_query {
                // Repeated searches can have identical input paths but are independent calls.
                let id = existing.cloned().unwrap_or_else(|| {
                    observed.call(call.id, call, None);
                    call.id.to_owned()
                });
                self.search_workers
                    .entry(query)
                    .or_default()
                    .push((call, id));
                self.groups.insert(root, None);
                continue;
            }
            let id = existing.cloned().unwrap_or_else(|| {
                let id = if has_wrapped_worker
                    && allow_antigravity
                    && user_text_blocks(&nodes[root].message).any(antigravity::main_thread_hint)
                {
                    let id = format!("{}:{session_id}", Antigravity.namespace());
                    observed.identified.insert(id.clone());
                    observed.main_history = Some(id.clone());
                    id
                } else {
                    format!("history:{root}")
                };
                observed.call(&id, call, None);
                id
            });
            // A shared history root cannot identify the author of a launch in that history.
            let group = self.groups.entry(root).or_insert_with(|| Some(id.clone()));
            if group.as_deref() != Some(id.as_str()) {
                *group = None;
            }
        }
    }

    fn observe_named_launches(&self, observed: &mut Observations) {
        for (id, node) in self.nodes {
            if !node.message.role.is(Role::User) {
                continue;
            }
            let Some(&root) = self.roots.get(id) else {
                continue;
            };
            let Some(parent) = self.groups.get(root).and_then(Option::as_deref) else {
                continue;
            };
            let known = self.latest[root].client_namespace(Some(parent));
            if known.is_some_and(|id| id != Claude.namespace()) {
                continue;
            }
            for (block, content) in node.message.content.iter().enumerate() {
                let Block::Text(part) = content else {
                    continue;
                };
                let text = part.text();
                let Some((local_id, label)) = claude::client_launch(text) else {
                    continue;
                };
                let child = format!("{}:{local_id}", Claude.namespace());
                let (launch, message) = self.first[id];
                if observed.identified.contains(&child)
                    && observed.threads.get(&child).is_some_and(|thread| {
                        launch.order() < (thread.first.0, thread.first.1.as_str())
                    })
                {
                    observed.parent(
                        &child,
                        parent,
                        LinkEvidence::ClientLaunch,
                        label,
                        Some(Locator::Input {
                            call: launch.id.to_owned(),
                            message,
                            block: Some(block),
                        }),
                    );
                }
            }
        }
    }

    fn observe_launches(&self, observed: &mut Observations) {
        let mut prompts = HashMap::new();
        for (&root, call) in &self.latest {
            let Some(agent) = self.groups[&root].as_deref() else {
                continue;
            };
            let allow_antigravity = allows_antigravity(call.client_namespace(Some(agent)));
            let root_prompts = user_text_blocks(&self.nodes[root].message).flat_map(|text| {
                let wrapped = allow_antigravity
                    .then(|| antigravity::wrapped_prompt(text))
                    .flatten()
                    .map(|prompt| (Some(Antigravity.namespace()), prompt));
                std::iter::once((None, text)).chain(wrapped)
            });
            for (format, prompt) in root_prompts {
                let prompt = prompt.trim();
                if prompt.is_empty() {
                    continue;
                }
                // Plain prompts can be submitted in shorter preparatory calls.
                let length = if format.is_some() { 0 } else { call.length };
                let entry = prompts
                    .entry((format, prompt))
                    .or_insert((length, Some(agent)));
                if length > entry.0 {
                    *entry = (length, Some(agent));
                } else if length == entry.0 && entry.1 != Some(agent) {
                    entry.1 = None;
                }
            }
        }
        for launch in successful_launches(self) {
            let root = self.roots[launch.node];
            let Block::ToolCall(mpx_model::ToolCallBlock {
                id,
                name: mpx_model::ToolName { local: name, .. },
                arguments,
                ..
            }) = &self.nodes[launch.node].message.content[launch.block]
            else {
                continue;
            };
            let Some(parent) = self.groups.get(root).and_then(Option::as_deref) else {
                continue;
            };
            let Ok(arguments) = arguments.value() else {
                continue;
            };
            let allow_antigravity =
                allows_antigravity(self.latest[root].client_namespace(Some(parent)));
            let search = if allow_antigravity {
                antigravity::search_query(name, &arguments).and_then(|query| {
                    let workers = self.search_workers.get(query.as_ref())?;
                    Some((query, workers))
                })
            } else {
                None
            };
            let custom = allow_antigravity
                .then(|| antigravity::launch_prompt(name, &arguments))
                .flatten()
                .map(str::trim)
                .filter(|prompt| !prompt.is_empty())
                .map(|prompt| (Some(Antigravity.namespace()), prompt));
            let prompt_match = unique(
                custom
                    .into_iter()
                    .chain(plain_launch(name, &arguments).map(|p| (None, p))),
            )
            .and_then(|key| Some((key.1, prompts.get(&key)?.1?)));
            if search.is_none() && prompt_match.is_none() {
                continue;
            }
            let identity = LaunchPrompt::from_tool_call(id.as_str(), name, &arguments);
            let (call, locator) = self.launch_location(root, &launch, &identity);
            let matched = if let Some((query, workers)) = &search {
                unique(workers.iter().filter(|(worker, _)| {
                    call.order() < worker.order() && worker.order() < launch.result_order
                }))
                .map(|(_, child)| (query.as_ref(), child.as_str()))
            } else {
                prompt_match
            };
            if let Some((prompt, child)) = matched
                && observed
                    .threads
                    .get(child)
                    .is_some_and(|thread| call.order() < (thread.first.0, thread.first.1.as_str()))
            {
                observed.parent(
                    child,
                    parent,
                    LinkEvidence::LaunchPrompt(identity),
                    Some(launch_label(&arguments, prompt)),
                    Some(locator),
                );
            }
        }
    }

    fn launch_location(
        &self,
        root: &'a str,
        launch: &SuccessfulLaunch<'_>,
        identity: &LaunchPrompt,
    ) -> (&'nodes ObservedCall<'a>, Locator) {
        let (call, message) = self.first[launch.node];
        let prior_reply = unique(
            self.reply_launches
                .get(&(root, identity.clone()))
                .into_iter()
                .flatten()
                .filter(|(earlier, _)| earlier.order() < call.order()),
        );
        if let Some(&(call, block)) = prior_reply {
            return (
                call,
                Locator::Reply {
                    call: call.id.to_owned(),
                    block: Some(block),
                },
            );
        }
        (
            call,
            Locator::Input {
                call: call.id.to_owned(),
                message,
                block: Some(launch.block),
            },
        )
    }
}

fn successful_launches<'a>(history: &HistoryIndex<'a, '_>) -> Vec<SuccessfulLaunch<'a>> {
    let nodes = history.nodes;
    let mut children = HashMap::<_, Vec<_>>::new();
    for (&id, node) in nodes {
        if history.roots.contains_key(id) {
            children.entry(node.parent).or_default().push(id);
        }
    }
    // Track the closest preceding call for each ID while traversing each submitted path.
    let mut calls = HashMap::new();
    let mut changes = Vec::new();
    let mut pending: Vec<_> = children
        .remove(&None)
        .into_iter()
        .flatten()
        .map(|id| (id, None))
        .collect();
    let mut seen = HashMap::<_, usize>::new();
    let mut launches = Vec::<SuccessfulLaunch<'_>>::new();
    while let Some((id, restore_at)) = pending.pop() {
        if let Some(restore_at) = restore_at {
            for (call_id, previous) in changes.drain(restore_at..).rev() {
                if let Some(previous) = previous {
                    calls.insert(call_id, previous);
                } else {
                    calls.remove(call_id);
                }
            }
            continue;
        }
        pending.push((id, Some(changes.len())));
        for (index, block) in nodes[id].message.content.iter().enumerate() {
            match block {
                Block::ToolCall(mpx_model::ToolCallBlock { id: call_id, .. }) => {
                    let previous = calls.insert(call_id, (id, index));
                    changes.push((call_id, previous));
                }
                Block::ToolResult(mpx_model::ToolResultBlock {
                    call_id, status, ..
                }) => {
                    if let Some((node, index)) = calls.remove(call_id) {
                        changes.push((call_id, Some((node, index))));
                        if !status.is_error() {
                            let result_order = history.first[id].0.order();
                            let index_in_launches =
                                *seen.entry((node, index)).or_insert(launches.len());
                            if let Some(launch) = launches.get_mut(index_in_launches) {
                                launch.result_order = launch.result_order.min(result_order);
                            } else {
                                launches.push(SuccessfulLaunch {
                                    node,
                                    block: index,
                                    result_order,
                                });
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        pending.extend(
            children
                .remove(&Some(id))
                .into_iter()
                .flatten()
                .map(|id| (id, None)),
        );
    }
    launches
}

fn root_for<'a>(
    id: &'a str,
    nodes: &'a BTreeMap<&'a str, ObservedMessageNode<'_>>,
    roots: &mut HashMap<&'a str, &'a str>,
) -> Option<&'a str> {
    let mut cursor = id;
    let mut path = Vec::new();
    let mut root = loop {
        if let Some(&root) = roots.get(cursor) {
            break root;
        }
        if path.len() == nodes.len() {
            return None;
        }
        path.push(cursor);
        let Some(parent) = nodes.get(cursor)?.parent else {
            break cursor;
        };
        cursor = parent;
    };
    // Histories can share leading system messages and diverge at their first turn.
    let mut leading_system = nodes[root].message.role.is(Role::System);
    for node in path.into_iter().rev() {
        if leading_system && !nodes[node].message.role.is(Role::System) {
            root = node;
            leading_system = false;
        }
        roots.insert(node, root);
    }
    Some(root)
}

fn user_text_blocks(message: &Message) -> impl Iterator<Item = &str> {
    message.content.iter().filter_map(|block| match block {
        Block::Text(part) if message.role.is(Role::User) => Some(part.text()),
        _ => None,
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn plain_launch_detects_supported_delegation_tools() {
        assert_eq!(
            plain_launch("Agent", &json!({"prompt": "  audit module  "})),
            Some("audit module")
        );
        assert_eq!(
            plain_launch("Task", &json!({"Prompt": "run checks"})),
            Some("run checks")
        );
        assert_eq!(
            plain_launch("subagent", &json!({"prompt": "explore repo"})),
            Some("explore repo")
        );
        assert_eq!(
            plain_launch(
                "task",
                &json!({"subagent_type": "explore", "prompt": "find callers"})
            ),
            Some("find callers")
        );
        assert_eq!(
            plain_launch("task", &json!({"prompt": "ordinary task"})),
            None
        );
        assert_eq!(
            plain_launch("task", &json!({"subagent_type": "   ", "prompt": "blank"})),
            None
        );
        assert_eq!(
            plain_launch("spawn_agent", &json!({"message": "check build"})),
            Some("check build")
        );
        assert_eq!(
            plain_launch("spawn_agent", &json!({"prompt": "fallback prompt"})),
            Some("fallback prompt")
        );
        assert_eq!(plain_launch("Agent", &json!({"prompt": "   "})), None);
        assert_eq!(
            plain_launch("lookup", &json!({"prompt": "not a launcher"})),
            None
        );
    }

    #[test]
    fn launch_label_prefers_explicit_fields_and_normalizes_whitespace() {
        assert_eq!(
            launch_label(&json!({"description": "  Review   PR  "}), "fallback"),
            "Review PR"
        );
        assert_eq!(
            launch_label(&json!({"Role": "Codebase Researcher"}), "fallback"),
            "Codebase Researcher"
        );
        assert_eq!(
            launch_label(&json!({"task_name": "Build\tCheck"}), "fallback"),
            "Build Check"
        );
        assert_eq!(
            launch_label(&json!({"description": "  "}), "  fallback\nprompt "),
            "fallback prompt"
        );
    }
}
