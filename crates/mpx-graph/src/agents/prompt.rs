use std::collections::{BTreeMap, HashMap, HashSet};

use mpx_protocol::{ContentBlock, Message, Role};
use serde_json::Value;

use crate::{Locator, ObservedCall, ObservedMessageNode};

use super::{Builtin, LaunchPrompt, LinkEvidence, Observations, unique};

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

pub(super) fn observe(
    session_id: &str,
    calls: &[&ObservedCall<'_>],
    nodes: &BTreeMap<&str, ObservedMessageNode<'_>>,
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
                if let ContentBlock::ToolCall {
                    id,
                    name,
                    arguments,
                    ..
                } = content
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
    let mut worker_clients = HashSet::new();
    for (&root, call) in &latest {
        let known = call.client_namespace(observed.by_call.get(call.id).map(String::as_str));
        for text in user_text_blocks(&nodes[root].message) {
            if let Some(client) =
                unique(Builtin::eligible(known).filter(|c| c.wrapped_prompt(text).is_some()))
            {
                worker_clients.insert(client.namespace());
            }
        }
    }
    let mut main_histories = HashSet::new();
    let mut groups = HashMap::<_, Option<String>>::new();
    for (call, root) in paths {
        let id = observed.by_call.get(call.id).cloned().unwrap_or_else(|| {
            let main_client = unique(Builtin::eligible(call.client_namespace(None)).filter(
                |client| {
                    worker_clients.contains(client.namespace())
                        && user_text_blocks(&nodes[root].message)
                            .any(|text| client.main_thread_hint(text))
                },
            ));
            let id = main_client.map_or_else(
                || format!("history:{root}"),
                |client| {
                    let id = format!("{}:{session_id}", client.namespace());
                    main_histories.insert(id.clone());
                    id
                },
            );
            observed.call(&id, call, None);
            id
        });
        // A shared history root cannot identify the author of a launch in that history.
        let group = groups.entry(root).or_insert_with(|| Some(id.clone()));
        if group.as_deref() != Some(id.as_str()) {
            *group = None;
        }
    }
    observed.identified.extend(main_histories.iter().cloned());
    observed.main_history = unique(main_histories.into_iter());
    observe_named_launches(nodes, &roots, &latest, &groups, &first, observed);
    observe_launches(
        nodes,
        &roots,
        &latest,
        &groups,
        observed,
        &first,
        &reply_launches,
    );
}

fn observe_named_launches(
    nodes: &BTreeMap<&str, ObservedMessageNode<'_>>,
    roots: &HashMap<&str, &str>,
    latest: &HashMap<&str, &ObservedCall<'_>>,
    groups: &HashMap<&str, Option<String>>,
    first: &HashMap<&str, (&ObservedCall<'_>, usize)>,
    observed: &mut Observations,
) {
    for (id, node) in nodes {
        let Some(&root) = roots.get(id) else {
            continue;
        };
        let Some(parent) = groups.get(root).and_then(Option::as_deref) else {
            continue;
        };
        let known = latest[root].client_namespace(Some(parent));
        for (block, content) in node.message.content.iter().enumerate() {
            let ContentBlock::Text { text, .. } = content else {
                continue;
            };
            if !node.message.role.is(Role::User) {
                continue;
            }
            let Some((child, label)) = unique(Builtin::eligible(known).filter_map(|client| {
                let (id, label) = client.client_launch(text)?;
                Some((format!("{}:{id}", client.namespace()), label))
            })) else {
                continue;
            };
            let (launch, message) = first[id];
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

fn observe_launches(
    nodes: &BTreeMap<&str, ObservedMessageNode<'_>>,
    roots: &HashMap<&str, &str>,
    latest: &HashMap<&str, &ObservedCall<'_>>,
    groups: &HashMap<&str, Option<String>>,
    observed: &mut Observations,
    first: &HashMap<&str, (&ObservedCall<'_>, usize)>,
    reply_launches: &HashMap<(&str, LaunchPrompt), Vec<(&ObservedCall<'_>, usize)>>,
) {
    let mut prompts = HashMap::new();
    for (&root, call) in latest {
        let Some(agent) = groups[&root].as_deref() else {
            continue;
        };
        let known = call.client_namespace(Some(agent));
        let root_prompts = user_text_blocks(&nodes[root].message).flat_map(|text| {
            let wrapped = unique(Builtin::eligible(known).filter_map(|client| {
                Some((Some(client.namespace()), client.wrapped_prompt(text)?))
            }));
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
    for (root, node, block_index, block) in successful_launches(nodes, roots) {
        let ContentBlock::ToolCall {
            id,
            name,
            arguments,
            ..
        } = block
        else {
            continue;
        };
        let Some(parent) = groups.get(root).and_then(Option::as_deref) else {
            continue;
        };
        let Ok(arguments) = arguments.value() else {
            continue;
        };
        let known = latest[root].client_namespace(Some(parent));
        let custom = Builtin::eligible(known).filter_map(|c| {
            let prompt = c.launch_prompt(name, &arguments)?.trim();
            (!prompt.is_empty()).then_some((Some(c.namespace()), prompt))
        });
        let Some((format, prompt)) =
            unique(custom.chain(plain_launch(name, &arguments).map(|p| (None, p))))
        else {
            continue;
        };
        let Some((_, Some(child))) = prompts.get(&(format, prompt)).copied() else {
            continue;
        };
        let identity = LaunchPrompt::from_tool_call(id.as_str(), name, &arguments);
        let (call, message) = first[node];
        let prior_reply = unique(
            reply_launches
                .get(&(root, identity.clone()))
                .into_iter()
                .flatten()
                .filter(|(earlier, _)| earlier.order() < call.order()),
        );
        let (call, locator) = if let Some(&(call, block)) = prior_reply {
            (
                call,
                Locator::Reply {
                    call: call.id.to_owned(),
                    block: Some(block),
                },
            )
        } else {
            (
                call,
                Locator::Input {
                    call: call.id.to_owned(),
                    message,
                    block: Some(block_index),
                },
            )
        };
        if observed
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

fn successful_launches<'a, 'nodes>(
    nodes: &'nodes BTreeMap<&'a str, ObservedMessageNode<'_>>,
    roots: &HashMap<&'a str, &'a str>,
) -> Vec<(&'a str, &'a str, usize, &'nodes ContentBlock)> {
    let mut children = HashMap::<_, Vec<_>>::new();
    for (&id, node) in nodes {
        if roots.contains_key(id) {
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
    let mut seen = HashSet::new();
    let mut launches = Vec::new();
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
                ContentBlock::ToolCall { id: call_id, .. } => {
                    let previous = calls.insert(call_id, (id, index));
                    changes.push((call_id, previous));
                }
                ContentBlock::ToolResult {
                    call_id, is_error, ..
                } => {
                    if let Some((node, index)) = calls.remove(call_id) {
                        changes.push((call_id, Some((node, index))));
                        if !is_error && seen.insert((node, index)) {
                            launches.push((
                                roots[node],
                                node,
                                index,
                                &nodes[node].message.content[index],
                            ));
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
        ContentBlock::Text { text, .. } if message.role.is(Role::User) => Some(text.as_str()),
        _ => None,
    })
}
