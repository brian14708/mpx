use std::collections::{BTreeMap, HashMap, HashSet};

use mpx_protocol::{ContentBlock, Role};
use serde_json::Value;

use crate::{CallHeader, ConversationKey, MessageNode, StoredMessage};

use super::{Observations, ParentEvidence, claude, launch_prompt_digest, order};

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum PromptFormat {
    Plain,
    Wrapped,
}

#[derive(Clone, Copy)]
enum LaunchTool {
    Prompt,
    Task,
    Message,
    Wrapped,
}

impl LaunchTool {
    fn named(name: &str) -> Option<Self> {
        match name {
            "Agent" | "Task" | "subagent" => Some(Self::Prompt),
            "task" => Some(Self::Task),
            "spawn_agent" => Some(Self::Message),
            "invoke_subagent" => Some(Self::Wrapped),
            _ => None,
        }
    }

    fn prompt(self, arguments: &Value) -> Option<&str> {
        if matches!(self, Self::Task) {
            arguments
                .get("subagent_type")
                .and_then(Value::as_str)
                .filter(|name| !name.trim().is_empty())?;
        }
        let prompt = arguments.get("prompt").or_else(|| arguments.get("Prompt"));
        if matches!(self, Self::Message) {
            arguments.get("message").or(prompt)
        } else {
            prompt
        }
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|prompt| !prompt.is_empty())
    }

    const fn format(self) -> PromptFormat {
        match self {
            Self::Wrapped => PromptFormat::Wrapped,
            _ => PromptFormat::Plain,
        }
    }
}

pub(super) fn launch_prompt<'a>(name: &str, arguments: &'a Value) -> Option<&'a str> {
    LaunchTool::named(name)?.prompt(arguments)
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

pub(super) fn observe<'a>(
    key: &ConversationKey,
    calls: impl Iterator<Item = &'a CallHeader>,
    nodes: &BTreeMap<String, MessageNode>,
    observed: &mut Observations<'a>,
) {
    let mut roots = HashMap::new();
    let mut latest = HashMap::<&str, &CallHeader>::new();
    let mut paths = Vec::new();
    for call in calls {
        let Some(root) = call
            .tip
            .as_deref()
            .and_then(|tip| root_for(tip, nodes, &mut roots))
        else {
            continue;
        };
        paths.push((call, root));
        let current = latest.entry(root).or_insert(call);
        if order(call) > order(current) {
            *current = call;
        }
    }
    let has_antigravity_child = latest.keys().any(|root| {
        user_text(&nodes[*root].message).any(|text| antigravity_prompt(text).is_some())
    });
    let antigravity_main = format!("antigravity:{}", key.conversation);
    let mut groups = HashMap::<_, Option<String>>::new();
    for (call, root) in paths {
        let id = observed
            .by_call
            .get(call.id.as_str())
            .cloned()
            .unwrap_or_else(|| {
                let id = if has_antigravity_child
                    && user_text(&nodes[root].message)
                        .any(|text| text.trim_start().starts_with("<USER_REQUEST>"))
                {
                    // Antigravity can start a new submitted path for each user turn.
                    antigravity_main.clone()
                } else {
                    format!("history:{root}")
                };
                observed.call(&id, call, None);
                id
            });
        // A shared history root cannot identify the author of a launch in that history.
        let group = groups.entry(root).or_insert_with(|| Some(id.clone()));
        if group.as_deref() != Some(id.as_str()) {
            *group = None;
        }
    }
    if observed.agents.contains_key(&antigravity_main) {
        observed.identified.insert(antigravity_main.clone());
        observed.main_history = Some(antigravity_main);
    }
    for (id, node) in nodes {
        let Some(parent) = roots
            .get(id.as_str())
            .and_then(|root| groups[*root].as_deref())
        else {
            continue;
        };
        for (child, label) in user_text(&node.message).filter_map(claude::client_launch) {
            if observed.identified.contains(&child) {
                observed.parent(
                    &child,
                    parent,
                    ParentEvidence::ClientLaunch {
                        node_ids: [id.clone()].into(),
                    },
                    label,
                );
            }
        }
    }
    observe_launches(nodes, &roots, &latest, &groups, observed);
}

fn observe_launches(
    nodes: &BTreeMap<String, MessageNode>,
    roots: &HashMap<&str, &str>,
    latest: &HashMap<&str, &CallHeader>,
    groups: &HashMap<&str, Option<String>>,
    observed: &mut Observations<'_>,
) {
    let mut prompts = HashMap::new();
    for (&root, call) in latest {
        let Some(agent) = groups[&root].as_deref() else {
            continue;
        };
        let root_prompts = user_text(&nodes[root].message).flat_map(|text| {
            std::iter::once((PromptFormat::Plain, text))
                .chain(antigravity_prompt(text).map(|prompt| (PromptFormat::Wrapped, prompt)))
        });
        for (tool, prompt) in root_prompts {
            let prompt = prompt.trim();
            if prompt.is_empty() {
                continue;
            }
            // Plain prompts can be submitted in shorter preparatory calls.
            let length = match tool {
                PromptFormat::Plain => call.length,
                PromptFormat::Wrapped => 0,
            };
            let entry = prompts
                .entry((tool, prompt))
                .or_insert((length, Some(agent)));
            if length > entry.0 {
                *entry = (length, Some(agent));
            } else if length == entry.0 && entry.1 != Some(agent) {
                entry.1 = None;
            }
        }
    }
    let blocks = nodes
        .iter()
        .filter_map(|(id, node)| {
            let root = *roots.get(id.as_str())?;
            if let StoredMessage::Extended { mpx } = &node.message {
                Some(mpx.content.iter().map(move |block| (root, block)))
            } else {
                None
            }
        })
        .flatten();
    let results: HashSet<_> = blocks
        .clone()
        .filter_map(|(root, block)| match block {
            ContentBlock::ToolResult {
                call_id,
                is_error: false,
                ..
            } => Some((root, call_id)),
            _ => None,
        })
        .collect();
    for (parent, block) in blocks {
        let ContentBlock::ToolCall {
            id,
            name,
            arguments,
            ..
        } = block
        else {
            continue;
        };
        let Some(tool) = LaunchTool::named(name) else {
            continue;
        };
        if !results.contains(&(parent, id)) {
            continue;
        }
        let Some(parent) = groups[parent].as_deref() else {
            continue;
        };
        let Ok(arguments) = arguments.value() else {
            continue;
        };
        let Some(prompt) = tool.prompt(&arguments) else {
            continue;
        };
        let Some((_, Some(child))) = prompts.get(&(tool.format(), prompt)).copied() else {
            continue;
        };
        observed.parent(
            child,
            parent,
            ParentEvidence::LaunchPrompt {
                tool_call_id: id.as_str().to_owned(),
                tool_name: name.clone(),
                prompt_digest: launch_prompt_digest(prompt),
            },
            Some(launch_label(&arguments, prompt)),
        );
    }
}

fn antigravity_prompt(text: &str) -> Option<&str> {
    let text = text.trim();
    let body = text
        .strip_prefix("<SYSTEM_MESSAGE>")
        .or_else(|| text.split_once("\n<SYSTEM_MESSAGE>").map(|(_, body)| body))?;
    let (_, prompt) = body
        .strip_suffix("</SYSTEM_MESSAGE>")?
        .trim_start()
        .strip_prefix("[Message] ")?
        .split_once(" content=")?;
    let prompt = prompt.trim();
    (!prompt.is_empty()).then_some(prompt)
}

fn root_for<'a>(
    id: &'a str,
    nodes: &'a BTreeMap<String, MessageNode>,
    roots: &mut HashMap<&'a str, &'a str>,
) -> Option<&'a str> {
    let mut cursor = id;
    let mut path = Vec::new();
    let root = loop {
        if let Some(&root) = roots.get(cursor) {
            break root;
        }
        if path.len() == nodes.len() {
            return None;
        }
        path.push(cursor);
        let Some(parent) = nodes.get(cursor)?.parent.as_deref() else {
            break cursor;
        };
        cursor = parent;
    };
    roots.extend(path.into_iter().map(|node| (node, root)));
    Some(root)
}

fn user_text(message: &StoredMessage) -> impl Iterator<Item = &str> {
    let (plain, blocks) = match message {
        StoredMessage::Text { source, message } if source == "user" => {
            (Some(message.as_str()), &[][..])
        }
        StoredMessage::Extended { mpx } if mpx.role == Role::User => (None, mpx.content.as_slice()),
        _ => (None, &[][..]),
    };
    plain
        .into_iter()
        .chain(blocks.iter().filter_map(|block| match block {
            ContentBlock::Text { text, .. } => Some(text.as_str()),
            _ => None,
        }))
}
