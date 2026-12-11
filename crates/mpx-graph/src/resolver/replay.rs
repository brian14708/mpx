use std::collections::{BTreeMap, HashMap};

use mpx_protocol::{ContentBlock, Extensions, Message, Protocol, Role};
use serde_json::Value;
use sha2::{Digest as _, Sha256};

use crate::{Error, ObservedCall, ObservedMessageNode, Result, agents::Builtin};

use super::compaction;

type Fingerprint = [u8; 32];

#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Prefix(Fingerprint);

impl Prefix {
    fn append(self, message: Fingerprint) -> Self {
        Self(
            Sha256::new()
                .chain_update(self.0)
                .chain_update(message)
                .finalize()
                .into(),
        )
    }
}

pub(crate) struct PathNode<'a, 'nodes> {
    pub(crate) parent: Option<&'a str>,
    pub(crate) replacement: Option<compaction::Marker<'nodes>>,
    contexts: std::rc::Rc<HashMap<&'static str, &'nodes str>>,
    prefix: Prefix,
    path_length: usize,
    message: Option<Fingerprint>,
}

pub(crate) fn index_paths<'a, 'nodes>(
    calls: &[&ObservedCall<'a>],
    nodes: &'nodes BTreeMap<&'a str, ObservedMessageNode<'a>>,
) -> Result<HashMap<&'a str, PathNode<'a, 'nodes>>> {
    let mut paths = HashMap::<_, PathNode<'_, '_>>::new();
    let mut pending = Vec::new();
    for call in calls {
        let mut next = call.tip;
        let mut prefix = Prefix::default();
        let mut path_length = 0;
        let mut replacement = None;
        let mut contexts = std::rc::Rc::default();
        while let Some(id) = next {
            if let Some(node) = paths.get(id) {
                prefix = node.prefix;
                path_length = node.path_length;
                replacement = node.replacement;
                contexts = std::rc::Rc::clone(&node.contexts);
                break;
            }
            if pending.len() >= call.length.min(nodes.len()) {
                return Err(Error::Invalid("message path length or cycle"));
            }
            let node = nodes
                .get(id)
                .ok_or(Error::Invalid("missing message node"))?;
            pending.push((id, node));
            next = node.parent;
        }
        if path_length.checked_add(pending.len()) != Some(call.length) {
            return Err(Error::Invalid("message path length"));
        }
        while let Some((id, node)) = pending.pop() {
            replacement = compaction::replacement(replacement, &node.message, path_length);
            for client in Builtin::all() {
                if let Some(context) = client.context(&node.message) {
                    std::rc::Rc::make_mut(&mut contexts).insert(client.namespace(), context);
                }
            }
            let message = if replay_message(&node.message) {
                let instructions = (path_length == 0)
                    .then(|| replay_instructions(&node.message))
                    .flatten();
                let message =
                    message_fingerprint(instructions.as_ref().unwrap_or(&node.message), None)?;
                prefix = prefix.append(message);
                Some(message)
            } else {
                None
            };
            path_length += 1;
            paths.insert(
                id,
                PathNode {
                    parent: node.parent,
                    replacement,
                    contexts: std::rc::Rc::clone(&contexts),
                    prefix,
                    path_length,
                    message,
                },
            );
        }
    }
    Ok(paths)
}

fn replay_instructions(message: &Message) -> Option<Message> {
    let [ContentBlock::Text { text, extensions }] = message.content.as_slice() else {
        return None;
    };
    if !extensions.is_empty() {
        return None;
    }
    if !message.role.is(Role::System) {
        return None;
    }
    let rewritten = Builtin::all().find_map(|client| client.replay_instructions(text))?;
    let mut normalized = message.clone();
    normalized.content = vec![ContentBlock::text(rewritten)];
    Some(normalized)
}

pub(crate) fn link_replays(
    calls: &[&ObservedCall<'_>],
    paths: &HashMap<&str, PathNode<'_, '_>>,
    thread_ids: &[Option<&str>],
    parents: &mut [Option<usize>],
) -> Result<Vec<usize>> {
    let histories = explicit_histories(calls, paths, parents)?;
    let mut replies = Vec::new();
    for (index, (call, history)) in calls.iter().zip(histories.iter().copied()).enumerate() {
        let thread = thread_ids[index];
        if let Some(reply) = &call.reply
            && reply
                .content
                .iter()
                .any(|block| !matches!(block, ContentBlock::Reasoning { .. }))
            && replay_message(reply)
        {
            replies.push(Reply {
                prefix: history.output,
                scope: (thread, None),
                call_index: index,
            });
            if call.previous_response_id.is_none()
                && let Some(tip) = call.tip
                && let Some(namespace) = call.client_namespace(thread)
                && let Some(context) = paths[tip].contexts.get(namespace)
                && let Some(format) = Builtin::named(namespace)
            {
                let echo = message_fingerprint(reply, Some((format, context)))?;
                if history.reply != Some(echo) {
                    replies.push(Reply {
                        prefix: paths[tip].prefix.append(echo),
                        scope: (thread, Some(namespace)),
                        call_index: index,
                    });
                }
            }
        }
    }

    // Sort by prefix, scope, and capture order so each lookup can check the
    // first two replies in its scope.
    replies.sort_unstable();
    let replies: HashMap<_, _> = replies
        .chunk_by(|a, b| a.prefix == b.prefix)
        .map(|group| (group[0].prefix, group))
        .collect();
    let mut ancestors = HashMap::new();
    let mut skipped = Vec::new();
    let mut offsets = Vec::with_capacity(calls.len());
    for (index, (call, history)) in calls.iter().zip(histories).enumerate() {
        let mut offset = history.submitted_from;
        if call.previous_response_id.is_none() && index != 0 && !replies.is_empty() {
            let thread = thread_ids[index];
            let client = call.client_namespace(thread);
            let mut next = call.tip;
            while let Some(id) = replay_prefix(next, paths, &replies, &mut ancestors, &mut skipped)
            {
                let node = &paths[id];
                let group = replies[&node.prefix];
                let candidate = earlier_reply(group, (thread, None), index).or_else(|| {
                    client.and_then(|client| earlier_reply(group, (thread, Some(client)), index))
                });
                if let Some(candidate) = candidate {
                    // An ambiguous deepest echo leaves the call on its submitted path.
                    if let Replay::Call(parent) = candidate {
                        parents[index] = Some(parent);
                        offset = node.path_length;
                    }
                    break;
                }
                next = node.parent;
            }
        }
        offsets.push(parents[index].map_or(0, |_| offset));
    }
    Ok(offsets)
}

fn replay_prefix<'a>(
    mut next: Option<&'a str>,
    paths: &HashMap<&str, PathNode<'a, '_>>,
    replies: &HashMap<Prefix, &[Reply<'_>]>,
    ancestors: &mut HashMap<&'a str, Option<&'a str>>,
    skipped: &mut Vec<&'a str>,
) -> Option<&'a str> {
    let candidate = loop {
        let Some(id) = next else { break None };
        if let Some(&candidate) = ancestors.get(id) {
            break candidate;
        }
        let node = &paths[id];
        // A filtered-out message does not extend the replay prefix. It can
        // still belong to the newly submitted suffix after the matched reply.
        if node.message.is_some() && replies.contains_key(&node.prefix) {
            break Some(id);
        }
        skipped.push(id);
        next = node.parent;
    };
    // Memoize the jump across prefixes with no matching reply fingerprint.
    ancestors.extend(skipped.drain(..).map(|id| (id, candidate)));
    candidate
}

// The second field is the client namespace for a rewritten reply.
type ReplyScope<'a> = (Option<&'a str>, Option<&'a str>);

#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct Reply<'a> {
    prefix: Prefix,
    scope: ReplyScope<'a>,
    call_index: usize,
}

fn earlier_reply(replies: &[Reply<'_>], scope: ReplyScope<'_>, before: usize) -> Option<Replay> {
    let start = replies.partition_point(|reply| reply.scope < scope);
    let (first, rest) = replies[start..].split_first()?;
    if first.scope != scope || first.call_index >= before {
        return None;
    }
    let ambiguous = rest
        .first()
        .is_some_and(|second| second.scope == scope && second.call_index < before);
    Some(if ambiguous {
        Replay::Ambiguous
    } else {
        Replay::Call(first.call_index)
    })
}

enum Replay {
    Call(usize),
    Ambiguous,
}

#[derive(Clone, Copy)]
struct History {
    output: Prefix,
    reply: Option<Fingerprint>,
    submitted_from: usize,
}

fn explicit_histories(
    calls: &[&ObservedCall<'_>],
    paths: &HashMap<&str, PathNode<'_, '_>>,
    parents: &[Option<usize>],
) -> Result<Vec<History>> {
    let mut histories = Vec::<History>::with_capacity(calls.len());
    let mut suffix = Vec::new();
    let submitted =
        |call: &ObservedCall<'_>| call.tip.map_or_else(Prefix::default, |id| paths[id].prefix);
    for (index, call) in calls.iter().enumerate() {
        let (input, submitted_from) = parents[index].map_or_else(
            || (submitted(call), 0),
            |parent| {
                continued_input(
                    call.tip,
                    submitted(calls[parent]),
                    histories[parent],
                    paths,
                    &mut suffix,
                )
            },
        );
        let reply = call
            .reply
            .as_deref()
            .filter(|reply| replay_message(reply))
            .map(|reply| message_fingerprint(reply, None))
            .transpose()?;
        histories.push(History {
            output: reply.map_or(input, |reply| input.append(reply)),
            reply,
            submitted_from,
        });
    }
    Ok(histories)
}

fn continued_input<'a>(
    mut next: Option<&'a str>,
    parent_submitted: Prefix,
    parent: History,
    paths: &HashMap<&str, PathNode<'a, '_>>,
    suffix: &mut Vec<Fingerprint>,
) -> (Prefix, usize) {
    // Require an echo of the parent's reply. A repeated prompt can be a new turn.
    let echoed = parent
        .reply
        .map(|reply| [parent.output, parent_submitted.append(reply)]);
    let mut offset = 0;
    while let Some(id) = next {
        let node = &paths[id];
        if node.message.is_some() && echoed.is_some_and(|echoed| echoed.contains(&node.prefix)) {
            offset = node.path_length;
            break;
        }
        if let Some(message) = node.message {
            suffix.push(message);
        }
        next = node.parent;
    }
    let mut input = parent.output;
    while let Some(message) = suffix.pop() {
        input = input.append(message);
    }
    (input, offset)
}

fn message_fingerprint(message: &Message, replay: Option<(Builtin, &str)>) -> Result<Fingerprint> {
    let blocks = replay_content(message);
    let role = message.role.value();
    let blocks = if role == Some(&Role::Assistant) {
        assistant_replay_blocks(blocks, message.protocol, replay)?
    } else {
        comparable_blocks(blocks, message.protocol, replay)?
    };
    Ok(mpx_protocol::json::digest_counted(&(
        role.map_or_else(|| message.role.text(), |role| role.as_str()),
        blocks,
    ))?
    .0)
}

fn assistant_replay_blocks(
    blocks: &[ContentBlock],
    protocol: Option<Protocol>,
    replay: Option<(Builtin, &str)>,
) -> Result<Vec<Value>> {
    const SIGNATURE: &str = "thoughtSignature";
    fn trailing_seal(block: &ContentBlock) -> Option<&str> {
        match block {
            ContentBlock::Reasoning {
                text,
                summary,
                seal: Some(seal),
                redacted: false,
                extensions,
            } if text.is_empty()
                && summary.is_empty()
                && extensions.is_empty()
                && seal.protocol == Protocol::GenerateContent =>
            {
                Some(seal.value.as_str())
            }
            _ => None,
        }
    }
    let signed_text = |extensions: &Extensions| {
        extensions
            .wire_field(Protocol::GenerateContent, SIGNATURE)
            .is_some_and(Value::is_string)
    };

    // Clients across protocols can omit unsigned reasoning and empty text on replay.
    // On Gemini, a text signature can also move from its own stream part onto the echoed text.
    let mut normalized = Vec::with_capacity(blocks.len());
    let mut blocks = blocks.iter().peekable();
    while let Some(block) = blocks.next() {
        let folded;
        let block = match block {
            ContentBlock::Text { text, extensions }
                if extensions.is_empty()
                    && let Some(ContentBlock::Text {
                        text: suffix,
                        extensions: suffix_ext,
                    }) = blocks.peek()
                    && suffix.is_empty()
                    && signed_text(suffix_ext) =>
            {
                let _ = blocks.next();
                folded = ContentBlock::Text {
                    text: text.clone(),
                    extensions: suffix_ext.clone(),
                };
                &folded
            }
            ContentBlock::Text { text, extensions }
                if extensions.is_empty()
                    && let Some(signature) = blocks.peek().copied().and_then(trailing_seal) =>
            {
                let _ = blocks.next();
                folded = ContentBlock::Text {
                    text: text.clone(),
                    extensions: Extensions::from_wire_fields(
                        Protocol::GenerateContent,
                        [(SIGNATURE, signature)],
                    ),
                };
                &folded
            }
            other => other,
        };
        let mut prepared = block.clone();
        prepared.strip_replay_bookkeeping(protocol);
        normalize_replay_reasoning(&mut prepared);
        match &prepared {
            ContentBlock::Reasoning {
                seal: None,
                extensions,
                redacted: false,
                ..
            } if extensions.is_empty() => continue,
            ContentBlock::Text { text, extensions }
                if text.is_empty() && extensions.is_empty() =>
            {
                continue;
            }
            _ => {}
        }
        normalized.push(comparable_prepared(&prepared, protocol, replay)?);
    }
    Ok(normalized)
}

/// The final assistant-origin segment is model output available for replay.
fn replay_content(message: &Message) -> &[ContentBlock] {
    let Some(&role) = message.role.value() else {
        return &message.content;
    };
    if !message
        .content
        .iter()
        .any(|block| block.is_assistant_output(role))
    {
        return &message.content;
    }
    let start = message
        .content
        .iter()
        .rposition(|block| !block.is_assistant_output(role))
        .map_or(0, |index| index + 1);
    &message.content[start..]
}

/// Whether a message contains content that a later request can replay.
fn replay_message(message: &Message) -> bool {
    !replay_content(message).is_empty()
}

fn comparable_blocks(
    blocks: &[ContentBlock],
    protocol: Option<Protocol>,
    replay: Option<(Builtin, &str)>,
) -> Result<Vec<Value>> {
    blocks
        .iter()
        .map(|block| comparable(block, protocol, replay))
        .collect()
}

fn comparable(
    block: &ContentBlock,
    protocol: Option<Protocol>,
    replay: Option<(Builtin, &str)>,
) -> Result<Value> {
    let mut block = block.clone();
    block.strip_replay_bookkeeping(protocol);
    normalize_replay_reasoning(&mut block);
    comparable_prepared(&block, protocol, replay)
}

fn comparable_prepared(
    block: &ContentBlock,
    protocol: Option<Protocol>,
    replay: Option<(Builtin, &str)>,
) -> Result<Value> {
    let mut value = serde_json::to_value(block)?;
    let fields = value
        .as_object_mut()
        .ok_or(Error::Invalid("content block shape"))?;
    match block {
        ContentBlock::ToolCall {
            name, arguments, ..
        } if !arguments.is_text() => {
            // Compare the parsed arguments because replay can change JSON whitespace.
            if let Ok(mut parsed) = arguments.value() {
                if let Some((format, context)) = replay
                    && let Some(candidate) = format.replay_candidate(name, &parsed, context)
                {
                    parsed = candidate;
                }
                fields.insert("arguments".to_owned(), parsed);
            }
        }
        ContentBlock::ToolResult { content, .. } => {
            fields.insert(
                "content".to_owned(),
                Value::Array(comparable_blocks(content, protocol, None)?),
            );
        }
        _ => {}
    }
    value.sort_all_objects();
    Ok(value)
}

// Responses streams expose reasoning text, while replayed conversation items
// carry the same content as summaries with response-specific seals.
fn normalize_replay_reasoning(block: &mut ContentBlock) {
    let ContentBlock::Reasoning {
        text,
        summary,
        seal,
        ..
    } = block
    else {
        return;
    };
    let mut combined = Vec::new();
    for part in std::iter::once(text.as_str()).chain(summary.iter().map(String::as_str)) {
        if !part.is_empty() && !combined.iter().any(|existing| existing == part) {
            combined.push(part.to_owned());
        }
    }
    *text = combined.join("\n");
    summary.clear();
    if seal
        .as_ref()
        .is_some_and(|seal| seal.protocol == Protocol::Responses)
    {
        *seal = None;
    }
}

#[cfg(test)]
mod tests {
    use mpx_protocol::{Role, ToolCallId};

    use super::{ContentBlock, Message, replay_content};

    #[test]
    fn replay_content_is_the_final_assistant_origin_segment() {
        let tool_result = |text: &str| ContentBlock::ToolResult {
            call_id: ToolCallId::new("call"),
            name: None,
            content: vec![ContentBlock::text(text)],
            discovered_tools: None,
            is_error: false,
            extensions: mpx_protocol::Extensions::new(),
        };
        let message = Message::builder()
            .role(Role::Assistant)
            .content(vec![
                ContentBlock::reasoning(),
                tool_result("first"),
                ContentBlock::text("working"),
                tool_result("second"),
            ])
            .build();
        assert_eq!(replay_content(&message), []);

        let message = Message::builder()
            .role(Role::Assistant)
            .content(vec![
                ContentBlock::text("prefix"),
                tool_result("task"),
                ContentBlock::text("working"),
            ])
            .build();
        assert_eq!(replay_content(&message), [ContentBlock::text("working")]);

        let message = Message::text(Role::User, "question");
        assert_eq!(replay_content(&message), [ContentBlock::text("question")]);
    }
}
