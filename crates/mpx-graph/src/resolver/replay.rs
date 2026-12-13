use std::collections::{BTreeMap, HashMap};

use mpx_protocol::{ContentBlock, Extensions, Message, Protocol, Role};
use serde_json::{Map, Value, json};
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
    // Index instructions even in older captures where they precede the input.
    last_instruction: Option<&'a str>,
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
        let mut last_instruction = None;
        while let Some(id) = next {
            if let Some(node) = paths.get(id) {
                prefix = node.prefix;
                path_length = node.path_length;
                replacement = node.replacement;
                contexts = std::rc::Rc::clone(&node.contexts);
                last_instruction = node.last_instruction;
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
            let message = if node.message.is_request_instruction() {
                last_instruction = Some(id);
                None
            } else if replay_message(&node.message) {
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
                    last_instruction,
                },
            );
        }
    }
    Ok(paths)
}

/// Recover the request-only instructions in submission order.
pub(super) fn request_instructions<'a>(
    tip: Option<&'a str>,
    paths: &HashMap<&'a str, PathNode<'a, '_>>,
) -> Vec<(usize, String)> {
    let mut instructions = Vec::new();
    let mut next = tip.and_then(|id| paths[id].last_instruction);
    while let Some(id) = next {
        let node = &paths[id];
        instructions.push((node.path_length - 1, id.to_owned()));
        next = node
            .parent
            .and_then(|parent| paths[parent].last_instruction);
    }
    instructions.reverse();
    instructions
}

fn replay_instructions(message: &Message) -> Option<Message> {
    let [
        ContentBlock::Text {
            text, extensions, ..
        },
    ] = message.content.as_slice()
    else {
        return None;
    };
    if !message.role.is(Role::System) {
        return None;
    }
    let rewritten = Builtin::all().find_map(|client| client.replay_instructions(text))?;
    let mut normalized = message.clone();
    normalized.content = vec![ContentBlock::Text {
        text: rewritten,
        extensions: extensions.clone(),
    }];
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
        assistant_replay_blocks(blocks, replay)?
    } else {
        semantic_blocks(blocks, replay)?
    };
    let mut blocks = Value::Array(blocks);
    blocks.sort_all_objects();
    Ok(mpx_protocol::json::digest_counted(&(
        role.map_or_else(|| message.role.text(), |role| role.as_str()),
        blocks,
    ))?
    .0)
}

fn assistant_replay_blocks(
    blocks: &[ContentBlock],
    replay: Option<(Builtin, &str)>,
) -> Result<Vec<Value>> {
    // Clients across protocols can omit unsigned reasoning and empty text on replay.
    // On Gemini, a text signature can also move from its own stream part onto the echoed text.
    let mut normalized = Vec::with_capacity(blocks.len());
    let mut blocks = blocks.iter().peekable();
    while let Some(block) = blocks.next() {
        match block {
            ContentBlock::Text {
                text, extensions, ..
            } => {
                let signature = text_signature(extensions).or_else(|| {
                    let signature = trailing_text_signature(blocks.peek().copied()?)?;
                    let _ = blocks.next();
                    Some(signature)
                });
                if !text.is_empty() || signature.is_some() {
                    normalized.push(semantic_text(text, signature));
                }
            }
            ContentBlock::Reasoning {
                seal,
                redacted: false,
                ..
            } if seal
                .as_ref()
                .is_none_or(|seal| seal.protocol == Protocol::Responses) => {}
            _ => normalized.push(semantic_block(block, replay)?),
        }
    }
    Ok(normalized)
}

fn text_signature(extensions: &Extensions) -> Option<&str> {
    extensions
        .wire_field(Protocol::GenerateContent, "thoughtSignature")?
        .as_str()
}

fn trailing_text_signature(block: &ContentBlock) -> Option<&str> {
    match block {
        ContentBlock::Text {
            text, extensions, ..
        } if text.is_empty() => text_signature(extensions),
        ContentBlock::Reasoning {
            text,
            summary,
            seal: Some(seal),
            redacted: false,
            ..
        } if text.is_empty()
            && summary.is_empty()
            && seal.protocol == Protocol::GenerateContent =>
        {
            Some(seal.value.as_str())
        }
        _ => None,
    }
}

fn semantic_text(text: &str, signature: Option<&str>) -> Value {
    let mut value = json!({"type": "text", "text": text});
    if let Some(signature) = signature {
        value["thought_signature"] = Value::String(signature.to_owned());
    }
    value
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

fn semantic_blocks(blocks: &[ContentBlock], replay: Option<(Builtin, &str)>) -> Result<Vec<Value>> {
    blocks
        .iter()
        .map(|block| semantic_block(block, replay))
        .collect()
}

fn semantic_block(block: &ContentBlock, replay: Option<(Builtin, &str)>) -> Result<Value> {
    if let ContentBlock::Text {
        text, extensions, ..
    } = block
    {
        return Ok(semantic_text(text, text_signature(extensions)));
    }
    let mut value = serde_json::to_value(block)?;
    let fields = semantic_fields(&mut value)?;
    match block {
        ContentBlock::ToolCall {
            name, arguments, ..
        } => {
            if let Some((namespace, _)) = block.native_tool_call_name() {
                fields.insert("namespace".to_owned(), Value::String(namespace.to_owned()));
            }
            // Compare the parsed arguments because replay can change JSON whitespace.
            if !arguments.is_text()
                && let Ok(mut parsed) = arguments.value()
            {
                if let Some((format, context)) = replay
                    && let Some(candidate) = format.replay_candidate(name, &parsed, context)
                {
                    parsed = candidate;
                }
                fields.insert("arguments".to_owned(), parsed);
            }
        }
        ContentBlock::ToolResult {
            content,
            discovered_tools,
            ..
        } => {
            fields.insert(
                "content".to_owned(),
                Value::Array(semantic_blocks(content, None)?),
            );
            if let Some((tools, Value::Array(values))) = discovered_tools
                .as_ref()
                .zip(fields.get_mut("discovered_tools"))
            {
                for (tool, value) in tools.iter().zip(values) {
                    let fields = semantic_fields(value)?;
                    if let Some(namespace) = tool.namespace() {
                        fields.insert("namespace".to_owned(), Value::String(namespace.to_owned()));
                    }
                }
            }
        }
        ContentBlock::WebSearchResult { .. } => {
            if let Some(Value::Array(results)) = fields.get_mut("results") {
                for result in results {
                    semantic_fields(result)?;
                }
            }
        }
        ContentBlock::Native { fallback, .. } if !fallback.is_empty() => {
            fields.insert(
                "fallback".to_owned(),
                Value::Array(semantic_blocks(fallback, None)?),
            );
        }
        ContentBlock::Reasoning {
            text,
            summary,
            seal,
            ..
        } => {
            fields.remove("summary");
            if seal
                .as_ref()
                .is_some_and(|seal| seal.protocol == Protocol::Responses)
            {
                fields.remove("seal");
            }
            let text = replay_reasoning_text(text, summary);
            if !text.is_empty() {
                fields.insert("text".to_owned(), Value::String(text));
            }
        }
        _ => {}
    }
    Ok(value)
}

fn semantic_fields(value: &mut Value) -> Result<&mut Map<String, Value>> {
    let fields = value
        .as_object_mut()
        .ok_or(Error::Invalid("replay content shape"))?;
    fields.remove("extensions");
    Ok(fields)
}

// Responses streams expose reasoning text, while replayed conversation items
// can carry the same content as summaries.
fn replay_reasoning_text(text: &str, summary: &[String]) -> String {
    let mut combined = Vec::new();
    for part in std::iter::once(text).chain(summary.iter().map(String::as_str)) {
        if !part.is_empty() && !combined.contains(&part) {
            combined.push(part);
        }
    }
    combined.join("\n")
}

#[cfg(test)]
mod tests {
    use super::{
        ContentBlock, Fingerprint, Message, Protocol, Role, json, message_fingerprint,
        replay_content,
    };

    fn assistant_fingerprint(block: ContentBlock) -> Fingerprint {
        let message = Message::builder()
            .role(Role::Assistant)
            .content(vec![block])
            .build();
        message_fingerprint(&message, None).unwrap()
    }

    #[test]
    fn replay_matching_ignores_unmodeled_text_extensions() {
        let text = ContentBlock::text("answer");
        let mut annotated = text.clone();
        annotated.extensions_mut().unwrap().insert_wire_field(
            Protocol::Messages,
            "cache",
            json!("transient"),
        );
        assert_eq!(
            assistant_fingerprint(text),
            assistant_fingerprint(annotated)
        );
    }

    #[test]
    fn replay_matching_uses_tool_namespaces_and_parsed_arguments() {
        let tool = |namespace: &str, arguments| {
            let mut call = ContentBlock::tool_call("call", "lookup", arguments);
            call.extensions_mut().unwrap().insert_wire_field(
                Protocol::Responses,
                "namespace",
                json!(namespace),
            );
            assistant_fingerprint(call)
        };
        let original = tool("first", r#"{"extensions":{"key":1}}"#);
        assert_eq!(original, tool("first", r#"{ "extensions": { "key": 1 } }"#));
        assert_ne!(original, tool("second", r#"{"extensions":{"key":1}}"#));
        assert_ne!(original, tool("first", r#"{"extensions":{"key":2}}"#));
    }

    #[test]
    fn replay_content_is_the_final_assistant_origin_segment() {
        let tool_result = |text| ContentBlock::tool_result("call", vec![ContentBlock::text(text)]);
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
