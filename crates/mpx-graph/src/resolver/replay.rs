use std::collections::{BTreeMap, HashMap};

use mpx_model::{Block, Extensions, Message, Protocol, Role};
use serde_json::{Map, Value, json};
use sha2::{Digest as _, Sha256};

use crate::{
    Error, ObservedCall, ObservedMessageNode, Result,
    agents::{self, ReplayContext},
};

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

    fn extend(self, parts: &[Fingerprint]) -> Self {
        parts.iter().copied().fold(self, Self::append)
    }
}

pub(crate) struct PathNode<'a, 'nodes> {
    pub(crate) parent: Option<&'a str>,
    pub(crate) replacement: Option<compaction::Marker<'nodes>>,
    context: Option<ReplayContext<'nodes>>,
    prefix: Prefix,
    path_length: usize,
    parts: Box<[Fingerprint]>,
    instructions_only: bool,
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
        let mut instructions_only = true;
        let mut replacement = None;
        let mut context = None;
        let mut last_instruction = None;
        while let Some(id) = next {
            if let Some(node) = paths.get(id) {
                prefix = node.prefix;
                path_length = node.path_length;
                instructions_only = node.instructions_only;
                replacement = node.replacement;
                context = node.context;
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
            replacement =
                compaction::replacement(replacement, &node.message, path_length, instructions_only);
            instructions_only &= node.message.role.is(Role::System);
            context = ReplayContext::from_message(&node.message).or(context);
            let parts = if node.message.is_request_instruction() {
                last_instruction = Some(id);
                Box::default()
            } else {
                let instructions = (path_length == 0)
                    .then(|| replay_instructions(&node.message))
                    .flatten();
                replay_parts(instructions.as_ref().unwrap_or(&node.message), None)?
            };
            prefix = prefix.extend(&parts);
            path_length += 1;
            paths.insert(
                id,
                PathNode {
                    parent: node.parent,
                    replacement,
                    context,
                    prefix,
                    path_length,
                    parts,
                    instructions_only,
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
    let [Block::Text(part)] = message.content.as_slice() else {
        return None;
    };
    if !message.role.is(Role::System) {
        return None;
    }
    let rewritten = agents::replay_instructions(part.text())?;
    let mut normalized = message.clone();
    normalized.content = vec![Block::Text(
        mpx_model::TextBlock::new(rewritten).with_extensions(part.extensions.clone()),
    )];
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
            && reply.content.iter().any(|block| {
                !matches!(block, Block::Reasoning(_)) && !block.is_empty_responses_reasoning_text()
            })
            && history.echo.is_some()
        {
            replies.push(Reply {
                prefix: history.output,
                scope: (thread, None),
                call_index: index,
            });
            if call.previous_response_id.is_none()
                && let Some(tip) = call.tip
                && let Some(namespace) = call.client_namespace(thread)
                && let Some(context) = paths[tip].context.and_then(|ctx| ctx.for_agent(namespace))
            {
                let echo = paths[tip]
                    .prefix
                    .extend(&replay_parts(reply, Some(context))?);
                if history.echo != Some(echo) {
                    replies.push(Reply {
                        prefix: echo,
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
        if !node.parts.is_empty() && replies.contains_key(&node.prefix) {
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
    // The same reply appended to just this call's submitted messages.
    echo: Option<Prefix>,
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
            |parent| continued_input(call.tip, histories[parent], paths, &mut suffix),
        );
        let reply = call
            .reply
            .as_deref()
            .map(|reply| replay_parts(reply, None))
            .transpose()?
            .unwrap_or_default();
        let output = input.extend(&reply);
        histories.push(History {
            output,
            echo: (!reply.is_empty()).then(|| {
                let submitted = submitted(call);
                if submitted == input {
                    output
                } else {
                    submitted.extend(&reply)
                }
            }),
            submitted_from,
        });
    }
    Ok(histories)
}

fn continued_input<'a>(
    mut next: Option<&'a str>,
    parent: History,
    paths: &HashMap<&str, PathNode<'a, '_>>,
    suffix: &mut Vec<Fingerprint>,
) -> (Prefix, usize) {
    // Require an echo of the parent's reply. A repeated prompt can be a new turn.
    let mut offset = 0;
    while let Some(id) = next {
        let node = &paths[id];
        if !node.parts.is_empty()
            && parent
                .echo
                .is_some_and(|echo| node.prefix == parent.output || node.prefix == echo)
        {
            offset = node.path_length;
            break;
        }
        suffix.extend(node.parts.iter().rev());
        next = node.parent;
    }
    let mut input = parent.output;
    while let Some(message) = suffix.pop() {
        input = input.append(message);
    }
    (input, offset)
}

// A single response can be replayed as multiple consecutive assistant items
// (e.g. Responses reasoning, commentary, and final text). Match its ordered
// blocks across those item boundaries. Other roles retain message boundaries.
fn replay_parts(
    message: &Message,
    replay: Option<ReplayContext<'_>>,
) -> Result<Box<[Fingerprint]>> {
    let blocks = replay_content(message);
    if blocks.is_empty() {
        return Ok(Box::default());
    }
    let role = match message.role.value() {
        Some(Role::System) | None => message.role.text(),
        Some(role) => role.as_str(),
    };
    let digest = |mut content: Value| -> Result<Fingerprint> {
        content.sort_all_objects();
        Ok(mpx_model::json::digest_counted(&(role, content))?.0)
    };
    if message.role.is(Role::Assistant) {
        assistant_replay_blocks(blocks, replay)?
            .into_iter()
            .map(digest)
            .collect()
    } else {
        Ok(Box::new([digest(Value::Array(semantic_blocks(
            blocks, replay,
        )?))?]))
    }
}

fn assistant_replay_blocks(
    blocks: &[Block],
    replay: Option<ReplayContext<'_>>,
) -> Result<Vec<Value>> {
    // Clients across protocols can omit unsigned reasoning and empty text on replay.
    // On Gemini, a text signature can also move from its own stream part onto the echoed text.
    let mut normalized = Vec::with_capacity(blocks.len());
    let mut blocks = blocks.iter().peekable();
    while let Some(block) = blocks.next() {
        match block {
            Block::Text(part) => {
                let signature = text_signature(&part.extensions).or_else(|| {
                    let signature = trailing_text_signature(blocks.peek().copied()?)?;
                    let _ = blocks.next();
                    Some(signature)
                });
                if !part.text().is_empty() || signature.is_some() {
                    normalized.push(semantic_text(part.text(), signature));
                }
            }
            Block::Reasoning(block)
                if !block.content().is_redacted()
                    && block
                        .seal()
                        .is_none_or(|seal| seal.protocol == Protocol::Responses) => {}
            // Earlier captures retained the empty standalone `reasoning_text`
            // item emitted by some Responses relays. Clients never replay it,
            // so it cannot be part of the response prefix they echo.
            block if block.is_empty_responses_reasoning_text() => {}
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

fn trailing_text_signature(block: &Block) -> Option<&str> {
    match block {
        Block::Text(part) if part.text().is_empty() => text_signature(&part.extensions),
        Block::Reasoning(block)
            if matches!(block.content(), mpx_model::ReasoningContent::Omitted) =>
        {
            block
                .seal()
                .filter(|s| s.protocol == Protocol::GenerateContent)
                .map(|s| s.value.as_str())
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
fn replay_content(message: &Message) -> &[Block] {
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

fn semantic_blocks(blocks: &[Block], replay: Option<ReplayContext<'_>>) -> Result<Vec<Value>> {
    blocks
        .iter()
        .map(|block| semantic_block(block, replay))
        .collect()
}

fn semantic_block(block: &Block, replay: Option<ReplayContext<'_>>) -> Result<Value> {
    if let Block::Text(part) = block {
        return Ok(semantic_text(part.text(), text_signature(&part.extensions)));
    }
    let mut value = serde_json::to_value(block)?;
    let fields = semantic_fields(&mut value)?;
    match block {
        Block::ToolCall(mpx_model::ToolCallBlock {
            name: mpx_model::ToolName { local: name, .. },
            arguments,
            ..
        }) => {
            // Compare the parsed arguments because replay can change JSON whitespace.
            if !arguments.is_text()
                && let Ok(mut parsed) = arguments.value()
            {
                if let Some(candidate) = replay.and_then(|context| context.rewrite(name, &parsed)) {
                    parsed = candidate;
                }
                // Preserve the argument kind. A JSON object can have exactly the
                // same shape as a serialized free-form input or invalid JSON.
                fields.insert("arguments".to_owned(), json!({"parsed": parsed}));
            }
        }
        Block::ToolResult(mpx_model::ToolResultBlock { output, .. }) => {
            if let Some((tools, Value::Array(values))) =
                output.tools().zip(fields.get_mut("discovery"))
            {
                for (tool, value) in tools.iter().zip(values) {
                    let fields = semantic_fields(value)?;
                    if let Some(namespace) = tool.namespace() {
                        fields.insert("namespace".to_owned(), Value::String(namespace.to_owned()));
                    }
                }
            }
            if let mpx_model::ToolOutput::Content(content) = output {
                fields.insert(
                    "content".into(),
                    Value::Array(semantic_blocks(content, None)?),
                );
            }
        }
        Block::WebSearchResult(_) => {
            if let Some(Value::Array(results)) = fields.get_mut("results") {
                for result in results {
                    semantic_fields(result)?;
                }
            }
        }
        Block::Native(mpx_model::NativeBlock { fallback, .. }) if !fallback.is_empty() => {
            fields.insert(
                "fallback".to_owned(),
                Value::Array(semantic_blocks(fallback, None)?),
            );
        }
        Block::Reasoning(block)
            if matches!(block.content(), mpx_model::ReasoningContent::Visible { .. }) =>
        {
            fields.remove("summary");
            fields.remove("text");
            if block
                .seal()
                .is_some_and(|seal| seal.protocol == Protocol::Responses)
            {
                fields.remove("seal");
            }
            let (text, summary) = block.content().parts();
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
fn replay_reasoning_text(text: &str, summary: &[mpx_model::ReasoningSummary]) -> String {
    let mut combined = Vec::new();
    for part in std::iter::once(text).chain(summary.iter().map(|part| part.text.as_str())) {
        if !part.is_empty() && !combined.contains(&part) {
            combined.push(part);
        }
    }
    combined.join("\n")
}

#[cfg(test)]
mod tests {
    use super::{Block, Fingerprint, Message, Protocol, Role, json, replay_content, replay_parts};

    fn assistant_fingerprint(block: Block) -> Fingerprint {
        let message = Message::builder()
            .role(Role::Assistant)
            .content(vec![block])
            .build();
        replay_parts(&message, None).unwrap()[0]
    }

    #[test]
    fn replay_matching_ignores_unmodeled_text_extensions() {
        let text = Block::text("answer");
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
    fn replay_matching_ignores_empty_responses_reasoning_text_items() {
        let answer = Message::builder()
            .role(Role::Assistant)
            .content(vec![Block::text("answer")])
            .build();
        let captured = Message::builder()
            .role(Role::Assistant)
            .content(vec![
                Block::reasoning("thinking"),
                Block::native(
                    Protocol::Responses,
                    json!({"type":"reasoning_text","text":""}),
                    vec![],
                ),
                Block::text("answer"),
            ])
            .build();
        assert_eq!(
            replay_parts(&answer, None).unwrap(),
            replay_parts(&captured, None).unwrap()
        );

        let nonempty = Message::builder()
            .role(Role::Assistant)
            .content(vec![Block::native(
                Protocol::Responses,
                json!({"type":"reasoning_text","text":"unexpected"}),
                vec![],
            )])
            .build();
        assert_ne!(
            replay_parts(&answer, None).unwrap(),
            replay_parts(&nonempty, None).unwrap()
        );
    }

    #[test]
    fn replay_matching_uses_tool_namespaces_and_parsed_arguments() {
        let tool = |namespace: &str, arguments| {
            let name = mpx_model::ToolName::namespaced(namespace, "lookup");
            assistant_fingerprint(Block::tool_call("call", name, arguments))
        };
        let original = tool("first", r#"{"extensions":{"key":1}}"#);
        assert_eq!(original, tool("first", r#"{ "extensions": { "key": 1 } }"#));
        assert_ne!(original, tool("second", r#"{"extensions":{"key":1}}"#));
        assert_ne!(original, tool("first", r#"{"extensions":{"key":2}}"#));
    }

    #[test]
    fn replay_distinguishes_json_objects_from_tagged_inputs() {
        use mpx_model::ToolArguments;
        let call = |args| assistant_fingerprint(Block::tool_call("call", "f", args));
        assert_ne!(
            call(ToolArguments::json(r#"{"text":"x"}"#)),
            call(ToolArguments::text("x"))
        );
        assert_ne!(
            call(ToolArguments::json(r#"{"json":"x"}"#)),
            call(ToolArguments::json("x"))
        );
    }

    #[test]
    fn replay_content_is_the_final_assistant_origin_segment() {
        let tool_result = |text| Block::tool_result("call", mpx_model::ToolOutput::text(text));
        let message = Message::builder()
            .role(Role::Assistant)
            .content(vec![
                Block::Reasoning(mpx_model::ReasoningBlock::omitted()),
                tool_result("first"),
                Block::text("working"),
                tool_result("second"),
            ])
            .build();
        assert_eq!(replay_content(&message), []);

        let message = Message::builder()
            .role(Role::Assistant)
            .content(vec![
                Block::text("prefix"),
                tool_result("task"),
                Block::text("working"),
            ])
            .build();
        assert_eq!(replay_content(&message), [Block::text("working")]);

        let message = Message::text(Role::User, "question");
        assert_eq!(replay_content(&message), [Block::text("question")]);
    }
}
