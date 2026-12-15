use crate::extensions::WireFields as _;
use std::collections::{HashMap, HashSet};

use crate::{CodecContext, Endpoint, Error, Result};
use mpx_model::{
    Block, DiagnosticKind, Message, ModelRequest, Protocol, Role, ToolCallId, ToolExecutor,
};

fn duplicate_call_id(protocol: Protocol, id: &ToolCallId) -> Error {
    Error::InvalidRequest {
        protocol: Some(protocol),
        message: format!("duplicate tool-call identifier `{id}`"),
    }
}

/// Validates structural tool-call invariants before encoding.
///
/// Oddities accepted by an unchanged protocol are warnings. Structural issues
/// that make the selected target impossible to encode return an error.
pub(crate) fn validate_request(
    request: &ModelRequest,
    endpoint: &Endpoint,
    source: Protocol,
    cx: &CodecContext,
) -> Result<()> {
    let target = endpoint.protocol();
    let mut calls = HashSet::new();
    for message in &request.messages {
        for block in &message.content {
            if let Block::ToolCall(mpx_model::ToolCallBlock { id, .. }) = block
                && !calls.insert(id)
            {
                return Err(duplicate_call_id(target, id));
            }
        }
    }
    if request.messages.is_empty() && !endpoint.is_compaction() {
        cx.diagnose(
            DiagnosticKind::Approximated,
            target,
            "messages",
            "request contains no messages",
        )?;
    }
    if source == target {
        return Ok(());
    }
    for message in &request.messages {
        for block in &message.content {
            if let Block::ToolResult(mpx_model::ToolResultBlock { call_id, .. }) = block
                && !calls.contains(call_id)
            {
                return Err(Error::InvalidRequest {
                    protocol: Some(target),
                    message: format!("tool result `{call_id}` has no matching call"),
                });
            }
        }
    }
    Ok(())
}

/// Text of a synthesized result for a call the history never answered.
const MISSING_RESULT: &str =
    "Tool result missing: the tool call was interrupted before a result was available.";

/// Returns whether repair runs for a route.
///
/// Translated routes always need it. Messages, `generateContent`, and Chat
/// Completions targets reject a broken tool exchange outright, so their
/// same-protocol traffic is repaired too; a well-formed history is left
/// untouched. Responses and Interactions histories may answer calls stored
/// server-side, so only translated traffic to them is repaired.
pub(crate) fn needs_repair(source: Protocol, target: Protocol) -> bool {
    source != target
        || matches!(
            target,
            Protocol::Messages | Protocol::GenerateContent | Protocol::ChatCompletions
        )
}

/// Whether repair could change this history. Plain messages need no rebuild.
pub(crate) fn history_may_change(request: &ModelRequest) -> bool {
    request.messages.iter().enumerate().any(|(index, message)| {
        let previous = index.checked_sub(1).map(|index| &request.messages[index]);
        previous.is_some_and(|previous| can_merge_assistant(previous, message))
            || message
                .content
                .iter()
                .any(|block| matches!(block, Block::ToolCall(_) | Block::ToolResult(_)))
    })
}

fn can_merge_assistant(previous: &Message, message: &Message) -> bool {
    previous.role.is(Role::Assistant) && message.role.is(Role::Assistant)
}

/// Repairs tool history positionally while preserving exact call arguments.
///
/// Afterwards every assistant message with client tool calls is immediately
/// followed by one result per call, in call order, before any other content:
/// results from later messages move into place, a second result for a call is
/// dropped, a result that answers no call of the preceding assistant message
/// becomes user text, an unanswered call receives an error result, an empty
/// assistant message inside an open exchange is dropped, and other messages
/// found between the calls and their results move after the results. A call
/// identifier reused by a later assistant message is renamed together with
/// that exchange's results. Each repair is reported as a diagnostic.
///
/// Returns whether the history changed.
pub(crate) fn repair_history(
    request: &mut ModelRequest,
    target: Protocol,
    cx: &CodecContext,
) -> Result<bool> {
    let recorded = cx.diagnostics.emissions();
    let merged = merge_split_assistant_messages(request, target, cx)?;

    let mut call_names = HashMap::<ToolCallId, String>::new();
    // Reserve literal IDs even if their declaration follows a reused ID.
    let mut reserved: HashSet<_> = crate::tool::history_ids(&request.messages)
        .cloned()
        .collect();
    let mut next_suffix = HashMap::<ToolCallId, usize>::new();
    let mut repaired = Vec::with_capacity(request.messages.len());
    let mut exchange: Option<Exchange> = None;
    for mut message in request.messages.drain(..) {
        if message.role.is(Role::Assistant) {
            if exchange.is_some() && is_empty_message(&message) {
                cx.diagnose(
                    DiagnosticKind::Dropped,
                    target,
                    "messages",
                    "an empty assistant message inside an open tool exchange was dropped",
                )?;
                continue;
            }
            if let Some(open) = exchange.take() {
                open.close(&mut repaired, target, cx)?;
            }
            let mut calls = Vec::new();
            let mut renamed_ids = HashMap::new();
            let mut in_message = HashSet::new();
            for block in &mut message.content {
                if let Block::ToolCall(mpx_model::ToolCallBlock {
                    id,
                    executor,
                    name: mpx_model::ToolName { local: name, .. },
                    ..
                }) = block
                {
                    // Reuse across exchanges can be repaired. Within an exchange
                    // there is no way to know which invocation a result answers.
                    if !in_message.insert(id.clone()) {
                        return Err(duplicate_call_id(target, id));
                    }
                    if call_names.contains_key(id) {
                        let renamed = unique_id(id, &mut reserved, &mut next_suffix);
                        cx.note(
                            DiagnosticKind::Approximated,
                            target,
                            "messages.content.tool_call.id",
                            format!("reused call identifier `{id}` was renamed `{renamed}`"),
                        )?;
                        renamed_ids.insert(id.clone(), renamed.clone());
                        *id = renamed;
                    }
                    call_names.insert(id.clone(), name.clone());
                    if *executor == ToolExecutor::Client {
                        calls.push(id.clone());
                    }
                }
            }
            repaired.push(message);
            if !calls.is_empty() {
                exchange = Some(Exchange {
                    calls,
                    renames: renamed_ids,
                    following: Vec::new(),
                });
            }
            continue;
        }
        match &mut exchange {
            Some(open) => {
                for block in &mut message.content {
                    if let Block::ToolResult(mpx_model::ToolResultBlock { call_id, .. }) = block
                        && let Some(renamed) = open.renames.get(call_id)
                    {
                        *call_id = renamed.clone();
                    }
                }
                open.following.push(message);
            }
            None => {
                if let Some(message) = orphans_to_text(message, target, cx)? {
                    repaired.push(message);
                }
            }
        }
    }
    if let Some(open) = exchange.take() {
        open.close(&mut repaired, target, cx)?;
    }
    for message in &mut repaired {
        for block in &mut message.content {
            if let Block::ToolResult(mpx_model::ToolResultBlock { call_id, name, .. }) = block
                && name.is_none()
            {
                *name = call_names.get(call_id).cloned();
            }
        }
    }
    request.messages = repaired;
    Ok(merged || cx.diagnostics.emissions() > recorded)
}

/// The client calls of one assistant message and the messages after it.
struct Exchange {
    calls: Vec<ToolCallId>,
    renames: HashMap<ToolCallId, ToolCallId>,
    following: Vec<Message>,
}

impl Exchange {
    /// Returns whether the following messages already pair with the calls:
    /// one result per call before any other content. A complete, adjacent
    /// result set is left in the order the client sent it, which providers
    /// accept and which keeps the request's prompt-cache bytes; a rebuilt
    /// set follows call order.
    fn is_paired(&self) -> bool {
        let mut single = None;
        let mut expected = HashSet::new();
        if let [call] = self.calls.as_slice() {
            single = Some(call);
        } else {
            expected.extend(&self.calls);
        }
        let mut results_done = false;
        for message in &self.following {
            for block in &message.content {
                if let Block::ToolResult(mpx_model::ToolResultBlock { call_id, .. }) = block {
                    if results_done
                        || !matches!(message.role.value(), Some(Role::User | Role::Tool))
                        || !(single.take() == Some(call_id) || expected.remove(call_id))
                    {
                        return false;
                    }
                } else {
                    if single.is_some() || !expected.is_empty() {
                        return false;
                    }
                    results_done = true;
                }
            }
        }
        single.is_none() && expected.is_empty()
    }

    /// Emits the exchange's results in call order, then everything else.
    fn close(self, output: &mut Vec<Message>, target: Protocol, cx: &CodecContext) -> Result<()> {
        if self.is_paired() {
            output.extend(self.following);
            return Ok(());
        }
        let call_set: HashSet<&ToolCallId> = self.calls.iter().collect();
        let mut results = HashMap::<ToolCallId, Block>::new();
        let mut held = Vec::new();
        let mut moved = false;
        for message in self.following {
            let mut rest = Vec::new();
            for block in message.content {
                let Block::ToolResult(mpx_model::ToolResultBlock { call_id, .. }) = &block else {
                    rest.push(block);
                    continue;
                };
                if !call_set.contains(call_id) {
                    cx.diagnose(
                        DiagnosticKind::Fallback,
                        target,
                        "messages.content.tool_result",
                        format!(
                            "orphan tool result `{call_id}` answers no call of the preceding \
                             assistant message and became user text"
                        ),
                    )?;
                    rest.extend(result_as_text(block));
                    continue;
                }
                if results.contains_key(call_id) {
                    cx.diagnose(
                        DiagnosticKind::Dropped,
                        target,
                        "messages.content.tool_result",
                        format!("a second result for call `{call_id}` was dropped"),
                    )?;
                    continue;
                }
                moved |= !held.is_empty() || !rest.is_empty();
                results.insert(call_id.clone(), block);
            }
            if !rest.is_empty() {
                held.push(
                    Message::builder()
                        .role(if message.role.is(Role::Tool) {
                            message.role.with_value(Role::User)
                        } else {
                            message.role
                        })
                        .content(rest)
                        .maybe_protocol(message.protocol)
                        .extensions(message.extensions)
                        .build(),
                );
            }
        }
        if moved {
            cx.diagnose(
                DiagnosticKind::Approximated,
                target,
                "messages",
                "content between tool calls and their results moved after the results",
            )?;
        }
        let mut content = Vec::with_capacity(self.calls.len());
        for call_id in self.calls {
            if let Some(result) = results.remove(&call_id) {
                content.push(result);
                continue;
            }
            cx.diagnose(
                DiagnosticKind::Synthesized,
                target,
                "messages.content.tool_result",
                format!("unanswered call `{call_id}` received a missing-result error"),
            )?;
            content.push(Block::ToolResult(mpx_model::ToolResultBlock {
                call_id,
                name: None,
                output: mpx_model::ToolOutput::text(MISSING_RESULT.to_owned()),
                status: mpx_model::ToolResultStatus::Error,
                extensions: mpx_model::Extensions::new(),
            }));
        }
        output.push(
            Message::builder()
                .role(Role::Tool)
                .content(content)
                .extensions(mpx_model::Extensions::new())
                .build(),
        );
        output.extend(held);
        Ok(())
    }
}

/// Turns results outside any open exchange into user text.
fn orphans_to_text(
    mut message: Message,
    target: Protocol,
    cx: &CodecContext,
) -> Result<Option<Message>> {
    if !message
        .content
        .iter()
        .any(|block| matches!(block, Block::ToolResult(_)))
    {
        return Ok(Some(message));
    }
    let mut content = Vec::with_capacity(message.content.len());
    for block in message.content {
        if let Block::ToolResult(mpx_model::ToolResultBlock { call_id, .. }) = &block {
            cx.diagnose(
                DiagnosticKind::Fallback,
                target,
                "messages.content.tool_result",
                format!(
                    "orphan tool result `{call_id}` has no preceding call and became user text"
                ),
            )?;
            content.extend(result_as_text(block));
        } else {
            content.push(block);
        }
    }
    message.content = content;
    if message.role.is(Role::Tool) {
        message.role = message.role.with_value(Role::User);
    }
    Ok((!message.content.is_empty()).then_some(message))
}

fn result_as_text(block: Block) -> Vec<Block> {
    match block {
        Block::ToolResult(mpx_model::ToolResultBlock {
            output: mpx_model::ToolOutput::Content(content),
            ..
        }) if !content.is_empty() => content.into_blocks(),
        Block::ToolResult(_) => vec![Block::text("Tool result received.")],
        other => vec![other],
    }
}

pub(crate) fn is_empty_message(message: &Message) -> bool {
    message.content.iter().all(|block| match block {
        Block::Text(part) => part.text().trim().is_empty(),
        _ => false,
    })
}

fn unique_id(
    id: &ToolCallId,
    reserved: &mut HashSet<ToolCallId>,
    next_suffix: &mut HashMap<ToolCallId, usize>,
) -> ToolCallId {
    let suffix = next_suffix.entry(id.clone()).or_insert(2);
    loop {
        let candidate = ToolCallId::new(format!("{id}_{suffix}"));
        *suffix = suffix.saturating_add(1);
        if reserved.insert(candidate.clone()) {
            return candidate;
        }
    }
}

/// Joins consecutive assistant messages; returns whether any were joined.
fn merge_split_assistant_messages(
    request: &mut ModelRequest,
    target: Protocol,
    cx: &CodecContext,
) -> Result<bool> {
    if !request
        .messages
        .windows(2)
        .any(|pair| can_merge_assistant(&pair[0], &pair[1]))
    {
        return Ok(false);
    }

    let mut merged: Vec<Message> = Vec::with_capacity(request.messages.len());
    for message in request.messages.drain(..) {
        if let Some(previous) = merged.last_mut()
            && can_merge_assistant(previous, &message)
        {
            previous.content.extend(message.content);
            if previous.extensions.is_empty() {
                previous.extensions = message.extensions;
            } else if message.extensions.has_wire_payload_fields() {
                cx.diagnose(
                    DiagnosticKind::Dropped,
                    target,
                    "messages.extra",
                    "extra fields of a merged assistant message were dropped",
                )?;
            }
            continue;
        }
        merged.push(message);
    }
    request.messages = merged;
    Ok(true)
}
