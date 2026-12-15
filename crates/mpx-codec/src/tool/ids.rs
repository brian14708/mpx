//! Request-local tool exchange pairing and IDs for model replies.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::{CodecContext, Result};
use mpx_model::{Block, DiagnosticKind, Message, Protocol, Role, ToolCallId, ToolExecutor};

pub(crate) fn history_ids(messages: &[Message]) -> impl Iterator<Item = &ToolCallId> + Clone {
    messages
        .iter()
        .flat_map(|m| &m.content)
        .filter_map(|block| match block {
            Block::ToolCall(call) => Some(&call.id),
            Block::ToolResult(result) => Some(&result.call_id),
            _ => None,
        })
}

/// Repair missing IDs only after decoding the whole history. IDs supplied
/// later in the request are reserved, and replaying a request is deterministic.
pub(crate) fn resolve_history_ids(
    messages: &mut [Message],
    protocol: Protocol,
    cx: &CodecContext,
) -> Result<()> {
    resolve_history_ids_with(messages, protocol, cx, |_, message| {
        message.role.is(Role::Assistant) && !crate::validate::is_empty_message(message)
    })
}

/// A codec may split a turn into messages that do not begin a new exchange.
pub(crate) fn resolve_history_ids_with(
    messages: &mut [Message],
    protocol: Protocol,
    cx: &CodecContext,
    is_assistant: impl Fn(usize, &Message) -> bool,
) -> Result<()> {
    let ids = history_ids(messages);
    if !ids.clone().any(|id| id.as_str().is_empty()) {
        return Ok(());
    }
    cx.note(
        DiagnosticKind::Synthesized,
        protocol,
        match protocol {
            Protocol::Responses => "input",
            Protocol::GenerateContent => "contents",
            _ => "messages",
        },
        "missing tool IDs were synthesized or paired with earlier calls",
    )?;
    let reserved: HashSet<_> = ids.cloned().collect();
    let mut fresh = (0_usize..)
        .map(|n| ToolCallId::new(format!("call_{n}")))
        .filter(|id| !reserved.contains(id));
    let mut next = || fresh.next().expect("more identifiers than history blocks");

    // Adjacent assistant items can be parallel calls. Once a new exchange
    // starts, its results cannot answer an interrupted call in an older one.
    let mut start = 0;
    let mut previous_assistant = false;
    for index in 0..messages.len() {
        let assistant = is_assistant(index, &messages[index]);
        if assistant && !previous_assistant && index != start {
            resolve_exchange_ids(&mut messages[start..index], &mut next);
            start = index;
        }
        previous_assistant = assistant;
    }
    resolve_exchange_ids(&mut messages[start..], &mut next);
    Ok(())
}

fn resolve_exchange_ids(messages: &mut [Message], next: &mut impl FnMut() -> ToolCallId) {
    // An ID-less result must not claim a call with an explicit result in
    // this exchange. A later exchange may reuse the same client ID.
    let paired: HashSet<_> = messages
        .iter()
        .flat_map(|m| &m.content)
        .filter_map(|b| b.as_tool_result().map(|r| r.call_id.clone()))
        .collect();
    let mut pending = Vec::new();
    let mut by_name = HashMap::<&str, VecDeque<usize>>::new();
    let mut anonymous = Vec::new();
    for block in messages.iter_mut().flat_map(|message| &mut message.content) {
        match block {
            Block::ToolCall(call) => {
                if call.id.as_str().is_empty() {
                    call.id = next();
                }
                if call.executor == ToolExecutor::Client && !paired.contains(&call.id) {
                    by_name
                        .entry(&call.name.local)
                        .or_default()
                        .push_back(pending.len());
                    pending.push(Some(&call.id));
                }
            }
            Block::ToolResult(result) if result.call_id.as_str().is_empty() => {
                if let Some(name) = result.name.as_deref().filter(|s| !s.is_empty()) {
                    result.call_id = by_name
                        .get_mut(name)
                        .and_then(VecDeque::pop_front)
                        .and_then(|pos| pending[pos].take())
                        .cloned()
                        .unwrap_or_else(&mut *next);
                } else {
                    anonymous.push((pending.len(), &mut result.call_id));
                }
            }
            _ => {}
        }
    }
    // Named results take priority over positional matches. An anonymous
    // result can only use a call that had already appeared when it arrived.
    let mut remaining = pending
        .into_iter()
        .enumerate()
        .filter_map(|(pos, id)| Some((pos, id?)))
        .peekable();
    for (limit, id) in anonymous {
        *id = remaining
            .next_if(|(pos, _)| *pos < limit)
            .map_or_else(&mut *next, |(_, id)| id.clone());
    }
}

/// A generated reply may be replayed alongside calls from any earlier turn.
pub(crate) fn resolve_reply_id(
    block: &mut Block,
    protocol: Protocol,
    cx: &CodecContext,
) -> Result<()> {
    if let Block::ToolCall(call) = block
        && call.id.as_str().is_empty()
    {
        cx.note(
            DiagnosticKind::Synthesized,
            protocol,
            match protocol {
                Protocol::Responses => "output.call_id",
                Protocol::Messages => "content.tool_use.id",
                Protocol::ChatCompletions => "choices[0].message.tool_calls.id",
                _ => "tool_call.id",
            },
            "missing tool-call id was synthesized",
        )?;
        call.id = unique_tool_call_id().into();
    }
    Ok(())
}

/// Returns a process-unique, unpredictable tool-call identifier.
///
/// Use this for calls synthesized in a *response*: the client replays them in
/// later requests beside identifiers from earlier turns, so position-derived
/// identifiers would collide across turns.
pub(crate) fn unique_tool_call_id() -> String {
    use std::{
        hash::{BuildHasher, Hasher},
        sync::atomic::{AtomicU64, Ordering},
    };
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let state = std::collections::hash_map::RandomState::new();
    let mut high = state.build_hasher();
    high.write_u64(COUNTER.fetch_add(1, Ordering::Relaxed));
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos());
    high.write_u128(nanos);
    let high = high.finish();
    let mut low = state.build_hasher();
    low.write_u64(high);
    let low = low.finish() >> 32;
    format!("call_{high:016x}{low:08x}")
}
