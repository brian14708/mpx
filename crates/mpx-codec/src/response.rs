use crate::Result;
use mpx_model::{
    Block, BlockDelta, EnumToken, ModelResponse, ResponseAccumulator, StopReason, StreamEvent,
    TokenCount,
};

/// The body of a decoded upstream response.
#[derive(Debug)]
#[non_exhaustive]
#[expect(
    clippy::large_enum_variant,
    reason = "complete replies are the dominant variant and boxing them would add an allocation"
)]
pub enum ModelResponseBody {
    /// A complete JSON response.
    Complete(ModelResponse),
    /// A normalized streaming response.
    Stream(crate::EventStream),
    /// Count of input tokens for the effective prompt.
    TokenCount(TokenCount),
    /// A non-success API response, preserved as data for retry middleware.
    Error(mpx_model::ApiError),
}

/// Whether `content` contains at least one client tool call.
pub(crate) fn has_tool_calls(content: &[Block]) -> bool {
    content
        .iter()
        .filter_map(Block::as_tool_call)
        .any(|call| call.executor == mpx_model::ToolExecutor::Client)
}

pub(crate) fn inferred_stop_reason(has_tool_calls: bool) -> EnumToken<StopReason> {
    if has_tool_calls {
        StopReason::ToolUse.into()
    } else {
        StopReason::EndTurn.into()
    }
}

/// Reconciles a stop reason with whether the turn produced client tool calls.
///
/// A completed turn with calls stops for tool use, and a tool-use stop with
/// no calls is a completed turn: clients wait for results that never come
/// otherwise.
pub(crate) fn normalize_tool_stop_reason(
    reason: EnumToken<StopReason>,
    has_tool_calls: bool,
) -> EnumToken<StopReason> {
    match reason.value() {
        Some(StopReason::EndTurn) if has_tool_calls => reason.with_value(StopReason::ToolUse),
        Some(StopReason::ToolUse) if !has_tool_calls => reason.with_value(StopReason::EndTurn),
        _ => reason,
    }
}

pub(crate) fn finish_with_diagnostics(
    accumulator: ResponseAccumulator,
    cx: &crate::CodecContext,
    target: mpx_model::Protocol,
) -> Result<ModelResponse> {
    accumulator.finish_checked(|error| {
        let (path, message) = match error {
            mpx_model::StreamError::IncompatibleDelta { index, kind } => (
                format!("response.content[{index}]"),
                format!("incompatible delta for {kind} block"),
            ),
            mpx_model::StreamError::InvalidAnnotation { block, source } => (
                format!(
                    "response.content[{block}].annotations[{}].span",
                    source.index
                ),
                format!(
                    "cleared range {}..{} outside the {}-character text",
                    source.start, source.end, source.length
                ),
            ),
            _ => return Err(error.into()),
        };
        cx.diagnose(mpx_model::DiagnosticKind::Dropped, target, path, message)
    })
}

/// Charge plain token deltas without serializing each one. Measure events
/// with variable metadata against the remaining budget, stopping at the limit.
pub(crate) fn remaining_budget(event: &StreamEvent, remaining: usize) -> Option<usize> {
    let cost = match event {
        StreamEvent::BlockDelta {
            delta:
                BlockDelta::Text(text)
                | BlockDelta::Reasoning(text)
                | BlockDelta::ToolArguments(text)
                | BlockDelta::Refusal(text),
            ..
        } => text.len().checked_add(32)?,
        StreamEvent::BlockDelta {
            delta: BlockDelta::SummaryPart {
                text, extensions, ..
            },
            ..
        } if extensions.is_empty() => text.len().checked_add(32)?,
        StreamEvent::Ping => 16,
        StreamEvent::BlockStop { .. }
        | StreamEvent::BlockDelta {
            delta: BlockDelta::Redacted,
            ..
        } => 32,
        _ => mpx_model::json::encoded_size_within(event, remaining)?,
    };
    remaining.checked_sub(cost)
}
