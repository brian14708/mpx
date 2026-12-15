//! Text labels for reasoning visibility. Gemini's boolean lives in its codec.

use crate::{CodecContext, Result};
use mpx_model::{DiagnosticKind, EnumToken, Protocol, ReasoningDisplay};

/// A visibility switch retains a request for a summary, but loses a specific
/// length or a request for progress updates.
pub(crate) fn summary_visibility(
    display: ReasoningDisplay,
    target: Protocol,
    cx: &CodecContext,
) -> Result<bool> {
    use ReasoningDisplay::{Concise, Detailed, Updates};
    if matches!(display, Concise | Detailed | Updates) {
        cx.diagnose(
            DiagnosticKind::Approximated,
            target,
            "reasoning.summary",
            format!("the destination can show a summary but cannot honor `{display}`"),
        )?;
    }
    Ok(display != ReasoningDisplay::None)
}

/// After native replay, use the target's vocabulary even for a model change
/// on the same protocol.
pub(crate) fn encode_summary<'a>(
    summary: &'a EnumToken<ReasoningDisplay>,
    target: Protocol,
    cx: &CodecContext,
) -> Result<Option<&'a str>> {
    use Protocol::{Interactions, Messages, Responses};
    use ReasoningDisplay::{Concise, Detailed, Updates};

    if let Some(text) = super::original_label(
        summary,
        target,
        cx,
        std::convert::identity,
        ReasoningDisplay::from_label,
    ) {
        return Ok(Some(text));
    }
    // project_controls already diagnosed opaque labels that cannot be replayed.
    let Some(value) = summary.value() else {
        return Ok(None);
    };
    if matches!(
        (target, value),
        (Responses, Concise | Detailed) | (Messages, Updates)
    ) {
        return Ok(Some(value.as_ref()));
    }
    let visible = summary_visibility(*value, target, cx)?;
    Ok(match (target, visible) {
        (Messages, true) => Some("summarized"),
        (Messages, false) => Some("omitted"),
        (Responses | Interactions, true) => Some("auto"),
        (Interactions, false) => Some("none"),
        // Responses hides translated summaries by omitting the field.
        _ => None,
    })
}
