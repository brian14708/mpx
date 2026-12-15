//! Provider effort tokens and their projection onto the destination wire format.

use std::cmp::Reverse;

use crate::{CodecContext, Result};
use mpx_model::{
    DiagnosticKind, EnumToken, Protocol, ReasoningEffort,
    capability::{EffortDialect, ModelCapabilities},
};

fn nearest(
    levels: impl IntoIterator<Item = ReasoningEffort>,
    want: ReasoningEffort,
) -> Option<ReasoningEffort> {
    levels
        .into_iter()
        .filter(|&level| level == want || level != ReasoningEffort::Off)
        .min_by_key(|&level| ((level as u8).abs_diff(want as u8), Reverse(level as u8)))
}

/// Choose from the model and protocol intersection once. Clamping twice can
/// invent a level excluded by one side when the other cannot express it.
fn destination_nearest(
    dialect: EffortDialect,
    protocol: Protocol,
    model: &ModelCapabilities,
    cx: &CodecContext,
    want: ReasoningEffort,
) -> Option<ReasoningEffort> {
    if model.reasoning_efforts.is_advertised() {
        return nearest(
            dialect
                .levels()
                .iter()
                .copied()
                .filter(|&level| model.reasoning_efforts.contains(level)),
            want,
        );
    }
    if dialect == EffortDialect::Gemini
        && !model.preserves_controls()
        && !cx.shares_dialect(protocol, EffortDialect::for_protocol)
    {
        return nearest(EffortDialect::COMMON.iter().copied(), want);
    }
    nearest(dialect.levels().iter().copied(), want)
}

fn canonical_label(level: ReasoningEffort) -> &'static str {
    match level {
        ReasoningEffort::Off => "none",
        _ => level.into(),
    }
}

pub(crate) fn encode_effort(
    effort: &EnumToken<ReasoningEffort>,
    protocol: Protocol,
    cx: &CodecContext,
) -> Result<Option<String>> {
    let dialect = EffortDialect::for_protocol(protocol);
    let model = cx.model_capabilities(protocol);
    let requested = effort
        .value()
        .copied()
        .or_else(|| model.reasoning_efforts.meaning(effort.text()));
    // A model-specific spelling for a known level is authoritative for that model.
    if let Some(level) = requested
        && dialect.levels().contains(&level)
        && let Some(label) = model.reasoning_efforts.label_for(level)
    {
        return Ok(Some(label.to_owned()));
    }
    // A custom-only mode has no portable level. Forward its exact spelling when
    // the selected model admits it instead of manufacturing a standard effort.
    if requested.is_none()
        && let Some(label) = model.reasoning_efforts.wire_label(effort.text())
    {
        return Ok(Some(label.to_owned()));
    }
    // An advertised list governs both level and spelling, even on native replay.
    if !model.reasoning_efforts.is_advertised()
        && let Some(label) =
            super::original_label(effort, protocol, cx, EffortDialect::for_protocol, |text| {
                dialect.parse(text)
            })
    {
        return Ok(Some(label.to_owned()));
    }
    let want = requested.unwrap_or(ReasoningEffort::Medium);
    let Some(target) = destination_nearest(dialect, protocol, &model, cx, want) else {
        cx.diagnose(
            DiagnosticKind::Dropped,
            protocol,
            "reasoning.effort",
            "the model and protocol have no compatible effort level for this request",
        )?;
        return Ok(None);
    };
    let label = model
        .reasoning_efforts
        .label_for(target)
        .unwrap_or_else(|| canonical_label(target));
    if requested != Some(target) {
        let message = if let Some(requested) = requested {
            format!(
                "reasoning effort `{}` was mapped to the nearest supported level `{label}`",
                model
                    .reasoning_efforts
                    .label_for(requested)
                    .unwrap_or_else(|| canonical_label(requested)),
            )
        } else if target == ReasoningEffort::Medium {
            format!("unrecognized reasoning effort was mapped to `{label}`")
        } else {
            format!(
                "unrecognized reasoning effort was mapped to `{label}`, the supported level closest to `medium`"
            )
        };
        cx.diagnose(
            DiagnosticKind::Approximated,
            protocol,
            "reasoning.effort",
            message,
        )?;
    }
    Ok(Some(label.to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ReasoningEffort::{High, Low, Max, Medium, Minimal, Off, XHigh};
    use strum::VariantArray;

    #[test]
    fn every_emitted_level_decodes_with_the_same_meaning() {
        use EffortDialect::{Catalog, Gemini, Messages, OpenAi};
        for &level in ReasoningEffort::VARIANTS {
            let text = canonical_label(level);
            assert_eq!(Catalog.parse(text), Some(level));
            for dialect in [OpenAi, Messages, Gemini] {
                let expected = dialect.levels().contains(&level).then_some(level);
                assert_eq!(dialect.parse(text), expected, "{dialect:?} {text}");
            }
        }
    }

    #[test]
    fn nearest_prefers_higher_on_ties_and_only_disables_on_request() {
        assert_eq!(nearest([Low, High], Medium), Some(High));
        assert_eq!(nearest([Off, Low], Medium), Some(Low));
        assert_eq!(nearest([Off, Low], Off), Some(Off));
        assert_eq!(nearest([Off, Low], Minimal), Some(Low));
        assert_eq!(nearest([Off], Low), None);
    }

    #[test]
    fn effort_aliases_are_scoped_to_the_provider() {
        for (protocol, label, expected) in [
            (Protocol::ChatCompletions, "none", Some(Off)),
            (Protocol::ChatCompletions, "extra_high", Some(XHigh)),
            (Protocol::Responses, "ultra", Some(Max)),
            (Protocol::Messages, "ultra", None),
            (Protocol::Responses, "future_level", None),
            (Protocol::GenerateContent, " HIGH ", Some(High)),
        ] {
            let token = protocol.decode_reasoning_effort(label);
            assert_eq!(token.value().copied(), expected, "{protocol} {label}");
            assert_eq!(token.original_text(), Some(label));
        }
    }
}
