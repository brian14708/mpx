//! Provider-specific request controls.
//!
//! Codecs own field placement. A feature defines its vocabulary and how to
//! translate its typed value for the destination. Use [`original_label`] for
//! replay and keep provider-specific fallbacks with the source vocabulary.
//! Model restrictions come from [`mpx_model::capability::ModelCapabilities`].

use std::borrow::Cow;

use crate::{CodecContext, Endpoint, Error, Result};
use mpx_model::{
    DiagnosticKind, EnumToken, ModelRequest, Protocol, SamplingParams, ToolChoice,
    capability::{ModelCapabilities, RouteCapabilities},
};

mod effort;
mod format;
mod summary;

pub(crate) use effort::encode_effort;
pub(crate) use format::{decode_flat_output_format, encode_flat_output_format};
pub(crate) use summary::{encode_summary, summary_visibility};

/// A future reasoning label stays on its source protocol. A recognized
/// spelling can also cross a shared dialect for an equivalent model, as long
/// as the caller has not edited the typed meaning.
fn original_label<'a, T: Eq, D: Eq>(
    token: &'a EnumToken<T>,
    target: Protocol,
    cx: &CodecContext,
    dialect: impl Fn(Protocol) -> D,
    parse: impl FnOnce(&str) -> Option<T>,
) -> Option<&'a str> {
    let text = token.original_text()?;
    let preserve = token.value().map_or_else(
        || cx.source_protocol() == Some(target),
        |value| cx.preserves_dialect(target, dialect) && parse(text).as_ref() == Some(value),
    );
    preserve.then_some(text)
}

/// Controls covered by the catalog's sampling flag. The codec retains its own
/// protocol constraints, including interactions with other request fields.
#[derive(Default)]
pub(crate) struct SamplingControls {
    pub(crate) temperature: Option<f64>,
    pub(crate) top_p: Option<f64>,
    pub(crate) top_k: Option<u32>,
}

impl SamplingControls {
    pub(crate) fn for_target(
        params: &SamplingParams,
        protocol: Protocol,
        cx: &CodecContext,
    ) -> Result<Self> {
        let controls = Self {
            temperature: params.temperature,
            top_p: params.top_p,
            top_k: match protocol {
                Protocol::Responses | Protocol::Interactions => None,
                _ => params.top_k,
            },
        };
        if cx.model_capabilities(protocol).allows_sampling() {
            return Ok(controls);
        }
        controls.diagnose_dropped(
            protocol,
            cx,
            "the selected model does not accept sampling controls",
        )?;
        Ok(Self::default())
    }

    pub(crate) fn diagnose_dropped(
        &self,
        protocol: Protocol,
        cx: &CodecContext,
        reason: &str,
    ) -> Result<()> {
        for (path, requested) in [
            ("sampling.temperature", self.temperature.is_some()),
            ("sampling.top_p", self.top_p.is_some()),
            ("sampling.top_k", self.top_k.is_some()),
        ] {
            if requested {
                cx.diagnose(DiagnosticKind::Dropped, protocol, path, reason)?;
            }
        }
        Ok(())
    }
}

/// Native objects can also be known policies whose full shape needs the
/// original protocol, such as namespaced selections, tool allowlists, and
/// required hosted-tool selections.
fn can_translate_choice(
    request: &ModelRequest,
    choice: &EnumToken<ToolChoice>,
    target: Protocol,
) -> bool {
    match choice.value() {
        Some(ToolChoice::Native { protocol, json }) if *protocol == target => match target {
            Protocol::ChatCompletions => crate::openai_chat::recognizes_choice(json),
            Protocol::Responses => {
                crate::openai_responses::ToolAliases::recognizes_choice(json, &request.tools)
            }
            Protocol::GenerateContent => crate::gemini::recognizes_choice(json),
            Protocol::Interactions => crate::interactions::recognizes_choice(json),
            Protocol::Messages => false,
        },
        None | Some(ToolChoice::Native { .. }) => false,
        Some(_) => true,
    }
}

fn must_preserve_choice(request: &ModelRequest, choice: &EnumToken<ToolChoice>) -> bool {
    let Some(ToolChoice::Native { protocol, json }) = choice.value() else {
        return false;
    };
    match protocol {
        Protocol::Responses => {
            crate::openai_responses::ToolAliases::is_required_hosted_choice(json, &request.tools)
        }
        // An optional call still has a mandatory restriction on eligible tools.
        Protocol::ChatCompletions | Protocol::Interactions => json.get("allowed_tools").is_some(),
        Protocol::GenerateContent => json
            .pointer("/functionCallingConfig/allowedFunctionNames")
            .is_some(),
        Protocol::Messages => false,
    }
}

/// Decide on controls after routing, when we know if their original wire form
/// is usable. Each codec places the resulting controls on its own wire.
pub(crate) fn project_controls(
    request: &mut Cow<'_, ModelRequest>,
    endpoint: &Endpoint,
    route: Option<&RouteCapabilities>,
    cx: &CodecContext,
) -> Result<()> {
    let protocol = endpoint.protocol();
    let profile = cx.model_capabilities(protocol);
    // Gemini counts include the full generation config. Other native
    // counts and Responses compaction have no output budget.
    if let Some(budget) = request.sampling.max_output_tokens
        && (matches!(endpoint, Endpoint::Generate { .. }) || protocol == Protocol::GenerateContent)
    {
        let bounded = profile.limit_output(budget);
        if bounded < budget {
            cx.diagnose(
                DiagnosticKind::Approximated,
                protocol,
                "max_output_tokens",
                format!(
                    "the destination model limits output to {bounded} tokens, reduced from {budget}"
                ),
            )?;
            request.to_mut().sampling.max_output_tokens = Some(bounded);
        }
    }
    if let Some(output) = &request.output_format {
        format::check_output(output, protocol, route, cx)?;
    }
    if matches!(protocol, Protocol::GenerateContent | Protocol::Interactions)
        && request.service_tier.is_some()
    {
        cx.diagnose(
            DiagnosticKind::Dropped,
            protocol,
            "service_tier",
            "the destination protocol cannot represent this request control",
        )?;
    }
    if cx.preserves_native(protocol) {
        resolve_custom_effort(request, &profile);
        return Ok(());
    }
    let drop_unknown = |path| {
        cx.diagnose(
            DiagnosticKind::Dropped,
            protocol,
            path,
            "unrecognized control cannot be translated to the selected model and protocol",
        )
    };
    if let Some(choice) = request.tool_choice.as_ref()
        && !can_translate_choice(request, choice, protocol)
    {
        // Translate function-only Chat Completions allowlists before falling back.
        if let Some(ToolChoice::Native {
            protocol: Protocol::ChatCompletions,
            json,
        }) = choice.value()
            && let Some(translated) = crate::openai_chat::translate_allowed_tools(json)
        {
            request.to_mut().tool_choice = Some(translated.into());
        } else if must_preserve_choice(request, choice) {
            return Err(Error::invalid_request(
                protocol,
                "required tool choice or allowlist cannot be enforced on the selected protocol",
            ));
        } else {
            drop_unknown("tool_choice")?;
            request.to_mut().tool_choice = None;
        }
    }
    if request
        .output_format
        .as_ref()
        .is_some_and(|format| format.kind.value().is_none())
    {
        drop_unknown("output_format.kind")?;
        request.to_mut().output_format = None;
    }
    if cx.source_protocol() == Some(Protocol::Responses) && protocol != Protocol::Responses {
        crate::openai_responses::project_reasoning_extensions(request.to_mut());
    }
    if cx.source_protocol() != Some(protocol)
        && request
            .reasoning
            .as_ref()
            .and_then(|reasoning| reasoning.summary.as_ref())
            .is_some_and(|summary| summary.value().is_none())
    {
        drop_unknown("reasoning.summary")?;
        if let Some(reasoning) = &mut request.to_mut().reasoning {
            reasoning.summary = None;
        }
    }
    resolve_custom_effort(request, &profile);
    Ok(())
}

/// Promote a model-specific effort spelling to its shared level before codecs
/// inspect the request. This keeps out-of-band behavior such as disabling
/// reasoning summaries consistent with the catalog's custom label.
fn resolve_custom_effort(request: &mut Cow<'_, ModelRequest>, profile: &ModelCapabilities) {
    let Some(level) = request
        .reasoning
        .as_ref()
        .and_then(|reasoning| reasoning.effort.as_ref())
        .filter(|effort| effort.value().is_none())
        .and_then(|effort| profile.reasoning_efforts.meaning(effort.text()))
    else {
        return;
    };
    let Some(effort) = request
        .to_mut()
        .reasoning
        .as_mut()
        .and_then(|reasoning| reasoning.effort.as_mut())
    else {
        return;
    };
    *effort = effort.clone().with_value(level);
}
