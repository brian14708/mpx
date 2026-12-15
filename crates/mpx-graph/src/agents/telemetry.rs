//! Interpret captured events using the producing agent's conventions.
use std::collections::BTreeMap;

use serde_json::Value;

use super::{Agent, builtin};
use crate::{ApprovalInfo, Event, Timing};

/// Correlation identifiers derived from an external runtime observation.
#[expect(
    clippy::struct_field_names,
    reason = "fields intentionally mirror external correlation identifier names"
)]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct ObservationLinks {
    /// Captured model call ID, when known by the emitter.
    pub(crate) call_id: Option<String>,
    /// Tool call / action ID (e.g. `tool_use_id`, `call_id`, `gen_ai.tool.call.id`).
    pub(crate) tool_call_id: Option<String>,
    /// Client-assigned request ID (e.g. `client_request_id`).
    pub(crate) client_request_id: Option<String>,
    /// Provider HTTP request ID (e.g. `request-id` / `x-request-id`).
    pub(crate) request_id: Option<String>,
    /// Provider model response ID (e.g. `gen_ai.response.id`).
    pub(crate) response_id: Option<String>,
    /// Native thread/conversation ID used to disambiguate repeated tool IDs.
    pub(crate) thread_id: Option<String>,
    /// Native turn/interaction ID (e.g. `prompt.id`, `turn.id`, `execution_id`).
    pub(crate) turn_id: Option<String>,
}

/// Semantic kind and extracted facts derived from a runtime observation on read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ObservationKind {
    /// A native turn/interaction boundary.
    Turn { timing: Timing },
    /// A model inference span or log event.
    Inference {
        timing: Timing,
        usage: Option<Box<mpx_model::Usage>>,
        failed: Option<bool>,
    },
    /// A tool/action execution span or log event.
    Tool {
        timing: Timing,
        failed: Option<bool>,
    },
    /// An approval/permission decision for a tool action.
    Decision { approval: Box<ApprovalInfo> },
    /// Contextual span/log contributing turn membership, span ancestry, or correlation data.
    Context,
}

pub(crate) struct Interpreted<'a> {
    pub(crate) index: usize,
    pub(crate) event: &'a Event,
    pub(crate) agent: Option<&'a str>,
    pub(crate) links: ObservationLinks,
    pub(crate) observation: ObservationKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TelemetryKind {
    Turn,
    Inference,
    Tool,
    Decision,
    Context,
}

/// Agent-specific event fields before applying common correlation rules.
#[derive(Default)]
pub(crate) struct Telemetry<'a> {
    pub(super) kind: Option<TelemetryKind>,
    pub(super) turn: Option<&'a str>,
    pub(super) tool: Option<&'a str>,
    pub(super) client_request: Option<&'a str>,
    pub(super) response: Option<&'a str>,
    pub(super) failed: bool,
}

pub(super) fn attr_text<'a>(attrs: &'a BTreeMap<String, Value>, key: &str) -> Option<&'a str> {
    attrs.get(key)?.as_str().filter(|s| !s.is_empty())
}

fn attr_u64(attrs: &BTreeMap<String, Value>, key: &str) -> Option<u64> {
    let v = attrs.get(key)?;
    v.as_u64().or_else(|| v.as_str()?.parse().ok())
}

fn duration_ms_to_ns(attrs: &BTreeMap<String, Value>, key: &str) -> Option<u64> {
    let v = attrs.get(key)?;
    if let Some(ms) = v.as_u64() {
        return ms.checked_mul(1_000_000);
    }
    let ms = v
        .as_f64()
        .or_else(|| v.as_str()?.parse::<f64>().ok())
        .filter(|n| n.is_finite() && *n >= 0.0)?;
    let ns = ms * 1_000_000.0;
    #[expect(
        clippy::cast_precision_loss,
        reason = "conversion to `f64` is required for the floating-point duration range check"
    )]
    if ns >= (u64::MAX as f64) {
        return None;
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the value is finite, non-negative, and checked below `u64::MAX` before rounding"
    )]
    Some(ns.round() as u64)
}

fn telemetry_timing(
    is_span: bool,
    timestamp_ns: u64,
    duration_ns: Option<u64>,
    attrs: &BTreeMap<String, Value>,
) -> Timing {
    let ns = duration_ns.or_else(|| {
        duration_ms_to_ns(attrs, "duration_ms")
            .or_else(|| duration_ms_to_ns(attrs, "antigravity.duration_ms"))
    });
    if is_span {
        Timing {
            start_ns: Some(timestamp_ns),
            end_ns: ns.and_then(|d| timestamp_ns.checked_add(d)),
        }
    } else {
        Timing {
            start_ns: ns.and_then(|d| timestamp_ns.checked_sub(d)),
            end_ns: Some(timestamp_ns),
        }
    }
}

fn telemetry_approval(timestamp_ns: u64, attrs: &BTreeMap<String, Value>) -> Option<ApprovalInfo> {
    let decision = match attr_text(attrs, "decision")
        .or_else(|| attr_text(attrs, "decision_type"))?
        .to_ascii_lowercase()
        .as_str()
    {
        "allowed" | "allow" | "approve" | "approved" | "accept" | "acceptforsession" => {
            crate::ApprovalDecision::Approved
        }
        "blocked" | "reject" | "rejected" | "denied" | "deny" | "decline" => {
            crate::ApprovalDecision::Rejected
        }
        "timeout" => crate::ApprovalDecision::Timeout,
        _ => return None,
    };
    let authority = match attr_text(attrs, "source")
        .or_else(|| attr_text(attrs, "decision_source"))?
        .to_ascii_lowercase()
        .as_str()
    {
        "user" | "user_permanent" | "user_temporary" | "user_reject" => {
            crate::ApprovalAuthority::User
        }
        "policy" | "config" | "settings" | "rules" | "permission_mode" => {
            crate::ApprovalAuthority::Policy
        }
        "agent" | "guardian" => crate::ApprovalAuthority::Agent,
        _ => return None,
    };
    Some(
        ApprovalInfo::builder()
            .decision(decision)
            .authority(authority)
            .decision_time_ns(timestamp_ns)
            .build(),
    )
}

/// Derive correlation links and semantic observation kind from sanitized runtime
/// evidence, delegating agent-specific conventions to [`Agent`].
#[expect(
    clippy::too_many_lines,
    reason = "event interpretation keeps built-in provider mappings and correlation extraction together"
)]
pub(crate) fn interpret_event(index: usize, event: &Event) -> Interpreted<'_> {
    let builtin = event.source.as_deref().and_then(builtin::named);
    let attrs = &event.attributes;
    let name = event.name.as_deref();
    let timestamp_ns = event.timestamp_ns;
    let duration_ns = event.duration_ns;
    let name_str = name.unwrap_or_default();
    let native = builtin.map_or_else(
        || Telemetry {
            turn: attr_text(attrs, "turn.id")
                .or_else(|| attr_text(attrs, "turn_id"))
                .or_else(|| attr_text(attrs, "prompt.id"))
                .or_else(|| attr_text(attrs, "antigravity.execution_id")),
            tool: attr_text(attrs, "tool_use_id")
                .or_else(|| attr_text(attrs, "tool_call_id"))
                .or_else(|| attr_text(attrs, "call_id")),
            client_request: attr_text(attrs, "client_request_id"),
            response: attr_text(attrs, "gen_ai.response.id"),
            ..Telemetry::default()
        },
        |agent| agent.interpret_event(event),
    );
    let links = ObservationLinks {
        call_id: attr_text(attrs, "mpx.call_id").map(str::to_owned),
        tool_call_id: native
            .tool
            .or_else(|| attr_text(attrs, "gen_ai.tool.call.id"))
            .map(str::to_owned),
        client_request_id: native.client_request.map(str::to_owned),
        request_id: attr_text(attrs, "request_id").map(str::to_owned),
        response_id: attr_text(attrs, "response_id")
            .or(native.response)
            .map(str::to_owned),
        thread_id: attr_text(attrs, "conversation.id")
            .or_else(|| attr_text(attrs, "session.id"))
            .or_else(|| attr_text(attrs, "gen_ai.conversation.id"))
            .or_else(|| attr_text(attrs, "antigravity.trajectory_id"))
            .or_else(|| attr_text(attrs, "thread_id"))
            .map(str::to_owned),
        turn_id: native.turn.map(str::to_owned),
    };
    let kind = native
        .kind
        .or(match name_str {
            "turn" | "turn.execution" => Some(TelemetryKind::Turn),
            "inference" | "llm.request" => Some(TelemetryKind::Inference),
            "tool" | "tool.execution" | "tool.result" => Some(TelemetryKind::Tool),
            "tool.decision" | "approval" => Some(TelemetryKind::Decision),
            _ => None,
        })
        .unwrap_or_else(|| {
            if telemetry_approval(timestamp_ns, attrs).is_some() {
                TelemetryKind::Decision
            } else if links.tool_call_id.is_some()
                && (duration_ns.is_some()
                    || attrs.contains_key("duration_ms")
                    || attrs.contains_key("success"))
            {
                TelemetryKind::Tool
            } else if attr_u64(attrs, "gen_ai.usage.input_tokens").is_some()
                || attr_u64(attrs, "gen_ai.usage.output_tokens").is_some()
                || attr_u64(attrs, "input_tokens").is_some()
                || attr_u64(attrs, "output_tokens").is_some()
            {
                TelemetryKind::Inference
            } else {
                TelemetryKind::Context
            }
        });
    let timing = telemetry_timing(event.is_interval(), timestamp_ns, duration_ns, attrs);
    let failed = if native.failed {
        Some(true)
    } else {
        attrs
            .get("success")
            .and_then(Value::as_bool)
            .or_else(|| attr_text(attrs, "success")?.parse::<bool>().ok())
            .map(|success| !success)
    };
    let observation = match kind {
        TelemetryKind::Turn => ObservationKind::Turn { timing },
        TelemetryKind::Inference => {
            let input = attr_u64(attrs, "gen_ai.usage.input_tokens")
                .or_else(|| attr_u64(attrs, "input_tokens"));
            let output = attr_u64(attrs, "gen_ai.usage.output_tokens")
                .or_else(|| attr_u64(attrs, "output_tokens"));
            let usage = (input.is_some() || output.is_some()).then(|| {
                Box::new(
                    mpx_model::Usage::builder()
                        .maybe_input_tokens(input)
                        .maybe_output_tokens(output)
                        .build(),
                )
            });
            ObservationKind::Inference {
                timing,
                usage,
                failed,
            }
        }
        TelemetryKind::Tool => ObservationKind::Tool { timing, failed },
        TelemetryKind::Decision => {
            telemetry_approval(timestamp_ns, attrs).map_or(ObservationKind::Context, |info| {
                ObservationKind::Decision {
                    approval: Box::new(info),
                }
            })
        }
        TelemetryKind::Context => ObservationKind::Context,
    };
    Interpreted {
        index,
        event,
        agent: builtin.map(Agent::namespace),
        links,
        observation,
    }
}
