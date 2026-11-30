use bon::Builder;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{Extra, Protocol};

pub(crate) fn synthesized_tool_call_id(index: impl std::fmt::Display) -> String {
    format!("call_{index}")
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

/// Normalizes a provider effort label to a canonical lowercase level.
///
/// Canonical levels are `none`, `minimal`, `low`, `medium`, `high`,
/// `xhigh`, and `max`. Codex's `ultra` maps to `max`. Unknown labels return
/// `None` so encoders can drop them instead of forwarding an invalid value.
pub(crate) fn normalize_effort(effort: &str) -> Option<&'static str> {
    let effort = effort.trim().to_ascii_lowercase();
    Some(match effort.as_str() {
        "none" | "off" | "disabled" => "none",
        "minimal" => "minimal",
        "low" => "low",
        "medium" => "medium",
        "high" => "high",
        "xhigh" | "extra_high" => "xhigh",
        "max" | "ultra" => "max",
        _ => return None,
    })
}

/// Maps an effort level to an Anthropic-style thinking budget.
///
/// Returns `None` for `none`, which disables thinking, and for unknown labels.
pub(crate) fn budget_of_effort(effort: &str) -> Option<u32> {
    Some(match normalize_effort(effort)? {
        "none" => return None,
        "minimal" | "low" => 4096,
        "high" => 24_000,
        "xhigh" | "max" => 32_000,
        _ => 10_000,
    })
}

/// Maps a thinking budget to the nearest effort level.
pub(crate) const fn effort_of_budget(budget: u32) -> &'static str {
    match budget {
        0 => "none",
        1..=4096 => "low",
        4097..=12_000 => "medium",
        12_001..=24_000 => "high",
        _ => "xhigh",
    }
}

/// Returns the requested effort, normalized, or one derived from a budget.
pub(crate) fn requested_effort(reasoning: &ReasoningParams) -> Option<&'static str> {
    reasoning
        .effort
        .as_deref()
        .and_then(normalize_effort)
        .or_else(|| reasoning.budget_tokens.map(effort_of_budget))
}

/// Whether a [`ReasoningParams::summary`] value asks to see the reasoning.
///
/// `none` and Anthropic's `omitted` hide it; Responses' `auto`, `concise`,
/// and `detailed` and Anthropic's `summarized` show it. Unknown values
/// return `None`.
pub(crate) fn summary_visible(summary: &str) -> Option<bool> {
    match summary.trim().to_ascii_lowercase().as_str() {
        "none" | "omitted" | "off" | "hidden" => Some(false),
        "auto" | "concise" | "detailed" | "summarized" => Some(true),
        _ => None,
    }
}

/// Whether a request asks for reasoning without hiding it, so a translated
/// request should ask the target to show it.
pub(crate) fn wants_visible_reasoning(reasoning: &ReasoningParams) -> bool {
    requested_effort(reasoning) != Some("none")
        && reasoning
            .summary
            .as_deref()
            .is_none_or(|summary| summary_visible(summary) != Some(false))
}

/// A client- or provider-hosted tool declaration.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Tool {
    /// A JSON-schema function tool.
    Function {
        /// Function name.
        name: String,
        /// Human- and model-readable purpose.
        description: Option<String>,
        /// JSON Schema for the arguments.
        parameters: Value,
        /// Whether strict schema adherence was requested.
        strict: Option<bool>,
        /// Whether a tool-search provider may defer loading this definition.
        defer_loading: Option<bool>,
        /// Unmodeled tool fields.
        extra: Option<Extra>,
    },
    /// A free-form custom tool.
    Custom {
        /// Tool name.
        name: String,
        /// Human- and model-readable purpose.
        description: Option<String>,
        /// Origin-specific input format declaration.
        format: Option<Value>,
        /// Unmodeled tool fields.
        extra: Option<Extra>,
    },
    /// A provider-hosted tool preserved as opaque wire data.
    Hosted {
        /// Protocol that understands this tool.
        protocol: Protocol,
        /// Complete original tool declaration.
        json: Value,
    },
}

impl Tool {
    /// Creates a function declaration with no optional fields.
    pub fn function(
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: Value,
    ) -> Self {
        Self::Function {
            name: name.into(),
            description: Some(description.into()),
            parameters,
            strict: None,
            defer_loading: None,
            extra: None,
        }
    }
}

/// Canonical tool-selection policy.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoice {
    /// The model may call any offered tool or answer directly.
    Auto,
    /// Tool calls are disabled.
    None,
    /// At least one tool call is required.
    Required,
    /// One named function must be called.
    Named(String),
    /// An origin-specific selection policy.
    Native {
        /// Protocol that understands this value.
        protocol: Protocol,
        /// Complete original value.
        json: Value,
    },
}

/// Normalized sampling controls.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Builder, Serialize, Deserialize)]
pub struct SamplingParams {
    /// Maximum generated tokens.
    pub max_output_tokens: Option<u32>,
    /// Randomness control.
    pub temperature: Option<f64>,
    /// Nucleus-sampling probability mass.
    pub top_p: Option<f64>,
    /// Number of highest-probability tokens considered.
    pub top_k: Option<u32>,
    /// Sequences that end generation.
    #[builder(default)]
    pub stop_sequences: Vec<String>,
    /// Deterministic generation seed where supported.
    pub seed: Option<i64>,
    /// `OpenAI` presence penalty.
    pub presence_penalty: Option<f64>,
    /// `OpenAI` frequency penalty.
    pub frequency_penalty: Option<f64>,
    /// Unmodeled sampling controls.
    pub extra: Option<Extra>,
}

/// Reasoning controls shared by the model APIs.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Builder, Serialize, Deserialize)]
pub struct ReasoningParams {
    /// Provider-neutral effort label such as `low`, `medium`, or `high`.
    #[builder(into)]
    pub effort: Option<String>,
    /// Legacy fixed reasoning-token budget.
    pub budget_tokens: Option<u32>,
    /// Requested reasoning visibility, the portable display intent.
    ///
    /// Responses `reasoning.summary` (`auto`, `concise`, `detailed`),
    /// Anthropic `thinking.display` (`summarized`, `omitted`), and Gemini
    /// `includeThoughts` (`auto` or `none`) all decode here. `none` and
    /// `omitted` hide reasoning; other values show it.
    #[builder(into)]
    pub summary: Option<String>,
    /// Unmodeled reasoning controls.
    pub extra: Option<Extra>,
}

/// The broad shape of constrained model output.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputFormatKind {
    /// Unconstrained text.
    Text,
    /// A JSON object without a supplied schema.
    JsonObject,
    /// JSON constrained by a schema.
    JsonSchema,
}

/// Structured-output requirements.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Builder, Serialize, Deserialize)]
pub struct OutputFormat {
    /// Broad output shape.
    pub kind: OutputFormatKind,
    /// Schema for [`OutputFormatKind::JsonSchema`].
    pub schema: Option<Value>,
    /// Schema name required by some `OpenAI` routes.
    #[builder(into)]
    pub name: Option<String>,
    /// Whether strict schema adherence was requested.
    pub strict: Option<bool>,
    /// Unmodeled format fields.
    pub extra: Option<Extra>,
}

pub(crate) fn decode_flat_output_format(value: Value, protocol: Protocol) -> Option<OutputFormat> {
    let Value::Object(mut map) = value else {
        return None;
    };
    let kind = match crate::json::take_string(&mut map, "type").as_deref() {
        Some("json_schema") => OutputFormatKind::JsonSchema,
        Some("json_object") => OutputFormatKind::JsonObject,
        _ => OutputFormatKind::Text,
    };
    Some(OutputFormat {
        kind,
        schema: map.remove("schema"),
        name: crate::json::take_string(&mut map, "name"),
        strict: crate::json::take_bool(&mut map, "strict"),
        extra: Extra::from_unknown(protocol, map),
    })
}
