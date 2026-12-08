use bon::Builder;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{AdapterContext, Error, Extra, Protocol, Result as ProtocolResult};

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

/// Returns the normalized requested effort.
pub(crate) fn requested_effort(reasoning: &ReasoningParams) -> Option<&'static str> {
    reasoning.effort.as_deref().and_then(normalize_effort)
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
#[serde(remote = "Self", tag = "type", rename_all = "snake_case")]
pub enum Tool {
    /// A JSON-schema function tool.
    Function {
        /// Function name within its namespace, when present.
        name: String,
        /// Human- and model-readable purpose.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
        /// JSON Schema for the arguments.
        parameters: Value,
        /// Whether strict schema adherence was requested.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        strict: Option<bool>,
        /// Whether a tool-search provider may defer loading this definition.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        defer_loading: Option<bool>,
        /// Unmodeled tool fields.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        extra: Option<Extra>,
    },
    /// A free-form custom tool.
    Custom {
        /// Tool name within its namespace, when present.
        name: String,
        /// Human- and model-readable purpose.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
        /// Origin-specific input format declaration.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        format: Option<Value>,
        /// Unmodeled tool fields.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        extra: Option<Extra>,
    },
    /// A provider-hosted tool preserved as opaque wire data.
    Hosted {
        /// Protocol that understands this tool.
        protocol: Protocol,
        /// Complete original tool declaration.
        json: Value,
        /// Metadata about where the declaration appeared on the wire.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        extra: Option<Extra>,
    },
}

impl Serialize for Tool {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        Self::serialize(self, serializer)
    }
}

impl<'de> Deserialize<'de> for Tool {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut tool = Self::deserialize(deserializer)?;
        crate::openai_responses::upgrade_tool_name(&mut tool);
        Ok(tool)
    }
}

impl Tool {
    /// Returns the stored name of a function or custom tool.
    #[must_use]
    pub fn name(&self) -> Option<&str> {
        match self {
            Self::Function { name, .. } | Self::Custom { name, .. } => Some(name),
            Self::Hosted { .. } => None,
        }
    }

    /// Returns the namespace of a function or custom tool, when present.
    #[must_use]
    pub fn namespace(&self) -> Option<&str> {
        match self {
            Self::Function { extra, .. } | Self::Custom { extra, .. } => {
                crate::openai_responses::declaration_namespace(extra.as_ref())
            }
            Self::Hosted { .. } => None,
        }
    }

    /// Decodes namespaced tool definitions in older normalized records.
    pub fn namespace_members(&self) -> impl Iterator<Item = Self> {
        let json = match self {
            Self::Hosted {
                protocol: Protocol::Responses,
                json,
                ..
            } => Some(json),
            _ => None,
        };
        json.into_iter()
            .flat_map(crate::openai_responses::legacy_namespace_members)
    }

    pub(crate) const fn extra(&self) -> Option<&Extra> {
        match self {
            Self::Function { extra, .. }
            | Self::Custom { extra, .. }
            | Self::Hosted { extra, .. } => extra.as_ref(),
        }
    }

    pub(crate) const fn extra_slot_mut(&mut self) -> &mut Option<Extra> {
        match self {
            Self::Function { extra, .. }
            | Self::Custom { extra, .. }
            | Self::Hosted { extra, .. } => extra,
        }
    }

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

    /// Wraps a custom tool as a function with the same name and one string input.
    #[must_use]
    pub fn custom_as_function(&self) -> Option<Self> {
        let Self::Custom {
            name,
            description,
            format,
            ..
        } = self
        else {
            return None;
        };
        Some(Self::function(
            name.clone(),
            custom_description(description.as_deref(), format.as_ref()),
            serde_json::json!({
                "type": "object",
                "properties": {
                    "input": {
                        "type": "string",
                        "description": "The tool's free-form input, the whole of it, exactly as it is to be run."
                    }
                },
                "required": ["input"],
                "additionalProperties": false
            }),
        ))
    }
}

fn custom_description(description: Option<&str>, format: Option<&Value>) -> String {
    let mut text = description.unwrap_or_default().trim().to_owned();
    if !text.is_empty() {
        text.push_str("\n\n");
    }
    text.push_str(
        "Put the tool's whole free-form input, as it is to be run, in the `input` string; it is passed on as written, so it is not itself JSON.",
    );
    if let Some(format) = format
        && format.get("type").and_then(Value::as_str) == Some("grammar")
        && let Some(definition) = format
            .get("definition")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|definition| !definition.is_empty())
    {
        let syntax = format
            .get("syntax")
            .and_then(Value::as_str)
            .unwrap_or("the");
        text.push_str("\n\nThe input follows this ");
        text.push_str(syntax);
        text.push_str(" grammar:\n");
        text.push_str(definition);
    }
    text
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
    /// Only these functions may be called, optionally requiring a call.
    AllowedFunctions {
        /// Function names eligible for selection.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        names: Vec<String>,
        /// Whether the model must call one of the functions.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        required: bool,
    },
    /// An origin-specific selection policy.
    Native {
        /// Protocol that understands this value.
        protocol: Protocol,
        /// Complete original value.
        json: Value,
    },
}

impl ToolChoice {
    /// Returns the stored name of a selection for a single tool.
    #[must_use]
    pub fn name(&self) -> Option<&str> {
        match self {
            Self::Named(name) => Some(name),
            Self::AllowedFunctions {
                names,
                required: true,
            } => match names.as_slice() {
                [name] => Some(name),
                _ => None,
            },
            Self::Native {
                protocol: Protocol::Responses,
                json,
            } if json["type"] != "allowed_tools" => json.get("name")?.as_str(),
            _ => None,
        }
    }

    /// Whether to declare a tool on a wire that expresses an allowlist by
    /// limiting its declarations.
    pub(crate) fn allows_declaration(&self, tool: &Tool) -> bool {
        match self {
            Self::AllowedFunctions { names, .. } => {
                matches!(tool, Tool::Function { name, .. } if names.contains(name))
            }
            _ => true,
        }
    }

    /// Validates a mandatory choice against declarations the encoder can send.
    /// An unnamed entry is a hosted tool that can satisfy an unrestricted choice.
    pub(crate) fn validate_callable<'a>(
        choice: Option<&Self>,
        offered: impl IntoIterator<Item = Option<&'a str>>,
        protocol: Protocol,
        cx: &AdapterContext,
    ) -> ProtocolResult<()> {
        if cx.counts_tokens() {
            return Ok(());
        }
        let callable = match choice {
            Some(Self::Required) => offered
                .into_iter()
                .any(|tool| tool.is_none_or(|name| !name.is_empty())),
            Some(Self::Named(name)) => {
                !name.is_empty() && offered.into_iter().any(|tool| tool == Some(name))
            }
            Some(Self::AllowedFunctions {
                names,
                required: true,
            }) => offered
                .into_iter()
                .flatten()
                .any(|name| names.iter().any(|allowed| allowed == name)),
            _ => true,
        };
        if !callable {
            return Err(Error::InvalidRequest {
                protocol,
                message: "required tool choice has no callable tools on the selected protocol"
                    .to_owned(),
            });
        }
        Ok(())
    }
}

/// Normalized sampling controls.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Builder, Serialize, Deserialize)]
pub struct SamplingParams {
    /// Maximum generated tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    /// Randomness control.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    /// Nucleus-sampling probability mass.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    /// Number of highest-probability tokens considered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    /// Sequences that end generation.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stop_sequences: Vec<String>,
    /// Deterministic generation seed where supported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    /// `OpenAI` presence penalty.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f64>,
    /// `OpenAI` frequency penalty.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f64>,
    /// Unmodeled sampling controls.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra: Option<Extra>,
}

/// Reasoning controls shared by the model APIs.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Builder, Serialize, Deserialize)]
pub struct ReasoningParams {
    /// MPX effort label such as `low`, `medium`, or `high`.
    #[builder(into)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    /// Requested reasoning visibility, the portable display intent.
    ///
    /// Responses `reasoning.summary` (`auto`, `concise`, `detailed`),
    /// Anthropic `thinking.display` (`summarized`, `omitted`), and Gemini
    /// `includeThoughts` (`auto` or `none`) all decode here. `none` and
    /// `omitted` hide reasoning; other values show it.
    #[builder(into)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    /// Unmodeled reasoning controls.
    #[serde(default, skip_serializing_if = "Option::is_none")]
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<Value>,
    /// Schema name required by some `OpenAI` routes.
    #[builder(into)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Whether strict schema adherence was requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
    /// Unmodeled format fields.
    #[serde(default, skip_serializing_if = "Option::is_none")]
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
