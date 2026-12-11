use bon::Builder;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use serde_with::{DeserializeFromStr, SerializeDisplay};
use strum::{AsRefStr, Display, EnumString, IntoStaticStr};

use crate::{
    AdapterContext, EnumToken, Error, Extensions, Protocol, Result as ProtocolResult, ToolExecutor,
};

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

/// Requested amount of model reasoning.
#[non_exhaustive]
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    AsRefStr,
    Display,
    EnumString,
    IntoStaticStr,
    SerializeDisplay,
    DeserializeFromStr,
)]
#[strum(serialize_all = "snake_case")]
pub enum ReasoningEffort {
    /// Disable reasoning where supported.
    Off,
    /// Use the least reasoning the model supports.
    Minimal,
    /// Use a small amount of reasoning.
    Low,
    /// Use a moderate amount of reasoning.
    Medium,
    /// Use a large amount of reasoning.
    High,
    /// Use extra-high reasoning.
    #[strum(to_string = "xhigh")]
    XHigh,
    /// Use the highest reasoning level.
    Max,
}

impl From<String> for EnumToken<ReasoningEffort> {
    fn from(text: String) -> Self {
        Self::parse_text(text)
    }
}

impl From<&str> for EnumToken<ReasoningEffort> {
    fn from(text: &str) -> Self {
        Self::parse_text(text.to_owned())
    }
}

/// Requested presentation of model reasoning.
#[non_exhaustive]
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    AsRefStr,
    Display,
    EnumString,
    IntoStaticStr,
    SerializeDisplay,
    DeserializeFromStr,
)]
#[strum(serialize_all = "snake_case")]
pub enum ReasoningSummary {
    /// Let the provider choose the presentation.
    Auto,
    /// Request a concise summary.
    Concise,
    /// Request a detailed summary.
    Detailed,
    /// Request Anthropic's summarized thinking.
    Summarized,
    /// Request Anthropic's progress updates.
    Updates,
    /// Disable reasoning summaries.
    None,
}

impl From<String> for EnumToken<ReasoningSummary> {
    fn from(text: String) -> Self {
        Self::parse_text(text)
    }
}

impl From<&str> for EnumToken<ReasoningSummary> {
    fn from(text: &str) -> Self {
        Self::parse_text(text.to_owned())
    }
}

impl ReasoningSummary {
    /// Whether this setting asks to show reasoning.
    #[must_use]
    pub const fn is_visible(&self) -> bool {
        !matches!(self, Self::None)
    }
}

/// Whether a request asks for reasoning without hiding it, so a translated
/// request should ask the target to show it.
pub(crate) fn wants_visible_reasoning(reasoning: &ReasoningParams) -> bool {
    reasoning.effort() != Some(&ReasoningEffort::Off)
        && reasoning.summary().is_none_or(ReasoningSummary::is_visible)
}

/// Optional MCP-aligned metadata for a tool declaration.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct ToolMetadata {
    /// Human-readable display title (MCP `Tool.title`).
    #[builder(into)]
    pub title: Option<String>,
    /// Optional JSON Schema describing structured tool output (MCP `Tool.outputSchema`).
    pub output_schema: Option<Value>,
    /// MCP tool behavior hints (such as `read_only_hint`, `destructive_hint`, `idempotent_hint`).
    pub annotations: Option<Value>,
    /// Default execution plane for calls to this tool.
    pub executor: Option<ToolExecutor>,
    /// Originating MCP server name when exposed through MCP.
    #[builder(into)]
    pub mcp_server: Option<String>,
    /// Optional canonical resource identifier (for example an ARD URN `"urn:air:..."`).
    #[builder(into)]
    pub identifier: Option<String>,
    /// Namespaced tool metadata extensions.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// A client- or provider-hosted tool declaration.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Tool {
    /// A JSON-schema function tool.
    Function {
        /// Function name within its namespace, when present.
        name: String,
        /// Human- and model-readable purpose.
        description: Option<String>,
        /// JSON Schema for the arguments.
        parameters: Value,
        /// Whether strict schema adherence was requested.
        strict: Option<bool>,
        /// Whether a tool-search provider may defer loading this definition.
        defer_loading: Option<bool>,
        /// Optional MCP-aligned metadata, default executor, and extensions.
        metadata: Option<Box<ToolMetadata>>,
        /// Namespaced tool extensions (including `mpx.wire.<protocol>`).
        #[serde(default, skip_serializing_if = "Extensions::is_empty")]
        extensions: Extensions,
    },
    /// A free-form custom tool.
    Custom {
        /// Tool name within its namespace, when present.
        name: String,
        /// Human- and model-readable purpose.
        description: Option<String>,
        /// Origin-specific input format declaration.
        format: Option<Value>,
        /// Namespaced tool extensions (including `mpx.wire.<protocol>`).
        #[serde(default, skip_serializing_if = "Extensions::is_empty")]
        extensions: Extensions,
    },
    /// A provider-hosted tool preserved as opaque wire data.
    Hosted {
        /// Protocol that understands this tool.
        protocol: Protocol,
        /// Complete original tool declaration.
        json: Value,
        /// Namespaced tool extensions (including `mpx.wire.<protocol>`).
        #[serde(default, skip_serializing_if = "Extensions::is_empty")]
        extensions: Extensions,
    },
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

    /// Returns the stored description of a function or custom tool, when present.
    #[must_use]
    pub fn description(&self) -> Option<&str> {
        match self {
            Self::Function { description, .. } | Self::Custom { description, .. } => {
                description.as_deref()
            }
            Self::Hosted { .. } => None,
        }
    }

    /// Returns the namespace of a function or custom tool, when present.
    #[must_use]
    pub fn namespace(&self) -> Option<&str> {
        match self {
            Self::Function { extensions, .. } | Self::Custom { extensions, .. } => {
                crate::openai_responses::declaration_namespace(extensions)
            }
            Self::Hosted { .. } => None,
        }
    }

    pub(crate) const fn extensions(&self) -> &Extensions {
        match self {
            Self::Function { extensions, .. }
            | Self::Custom { extensions, .. }
            | Self::Hosted { extensions, .. } => extensions,
        }
    }

    pub(crate) const fn extensions_mut(&mut self) -> &mut Extensions {
        match self {
            Self::Function { extensions, .. }
            | Self::Custom { extensions, .. }
            | Self::Hosted { extensions, .. } => extensions,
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
            metadata: None,
            extensions: Extensions::new(),
        }
    }

    /// Returns optional MCP-aligned metadata attached to a function tool.
    #[must_use]
    pub fn metadata(&self) -> Option<&ToolMetadata> {
        match self {
            Self::Function { metadata, .. } => metadata.as_deref(),
            Self::Custom { .. } | Self::Hosted { .. } => None,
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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, IntoStaticStr)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
pub enum ToolChoice {
    /// The model may call any offered tool or answer directly.
    Auto,
    /// Tool calls are disabled.
    None,
    /// At least one tool call is required.
    Required,
    /// One named function must be called.
    Named(String),
    /// One named free-form tool must be called.
    NamedCustom(String),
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
            Self::Named(name) | Self::NamedCustom(name) => Some(name),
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
            Some(Self::Named(name) | Self::NamedCustom(name)) => {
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
                protocol: Some(protocol),
                message: "required tool choice has no callable tools on the selected protocol"
                    .to_owned(),
            });
        }
        Ok(())
    }
}

/// Normalized sampling controls.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stop_sequences: Vec<String>,
    /// Deterministic generation seed where supported.
    pub seed: Option<i64>,
    /// `OpenAI` presence penalty.
    pub presence_penalty: Option<f64>,
    /// `OpenAI` frequency penalty.
    pub frequency_penalty: Option<f64>,
    /// Namespaced sampling extensions (including `mpx.wire.<protocol>`).
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Reasoning controls shared by the model APIs.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Builder, Serialize, Deserialize)]
pub struct ReasoningParams {
    /// How much reasoning to request from the model.
    #[builder(into)]
    pub effort: Option<EnumToken<ReasoningEffort>>,
    /// Numeric thinking token budget when explicitly configured.
    pub budget: Option<u32>,
    /// Requested reasoning visibility, the portable display intent.
    ///
    /// Responses `reasoning.summary` (`auto`, `concise`, `detailed`),
    /// Anthropic `thinking.display` (`summarized`, `omitted`), and Gemini
    /// `includeThoughts` (`auto` or `none`) all decode here. `none` and
    /// `omitted` hide reasoning; other values show it.
    #[builder(into)]
    pub summary: Option<EnumToken<ReasoningSummary>>,
    /// Namespaced reasoning extensions (including `mpx.wire.<protocol>`).
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

impl ReasoningParams {
    /// Returns the recognized reasoning effort, if any.
    #[must_use]
    pub fn effort(&self) -> Option<&ReasoningEffort> {
        self.effort.as_ref().and_then(EnumToken::value)
    }

    /// Returns the recognized reasoning summary mode, if any.
    #[must_use]
    pub fn summary(&self) -> Option<&ReasoningSummary> {
        self.summary.as_ref().and_then(EnumToken::value)
    }
}

/// The broad shape of constrained model output.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, EnumString, IntoStaticStr)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
pub enum OutputFormatKind {
    /// Unconstrained text.
    Text,
    /// A JSON object without a supplied schema.
    JsonObject,
    /// JSON constrained by a schema.
    JsonSchema,
}

impl From<String> for EnumToken<OutputFormatKind> {
    fn from(text: String) -> Self {
        Self::parse_text(text)
    }
}

impl From<&str> for EnumToken<OutputFormatKind> {
    fn from(text: &str) -> Self {
        Self::parse_text(text.to_owned())
    }
}

/// Structured-output requirements.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Builder, Serialize, Deserialize)]
pub struct OutputFormat {
    /// Broad output shape.
    #[builder(into)]
    pub kind: EnumToken<OutputFormatKind>,
    /// Schema for [`OutputFormatKind::JsonSchema`].
    #[serde(default, deserialize_with = "crate::json::present_value")]
    pub schema: Option<Value>,
    /// Schema name required by some `OpenAI` routes.
    #[builder(into)]
    pub name: Option<String>,
    /// Whether strict schema adherence was requested.
    pub strict: Option<bool>,
    /// Namespaced format extensions (including `mpx.wire.<protocol>`).
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

pub(crate) fn decode_flat_output_format(protocol: Protocol, value: Value) -> Option<OutputFormat> {
    let Value::Object(mut map) = value else {
        return None;
    };
    let kind = crate::json::take_str(&mut map, "type")
        .map_or_else(|| OutputFormatKind::Text.into(), EnumToken::parse_text);
    Some(OutputFormat {
        kind,
        schema: map.remove("schema"),
        name: crate::json::take_string(&mut map, "name"),
        strict: crate::json::take_bool(&mut map, "strict"),
        extensions: Extensions::from_wire(protocol, map),
    })
}
