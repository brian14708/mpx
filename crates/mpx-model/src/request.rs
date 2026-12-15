use bon::Builder;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use strum::{EnumString, IntoStaticStr};

use crate::{
    EnumToken, Extensions, Message, ReasoningDisplay, ReasoningEffort, ReasoningParams, ResponseId,
    ServiceTier, ToolCatalog, ToolChoice,
};

/// An editable, protocol-independent model request.
///
/// Start with [`Self::new`] for a conversation or [`Self::builder`] for a
/// request with additional controls. Both leave unspecified settings absent.
///
/// ```
/// use mpx_model::{Message, ModelRequest, ReasoningDisplay, ReasoningEffort};
///
/// let mut request = ModelRequest::new("model", [
///     Message::system("Answer in one sentence."),
///     Message::user("What is a light year?"),
/// ]);
/// request.set_reasoning_effort(ReasoningEffort::High);
/// request.set_reasoning_summary(ReasoningDisplay::Concise);
/// request.stream = true;
/// assert_eq!(request.reasoning_effort(), Some(ReasoningEffort::High));
/// ```
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Builder, Serialize, Deserialize)]
pub struct ModelRequest {
    /// Provider model identifier.
    #[builder(into)]
    pub model: String,
    /// Client session identifier, extracted from recognized headers or provider fields.
    /// Recognized nonempty values must agree across headers and body fields.
    #[builder(into)]
    pub session_id: Option<String>,
    /// Ordered conversation history and current input, including instructions at
    /// their effective position. Request-scoped Responses instructions retain
    /// their wire origin for re-encoding.
    #[builder(default, into)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub messages: Vec<Message>,
    /// Tools available to the model.
    #[builder(default, into)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: ToolCatalog,
    /// Tool-selection policy, if explicitly supplied.
    #[builder(into)]
    pub tool_choice: Option<EnumToken<ToolChoice>>,
    /// Generation controls.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "crate::json::is_default")]
    pub sampling: SamplingParams,
    /// Reasoning controls.
    #[builder(into)]
    pub reasoning: Option<ReasoningParams>,
    /// Structured-output requirements.
    pub output_format: Option<OutputFormat>,
    /// Whether parallel calls are permitted, if explicitly supplied.
    pub parallel_tool_calls: Option<bool>,
    /// Whether the client requested a stream.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub stream: bool,
    /// Client metadata retained for the origin protocol.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub metadata: Map<String, Value>,
    /// Automatic placement and explicit breakpoints for prompt prefix caching.
    pub prompt_cache: Option<crate::PromptCachePolicy>,
    /// Requested processing tier, such as `auto`, `default`, `flex`, `priority`, or `standard_only`.
    #[builder(into)]
    pub service_tier: Option<EnumToken<ServiceTier>>,
    /// Provider response to continue on its original account and protocol.
    ///
    /// Set this to a previous [response ID](crate::ModelResponse::id) to reference
    /// server-side history. The current request's storage preference is a separate
    /// provider setting in [`Self::extensions`].
    #[builder(into)]
    pub previous_response_id: Option<ResponseId>,
    /// Origin wire protocol, when decoded from wire.
    pub protocol: Option<crate::Protocol>,
    /// Reverse-DNS/URI-namespaced extensions (including `mpx.wire.<protocol>`).
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

impl ModelRequest {
    /// Create a request with the supplied messages in conversation order.
    pub fn new(model: impl Into<String>, messages: impl Into<Vec<Message>>) -> Self {
        Self {
            model: model.into(),
            messages: messages.into(),
            ..Self::default()
        }
    }

    /// The recognized reasoning effort. Use [`Self::reasoning_effort_label`]
    /// to include unfamiliar provider labels when displaying a request.
    #[must_use]
    pub fn reasoning_effort(&self) -> Option<ReasoningEffort> {
        self.reasoning.as_ref().and_then(ReasoningParams::effort)
    }

    /// The requested effort label for display or export, including native
    /// spellings. An explicit edit takes precedence over captured fields.
    #[must_use]
    pub fn reasoning_effort_label(&self) -> Option<&str> {
        let reasoning = self.reasoning.as_ref()?;
        if let Some(token) = &reasoning.effort {
            return Some(token.text());
        }
        if self
            .protocol
            .is_some_and(|protocol| protocol != crate::Protocol::Responses)
        {
            return None;
        }
        reasoning
            .extensions
            .wire_field(crate::Protocol::Responses, "effort")?
            .as_str()
    }

    /// Set the effort without replacing the summary or provider metadata.
    /// Setting the current level preserves its original spelling.
    pub fn set_reasoning_effort(&mut self, effort: ReasoningEffort) {
        let reasoning = self.reasoning.get_or_insert_default();
        if reasoning.effort() != Some(effort) {
            reasoning.effort = Some(effort.into());
        }
    }

    /// The recognized summary preference, if any.
    #[must_use]
    pub fn reasoning_summary(&self) -> Option<ReasoningDisplay> {
        self.reasoning.as_ref().and_then(ReasoningParams::summary)
    }

    /// Set the presentation without changing the requested effort.
    /// Setting the current preference preserves its original spelling.
    pub fn set_reasoning_summary(&mut self, display: ReasoningDisplay) {
        let reasoning = self.reasoning.get_or_insert_default();
        if reasoning.summary() != Some(display) {
            reasoning.summary = Some(display.into());
        }
    }

    /// Returns the recognized tool choice, if any.
    #[must_use]
    pub fn tool_choice(&self) -> Option<&ToolChoice> {
        self.tool_choice.as_ref().and_then(EnumToken::value)
    }

    /// Visits every content block, including nested tool-result content.
    pub fn visit_blocks_mut(&mut self, mut visitor: impl FnMut(crate::BlockMut<'_>)) {
        for message in &mut self.messages {
            for block in &mut message.content {
                block.visit_mut(crate::Traversal::IncludeFallbacks, &mut visitor);
            }
        }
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
    #[builder(default, into)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stop_sequences: Vec<String>,
    /// Deterministic generation seed where supported.
    pub seed: Option<i64>,
    /// Namespaced sampling extensions (including `mpx.wire.<protocol>`).
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// The broad shape of constrained model output.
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
