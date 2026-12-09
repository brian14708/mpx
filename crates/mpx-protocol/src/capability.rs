use bon::Builder;

use crate::{
    AssistantPrefill, ContentBlock, Error, ModelRequest, OutputFormatKind, Protocol,
    ReasoningEffort, Result, Tool, gemini::ThinkingLevel,
};

/// Reasoning effort labels accepted by the selected destination.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ReasoningLevels {
    /// Use the ordinary labels for this protocol.
    #[default]
    Default,
    /// Claude Opus and Sonnet 4.6 use `max` in place of `xhigh`.
    ClaudeMax,
    /// Gemini accepts low and high.
    Gemini,
    /// Gemini accepts low, medium, and high.
    GeminiMedium,
    /// Gemini also accepts medium and xhigh.
    GeminiExtended,
    /// Gemini Flash also accepts minimal and medium.
    GeminiFlash,
    /// Gemini Flash also accepts minimal, medium, and xhigh.
    GeminiFlashExtended,
}

/// Wire capabilities for a selected model on one protocol.
///
/// Attach a profile as an HTTP request extension after routing to override
/// model-name defaults, including for provider-specific aliases. The translator
/// resolves the profile against the destination protocol and final model ID.
/// Use [`RouteCapabilities`] for end-to-end feature support.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct ModelCapabilities {
    protocol: Protocol,
    /// Reasoning effort labels accepted by the destination.
    pub reasoning_levels: ReasoningLevels,
    /// Whether the destination accepts sampling controls.
    pub sampling: bool,
    /// Whether Messages accepts system or developer turns inside `messages`.
    ///
    /// The built-in Messages model policy sets this for the Anthropic model
    /// versions that accept mid-conversation instruction turns.
    pub mid_conversation_system_messages: bool,
    /// Default output limit when a Messages request omits its required limit.
    pub default_max_output_tokens: u32,
}

impl ModelCapabilities {
    /// Returns the built-in defaults for a destination protocol and model ID.
    #[must_use]
    pub fn for_model(protocol: Protocol, model: &str) -> Self {
        let mut profile = Self {
            protocol,
            reasoning_levels: ReasoningLevels::default(),
            sampling: true,
            mid_conversation_system_messages: protocol == Protocol::Messages,
            default_max_output_tokens: 8192,
        };
        match protocol {
            Protocol::Messages => crate::anthropic_messages::configure_model(&mut profile, model),
            Protocol::GenerateContent | Protocol::Interactions => {
                profile.reasoning_levels = crate::gemini::model_reasoning_levels(model);
            }
            _ => {}
        }
        profile
    }

    /// Returns the protocol this profile configures.
    #[must_use]
    pub const fn protocol(&self) -> Protocol {
        self.protocol
    }
}

impl ReasoningLevels {
    pub(crate) const fn gemini_level(self, effort: &ReasoningEffort) -> ThinkingLevel {
        let flash = matches!(self, Self::GeminiFlash | Self::GeminiFlashExtended);
        let extended = matches!(self, Self::GeminiExtended | Self::GeminiFlashExtended);
        match effort {
            ReasoningEffort::Off | ReasoningEffort::Minimal if flash => ThinkingLevel::Minimal,
            ReasoningEffort::Off | ReasoningEffort::Minimal | ReasoningEffort::Low => {
                ThinkingLevel::Low
            }
            ReasoningEffort::Medium if flash || extended || matches!(self, Self::GeminiMedium) => {
                ThinkingLevel::Medium
            }
            ReasoningEffort::XHigh | ReasoningEffort::Max if extended => ThinkingLevel::XHigh,
            _ => ThinkingLevel::High,
        }
    }
}

/// How a selected route implements a model feature.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Support {
    /// The selected provider supports the feature directly.
    Native,
    /// The selected route supplies the feature through translation.
    Translated,
    /// The route cannot satisfy requests for this feature.
    #[default]
    Unsupported,
}

/// Feature manifest for a selected model and provider route.
///
/// Supply the manifest using [`crate::RequestContext::set_route_capabilities`]
/// after routing. Omitted features are unsupported when a manifest is present.
#[derive(Debug, Clone, Default, Builder)]
pub struct RouteCapabilities {
    /// Streaming response output.
    #[builder(default)]
    pub streaming: Support,
    /// Function tools and call history.
    #[builder(default)]
    pub function_tools: Support,
    /// Provider-hosted tools.
    #[builder(default)]
    pub hosted_tools: Support,
    /// Reasoning controls and history.
    #[builder(default)]
    pub reasoning: Support,
    /// Image input.
    #[builder(default)]
    pub images: Support,
    /// Audio input.
    #[builder(default)]
    pub audio: Support,
    /// File and video input.
    #[builder(default)]
    pub files: Support,
    /// Structured output without a strict schema guarantee.
    #[builder(default)]
    pub structured_output: Support,
    /// Structured output with exact schema adherence.
    #[builder(default)]
    pub strict_output: Support,
    /// Provider-side continuation by response ID.
    #[builder(default)]
    pub continuation: Support,
    /// Continuation from a final assistant answer supplied inline.
    #[builder(default)]
    pub assistant_prefill: Support,
    /// Continuation from a final assistant reasoning prefix supplied inline.
    #[builder(default)]
    pub reasoning_prefill: Support,
    /// Native counting, local estimation, or no counting support.
    #[builder(default)]
    pub token_count: Support,
}

impl RouteCapabilities {
    pub(crate) fn validate(&self, request: &ModelRequest, protocol: Protocol) -> Result<()> {
        let check = |path: &str, requested, support| {
            if requested && support == Support::Unsupported {
                Err(Error::InvalidRequest {
                    protocol,
                    message: format!("{path} is unsupported on the selected route"),
                })
            } else {
                Ok(())
            }
        };
        check("stream", request.stream, self.streaming)?;
        check("reasoning", request.reasoning.is_some(), self.reasoning)?;
        match request.assistant_prefill {
            Some(AssistantPrefill::Answer) => {
                check("assistant_prefill", true, self.assistant_prefill)?;
            }
            Some(AssistantPrefill::Reasoning) => {
                check("reasoning_prefill", true, self.reasoning_prefill)?;
            }
            None => {}
        }
        check(
            "continuation",
            request.continuation.is_some(),
            self.continuation,
        )?;
        if let Some(format) = &request.output_format {
            if format.strict == Some(true) {
                check("output_format.strict", true, self.strict_output)?;
                if format.kind != OutputFormatKind::JsonSchema || format.schema.is_none() {
                    return Err(Error::InvalidRequest {
                        protocol,
                        message: "output_format.strict requires a JSON schema".to_owned(),
                    });
                }
            } else {
                check(
                    "output_format",
                    format.kind != OutputFormatKind::Text,
                    self.structured_output,
                )?;
            }
        }
        for tool in &request.tools {
            if matches!(tool, Tool::Hosted { .. }) {
                check("tools.hosted", true, self.hosted_tools)?;
            } else {
                check("tools", true, self.function_tools)?;
            }
        }
        for block in request
            .instructions
            .iter()
            .chain(request.messages.iter().flat_map(|message| &message.content))
        {
            self.validate_block(block, &check)?;
        }
        Ok(())
    }

    fn validate_block(
        &self,
        block: &ContentBlock,
        check: &impl Fn(&str, bool, Support) -> Result<()>,
    ) -> Result<()> {
        match block {
            ContentBlock::ToolCall { .. }
                if block.tool_executor() == Some(crate::ToolExecutor::Provider) =>
            {
                check("tools.hosted", true, self.hosted_tools)
            }
            ContentBlock::ToolCall { .. } => check("tools", true, self.function_tools),
            ContentBlock::ToolResult { content, .. } => {
                check("tools", true, self.function_tools)?;
                for block in content {
                    self.validate_block(block, check)?;
                }
                Ok(())
            }
            ContentBlock::Reasoning { .. } => check("reasoning", true, self.reasoning),
            ContentBlock::Image { .. } => check("messages.image", true, self.images),
            ContentBlock::Audio { .. } => check("messages.audio", true, self.audio),
            ContentBlock::File { .. } => check("messages.file", true, self.files),
            _ => Ok(()),
        }
    }
}
