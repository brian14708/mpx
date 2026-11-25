use bon::Builder;

use crate::{
    AssistantPrefill, ContentBlock, Error, ModelRequest, OutputFormatKind, Protocol, Result, Tool,
};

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
/// Supply the manifest as an HTTP request extension after selecting the
/// route. Omitted features are unsupported when a manifest is present.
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
        check("tools", request.tool_choice.is_some(), self.function_tools)?;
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
