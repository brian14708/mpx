//! Model-level wire defaults and route-level feature support manifests.

use bon::Builder;

use crate::{Block, ModelRequest, OutputFormatKind, Protocol, Tool};

mod effort;
pub use effort::{EffortDialect, ReasoningEfforts};

/// How the requested model relates to the selected upstream model.
///
/// Matching a provider, protocol, or model family alone does not establish equivalence.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ModelMatch {
    /// Equivalence is unverified. Apply the destination's restrictions even
    /// when the providers use identical wire IDs.
    #[default]
    Unknown,
    /// Both model IDs refer to the same logical model.
    Equivalent,
    /// The selected model differs from the requested one.
    Different,
}

/// Wire capabilities for a selected model on one protocol.
///
/// Attach the destination profile through
/// `mpx_codec::RequestContext::set_model_capabilities` after routing.
/// Use [`RouteCapabilities`] for end-to-end feature support.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ModelCapabilities {
    protocol: Protocol,
    /// The catalog's comparison of the original model and the routed model.
    pub model_match: ModelMatch,
    /// Whether the destination accepts sampling controls (`temperature`, `top_p`, `top_k`).
    pub sampling: bool,
    /// Default output limit when a request protocol requires one and the client omits it.
    pub default_max_output_tokens: u32,
    /// Advertised ceiling for generated tokens. Unknown limits are left unset.
    pub max_output_tokens: Option<u32>,
    /// Advertised reasoning effort levels and model-specific wire labels.
    ///
    /// Advertised efforts apply even to an equivalent model on the same protocol.
    /// [`ReasoningEfforts::UNSPECIFIED`] leaves level selection to the protocol.
    /// [`ReasoningEfforts::EMPTY`] means the model advertises no recognized
    /// level. Tokens with a supplied spelling override the protocol's default
    /// label, while custom-only tokens have no shared level and are forwarded
    /// only when explicitly requested.
    pub reasoning_efforts: ReasoningEfforts,
}

impl ModelCapabilities {
    /// Returns protocol-level defaults without model-name specialization.
    ///
    /// Anthropic Messages uses 64,000 as the default output-token budget.
    #[must_use]
    pub const fn for_protocol(protocol: Protocol) -> Self {
        Self {
            protocol,
            model_match: ModelMatch::Unknown,
            sampling: true,
            default_max_output_tokens: if matches!(protocol, Protocol::Messages) {
                64_000
            } else {
                8192
            },
            max_output_tokens: None,
            reasoning_efforts: ReasoningEfforts::UNSPECIFIED,
        }
    }

    /// Returns the protocol this profile configures.
    #[must_use]
    pub const fn protocol(&self) -> Protocol {
        self.protocol
    }

    /// Caps a requested output budget when routing to a different model.
    #[must_use]
    pub fn limit_output(&self, requested: u32) -> u32 {
        if self.preserves_controls() {
            return requested;
        }
        self.max_output_tokens
            .map_or(requested, |limit| requested.min(limit))
    }

    /// Whether to forward sampling controls that the destination protocol can express.
    #[must_use]
    pub const fn allows_sampling(&self) -> bool {
        self.sampling || self.preserves_controls()
    }

    /// Whether to preserve explicit sampling and output limits for the same model.
    /// Advertised reasoning efforts apply independently of model identity.
    #[must_use]
    pub const fn preserves_controls(&self) -> bool {
        matches!(self.model_match, ModelMatch::Equivalent)
    }
}

/// How a selected route can count input tokens.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TokenCountMode {
    /// Forward the count request to the provider's native counting endpoint.
    Native,
    /// Estimate the count locally when the transcoder's policy allows it.
    Estimate,
    /// Reject token count requests on this route.
    #[default]
    Unsupported,
}

/// Feature manifest for a selected model and provider route.
///
/// Supply the manifest using `RequestContext::set_route_capabilities`
/// after routing. Omitted features are unsupported when a manifest is present.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "each flag represents an independent route capability"
)]
pub struct RouteCapabilities {
    /// Streaming response output.
    #[builder(default)]
    pub streaming: bool,
    /// Function tools and call history.
    #[builder(default)]
    pub function_tools: bool,
    /// Provider-hosted tools.
    #[builder(default)]
    pub hosted_tools: bool,
    /// Reasoning controls and history.
    #[builder(default)]
    pub reasoning: bool,
    /// Image input.
    #[builder(default)]
    pub images: bool,
    /// Audio input.
    #[builder(default)]
    pub audio: bool,
    /// File and video input.
    #[builder(default)]
    pub files: bool,
    /// Structured output without a strict schema guarantee.
    #[builder(default)]
    pub structured_output: bool,
    /// Structured output with exact schema adherence.
    #[builder(default)]
    pub strict_output: bool,
    /// Provider-side continuation by response ID.
    #[builder(default)]
    pub continuation: bool,
    /// Native counting, local estimation, or no counting support.
    #[builder(default)]
    pub token_count: TokenCountMode,
}

/// A request requires a capability the selected route lacks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("{} is unsupported on the selected route", self.path())]
pub enum UnsupportedFeature {
    /// Streamed replies.
    Streaming,
    /// Function declarations, calls, or results.
    FunctionTools,
    /// Provider-hosted tools.
    HostedTools,
    /// Reasoning controls or history.
    Reasoning,
    /// Input images.
    Images,
    /// Input audio.
    Audio,
    /// Input files or video.
    Files,
    /// Structured output without strict schema adherence.
    StructuredOutput,
    /// Strict schema adherence.
    StrictOutput,
    /// Server-side continuation.
    Continuation,
}

impl UnsupportedFeature {
    /// Model request field responsible for the failure.
    #[must_use]
    pub const fn path(self) -> &'static str {
        match self {
            Self::Streaming => "stream",
            Self::FunctionTools => "tools",
            Self::HostedTools => "tools.hosted",
            Self::Reasoning => "reasoning",
            Self::Images => "messages.image",
            Self::Audio => "messages.audio",
            Self::Files => "messages.file",
            Self::StructuredOutput => "output_format",
            Self::StrictOutput => "output_format.strict",
            Self::Continuation => "previous_response_id",
        }
    }
}

impl RouteCapabilities {
    /// Checks a request against the capabilities of this route.
    ///
    /// # Errors
    /// Returns the first feature the route cannot provide.
    pub fn validate(&self, request: &ModelRequest) -> Result<(), UnsupportedFeature> {
        if request.stream && !self.streaming {
            return Err(UnsupportedFeature::Streaming);
        }
        if request.reasoning.is_some() && !self.reasoning {
            return Err(UnsupportedFeature::Reasoning);
        }
        if request.previous_response_id.is_some() && !self.continuation {
            return Err(UnsupportedFeature::Continuation);
        }
        if let Some(format) = &request.output_format {
            if format.strict == Some(true) {
                if !self.strict_output {
                    return Err(UnsupportedFeature::StrictOutput);
                }
            } else if !format.kind.is(OutputFormatKind::Text) && !self.structured_output {
                return Err(UnsupportedFeature::StructuredOutput);
            }
        }
        for tool in &request.tools {
            self.validate_tool(matches!(tool, Tool::Hosted { .. }))?;
        }
        for block in request.messages.iter().flat_map(|message| &message.content) {
            self.validate_block(block)?;
        }
        Ok(())
    }

    const fn validate_tool(&self, hosted: bool) -> Result<(), UnsupportedFeature> {
        match hosted {
            true if !self.hosted_tools => Err(UnsupportedFeature::HostedTools),
            false if !self.function_tools => Err(UnsupportedFeature::FunctionTools),
            _ => Ok(()),
        }
    }

    fn validate_block(&self, block: &Block) -> Result<(), UnsupportedFeature> {
        match block {
            Block::ToolCall(call) => {
                self.validate_tool(call.executor == crate::ToolExecutor::Provider)
            }
            Block::ToolResult(result) => {
                self.validate_tool(false)?;
                for block in result.output.blocks() {
                    self.validate_block(block)?;
                }
                Ok(())
            }
            Block::Reasoning(_) if !self.reasoning => Err(UnsupportedFeature::Reasoning),
            Block::Image(_) if !self.images => Err(UnsupportedFeature::Images),
            Block::Audio(_) if !self.audio => Err(UnsupportedFeature::Audio),
            Block::File(_) if !self.files => Err(UnsupportedFeature::Files),
            _ => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_validation_reports_typed_features_in_request_order() {
        let request = ModelRequest::builder()
            .model("m")
            .stream(true)
            .messages([crate::Message::new(
                crate::Role::Assistant,
                [Block::tool_call("call", "lookup", "{}")],
            )])
            .build();
        let mut route = RouteCapabilities::default();
        assert_eq!(route.validate(&request), Err(UnsupportedFeature::Streaming));
        route.streaming = true;
        let missing = route.validate(&request).unwrap_err();
        assert_eq!(missing, UnsupportedFeature::FunctionTools);
        assert_eq!(missing.path(), "tools");
        route.function_tools = true;
        assert_eq!(route.validate(&request), Ok(()));
    }
}
