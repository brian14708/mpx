//! Model-level wire defaults and route-level feature support manifests.

use bon::Builder;

use crate::{
    ContentBlock, Error, ModelRequest, OutputFormatKind, Protocol, ReasoningEffort, Result, Tool,
};

/// Ordered reasoning effort levels from lowest to highest.
const EFFORT_ORDER: [ReasoningEffort; 7] = [
    ReasoningEffort::Off,
    ReasoningEffort::Minimal,
    ReasoningEffort::Low,
    ReasoningEffort::Medium,
    ReasoningEffort::High,
    ReasoningEffort::XHigh,
    ReasoningEffort::Max,
];

/// Compact set of [`ReasoningEffort`] levels a model accepts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct ReasoningEfforts(u8);

impl ReasoningEfforts {
    /// Empty set, indicating no model-specific effort restrictions are configured.
    pub const EMPTY: Self = Self(0);

    /// Collects the recognized effort levels from a provider's metadata.
    #[must_use]
    pub fn from_provider_labels<'a>(labels: impl IntoIterator<Item = &'a str>) -> Self {
        labels
            .into_iter()
            .filter_map(|label| {
                if label.trim().eq_ignore_ascii_case("light") {
                    Some(ReasoningEffort::Low)
                } else {
                    crate::reasoning::known_provider_effort(label)
                }
            })
            .collect()
    }

    const fn bit(effort: ReasoningEffort) -> u8 {
        match effort {
            ReasoningEffort::Off => 1 << 0,
            ReasoningEffort::Minimal => 1 << 1,
            ReasoningEffort::Low => 1 << 2,
            ReasoningEffort::Medium => 1 << 3,
            ReasoningEffort::High => 1 << 4,
            ReasoningEffort::XHigh => 1 << 5,
            ReasoningEffort::Max => 1 << 6,
        }
    }

    const fn rank(effort: ReasoningEffort) -> usize {
        match effort {
            ReasoningEffort::Off => 0,
            ReasoningEffort::Minimal => 1,
            ReasoningEffort::Low => 2,
            ReasoningEffort::Medium => 3,
            ReasoningEffort::High => 4,
            ReasoningEffort::XHigh => 5,
            ReasoningEffort::Max => 6,
        }
    }

    /// Returns whether no effort levels are recorded.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns whether `effort` is in the set.
    #[must_use]
    pub const fn contains(self, effort: ReasoningEffort) -> bool {
        self.0 & Self::bit(effort) != 0
    }

    /// Returns a copy of the set with `effort` included.
    #[must_use]
    pub const fn with(self, effort: ReasoningEffort) -> Self {
        Self(self.0 | Self::bit(effort))
    }

    /// Adds `effort` to the set.
    pub const fn insert(&mut self, effort: ReasoningEffort) {
        self.0 |= Self::bit(effort);
    }

    /// Returns the supported effort nearest `want` in ascending effort order.
    ///
    /// Ties choose the higher effort. [`ReasoningEffort::Off`] is returned only
    /// when `want` itself is `Off` and `Off` is supported. Returns `None` when
    /// the set is empty or contains no matching effort.
    #[must_use]
    pub fn nearest(self, want: ReasoningEffort) -> Option<ReasoningEffort> {
        if self.is_empty() {
            return None;
        }
        if self.contains(want) {
            return Some(want);
        }
        let target = Self::rank(want);
        let mut best: Option<(usize, usize, ReasoningEffort)> = None;
        for candidate in EFFORT_ORDER {
            if candidate == ReasoningEffort::Off || !self.contains(candidate) {
                continue;
            }
            let rank = Self::rank(candidate);
            let distance = rank.abs_diff(target);
            let better = match best {
                None => true,
                Some((best_dist, best_rank, _)) => {
                    distance < best_dist || (distance == best_dist && rank > best_rank)
                }
            };
            if better {
                best = Some((distance, rank, candidate));
            }
        }
        best.map(|(_, _, effort)| effort)
    }
}

impl FromIterator<ReasoningEffort> for ReasoningEfforts {
    fn from_iter<T: IntoIterator<Item = ReasoningEffort>>(iter: T) -> Self {
        let mut set = Self::EMPTY;
        for effort in iter {
            set.insert(effort);
        }
        set
    }
}

/// Wire capabilities for a selected model on one protocol.
///
/// Attach the destination profile through
/// [`crate::RequestContext::set_model_capabilities`] after routing.
/// Use [`RouteCapabilities`] for end-to-end feature support.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct ModelCapabilities {
    protocol: Protocol,
    /// Whether the destination accepts sampling controls (`temperature`, `top_p`, `top_k`).
    pub sampling: bool,
    /// Default output limit when a request protocol requires one and the client omits it.
    pub default_max_output_tokens: u32,
    /// Supported reasoning effort levels for the model, when known.
    ///
    /// When empty, codecs fall back to protocol-level effort handling.
    pub reasoning_efforts: ReasoningEfforts,
}

impl ModelCapabilities {
    /// Returns protocol-level defaults without model-name specialization.
    ///
    /// Anthropic Messages uses 64,000 as the default output-token budget.
    #[must_use]
    pub const fn for_protocol(protocol: Protocol) -> Self {
        let default_max_output_tokens = match protocol {
            Protocol::Messages => 64_000,
            _ => 8192,
        };
        Self {
            protocol,
            sampling: true,
            default_max_output_tokens,
            reasoning_efforts: ReasoningEfforts::EMPTY,
        }
    }

    /// Returns the protocol this profile configures.
    #[must_use]
    pub const fn protocol(&self) -> Protocol {
        self.protocol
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
/// Supply the manifest using [`crate::RequestContext::set_route_capabilities`]
/// after routing. Omitted features are unsupported when a manifest is present.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder)]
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

impl RouteCapabilities {
    pub(crate) fn validate(&self, request: &ModelRequest, protocol: Protocol) -> Result<()> {
        let check = |path: &str, requested, supported: bool| {
            if requested && !supported {
                Err(Error::InvalidRequest {
                    protocol: Some(protocol),
                    message: format!("{path} is unsupported on the selected route"),
                })
            } else {
                Ok(())
            }
        };
        check("stream", request.stream, self.streaming)?;
        check("reasoning", request.reasoning.is_some(), self.reasoning)?;
        check(
            "continuation",
            request.continuation.is_some(),
            self.continuation,
        )?;
        if let Some(format) = &request.output_format {
            if format.strict == Some(true) {
                check("output_format.strict", true, self.strict_output)?;
                if !format.kind.is(OutputFormatKind::JsonSchema) || format.schema.is_none() {
                    return Err(Error::InvalidRequest {
                        protocol: Some(protocol),
                        message: "output_format.strict requires a JSON schema".to_owned(),
                    });
                }
            } else {
                check(
                    "output_format",
                    !format.kind.is(OutputFormatKind::Text),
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
        for block in request.messages.iter().flat_map(|message| &message.content) {
            self.validate_block(block, &check)?;
        }
        Ok(())
    }

    fn validate_block(
        &self,
        block: &ContentBlock,
        check: &impl Fn(&str, bool, bool) -> Result<()>,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_effort_snaps_with_ties_up_and_preserves_off_only_when_requested() {
        assert_eq!(ReasoningEfforts::EMPTY.nearest(ReasoningEffort::High), None);

        let lmhx = ReasoningEfforts::EMPTY
            .with(ReasoningEffort::Low)
            .with(ReasoningEffort::Medium)
            .with(ReasoningEffort::High)
            .with(ReasoningEffort::XHigh);
        assert_eq!(
            lmhx.nearest(ReasoningEffort::Off),
            Some(ReasoningEffort::Low)
        );
        assert_eq!(
            lmhx.nearest(ReasoningEffort::Minimal),
            Some(ReasoningEffort::Low)
        );
        assert_eq!(
            lmhx.nearest(ReasoningEffort::Medium),
            Some(ReasoningEffort::Medium)
        );
        assert_eq!(
            lmhx.nearest(ReasoningEffort::Max),
            Some(ReasoningEffort::XHigh)
        );

        // Tie between Low and High goes up to High.
        let lh = ReasoningEfforts::EMPTY
            .with(ReasoningEffort::Low)
            .with(ReasoningEffort::High);
        assert_eq!(
            lh.nearest(ReasoningEffort::Medium),
            Some(ReasoningEffort::High)
        );

        // Off is returned only when Off itself is requested and supported.
        let with_off = ReasoningEfforts::EMPTY
            .with(ReasoningEffort::Off)
            .with(ReasoningEffort::Low)
            .with(ReasoningEffort::High);
        assert_eq!(
            with_off.nearest(ReasoningEffort::Off),
            Some(ReasoningEffort::Off)
        );
        assert_eq!(
            with_off.nearest(ReasoningEffort::Minimal),
            Some(ReasoningEffort::Low)
        );
    }

    #[test]
    fn model_capabilities_apply_only_to_their_protocol() {
        let mut profile = ModelCapabilities::for_protocol(Protocol::Messages);
        profile.sampling = false;
        profile.default_max_output_tokens = 4096;
        let cx = crate::CodecContext::default().with_model_capabilities(profile);
        assert_eq!(cx.model_capabilities(Protocol::Messages), profile);
        assert_eq!(
            cx.model_capabilities(Protocol::Responses),
            ModelCapabilities::for_protocol(Protocol::Responses),
        );
    }
}
