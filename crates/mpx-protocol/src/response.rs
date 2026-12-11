use crate::{
    ContentBlock, EnumToken, Extensions, Message, Role, ServiceTier, StreamEvent, Usage,
};
use bon::Builder;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// A cited source or grounding reference attached to model output.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct Citation {
    /// RFC 3986 URI (web URL, file URI, or document URI).
    #[builder(into)]
    pub uri: Option<String>,
    /// Page title, document title, or filename.
    #[builder(into)]
    pub title: Option<String>,
    /// Quoted excerpt from the cited source.
    #[builder(into)]
    pub cited_text: Option<String>,
    /// Namespaced provider-specific span offsets, page numbers, or scores.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// The cause reported for a refusal stop.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RefusalCause {
    /// The provider reported that a content filter blocked input or stopped generation.
    ContentFilter,
    /// The provider reported a refusal without specifying a cause.
    Unspecified,
}

/// Why model generation stopped.
#[non_exhaustive]
#[derive(
    Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, strum::IntoStaticStr,
)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
pub enum StopReason {
    /// The model completed its turn.
    #[default]
    EndTurn,
    /// The configured output-token limit was reached.
    MaxTokens,
    /// At least one client tool call requires a result.
    ToolUse,
    /// A provider-hosted tool paused the turn.
    PauseTurn,
    /// The provider requires another request to continue generation.
    RequiresContinuation,
    /// A configured stop sequence ended generation.
    StopSequence,
    /// The provider reported a refusal or a content filter.
    Refusal(RefusalCause),
    /// A Responses turn ended incomplete for another reason.
    Incomplete,
}

/// Whether `content` is an uncounted reply with nothing but reasoning.
pub(crate) fn is_empty_reply(
    content: &[ContentBlock],
    usage: &Usage,
    stop: &EnumToken<StopReason>,
) -> bool {
    let said_something = content.iter().any(|block| match block {
        ContentBlock::Text { text, .. } | ContentBlock::Refusal { text, .. } => !text.is_empty(),
        ContentBlock::Reasoning { .. } => false,
        _ => true,
    });
    matches!(
        stop.value(),
        Some(StopReason::EndTurn | StopReason::StopSequence | StopReason::ToolUse)
    ) && !said_something
        && usage.visible_output_tokens() == 0
}

/// Whether `content` contains at least one client tool call.
pub(crate) fn has_tool_calls(content: &[ContentBlock]) -> bool {
    content
        .iter()
        .any(|block| block.tool_executor() == Some(crate::ToolExecutor::Client))
}

pub(crate) fn inferred_stop_reason(has_tool_calls: bool) -> EnumToken<StopReason> {
    if has_tool_calls {
        StopReason::ToolUse.into()
    } else {
        StopReason::EndTurn.into()
    }
}

/// Reconciles a stop reason with whether the turn produced client tool calls.
///
/// A completed turn with calls stops for tool use, and a tool-use stop with
/// no calls is a completed turn: clients wait for results that never come
/// otherwise.
pub(crate) fn normalize_tool_stop_reason(
    reason: EnumToken<StopReason>,
    has_tool_calls: bool,
) -> EnumToken<StopReason> {
    match reason.value() {
        Some(StopReason::EndTurn) if has_tool_calls => reason.with_value(StopReason::ToolUse),
        Some(StopReason::ToolUse) if !has_tool_calls => reason.with_value(StopReason::EndTurn),
        _ => reason,
    }
}

/// A complete model response.
#[serde_with::serde_as]
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Builder, Serialize, Deserialize)]
pub struct ModelResponse {
    /// Provider response identifier.
    #[builder(into)]
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub id: String,
    /// Model that generated the response.
    #[builder(into)]
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub model: String,
    /// Processing tier actually used by the provider, when reported.
    #[builder(into)]
    pub service_tier: Option<EnumToken<ServiceTier>>,
    /// Ordered model output blocks.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub content: Vec<ContentBlock>,
    /// Token scores keyed by the position of the scored content block.
    #[builder(default)]
    #[serde_as(as = "BTreeMap<serde_with::DisplayFromStr, _>")]
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub logprobs: BTreeMap<usize, Vec<crate::TokenLogprob>>,
    /// Cited sources or grounding references returned with this response.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub citations: Vec<Citation>,
    /// Prompt token IDs when supplied by an inference engine or harness.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prompt_token_ids: Vec<u32>,
    /// Completion token IDs when supplied by an inference engine or harness.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub completion_token_ids: Vec<u32>,
    /// Terminal generation reason.
    #[builder(default, into)]
    pub stop_reason: EnumToken<StopReason>,
    /// Token accounting.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "crate::json::is_default")]
    pub usage: Usage,
    /// Origin wire protocol, when decoded from wire.
    pub protocol: Option<crate::Protocol>,
    /// Reverse-DNS/URI-namespaced extensions (including `mpx.wire.<protocol>`).
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

impl ModelResponse {
    /// Returns whether the model finished its turn without saying anything.
    ///
    /// True when the turn ended normally (`EndTurn`, `StopSequence`, or
    /// `ToolUse`) with no visible text, refusal, tool call, or other output
    /// block — reasoning alone does not count — and no counted visible output
    /// tokens. A provider that counted output tokens it never sent still
    /// replied, so this reports only empty replies that are also uncounted:
    /// a Gemini `STOP` with no parts or only thoughts, or a relay's
    /// usage-only reply. Retry middleware can ask again for such a reply.
    #[must_use]
    pub fn is_empty_reply(&self) -> bool {
        is_empty_reply(&self.content, &self.usage, &self.stop_reason)
    }

    /// Visits every content block, including nested tool-result content.
    pub fn visit_blocks_mut(&mut self, mut visitor: impl FnMut(&mut ContentBlock)) {
        crate::request::visit_slice(&mut self.content, &mut visitor);
    }

    /// Returns the generation speed when the provider reports it alongside usage.
    #[must_use]
    pub fn reported_speed(&self) -> Option<&str> {
        self.usage.reported_speed()
    }

    /// Converts the response to an assistant message without losing blocks.
    ///
    /// The message keeps only the `message` sub-object from each `mpx.wire.*`
    /// namespace; the rest describe the response itself.
    #[must_use]
    pub fn to_message(&self) -> Message {
        Message {
            role: Role::Assistant.into(),
            content: self.content.clone(),
            protocol: self.protocol,
            extensions: self.extensions.extract_wire_message(),
        }
    }

    /// Expands a complete response into model stream events.
    ///
    /// Block indices are local to this response. Encoders renumber them for
    /// the client and emit usage and stop only after every block is closed.
    #[must_use]
    pub fn to_stream_events(&self) -> Vec<StreamEvent> {
        self.clone().into_stream_events()
    }

    /// Like [`Self::to_stream_events`], but moves block text into the deltas.
    #[must_use]
    pub fn into_stream_events(self) -> Vec<StreamEvent> {
        self.into_stream_events_with_opening_usage(None)
    }

    pub(crate) fn into_stream_events_with_opening_usage(
        self,
        opening_usage: Option<Usage>,
    ) -> Vec<StreamEvent> {
        let Self {
            id,
            model,
            service_tier,
            content,
            mut logprobs,
            citations: _,
            prompt_token_ids: _,
            completion_token_ids: _,
            stop_reason,
            usage,
            protocol,
            extensions,
        } = self;
        let mut events =
            Vec::with_capacity(content.len() * 3 + 4 + usize::from(opening_usage.is_some()));
        events.push(StreamEvent::MessageStart {
            id,
            model,
            protocol,
            extensions,
        });
        if let Some(usage) = opening_usage {
            events.push(StreamEvent::UsageUpdate { usage });
        }
        if service_tier.is_some() {
            events.push(StreamEvent::ServiceTier { service_tier });
        }
        for (position, block) in content.into_iter().enumerate() {
            let index = u32::try_from(position).unwrap_or(u32::MAX);
            let (start, delta) = into_stream_block(block);
            events.push(StreamEvent::BlockStart {
                index,
                block: start,
            });
            if let Some(mut delta) = delta {
                if let Some(scores) = logprobs
                    .remove(&position)
                    .filter(|scores| !scores.is_empty())
                {
                    delta = delta.with_scores(scores);
                }
                events.push(StreamEvent::BlockDelta { index, delta });
            }
            events.push(StreamEvent::BlockStop { index });
        }
        events.push(StreamEvent::Usage { usage });
        events.push(StreamEvent::MessageStop { stop_reason });
        events
    }
}

pub(crate) fn stream_block(block: &ContentBlock) -> (ContentBlock, Option<crate::BlockDelta>) {
    into_stream_block(block.clone())
}

/// Splits a complete block into an empty start block and the delta that fills it.
pub(crate) fn into_stream_block(block: ContentBlock) -> (ContentBlock, Option<crate::BlockDelta>) {
    match block {
        ContentBlock::Text { text, extensions } => (
            ContentBlock::Text {
                text: String::new(),
                extensions,
            },
            Some(crate::BlockDelta::Text(text)),
        ),
        ContentBlock::Reasoning {
            text,
            summary,
            seal,
            redacted,
            extensions,
        } => (
            ContentBlock::Reasoning {
                text: String::new(),
                summary,
                seal,
                redacted,
                extensions,
            },
            (!text.is_empty()).then_some(crate::BlockDelta::Reasoning(text)),
        ),
        ContentBlock::ToolCall {
            executor,
            id,
            name,
            arguments,
            seal,
            extensions,
        } => (
            ContentBlock::ToolCall {
                executor,
                id,
                name,
                arguments: if arguments.is_text() {
                    crate::ToolArguments::text("")
                } else {
                    crate::ToolArguments::default()
                },
                seal,
                extensions,
            },
            Some(crate::BlockDelta::ToolArguments(arguments.into_string())),
        ),
        ContentBlock::Refusal { text, extensions } => (
            ContentBlock::Refusal {
                text: String::new(),
                extensions,
            },
            Some(crate::BlockDelta::Refusal(text)),
        ),
        other => (other, None),
    }
}

/// The body of a decoded upstream response.
#[derive(Debug)]
#[non_exhaustive]
pub enum ModelResponseBody {
    /// A complete JSON response.
    Complete(ModelResponse),
    /// A normalized streaming response.
    Stream(crate::EventStream),
    /// Count of input tokens for the effective prompt.
    TokenCount(TokenCount),
    /// A non-success API response, preserved as data for retry middleware.
    Error(crate::ApiError),
}

/// An upstream token count or a local approximation of one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenCount {
    /// Count reported by a native upstream counting endpoint.
    Exact(u64),
    /// Count produced by the translator's local estimator.
    Estimated(u64),
}

impl TokenCount {
    /// Returns the numeric count used in provider HTTP responses.
    #[must_use]
    pub const fn value(self) -> u64 {
        match self {
            Self::Exact(count) | Self::Estimated(count) => count,
        }
    }
}
