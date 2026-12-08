use bon::Builder;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::{ContentBlock, Extra, Message, Role, StreamEvent, Usage};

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
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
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
    /// A configured stop sequence ended generation.
    StopSequence,
    /// The provider reported a refusal or a content filter.
    Refusal(RefusalCause),
    /// A Responses turn ended incomplete for another reason.
    Incomplete,
    /// A provider value not yet modeled explicitly.
    Other(String),
}

#[derive(Deserialize)]
#[serde(
    remote = "StopReason",
    rename = "StopReason",
    rename_all = "snake_case"
)]
enum CurrentStopReason {
    EndTurn,
    MaxTokens,
    ToolUse,
    PauseTurn,
    StopSequence,
    Refusal(RefusalCause),
    Incomplete,
    Other(String),
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum LegacyStopReason {
    Refusal,
    ContentFilter,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum StoredStopReason {
    Current(#[serde(with = "CurrentStopReason")] StopReason),
    Legacy(LegacyStopReason),
}

impl<'de> Deserialize<'de> for StopReason {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        if !deserializer.is_human_readable() {
            return CurrentStopReason::deserialize(deserializer);
        }
        Ok(match StoredStopReason::deserialize(deserializer)? {
            StoredStopReason::Current(reason) => reason,
            StoredStopReason::Legacy(LegacyStopReason::Refusal) => {
                Self::Refusal(RefusalCause::Unspecified)
            }
            StoredStopReason::Legacy(LegacyStopReason::ContentFilter) => {
                Self::Refusal(RefusalCause::ContentFilter)
            }
        })
    }
}

/// Whether `content` is an uncounted reply with nothing but reasoning.
pub(crate) fn is_empty_reply(content: &[ContentBlock], usage: &Usage, stop: &StopReason) -> bool {
    let said_something = content.iter().any(|block| match block {
        ContentBlock::Text { text, .. } | ContentBlock::Refusal { text, .. } => !text.is_empty(),
        ContentBlock::Reasoning { .. } => false,
        _ => true,
    });
    matches!(
        stop,
        StopReason::EndTurn | StopReason::StopSequence | StopReason::ToolUse
    ) && !said_something
        && usage.visible_output_tokens() == 0
}

/// Whether `content` contains at least one client tool call.
pub(crate) fn has_tool_calls(content: &[ContentBlock]) -> bool {
    content
        .iter()
        .any(|block| block.tool_executor() == Some(crate::ToolExecutor::Client))
}

/// Reconciles a stop reason with whether the turn produced client tool calls.
///
/// A completed turn with calls stops for tool use, and a tool-use stop with
/// no calls is a completed turn: clients wait for results that never come
/// otherwise.
pub(crate) fn normalize_tool_stop_reason(reason: StopReason, has_tool_calls: bool) -> StopReason {
    match reason {
        StopReason::EndTurn if has_tool_calls => StopReason::ToolUse,
        StopReason::ToolUse if !has_tool_calls => StopReason::EndTurn,
        reason => reason,
    }
}

/// One provider safety rating associated with a response.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Builder, Serialize, Deserialize)]
pub struct SafetyRating {
    /// Provider safety category.
    #[builder(into)]
    pub category: String,
    /// Provider probability or severity label.
    #[builder(into)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probability: Option<String>,
    /// Whether this rating blocked output.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub blocked: bool,
    /// Unmodeled rating fields.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra: Option<Extra>,
}

/// A complete model response.
#[non_exhaustive]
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
    /// Ordered model output blocks.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub content: Vec<ContentBlock>,
    /// Token scores keyed by the position of the scored content block.
    #[builder(default)]
    #[serde(
        default,
        deserialize_with = "crate::logprobs::deserialize_by_block",
        skip_serializing_if = "BTreeMap::is_empty"
    )]
    pub logprobs: BTreeMap<usize, Vec<crate::TokenLogprob>>,
    /// Terminal generation reason.
    #[builder(default)]
    pub stop_reason: StopReason,
    /// Token accounting.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "crate::json::is_default")]
    pub usage: Usage,
    /// Provider safety ratings.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub safety: Vec<SafetyRating>,
    /// Unmodeled response fields.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra: Option<Extra>,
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
    pub fn visit_blocks_mut(&mut self, visitor: &mut impl FnMut(&mut ContentBlock)) {
        crate::request::visit_slice(&mut self.content, visitor);
    }

    /// Converts the response to an assistant message without losing blocks.
    ///
    /// The message keeps only the [`Extra::MESSAGE`] sub-object of the
    /// response's extra fields; the rest describe the response itself.
    #[must_use]
    pub fn to_message(&self) -> Message {
        let extra = self.extra.as_ref().and_then(|extra| {
            let fields = extra.sub_object(Extra::MESSAGE)?.clone();
            Extra::from_unknown(extra.protocol, fields)
        });
        Message {
            role: Role::Assistant,
            content: self.content.clone(),
            extra,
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
            stop_reason,
            usage,
            safety,
            extra,
        } = self;
        let mut events =
            Vec::with_capacity(content.len() * 3 + 4 + usize::from(opening_usage.is_some()));
        events.push(StreamEvent::MessageStart { id, model, extra });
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
        if !safety.is_empty() {
            events.push(StreamEvent::Safety { ratings: safety });
        }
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
        ContentBlock::Text { text, extra } => (
            ContentBlock::Text {
                text: String::new(),
                extra,
            },
            Some(crate::BlockDelta::Text(text)),
        ),
        ContentBlock::Reasoning {
            text,
            summary,
            seal,
            redacted,
            extra,
        } => (
            ContentBlock::Reasoning {
                text: String::new(),
                summary,
                seal,
                redacted,
                extra,
            },
            (!text.is_empty()).then_some(crate::BlockDelta::Reasoning(text)),
        ),
        ContentBlock::ToolCall {
            executor,
            id,
            name,
            arguments,
            seal,
            extra,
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
                extra,
            },
            Some(crate::BlockDelta::ToolArguments(arguments.into_string())),
        ),
        ContentBlock::Refusal { text, extra } => (
            ContentBlock::Refusal {
                text: String::new(),
                extra,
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
    /// An opaque payload owned by the caller for a passthrough route.
    Passthrough(Box<dyn std::any::Any + Send>),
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

#[cfg(test)]
mod tests {
    use super::{RefusalCause, StopReason};

    #[test]
    fn legacy_refusals_round_trip_in_the_current_format() {
        for (legacy, cause, current) in [
            (
                r#""refusal""#,
                RefusalCause::Unspecified,
                r#"{"refusal":"unspecified"}"#,
            ),
            (
                r#""content_filter""#,
                RefusalCause::ContentFilter,
                r#"{"refusal":"content_filter"}"#,
            ),
        ] {
            let reason: StopReason = serde_json::from_str(legacy).unwrap();
            assert_eq!(reason, StopReason::Refusal(cause));
            assert_eq!(serde_json::to_string(&reason).unwrap(), current);
            assert_eq!(serde_json::from_str::<StopReason>(current).unwrap(), reason);
        }
    }
}
