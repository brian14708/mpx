use crate::{
    Block, EnumToken, Extensions, Message, Protocol, Role, ServiceTier, StreamEvent, Usage,
};
use bon::Builder;
use serde::{Deserialize, Serialize};
use std::{borrow::Borrow, fmt};

/// A provider response identifier shared by replies, streams, and continuations.
/// An empty ID means the provider has not supplied one yet.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ResponseId(String);

impl ResponseId {
    /// Creates an identifier from provider text.
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    /// Returns whether the identifier is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Returns the identifier text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Consumes the identifier and returns its wire spelling.
    #[must_use]
    pub fn into_string(self) -> String {
        self.0
    }
}

impl PartialEq<str> for ResponseId {
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}

impl PartialEq<&str> for ResponseId {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

impl PartialEq<String> for ResponseId {
    fn eq(&self, other: &String) -> bool {
        self.as_str() == other.as_str()
    }
}

impl From<String> for ResponseId {
    fn from(value: String) -> Self {
        Self(value)
    }
}

impl From<&str> for ResponseId {
    fn from(value: &str) -> Self {
        Self(value.to_owned())
    }
}

impl AsRef<str> for ResponseId {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl Borrow<str> for ResponseId {
    fn borrow(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Display for ResponseId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

// The wire decoder consumes `choices`, so this slot can never collide with
// envelope extensions named `message` or `choice`.
const CHAT_CHOICES: &str = "choices";

/// Only the selected choice's message fields belong in conversation history.
fn response_message_extensions(extensions: &Extensions) -> Extensions {
    extensions
        .wire_object(Protocol::ChatCompletions, CHAT_CHOICES)
        .and_then(|choice| choice.get("message")?.as_object())
        .map_or_else(Extensions::new, |fields| {
            Extensions::from_wire(Protocol::ChatCompletions, fields.clone())
        })
}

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
    content: &[Block],
    usage: &Usage,
    stop: &EnumToken<StopReason>,
) -> bool {
    let said_something = content.iter().any(|block| match block {
        Block::Text(crate::TextBlock { text, .. })
        | Block::Refusal(crate::RefusalBlock { text, .. }) => !text.is_empty(),
        Block::Reasoning(_) => false,
        _ => true,
    });
    matches!(
        stop.value(),
        Some(StopReason::EndTurn | StopReason::StopSequence | StopReason::ToolUse)
    ) && !said_something
        && usage.visible_output_tokens() == 0
}

fn client_tool_calls(content: &[Block]) -> impl Iterator<Item = &crate::ToolCallBlock> {
    content
        .iter()
        .filter_map(Block::as_tool_call)
        .filter(|call| call.executor == crate::ToolExecutor::Client)
}

/// Model output in generation order, with usage and a stop reason.
///
/// Use [`Self::output_text`] for a plain-text answer and [`Self::into_message`]
/// to carry all content blocks into the next turn.
///
/// ```
/// use mpx_model::{Block, Message, ModelRequest, ModelResponse};
///
/// let mut request = ModelRequest::new("model", [Message::user("What is 6 × 7?")]);
/// let response = ModelResponse::builder()
///     .content([Block::reasoning("multiply"), Block::text("4"), Block::text("2")])
///     .build();
/// assert_eq!(response.output_text(), "42");
/// request.messages.push(response.into_message());
/// assert_eq!(request.messages[1].content.len(), 3);
/// ```
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Builder, Serialize, Deserialize)]
pub struct ModelResponse {
    /// Provider response identifier.
    #[builder(default, into)]
    #[serde(default, skip_serializing_if = "ResponseId::is_empty")]
    pub id: ResponseId,
    /// Model that generated the response.
    #[builder(default, into)]
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub model: String,
    /// Processing tier actually used by the provider, when reported.
    #[builder(into)]
    pub service_tier: Option<EnumToken<ServiceTier>>,
    /// Ordered model output blocks.
    #[builder(default, into)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub content: Vec<Block>,
    /// Cited sources or grounding references returned with this response.
    #[builder(default, into)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub citations: Vec<Citation>,
    /// Terminal generation reason.
    #[builder(default, into)]
    pub stop_reason: EnumToken<StopReason>,
    /// Token accounting.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "crate::json::is_default")]
    pub usage: Usage,
    /// Origin wire protocol, when decoded from wire.
    pub protocol: Option<Protocol>,
    /// Reverse-DNS/URI-namespaced extensions (including `mpx.wire.<protocol>`).
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

impl ModelResponse {
    /// Create a plain-text reply with no provider ID, usage, or metadata.
    /// Use [`Self::builder`] for mixed content or a provider-specific reply.
    #[must_use]
    pub fn text(text: impl Into<String>) -> Self {
        Self::builder().content([Block::text(text)]).build()
    }

    /// Append an owned payload or plain text to this response.
    pub fn push(&mut self, block: impl Into<Block>) {
        self.content.push(block.into());
    }

    /// Concatenate top-level [`Block::Text`] content in order, without separators.
    /// Reasoning, refusals, tool results and native fallbacks stay in [`Self::content`].
    #[must_use]
    pub fn output_text(&self) -> String {
        self.output_text_parts().collect()
    }

    /// Borrow the pieces of [`Self::output_text`] in order without allocating.
    pub fn output_text_parts(&self) -> impl Iterator<Item = &str> {
        self.content
            .iter()
            .filter_map(Block::as_text)
            .map(crate::TextBlock::text)
    }

    /// Borrow top-level calls for [`crate::ToolExecutor::Client`] in output order.
    /// Use [`crate::ToolCallBlock::result`] to preserve each call's ID.
    ///
    /// ```
    /// use mpx_model::{Block, Message, ModelRequest, ModelResponse, Role, ToolOutput};
    ///
    /// let mut request = ModelRequest::new("model", [Message::user("Weather in Oakland?")]);
    /// let response = ModelResponse::builder()
    ///     .content([Block::text("Checking."), Block::tool_call("t1", "weather", r#"{"city":"Oakland"}"#)])
    ///     .build();
    ///
    /// assert_eq!(response.output_text(), "Checking.");
    /// let call = response.client_tool_calls().next().unwrap();
    /// let result = call.result(ToolOutput::text("18 °C"));
    /// request.messages.push(response.into_message());
    /// request.messages.push(Message::new(Role::Tool, [Block::ToolResult(result)]));
    /// ```
    pub fn client_tool_calls(&self) -> impl Iterator<Item = &crate::ToolCallBlock> {
        client_tool_calls(&self.content)
    }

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
    pub fn visit_blocks_mut(&mut self, mut visitor: impl FnMut(crate::BlockMut<'_>)) {
        for block in &mut self.content {
            block.visit_mut(crate::Traversal::IncludeFallbacks, &mut visitor);
        }
    }

    /// Returns the generation speed when the provider reports it alongside usage.
    #[must_use]
    pub fn reported_speed(&self) -> Option<&str> {
        self.usage.reported_speed()
    }

    /// Copy this response into a history message. See [`Self::into_message`]
    /// to move the content instead.
    #[must_use]
    pub fn to_message(&self) -> Message {
        self.assistant_message(self.content.clone())
    }

    /// Move all response blocks into an assistant message for the next turn.
    ///
    /// Only fields from the assistant message itself follow it into history.
    /// Usage, stop reason and other response metadata stay out of history.
    #[must_use]
    pub fn into_message(mut self) -> Message {
        let content = std::mem::take(&mut self.content);
        self.assistant_message(content)
    }

    fn assistant_message(&self, content: Vec<Block>) -> Message {
        Message {
            role: Role::Assistant.into(),
            content,
            protocol: self.protocol,
            extensions: response_message_extensions(&self.extensions),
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

    /// Expands the response, optionally reporting partial usage at stream start.
    #[must_use]
    pub fn into_stream_events_with_opening_usage(
        self,
        opening_usage: Option<Usage>,
    ) -> Vec<StreamEvent> {
        let Self {
            id,
            model,
            service_tier,
            content,
            citations,
            stop_reason,
            usage,
            protocol,
            extensions,
        } = self;
        let mut events =
            Vec::with_capacity(content.len() * 3 + 6 + usize::from(opening_usage.is_some()));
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
            let (start, delta) = block.into_stream_block();
            events.push(StreamEvent::BlockStart {
                index,
                block: start,
            });
            if let Some(delta) = delta {
                events.push(StreamEvent::BlockDelta { index, delta });
            }
            events.push(StreamEvent::BlockStop { index });
        }
        if !citations.is_empty() {
            events.push(StreamEvent::Citations { citations });
        }
        events.push(StreamEvent::Usage { usage });
        events.push(StreamEvent::MessageStop { stop_reason });
        events
    }
}

impl Block {
    /// Split off a delta when the start block can stand on its own.
    #[must_use]
    pub fn into_stream_block(mut self) -> (Self, Option<crate::BlockDelta>) {
        use crate::BlockDelta;
        let delta = match &mut self {
            // A stored start must contain the text addressed by its spans.
            Self::Text(part) if part.annotations().iter().all(|a| a.span.is_none()) => {
                Some(BlockDelta::Text(std::mem::take(&mut part.text)))
            }
            Self::Reasoning(part) => part
                .edit_visible(|text, _| std::mem::take(text))
                .filter(|text| !text.is_empty())
                .map(BlockDelta::Reasoning),
            Self::ToolCall(call) => Some(BlockDelta::ToolArguments(std::mem::take(
                call.arguments.as_mut_string(),
            ))),
            Self::Refusal(part) => Some(BlockDelta::Refusal(std::mem::take(&mut part.text))),
            _ => None,
        };
        (self, delta)
    }
}

/// An upstream token count or a local approximation of one.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenCount {
    /// Count reported by a native upstream counting endpoint.
    Upstream(u64),
    /// Count produced by the transcoder's local estimator.
    Estimated(u64),
}

impl TokenCount {
    /// Returns the numeric count used in provider HTTP responses.
    #[must_use]
    pub const fn value(self) -> u64 {
        match self {
            Self::Upstream(count) | Self::Estimated(count) => count,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ApiError, ApiErrorKind, ToolCallBlock, ToolExecutor};

    #[test]
    fn borrowed_output_selects_visible_text_and_client_invocations() {
        let mut response = ModelResponse::text("first");
        response.push(Block::reasoning("private"));
        response.push(Block::tool_call("a", "lookup", "{}"));
        let mut hosted = ToolCallBlock::new("b", "search", "{}");
        hosted.executor = ToolExecutor::Provider;
        response.push(hosted);
        response.push(Block::native(
            Protocol::Messages,
            serde_json::json!({"type":"other"}),
            vec![Block::text("fallback")],
        ));
        response.push("last");

        assert_eq!(
            response.output_text_parts().collect::<Vec<_>>(),
            ["first", "last"]
        );
        assert_eq!(response.output_text(), "firstlast");
        let mut calls = response.client_tool_calls();
        assert_eq!(calls.next().unwrap().id.as_str(), "a");
        assert!(calls.next().is_none());
        assert_eq!(
            response
                .to_stream_events()
                .iter()
                .filter(|event| event.is_terminal())
                .count(),
            1
        );
        assert!(
            StreamEvent::Error {
                error: Box::new(ApiError::new(ApiErrorKind::Timeout, "timed out")),
            }
            .is_terminal()
        );
        assert!(!StreamEvent::Ping.is_terminal());
    }
}
