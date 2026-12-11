use std::collections::HashMap;

use crate::{
    ApiError, BlockDelta, ContentBlock, Extensions, ModelResponse, StopReason, StreamEvent, Usage,
};

/// Builds a complete response from normalized stream events.
///
/// The accumulator also supports continuation segments. Usage sums across
/// segments, non-zero reports overwrite within a segment, and the first text
/// block after a `MaxTokens` cut can continue the preceding block of that kind.
#[derive(Debug, Default, Clone)]
pub struct ResponseAccumulator {
    response: ModelResponse,
    completed_usage: Usage,
    blocks: HashMap<u32, BlockPosition>,
    continue_last_block: bool,
    error: Option<ApiError>,
    stopped: bool,
}

#[derive(Debug, Clone, Copy)]
struct BlockPosition {
    position: usize,
    complete_arguments: bool,
}

impl ResponseAccumulator {
    /// Creates an empty accumulator.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Applies one event.
    pub fn push(&mut self, event: StreamEvent) {
        match event {
            StreamEvent::MessageStart {
                id,
                model,
                protocol,
                extensions,
            } => {
                if !id.is_empty() {
                    self.response.id = id;
                }
                if !model.is_empty() {
                    self.response.model = model;
                }
                if protocol.is_some() {
                    self.response.protocol = protocol;
                }
                if !extensions.is_empty() {
                    self.response.extensions = extensions;
                }
            }
            StreamEvent::BlockStart { index, block } => self.start_block(index, block),
            StreamEvent::BlockDelta { index, delta } => self.apply_delta(index, delta),
            StreamEvent::BlockStop { .. } | StreamEvent::Ping => {}
            StreamEvent::Usage { usage } => self.response.usage = usage,
            StreamEvent::UsageUpdate { usage } => self.response.usage.apply_update(&usage),
            StreamEvent::ResponseId { id } => self.response.id = id,
            StreamEvent::ServiceTier { service_tier } => self.response.service_tier = service_tier,
            StreamEvent::ResponseMetadata { extensions } => {
                self.response.extensions.extend_from(extensions);
            }
            StreamEvent::MessageStop { stop_reason } => {
                self.response.stop_reason = stop_reason;
                self.stopped = true;
            }
            StreamEvent::Error { error } => self.error = Some(*error),
        }
    }

    /// Like [`Self::push`], but appends text deltas without copying the event.
    pub fn push_ref(&mut self, event: &StreamEvent) {
        if let StreamEvent::BlockDelta { index, delta } = event
            && self.append_text(*index, delta)
        {
            return;
        }
        self.push(event.clone());
    }

    /// Appends a text-like delta to its open block, returning whether it applied.
    fn append_text(&mut self, index: u32, delta: &BlockDelta) -> bool {
        let Some(BlockPosition {
            position,
            complete_arguments,
        }) = self.blocks.get(&index).copied()
        else {
            return false;
        };
        let Some(block) = self.response.content.get_mut(position) else {
            return false;
        };
        match (block, delta) {
            (ContentBlock::Text { text, .. }, BlockDelta::Text(value))
            | (ContentBlock::Refusal { text, .. }, BlockDelta::Refusal(value))
            | (ContentBlock::Reasoning { text, .. }, BlockDelta::Reasoning(value)) => {
                text.push_str(value);
                true
            }
            (ContentBlock::Reasoning { summary, .. }, BlockDelta::ReasoningSummary(value)) => {
                if let Some(last) = summary.last_mut() {
                    last.push_str(value);
                } else {
                    summary.push(value.clone());
                }
                true
            }
            (
                ContentBlock::Text { text, .. },
                BlockDelta::ScoredText {
                    text: value,
                    refusal: false,
                    logprobs,
                },
            )
            | (
                ContentBlock::Refusal { text, .. },
                BlockDelta::ScoredText {
                    text: value,
                    refusal: true,
                    logprobs,
                },
            ) => {
                text.push_str(value);
                self.response
                    .logprobs
                    .entry(position)
                    .or_default()
                    .extend(logprobs.iter().cloned());
                true
            }
            (ContentBlock::ToolCall { arguments, .. }, BlockDelta::ToolArguments(value))
                if !complete_arguments =>
            {
                if value.is_empty() {
                    return true;
                }
                let json_placeholder = !arguments.is_text() && arguments.as_str() == "{}";
                let arguments = arguments.as_mut_string();
                if json_placeholder {
                    arguments.clear();
                }
                arguments.push_str(value);
                true
            }
            _ => false,
        }
    }

    /// Starts another upstream segment after continuation.
    ///
    /// Existing content is retained. The next compatible block can merge into
    /// the final block if the previous segment stopped at `MaxTokens`.
    pub fn next_segment(&mut self) {
        self.completed_usage.add_segment(&self.response.usage);
        self.response.usage = Usage::default();
        self.response.service_tier = None;
        self.blocks.clear();
        self.stopped = false;
        self.continue_last_block = self.response.stop_reason.is(StopReason::MaxTokens);
    }

    /// Returns the first stream error, if one occurred.
    #[must_use]
    pub const fn error(&self) -> Option<&ApiError> {
        self.error.as_ref()
    }

    /// Reports a terminal event with no stream error for the current response.
    #[must_use]
    pub const fn is_complete(&self) -> bool {
        self.stopped && self.error.is_none()
    }

    /// Returns whether the stream so far is a complete but empty reply.
    ///
    /// See [`ModelResponse::is_empty_reply`]; usage sums across segments.
    #[must_use]
    pub fn is_empty_reply(&self) -> bool {
        let mut usage = self.completed_usage.clone();
        usage.add_segment(&self.response.usage);
        self.is_complete()
            && crate::response::is_empty_reply(
                &self.response.content,
                &usage,
                &self.response.stop_reason,
            )
    }

    /// Returns the response assembled from the events observed so far.
    /// Check for a terminal event and stream errors to determine completeness.
    #[must_use]
    pub fn finish(mut self) -> ModelResponse {
        let mut usage = self.completed_usage;
        usage.add_segment(&self.response.usage);
        self.response.usage = usage;
        let has_tool_calls = crate::response::has_tool_calls(&self.response.content);
        self.response.stop_reason = crate::response::normalize_tool_stop_reason(
            std::mem::take(&mut self.response.stop_reason),
            has_tool_calls,
        );
        self.response
    }
}

impl Extend<StreamEvent> for ResponseAccumulator {
    fn extend<T: IntoIterator<Item = StreamEvent>>(&mut self, iter: T) {
        for event in iter {
            self.push(event);
        }
    }
}

impl FromIterator<StreamEvent> for ResponseAccumulator {
    fn from_iter<T: IntoIterator<Item = StreamEvent>>(iter: T) -> Self {
        let mut accumulator = Self::new();
        accumulator.extend(iter);
        accumulator
    }
}

impl ResponseAccumulator {
    fn start_block(&mut self, index: u32, block: ContentBlock) {
        if self.continue_last_block
            && self.blocks.is_empty()
            && let Some((last_index, last)) = self.response.content.iter_mut().enumerate().last()
            && can_continue(last, &block)
        {
            append_initial(last, &block);
            self.blocks.insert(
                index,
                BlockPosition {
                    position: last_index,
                    complete_arguments: false,
                },
            );
            self.continue_last_block = false;
            return;
        }
        self.continue_last_block = false;
        let position = self.response.content.len();
        let complete_arguments = matches!(
            &block,
            ContentBlock::ToolCall { arguments, .. } if !arguments.is_text() && !arguments.is_trivial()
        );
        self.blocks.insert(
            index,
            BlockPosition {
                position,
                complete_arguments,
            },
        );
        self.response.content.push(block);
    }

    fn apply_delta(&mut self, index: u32, delta: BlockDelta) {
        if !self.blocks.contains_key(&index) {
            self.start_block(index, block_for_delta(&delta));
        }
        if self.append_text(index, &delta) {
            return;
        }
        let Some(BlockPosition { position, .. }) = self.blocks.get(&index).copied() else {
            return;
        };
        let Some(block) = self.response.content.get_mut(position) else {
            return;
        };
        match (block, delta) {
            (
                ContentBlock::Text { text, .. },
                BlockDelta::ScoredText {
                    text: value,
                    refusal: false,
                    logprobs,
                },
            )
            | (
                ContentBlock::Refusal { text, .. },
                BlockDelta::ScoredText {
                    text: value,
                    refusal: true,
                    logprobs,
                },
            ) => {
                text.push_str(&value);
                self.response
                    .logprobs
                    .entry(position)
                    .or_default()
                    .extend(logprobs);
            }
            (ContentBlock::Reasoning { summary, .. }, BlockDelta::ReasoningSummary(value)) => {
                if let Some(last) = summary.last_mut() {
                    last.push_str(&value);
                } else {
                    summary.push(value);
                }
            }
            (
                ContentBlock::Reasoning { seal, .. } | ContentBlock::ToolCall { seal, .. },
                BlockDelta::Seal(value),
            ) => {
                *seal = Some(value);
            }
            (ContentBlock::Reasoning { redacted, .. }, BlockDelta::Redacted) => *redacted = true,
            (ContentBlock::Text { extensions, .. }, delta) => {
                if let Some(annotation) = delta.text_annotation()
                    && self
                        .response
                        .protocol
                        .is_none_or(|protocol| protocol == annotation.protocol)
                {
                    self.response.protocol.get_or_insert(annotation.protocol);
                    annotation.insert_into(extensions.wire_mut(annotation.protocol));
                }
            }
            _ => {}
        }
    }
}

const fn can_continue(last: &ContentBlock, next: &ContentBlock) -> bool {
    matches!(
        (last, next),
        (ContentBlock::Text { .. }, ContentBlock::Text { .. })
            | (
                ContentBlock::Reasoning { .. },
                ContentBlock::Reasoning { .. }
            )
            | (ContentBlock::Refusal { .. }, ContentBlock::Refusal { .. })
    )
}

fn append_initial(last: &mut ContentBlock, next: &ContentBlock) {
    match (last, next) {
        (ContentBlock::Text { text, .. }, ContentBlock::Text { text: value, .. })
        | (ContentBlock::Reasoning { text, .. }, ContentBlock::Reasoning { text: value, .. })
        | (ContentBlock::Refusal { text, .. }, ContentBlock::Refusal { text: value, .. }) => {
            text.push_str(value);
        }
        _ => {}
    }
}

fn block_for_delta(delta: &BlockDelta) -> ContentBlock {
    match delta {
        BlockDelta::Text(_)
        | BlockDelta::Annotation(_)
        | BlockDelta::ScoredText { refusal: false, .. } => ContentBlock::text(""),
        BlockDelta::Reasoning(_)
        | BlockDelta::ReasoningSummary(_)
        | BlockDelta::Seal(_)
        | BlockDelta::Redacted => ContentBlock::reasoning(),
        BlockDelta::ToolArguments(_) => ContentBlock::tool_call("", "", ""),
        BlockDelta::Refusal(_) | BlockDelta::ScoredText { refusal: true, .. } => {
            ContentBlock::Refusal {
                text: String::new(),
                extensions: Extensions::new(),
            }
        }
        BlockDelta::Native { protocol, json } => {
            ContentBlock::native(*protocol, json.clone(), vec![])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{StopReason, ToolArguments};

    #[test]
    fn empty_tool_arguments_delta_preserves_empty_object_placeholder() {
        let mut acc = ResponseAccumulator::new();
        acc.push(StreamEvent::BlockStart {
            index: 0,
            block: ContentBlock::tool_call("call_1", "ping", ToolArguments::json("{}")),
        });
        acc.push(StreamEvent::BlockDelta {
            index: 0,
            delta: BlockDelta::ToolArguments(String::new()),
        });
        acc.push(StreamEvent::BlockStop { index: 0 });
        acc.push(StreamEvent::MessageStop {
            stop_reason: StopReason::ToolUse.into(),
        });
        let response = acc.finish();
        let Some(ContentBlock::ToolCall { arguments, .. }) = response.content.first() else {
            panic!("expected tool call block");
        };
        assert_eq!(arguments.as_str(), "{}");
    }

    #[test]
    fn next_segment_merges_truncated_text_and_sums_usage() {
        let mut acc = ResponseAccumulator::new();
        acc.push(StreamEvent::BlockStart {
            index: 0,
            block: ContentBlock::text("hel"),
        });
        acc.push(StreamEvent::Usage {
            usage: Usage {
                input_tokens: Some(10),
                output_tokens: Some(5),
                ..Usage::default()
            },
        });
        acc.push(StreamEvent::MessageStop {
            stop_reason: StopReason::MaxTokens.into(),
        });
        acc.next_segment();
        acc.push(StreamEvent::BlockStart {
            index: 0,
            block: ContentBlock::text("lo"),
        });
        acc.push(StreamEvent::Usage {
            usage: Usage {
                input_tokens: Some(12),
                output_tokens: Some(3),
                ..Usage::default()
            },
        });
        acc.push(StreamEvent::MessageStop {
            stop_reason: StopReason::EndTurn.into(),
        });
        let response = acc.finish();
        assert_eq!(response.content, vec![ContentBlock::text("hello")]);
        assert_eq!(response.usage.input_tokens, Some(22));
        assert_eq!(response.usage.output_tokens, Some(8));
    }
}
