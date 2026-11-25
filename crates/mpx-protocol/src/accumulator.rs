use std::collections::HashMap;

use crate::{
    ApiError, BlockDelta, ContentBlock, Extra, ModelResponse, StopReason, StreamEvent, Usage,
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
            StreamEvent::MessageStart { id, model, extra } => {
                if !id.is_empty() {
                    self.response.id = id;
                }
                if !model.is_empty() {
                    self.response.model = model;
                }
                if extra.is_some() {
                    self.response.extra = extra;
                }
            }
            StreamEvent::BlockStart { index, block } => self.start_block(index, block),
            StreamEvent::BlockDelta { index, delta } => self.apply_delta(index, delta),
            StreamEvent::BlockStop { .. } | StreamEvent::Ping => {}
            StreamEvent::Usage { usage } => self.response.usage.merge_nonzero(&usage),
            StreamEvent::UsageUpdate { usage } => self.response.usage.apply_update(&usage),
            StreamEvent::ResponseId { id } => self.response.id = id,
            StreamEvent::ServiceTier { service_tier } => self.response.service_tier = service_tier,
            StreamEvent::ResponseMetadata { mut extra } => {
                if let Some(id) = extra.take_legacy_response_id() {
                    self.response.id = id;
                }
                if let Some(current) = self.response.extra.as_mut()
                    && current.protocol == extra.protocol
                {
                    current.extend(extra);
                } else {
                    self.response.extra = Some(extra);
                }
            }
            StreamEvent::Safety { ratings } => self.response.safety.extend(ratings),
            StreamEvent::MessageStop { stop_reason } => {
                self.response.stop_reason = stop_reason;
                self.stopped = true;
            }
            StreamEvent::Error { error } => self.error = Some(error),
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
            (ContentBlock::ToolCall { arguments, .. }, BlockDelta::ToolArguments(value))
                if !complete_arguments =>
            {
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

    /// Extends the accumulator with an event iterator.
    pub fn extend(&mut self, events: impl IntoIterator<Item = StreamEvent>) {
        for event in events {
            self.push(event);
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
        self.continue_last_block = self.response.stop_reason == StopReason::MaxTokens;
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
            (ContentBlock::Text { extra, .. }, delta) => {
                if let Some(annotation) = delta.text_annotation()
                    && extra
                        .as_ref()
                        .is_none_or(|extra| extra.protocol == annotation.protocol)
                {
                    let extra = extra.get_or_insert_with(|| Extra::new(annotation.protocol));
                    annotation.insert_into(&mut extra.fields);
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
                extra: None,
            }
        }
        BlockDelta::Native { protocol, json } => ContentBlock::Native {
            protocol: *protocol,
            json: json.clone(),
        },
    }
}
