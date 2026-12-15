use std::collections::HashMap;

use crate::{
    ApiError, Block, BlockDelta, ModelResponse, StopReason, StreamError, StreamEvent, Usage,
};

/// Assembles normalized events into an ordered response.
///
/// Call [`Self::finish`] to require a complete, valid reply. Use
/// [`Self::into_partial`] to capture an interrupted reply.
/// Collect owned events to move their payloads, or borrow a saved event log
/// to append text deltas directly without cloning each event.
///
/// Usage reports update individual counters within a segment and add across
/// segments. After a token limit, adjacent plain text can continue across the
/// segment boundary.
///
/// ```
/// use mpx_model::{ModelResponse, ResponseAccumulator};
///
/// # fn main() -> Result<(), mpx_model::StreamError> {
/// let response = ModelResponse::text("Hello");
/// let events = response.to_stream_events();
/// let assembled = events.iter().collect::<ResponseAccumulator>().finish()?;
/// assert_eq!(assembled, response);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Default, Clone)]
pub struct ResponseAccumulator {
    response: ModelResponse,
    completed_usage: Option<Usage>,
    blocks: HashMap<u32, usize>,
    segment_start: usize,
    continue_last_block: bool,
    merge_at: Option<usize>,
    pending_summaries: std::collections::BTreeMap<(usize, u32), crate::ReasoningSummary>,
    incompatible: Option<(u32, crate::BlockKind)>,
    invalid_span: Option<(usize, crate::InvalidSpan)>,
    error: Option<Box<ApiError>>,
    stopped: bool,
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
            StreamEvent::BlockMetadata { index, extensions } => {
                if let Some(fields) = self
                    .blocks
                    .get(&index)
                    .and_then(|&position| self.response.content.get_mut(position))
                    .and_then(Block::extensions_mut)
                {
                    fields.extend_from(extensions);
                }
            }
            StreamEvent::BlockStop { .. } | StreamEvent::Ping => {}
            StreamEvent::Usage { usage } => self.response.usage = usage,
            StreamEvent::UsageUpdate { usage } => self.response.usage.apply_update(&usage),
            StreamEvent::ResponseId { id } => self.response.id = id,
            StreamEvent::ServiceTier { service_tier } => self.response.service_tier = service_tier,
            StreamEvent::ResponseMetadata { extensions } => {
                self.response.extensions.extend_from(extensions);
            }
            StreamEvent::Citations { citations } => {
                self.response.citations.extend(citations);
            }
            StreamEvent::MessageStop { stop_reason } => {
                self.response.stop_reason = stop_reason;
                self.stopped = true;
            }
            StreamEvent::Error { error } => {
                self.error.get_or_insert(error);
            }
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
        let Some(position) = self.blocks.get(&index).copied() else {
            return false;
        };
        let Some(block) = self.response.content.get_mut(position) else {
            return false;
        };
        match (block, delta) {
            (Block::Text(crate::TextBlock { text, .. }), BlockDelta::Text(value))
            | (Block::Refusal(crate::RefusalBlock { text, .. }), BlockDelta::Refusal(value)) => {
                text.push_str(value);
                true
            }
            (Block::Reasoning(block), BlockDelta::Reasoning(value)) => block.append_text(value),
            (
                Block::ToolCall(crate::ToolCallBlock { arguments, .. }),
                BlockDelta::ToolArguments(value),
            ) => {
                arguments.as_mut_string().push_str(value);
                true
            }
            _ => false,
        }
    }

    /// First incompatible delta, with its segment-local index and block kind.
    #[must_use]
    pub const fn incompatible_delta(&self) -> Option<(u32, crate::BlockKind)> {
        self.incompatible
    }

    // Wait for all annotations before deciding whether merging is lossless.
    fn finish_segment(&mut self) {
        // A provider can send an annotation before the text it refers to.
        // Only completed segments have a definitive character count.
        for (position, block) in self
            .response
            .content
            .iter_mut()
            .enumerate()
            .skip(self.segment_start)
        {
            if let Block::Text(part) = block
                && let Some(error) = part.clear_invalid_spans()
            {
                self.invalid_span.get_or_insert((position, error));
            }
        }
        for ((position, _), part) in std::mem::take(&mut self.pending_summaries) {
            if let Some(Block::Reasoning(crate::ReasoningBlock {
                content: reasoning, ..
            })) = self.response.content.get_mut(position)
                && let Some((_, summary)) = reasoning.open()
            {
                summary.push(part);
            }
        }
        if let Some(at) = self.merge_at.take()
            && let (left, right) = self.response.content.split_at_mut(at)
            && let (Some(last), Some(first)) = (left.last_mut(), right.first_mut())
            && last.try_append(first)
        {
            self.response.content.remove(at);
        }
    }

    /// Start a continuation after a successful stop.
    ///
    /// The first compatible block can merge into the previous one after
    /// [`StopReason::MaxTokens`]. A missing stop or provider error leaves
    /// the current segment available for [`Self::into_partial`].
    ///
    /// # Errors
    /// Returns the provider error or an interruption if the segment did not stop.
    pub fn next_segment(&mut self) -> Result<(), StreamError> {
        self.require_stop()?;
        self.finish_segment();
        self.completed_usage
            .get_or_insert_default()
            .add_segment(&self.response.usage);
        self.response.usage = Usage::default();
        self.response.service_tier = None;
        self.blocks.clear();
        self.segment_start = self.response.content.len();
        self.stopped = false;
        self.continue_last_block = self.response.stop_reason.is(StopReason::MaxTokens);
        Ok(())
    }

    /// Returns the first stream error, if one occurred.
    #[must_use]
    pub fn error(&self) -> Option<&ApiError> {
        self.error.as_deref()
    }

    /// Reports a terminal event with no stream error for the current response.
    #[must_use]
    pub const fn is_complete(&self) -> bool {
        self.stopped && self.error.is_none()
    }

    fn require_stop(&self) -> Result<(), StreamError> {
        if let Some(error) = &self.error {
            return Err(StreamError::Provider {
                error: error.clone(),
            });
        }
        if !self.stopped {
            return Err(StreamError::Interrupted {
                message: "generation stream ended without a terminal event".to_owned(),
            });
        }
        Ok(())
    }

    /// Returns whether the stream so far is a complete but empty reply.
    ///
    /// See [`ModelResponse::is_empty_reply`]; usage sums across segments.
    #[must_use]
    pub fn is_empty_reply(&self) -> bool {
        if !self.is_complete() {
            return false;
        }
        let Some(mut usage) = self.completed_usage.clone() else {
            return self.response.is_empty_reply();
        };
        usage.add_segment(&self.response.usage);
        crate::response::is_empty_reply(&self.response.content, &usage, &self.response.stop_reason)
    }

    /// Collect a successful response. A missing stop, a provider error, an
    /// incompatible delta or an invalid citation range fails the operation.
    ///
    /// # Errors
    /// Returns a stream error if the reply was interrupted or its content was invalid.
    pub fn finish(self) -> Result<ModelResponse, StreamError> {
        self.finish_checked(Err)
    }

    /// Keep the available content even after an error or interruption.
    ///
    /// This skips incompatible deltas and clears invalid citation ranges.
    /// An interrupted segment gets [`StopReason::Incomplete`].
    /// Inspect [`Self::error`] and [`Self::is_complete`] before consuming the
    /// accumulator if you need the outcome as well as the content.
    #[must_use]
    pub fn into_partial(mut self) -> ModelResponse {
        self.finish_segment();
        if !self.is_complete() {
            self.response.stop_reason = StopReason::Incomplete.into();
        }
        self.into_response()
    }

    /// Complete a stopped stream, reporting recoverable losses to the caller.
    ///
    /// Accept a loss by returning `Ok(())` or reject it by returning an error.
    /// Missing stops and provider errors always fail.
    ///
    /// # Errors
    /// Returns a fatal stream error or a loss rejected by the callback.
    pub fn finish_checked<E: From<StreamError>>(
        mut self,
        mut loss: impl FnMut(StreamError) -> Result<(), E>,
    ) -> Result<ModelResponse, E> {
        self.require_stop()?;
        if let Some((index, kind)) = self.incompatible {
            loss(StreamError::IncompatibleDelta { index, kind })?;
        }
        self.finish_segment();
        if let Some((block, source)) = self.invalid_span {
            loss(StreamError::InvalidAnnotation { block, source })?;
        }
        Ok(self.into_response())
    }

    fn into_response(mut self) -> ModelResponse {
        if let Some(mut usage) = self.completed_usage {
            usage.add_segment(&self.response.usage);
            self.response.usage = usage;
        }
        // The codec reconciles provider stop reasons with tool calls. A
        // normalized event sequence already carries the caller's chosen value.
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

impl<'a> Extend<&'a StreamEvent> for ResponseAccumulator {
    fn extend<T: IntoIterator<Item = &'a StreamEvent>>(&mut self, iter: T) {
        for event in iter {
            self.push_ref(event);
        }
    }
}

impl<E> FromIterator<E> for ResponseAccumulator
where
    Self: Extend<E>,
{
    fn from_iter<T: IntoIterator<Item = E>>(iter: T) -> Self {
        let mut accumulator = Self::new();
        accumulator.extend(iter);
        accumulator
    }
}

impl ResponseAccumulator {
    fn start_block(&mut self, index: u32, block: Block) {
        let position = self.response.content.len();
        if self.continue_last_block && position > 0 {
            self.merge_at = Some(position);
        }
        self.continue_last_block = false;
        self.blocks.insert(index, position);
        self.response.content.push(block);
    }

    fn apply_delta(&mut self, index: u32, delta: BlockDelta) {
        if !self.blocks.contains_key(&index) {
            self.start_block(index, block_for_delta(&delta));
            if matches!(delta, BlockDelta::Native { .. }) {
                return;
            }
        }
        if self.append_text(index, &delta) {
            return;
        }
        let Some(position) = self.blocks.get(&index).copied() else {
            return;
        };
        let Some(block) = self.response.content.get_mut(position) else {
            return;
        };
        let kind = block.kind();
        if !delta.applies_to(kind) {
            self.incompatible.get_or_insert((index, kind));
            return;
        }
        match (block, delta) {
            (
                Block::Reasoning(crate::ReasoningBlock {
                    content: reasoning, ..
                }),
                BlockDelta::SummaryPart {
                    index: part,
                    text,
                    extensions,
                },
            ) => {
                let Some((_, summary)) = reasoning.open() else {
                    self.incompatible.get_or_insert((index, kind));
                    return;
                };
                // Hold sparse indices without allocating space for missing parts.
                if let Some(value) = summary.get_mut(part as usize) {
                    value.text.push_str(&text);
                    value.extensions.extend_from(extensions);
                } else if part as usize == summary.len() {
                    summary.push(crate::ReasoningSummary { text, extensions });
                    while let Ok(next) = u32::try_from(summary.len())
                        && let Some(pending) = self.pending_summaries.remove(&(position, next))
                    {
                        summary.push(pending);
                    }
                } else {
                    let pending = self.pending_summaries.entry((position, part)).or_default();
                    pending.text.push_str(&text);
                    pending.extensions.extend_from(extensions);
                }
            }
            (Block::ToolCall(crate::ToolCallBlock { seal, .. }), BlockDelta::Seal(value)) => {
                *seal = Some(value);
            }
            (Block::Reasoning(block), BlockDelta::Seal(value)) => {
                if block.set_seal(Some(value)).is_err() {
                    self.incompatible.get_or_insert((index, kind));
                }
            }
            (Block::Reasoning(block), BlockDelta::Redacted) => block.redact(),
            (
                Block::Text(crate::TextBlock { annotations, .. }),
                BlockDelta::Annotation(annotation),
            ) if self
                .response
                .protocol
                .is_none_or(|protocol| protocol == annotation.protocol) =>
            {
                self.response.protocol.get_or_insert(annotation.protocol);
                annotation.insert_into(annotations);
            }
            _ => {
                self.incompatible.get_or_insert((index, kind));
            }
        }
    }
}

fn block_for_delta(delta: &BlockDelta) -> Block {
    match delta {
        BlockDelta::Text(_) | BlockDelta::Annotation(_) => Block::text(""),
        BlockDelta::Reasoning(_)
        | BlockDelta::SummaryPart { .. }
        | BlockDelta::Seal(_)
        | BlockDelta::Redacted => Block::Reasoning(crate::ReasoningBlock::omitted()),
        BlockDelta::ToolArguments(_) => Block::tool_call("", "", ""),
        BlockDelta::Refusal(_) => Block::refusal(""),
        BlockDelta::Native { protocol, json } => Block::native(*protocol, json.clone(), vec![]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AnnotationSource, ApiErrorKind, InvalidSpan, Protocol, ReasoningBlock, ReasoningContent,
        ReasoningSeal, TextAnnotation, TextSpan,
    };

    #[test]
    fn next_segment_merges_truncated_text_and_sums_usage() {
        let mut acc = ResponseAccumulator::new();
        acc.push(StreamEvent::BlockStart {
            index: 0,
            block: Block::text("hel"),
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
        acc.next_segment().unwrap();
        acc.push(StreamEvent::BlockStart {
            index: 0,
            block: Block::text("lo"),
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
        let response = acc.finish().unwrap();
        assert_eq!(response.content, vec![Block::text("hello")]);
        assert_eq!(response.usage.input_tokens, Some(22));
        assert_eq!(response.usage.output_tokens, Some(8));
    }

    #[test]
    fn independent_seals_and_summaries_survive_continuation() {
        let mut acc = ResponseAccumulator::new();
        let mut expected = Vec::new();
        for value in ["one", "two"] {
            let block = Block::from(
                ReasoningBlock::summarized(vec![value.into()])
                    .with_seal(ReasoningSeal::new(Protocol::Responses, value))
                    .unwrap(),
            );
            expected.push(block.clone());
            acc.push(StreamEvent::BlockStart { index: 0, block });
            acc.push(StreamEvent::MessageStop {
                stop_reason: StopReason::MaxTokens.into(),
            });
            acc.next_segment().unwrap();
        }
        assert_eq!(acc.into_partial().content, expected);
    }

    #[test]
    fn late_annotations_prevent_continuation_merge() {
        let mut acc = ResponseAccumulator::new();
        acc.push(StreamEvent::BlockStart {
            index: 0,
            block: Block::text("a"),
        });
        acc.push(StreamEvent::MessageStop {
            stop_reason: StopReason::MaxTokens.into(),
        });
        acc.next_segment().unwrap();
        acc.push(StreamEvent::BlockStart {
            index: 0,
            block: Block::text("b"),
        });
        acc.push(StreamEvent::BlockDelta {
            index: 0,
            delta: BlockDelta::Annotation(TextAnnotation::new(
                Protocol::Responses,
                AnnotationSource::Native,
            )),
        });
        assert_eq!(acc.into_partial().content.len(), 2);
    }

    #[test]
    fn incompatible_delta_is_reported() {
        let mut acc = ResponseAccumulator::new();
        acc.push(StreamEvent::BlockStart {
            index: 3,
            block: Block::text("a"),
        });
        acc.push(StreamEvent::BlockDelta {
            index: 3,
            delta: BlockDelta::Reasoning("b".into()),
        });
        acc.push(StreamEvent::MessageStop {
            stop_reason: StopReason::EndTurn.into(),
        });
        assert_eq!(acc.incompatible_delta(), Some((3, crate::BlockKind::Text)));
        assert_eq!(acc.clone().into_partial().content, [Block::text("a")]);
        assert!(matches!(
            acc.finish(),
            Err(StreamError::IncompatibleDelta {
                index: 3,
                kind: crate::BlockKind::Text,
            })
        ));
    }

    #[test]
    fn finish_checked_accepts_or_rejects_recoverable_losses() {
        let mut invalid = ResponseAccumulator::new();
        invalid.push(StreamEvent::BlockStart {
            index: 0,
            block: Block::text("é"),
        });
        invalid.push(StreamEvent::BlockDelta {
            index: 0,
            delta: BlockDelta::Annotation(
                TextAnnotation::new(Protocol::Responses, AnnotationSource::Native)
                    .with_span(TextSpan { start: 0, end: 2 }),
            ),
        });
        invalid.push(StreamEvent::MessageStop {
            stop_reason: StopReason::EndTurn.into(),
        });
        let response = invalid
            .clone()
            .finish_checked(|error| -> Result<(), StreamError> {
                assert!(matches!(
                    error,
                    StreamError::InvalidAnnotation {
                        block: 0,
                        source: InvalidSpan {
                            index: 0,
                            start: 0,
                            end: 2,
                            length: 1,
                        },
                    }
                ));
                Ok(())
            })
            .unwrap();
        let Block::Text(text) = &response.content[0] else {
            panic!("expected text block");
        };
        assert_eq!(text.annotations().len(), 1);
        assert_eq!(text.annotations()[0].span, None);
        assert!(matches!(
            invalid.finish_checked(|error| -> Result<(), StreamError> { Err(error) }),
            Err(StreamError::InvalidAnnotation { .. })
        ));

        let mut incompatible = ResponseAccumulator::new();
        incompatible.push(StreamEvent::BlockStart {
            index: 2,
            block: Block::text("a"),
        });
        incompatible.push(StreamEvent::BlockDelta {
            index: 2,
            delta: BlockDelta::Reasoning("b".into()),
        });
        incompatible.push(StreamEvent::MessageStop {
            stop_reason: StopReason::EndTurn.into(),
        });
        let response = incompatible
            .finish_checked(|error| -> Result<(), StreamError> {
                assert!(matches!(
                    error,
                    StreamError::IncompatibleDelta {
                        index: 2,
                        kind: crate::BlockKind::Text,
                    }
                ));
                Ok(())
            })
            .unwrap();
        assert_eq!(response.content, [Block::text("a")]);
    }

    #[test]
    fn into_partial_clears_invalid_spans_and_marks_interrupted_output() {
        let mut acc = ResponseAccumulator::new();
        acc.push(StreamEvent::BlockStart {
            index: 0,
            block: Block::text("é"),
        });
        acc.push(StreamEvent::BlockDelta {
            index: 0,
            delta: BlockDelta::Annotation(
                TextAnnotation::new(Protocol::Responses, AnnotationSource::Native)
                    .with_span(TextSpan { start: 1, end: 3 }),
            ),
        });
        assert!(!acc.is_complete());
        let response = acc.into_partial();
        assert_eq!(response.stop_reason.value(), Some(&StopReason::Incomplete));
        let Block::Text(text) = &response.content[0] else {
            panic!("expected text block");
        };
        assert_eq!(text.annotations()[0].span, None);
    }

    #[test]
    fn is_empty_reply_uses_usage_summed_across_segments() {
        let mut uncounted = ResponseAccumulator::new();
        for stop in [StopReason::MaxTokens, StopReason::EndTurn] {
            uncounted.push(StreamEvent::BlockStart {
                index: 0,
                block: Block::Reasoning(ReasoningBlock::visible("thinking")),
            });
            uncounted.push(StreamEvent::Usage {
                usage: Usage {
                    input_tokens: Some(10),
                    output_tokens: Some(0),
                    ..Usage::default()
                },
            });
            uncounted.push(StreamEvent::MessageStop {
                stop_reason: stop.into(),
            });
            if stop == StopReason::MaxTokens {
                uncounted.next_segment().unwrap();
            }
        }
        assert!(uncounted.is_empty_reply());

        let mut counted = ResponseAccumulator::new();
        for (stop, output_tokens) in [(StopReason::MaxTokens, 1), (StopReason::EndTurn, 0)] {
            counted.push(StreamEvent::BlockStart {
                index: 0,
                block: Block::Reasoning(ReasoningBlock::visible("thinking")),
            });
            counted.push(StreamEvent::Usage {
                usage: Usage {
                    input_tokens: Some(10),
                    output_tokens: Some(output_tokens),
                    ..Usage::default()
                },
            });
            counted.push(StreamEvent::MessageStop {
                stop_reason: stop.into(),
            });
            if stop == StopReason::MaxTokens {
                counted.next_segment().unwrap();
            }
        }
        assert!(!counted.is_empty_reply());
    }

    #[test]
    fn first_provider_error_is_retained_after_later_events() {
        let first = ApiError::new(ApiErrorKind::Overloaded, "first").with_code(Some("busy"));
        let second = ApiError::new(ApiErrorKind::Internal, "second");
        let mut acc = ResponseAccumulator::new();
        acc.push(StreamEvent::Error {
            error: Box::new(first.clone()),
        });
        acc.push(StreamEvent::Error {
            error: Box::new(second),
        });
        acc.push(StreamEvent::MessageStop {
            stop_reason: StopReason::EndTurn.into(),
        });
        assert_eq!(acc.error(), Some(&first));
        assert!(!acc.is_complete());
        assert_eq!(
            acc.clone().into_partial().stop_reason.value(),
            Some(&StopReason::Incomplete)
        );
        assert!(matches!(
            acc.finish(),
            Err(StreamError::Provider { error }) if *error == first
        ));
    }

    #[test]
    fn sparse_reasoning_summaries_flush_in_index_order() {
        let mut acc = ResponseAccumulator::new();
        acc.push(StreamEvent::BlockStart {
            index: 0,
            block: Block::Reasoning(ReasoningBlock::omitted()),
        });
        for (index, text) in [(2, "tail"), (0, "head"), (2, "!"), (1, "middle")] {
            acc.push(StreamEvent::BlockDelta {
                index: 0,
                delta: BlockDelta::SummaryPart {
                    index,
                    text: text.into(),
                    extensions: crate::Extensions::default(),
                },
            });
        }
        acc.push(StreamEvent::MessageStop {
            stop_reason: StopReason::EndTurn.into(),
        });
        let response = acc.finish().unwrap();
        let Block::Reasoning(reasoning) = &response.content[0] else {
            panic!("expected reasoning block");
        };
        let ReasoningContent::Visible { summary, .. } = reasoning.content() else {
            panic!("expected visible reasoning");
        };
        let texts: Vec<_> = summary.iter().map(|part| part.text.as_str()).collect();
        assert_eq!(texts, ["head", "middle", "tail!"]);
    }

    #[test]
    fn next_segment_requires_a_terminal_stop() {
        let mut acc = ResponseAccumulator::new();
        assert!(matches!(
            acc.next_segment(),
            Err(StreamError::Interrupted { .. })
        ));
        acc.push(StreamEvent::MessageStop {
            stop_reason: StopReason::EndTurn.into(),
        });
        acc.next_segment().unwrap();
        assert!(!acc.is_complete());
    }
}
