use crate::extensions::WireFields as _;
use serde_json::{Map, Value};

use crate::json::nonempty;
use crate::{CodecContext, Error, Result, SseEvent, StreamDecoder, StreamEncoder};
use mpx_model::{
    Block, BlockDelta, DiagnosticKind, Extensions, Protocol, StopReason, StreamEvent,
    ToolArguments, Usage,
};

use super::{
    CONTINUATION_TOKEN_FIELD,
    conversion::{
        GROUNDING_METADATA, Origin, PROMPT_FEEDBACK, Target, decode_blocks,
        decode_error_from_value, decode_usage, encode_error_value, encode_finish_reason,
        encode_part, encode_seal, encode_usage, grounding_block, grounding_metadata,
        mark_finish_reason, normalized_stop_reason, prompt_feedback, prompt_feedback_fields,
        response_chunk, response_extras, response_fields, take_candidate_extra,
        take_continuation_token, take_continuation_token_from_extensions,
    },
    wire::{GenerateContentResponse, Part, PromptFeedback, UsageMetadata},
};

const PROTOCOL: Protocol = Protocol::GenerateContent;

#[derive(Debug, Default)]
pub(super) struct GeminiStreamDecoder {
    started: bool,
    stopped: bool,
    next_index: u32,
    open: Option<OpenKind>,
    saw_tool_call: bool,
    pending_usage: Option<UsageMetadata>,
}

#[derive(Debug, Clone, Copy)]
struct OpenKind {
    index: u32,
    kind: StreamingKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamingKind {
    Text,
    Reasoning,
    Refusal,
}

impl StreamDecoder for GeminiStreamDecoder {
    fn decode(
        &mut self,
        frame: SseEvent,
        cx: &CodecContext,
        out: &mut Vec<StreamEvent>,
    ) -> Result<()> {
        if self.stopped {
            return Ok(());
        }
        if frame.data.trim().is_empty() {
            out.push(StreamEvent::Ping);
            return Ok(());
        }
        if crate::sse::is_done(&frame) {
            out.extend(self.terminal_events());
            return Ok(());
        }
        let mut value: Value = crate::json::from_str(PROTOCOL, &frame.data)?;
        if let Some(wrapped) = value
            .as_object_mut()
            .and_then(|object| object.remove("response"))
        {
            value = wrapped;
        }
        if value
            .as_object()
            .is_some_and(|object| object.contains_key("error"))
        {
            self.stopped = true;
            out.push(decode_error_from_value(value)?);
            return Ok(());
        }
        let wire: GenerateContentResponse =
            serde_json::from_value(value).map_err(|error| crate::error::json(PROTOCOL, &error))?;
        out.extend(self.decode_response(wire, cx)?);
        Ok(())
    }

    fn finish(&mut self, _cx: &CodecContext, _out: &mut Vec<StreamEvent>) -> Result<()> {
        if self.stopped {
            Ok(())
        } else {
            Err(Error::interrupted(
                "Gemini stream ended before its finish reason",
            ))
        }
    }
}

impl GeminiStreamDecoder {
    fn terminal_events(&mut self) -> Vec<StreamEvent> {
        if self.stopped {
            return Vec::new();
        }
        let mut events = Vec::new();
        close_open(&mut self.open, &mut events);
        if let Some(usage) = self.pending_usage.take() {
            events.push(StreamEvent::Usage {
                usage: decode_usage(Some(usage)),
            });
        }
        events.push(StreamEvent::MessageStop {
            stop_reason: crate::response::inferred_stop_reason(self.saw_tool_call),
        });
        self.stopped = true;
        events
    }

    fn decode_response(
        &mut self,
        mut wire: GenerateContentResponse,
        cx: &CodecContext,
    ) -> Result<Vec<StreamEvent>> {
        let empty_reply = !self.started
            && wire.candidates.is_empty()
            && wire
                .usage_metadata
                .as_ref()
                .is_some_and(|usage| usage.prompt_token_count == Some(0));
        let mut events = Vec::new();
        if !self.started {
            events.push(StreamEvent::MessageStart {
                id: wire.response_id.clone().unwrap_or_default().into(),
                model: wire.model_version.clone().unwrap_or_default(),
                protocol: Some(PROTOCOL),
                extensions: response_extras(
                    std::mem::take(&mut wire.extra),
                    Map::new(),
                    Map::new(),
                ),
            });
            self.started = true;
        }

        let mut finish_reason = None;
        let blocked = wire
            .prompt_feedback
            .as_ref()
            .is_some_and(PromptFeedback::is_blocked);
        let feedback = wire
            .prompt_feedback
            .take()
            .map_or_else(Map::new, |feedback| {
                prompt_feedback_fields(feedback.block_reason, feedback.extra)
            });
        if wire.candidates.len() > 1
            || wire
                .candidates
                .iter()
                .any(|candidate| candidate.index.unwrap_or_default() != 0)
        {
            cx.diagnose(
                DiagnosticKind::Dropped,
                PROTOCOL,
                "candidates",
                "the model response can represent only candidate 0",
            )?;
        }
        if let Some(mut candidate) = wire
            .candidates
            .into_iter()
            .find(|candidate| candidate.index.unwrap_or_default() == 0)
        {
            finish_reason = candidate.finish_reason;
            mark_finish_reason(finish_reason.as_ref(), &mut candidate.extra);
            let search = grounding_block(&candidate.extra);
            let mut fields = Map::new();
            if let Some(token) = take_continuation_token(&mut candidate.extra) {
                fields.insert(CONTINUATION_TOKEN_FIELD.to_owned(), token);
            }
            let extensions = response_extras(fields, candidate.extra, feedback);
            if !extensions.is_empty() {
                events.push(StreamEvent::ResponseMetadata { extensions });
            }
            if let Some(content) = candidate.content {
                let blocks = decode_blocks(
                    content.parts,
                    "candidates[0].content.parts",
                    Origin::Response,
                    cx,
                )?;
                for block in blocks {
                    self.emit_block(block, &mut events);
                }
            }
            if let Some(search) = search {
                self.emit_block(search, &mut events);
            }
        } else {
            let extensions = response_extras(Map::new(), Map::new(), feedback);
            if !extensions.is_empty() {
                events.push(StreamEvent::ResponseMetadata { extensions });
            }
        }

        if let Some(usage) = wire.usage_metadata {
            self.pending_usage.get_or_insert_default().update(usage);
        }
        if finish_reason.is_some() || blocked || empty_reply {
            close_open(&mut self.open, &mut events);
            if let Some(usage) = self.pending_usage.take() {
                events.push(StreamEvent::Usage {
                    usage: decode_usage(Some(usage)),
                });
            }
            let stop_reason =
                normalized_stop_reason(finish_reason.as_ref(), blocked, self.saw_tool_call);
            events.push(StreamEvent::MessageStop { stop_reason });
            self.stopped = true;
        }
        Ok(events)
    }

    fn emit_block(&mut self, block: Block, events: &mut Vec<StreamEvent>) {
        match block {
            Block::Text(part) => {
                let (text, _, extensions) = part.into_parts();
                let code = extensions.wire(PROTOCOL).is_some_and(|wire| {
                    super::conversion::CODE_FIELDS
                        .iter()
                        .any(|key| wire.contains_key(*key))
                });
                if !extensions.is_empty() {
                    // A signed (or otherwise annotated) text part keeps its
                    // own fields, so it opens a block of its own.
                    close_open(&mut self.open, events);
                }
                self.emit_streaming_text(StreamingKind::Text, text, extensions, None, events);
                if code {
                    // Rendered code execution is one whole part.
                    close_open(&mut self.open, events);
                }
            }
            Block::Reasoning(part) => {
                let (reasoning, seal, extensions) = part.into_parts();
                let (text, summary) = reasoning.parts();
                let redacted = reasoning.is_redacted();
                let mut text = text.to_owned();
                if !summary.is_empty() {
                    if !text.is_empty() {
                        text.push('\n');
                    }
                    text.push_str(&summary.join("\n"));
                }
                self.emit_streaming_text(StreamingKind::Reasoning, text, extensions, seal, events);
                if redacted && let Some(open) = self.open {
                    events.push(StreamEvent::BlockDelta {
                        index: open.index,
                        delta: BlockDelta::Redacted,
                    });
                }
            }
            Block::Refusal(mpx_model::RefusalBlock {
                text, extensions, ..
            }) => {
                self.emit_streaming_text(StreamingKind::Refusal, text, extensions, None, events);
            }
            Block::ToolCall(mpx_model::ToolCallBlock {
                executor,
                id,
                name,
                arguments,
                seal,
                extensions,
            }) => {
                close_open(&mut self.open, events);
                let index = self.take_index();
                self.saw_tool_call = true;
                let id = if id.as_str().is_empty() {
                    crate::tool::unique_tool_call_id()
                } else {
                    id.into_string()
                };
                events.push(StreamEvent::BlockStart {
                    index,
                    block: Block::ToolCall(mpx_model::ToolCallBlock {
                        executor,
                        id: id.into(),
                        name,
                        arguments: ToolArguments::json(""),
                        seal,
                        extensions,
                    }),
                });
                if !arguments.as_str().is_empty() {
                    events.push(StreamEvent::BlockDelta {
                        index,
                        delta: BlockDelta::ToolArguments(arguments.into_string()),
                    });
                }
                events.push(StreamEvent::BlockStop { index });
            }
            other => {
                close_open(&mut self.open, events);
                let index = self.take_index();
                events.push(StreamEvent::BlockStart {
                    index,
                    block: other,
                });
                events.push(StreamEvent::BlockStop { index });
            }
        }
    }

    fn emit_streaming_text(
        &mut self,
        kind: StreamingKind,
        text: String,
        extensions: Extensions,
        seal: Option<Box<mpx_model::ReasoningSeal>>,
        events: &mut Vec<StreamEvent>,
    ) {
        let index = match self.open {
            Some(open) if open.kind == kind => {
                if let Some(seal) = seal {
                    events.push(StreamEvent::BlockDelta {
                        index: open.index,
                        delta: BlockDelta::Seal(seal),
                    });
                }
                open.index
            }
            _ => {
                close_open(&mut self.open, events);
                let index = self.take_index();
                let block = match kind {
                    StreamingKind::Text => {
                        Block::Text(mpx_model::TextBlock::default().with_extensions(extensions))
                    }
                    StreamingKind::Reasoning => {
                        let mut part =
                            mpx_model::ReasoningBlock::omitted().with_extensions(extensions);
                        part.set_seal(seal)
                            .expect("Gemini only supplies thought signatures");
                        Block::Reasoning(part)
                    }
                    StreamingKind::Refusal => Block::Refusal(mpx_model::RefusalBlock {
                        text: String::new(),
                        extensions,
                    }),
                };
                events.push(StreamEvent::BlockStart { index, block });
                self.open = Some(OpenKind { index, kind });
                index
            }
        };
        if !text.is_empty() {
            let delta = match kind {
                StreamingKind::Text => BlockDelta::Text(text),
                StreamingKind::Reasoning => BlockDelta::Reasoning(text),
                StreamingKind::Refusal => BlockDelta::Refusal(text),
            };
            events.push(StreamEvent::BlockDelta { index, delta });
        }
    }

    const fn take_index(&mut self) -> u32 {
        let index = self.next_index;
        self.next_index = self.next_index.saturating_add(1);
        index
    }
}

fn close_open(open: &mut Option<OpenKind>, events: &mut Vec<StreamEvent>) {
    if let Some(open) = open.take() {
        events.push(StreamEvent::BlockStop { index: open.index });
    }
}

#[derive(Debug, Default)]
pub(super) struct GeminiStreamEncoder {
    id: String,
    model: String,
    extensions: Extensions,
    continuation_token: Option<Value>,
    candidate_fields: Map<String, Value>,
    feedback_fields: Map<String, Value>,
    searches: Vec<Block>,
    open: std::collections::BTreeMap<u32, EncoderBlock>,
    usage: Option<Usage>,
    stop_reason: Option<mpx_model::EnumToken<StopReason>>,
    finished: bool,
    errored: bool,
}

#[derive(Debug)]
struct EncoderBlock {
    block: Block,
    emitted: bool,
}

impl StreamEncoder for GeminiStreamEncoder {
    fn encode(
        &mut self,
        event: StreamEvent,
        cx: &CodecContext,
        out: &mut Vec<SseEvent>,
    ) -> Result<()> {
        if self.finished {
            return Ok(());
        }
        match event {
            StreamEvent::MessageStart {
                id,
                model,
                protocol: _,
                mut extensions,
            } => {
                out.extend(self.flush_all(cx)?);
                self.id = id.into_string();
                self.model = model;
                self.continuation_token = take_continuation_token_from_extensions(&mut extensions);
                self.candidate_fields = take_candidate_extra(&mut extensions);
                self.feedback_fields = extensions
                    .remove_wire_object(PROTOCOL, PROMPT_FEEDBACK)
                    .unwrap_or_default();
                self.searches.clear();
                self.extensions = extensions;
            }
            StreamEvent::BlockStart { index, mut block } => {
                out.extend(self.flush_block(index, cx)?);
                if matches!(block, Block::WebSearchResult(_)) {
                    // Gemini reports searches as the candidate's groundingMetadata.
                    self.searches.push(block);
                    return Ok(());
                }
                crate::openai_responses::strip_block_bookkeeping(&mut block);
                if let Block::ToolCall(mpx_model::ToolCallBlock { arguments, .. }) = &mut block
                    && arguments.as_str() == "{}"
                {
                    arguments.as_mut_string().clear();
                }
                self.open.insert(
                    index,
                    EncoderBlock {
                        block,
                        emitted: false,
                    },
                );
            }
            StreamEvent::BlockDelta { index, delta } => {
                out.extend(self.encode_delta(index, &delta, cx)?);
            }
            StreamEvent::BlockStop { index } => out.extend(self.flush_block(index, cx)?),
            StreamEvent::UsageUpdate { usage } => {
                self.usage
                    .get_or_insert_with(Usage::default)
                    .apply_update(&usage);
            }
            StreamEvent::Usage { usage } => {
                self.usage = Some(usage);
            }
            StreamEvent::MessageStop { stop_reason } => {
                out.extend(self.flush_all(cx)?);
                self.stop_reason = Some(stop_reason);
                if !self.finished && !self.errored {
                    out.push(self.final_frame(cx)?);
                }
            }
            StreamEvent::Error { error } => {
                self.errored = true;
                self.finished = true;
                out.push(crate::sse::json_data(
                    PROTOCOL,
                    &encode_error_value(&error),
                )?);
            }
            StreamEvent::ResponseMetadata { mut extensions } => {
                if let Some(token) = take_continuation_token_from_extensions(&mut extensions) {
                    self.continuation_token = Some(token);
                }
                self.candidate_fields
                    .extend(take_candidate_extra(&mut extensions));
                if let Some(feedback) = extensions.remove_wire_object(PROTOCOL, PROMPT_FEEDBACK) {
                    self.feedback_fields.extend(feedback);
                }
            }
            StreamEvent::BlockMetadata { .. } | StreamEvent::ResponseId { .. }
            | StreamEvent::ServiceTier { .. }
            // Gemini streams have no keepalive event, and an empty `data:`
            // frame breaks clients that parse every event as JSON.
            | StreamEvent::Citations { .. }
            | StreamEvent::Ping => {}
        }
        Ok(())
    }

    fn finish(&mut self, cx: &CodecContext, out: &mut Vec<SseEvent>) -> Result<()> {
        if self.finished {
            return Ok(());
        }
        out.extend(self.flush_all(cx)?);
        if !self.errored {
            out.push(self.final_frame(cx)?);
        }
        Ok(())
    }
}

impl GeminiStreamEncoder {
    fn encode_delta(
        &mut self,
        index: u32,
        delta: &BlockDelta,
        cx: &CodecContext,
    ) -> Result<Vec<SseEvent>> {
        if !self.open.contains_key(&index) {
            return Err(Error::InvalidRequest {
                protocol: Some(PROTOCOL),
                message: format!("stream delta references unopened block {index}"),
            });
        }
        match delta {
            BlockDelta::Annotation(_) => {
                cx.diagnose(
                    DiagnosticKind::Dropped,
                    PROTOCOL,
                    "stream.content.annotations",
                    "text annotations cannot be represented by Gemini",
                )?;
                Ok(Vec::new())
            }
            BlockDelta::Text(text) => {
                self.emit_text_delta(index, text.clone(), StreamingKind::Text, cx)
            }
            BlockDelta::Reasoning(text) | BlockDelta::SummaryPart { text, .. } => {
                self.emit_text_delta(index, text.clone(), StreamingKind::Reasoning, cx)
            }
            BlockDelta::Refusal(text) => {
                self.emit_text_delta(index, text.clone(), StreamingKind::Refusal, cx)
            }
            BlockDelta::ToolArguments(arguments) => {
                if let Some(open) = self.open.get_mut(&index)
                    && let Block::ToolCall(mpx_model::ToolCallBlock {
                        arguments: target, ..
                    }) = &mut open.block
                {
                    target.as_mut_string().push_str(arguments);
                    return Ok(Vec::new());
                }
                Err(mismatched_delta(index, "tool arguments"))
            }
            BlockDelta::Seal(seal) => {
                let open = self
                    .open
                    .get_mut(&index)
                    .ok_or_else(|| mismatched_delta(index, "seal"))?;
                let should_emit = open.emitted && matches!(open.block, Block::Reasoning(_));
                match &mut open.block {
                    Block::Reasoning(part) => {
                        if part.seal() == Some(seal) {
                            return Ok(Vec::new());
                        }
                        part.set_seal(Some(seal.clone()))
                            .map_err(|_| mismatched_delta(index, "seal"))?;
                    }
                    Block::ToolCall(call) => {
                        if call.seal.as_ref() == Some(seal) {
                            return Ok(Vec::new());
                        }
                        call.seal = Some(seal.clone());
                    }
                    _ => return Err(mismatched_delta(index, "seal")),
                }
                if should_emit
                    && let Some(signature) =
                        encode_seal(Some(seal), Target::Response, cx, "stream.content")?
                {
                    let part = Part {
                        thought_signature: Some(signature),
                        ..Part::default()
                    };
                    self.part_frame(part, cx).map(|frame| vec![frame])
                } else {
                    Ok(Vec::new())
                }
            }
            BlockDelta::Redacted => {
                if let Some(open) = self.open.get_mut(&index)
                    && let Block::Reasoning(part) = &mut open.block
                {
                    part.redact();
                    return Ok(Vec::new());
                }
                Err(mismatched_delta(index, "redaction"))
            }
            BlockDelta::Native {
                protocol: PROTOCOL,
                json,
            } => {
                let part = <Part as serde::Deserialize>::deserialize(json)
                    .map_err(|error| crate::error::json(PROTOCOL, &error))?;
                self.part_frame(part, cx).map(|frame| vec![frame])
            }
            BlockDelta::Native { .. } => {
                cx.diagnose(
                    DiagnosticKind::Dropped,
                    PROTOCOL,
                    "stream.native",
                    "foreign native stream delta was omitted",
                )?;
                Ok(Vec::new())
            }
        }
    }

    fn emit_text_delta(
        &mut self,
        index: u32,
        text: String,
        kind: StreamingKind,
        cx: &CodecContext,
    ) -> Result<Vec<SseEvent>> {
        let block = {
            let open = self
                .open
                .get_mut(&index)
                .ok_or_else(|| mismatched_delta(index, "text"))?;
            let matches = matches!(
                (&open.block, kind),
                (Block::Text(_), StreamingKind::Text)
                    | (Block::Reasoning(_), StreamingKind::Reasoning)
                    | (Block::Refusal(_), StreamingKind::Refusal)
            );
            if !matches {
                return Err(mismatched_delta(index, "text kind"));
            }
            if let Block::Reasoning(part) = &open.block
                && part.content().is_redacted()
            {
                return Err(mismatched_delta(index, "text on redacted reasoning"));
            }
            let first_emission = !open.emitted;
            open.emitted = true;
            match &mut open.block {
                Block::Text(part) => {
                    // Provider metadata is sent only with the first fragment.
                    if first_emission {
                        let mut part = std::mem::take(part);
                        part.edit_clearing_spans(|value| value.push_str(&text));
                        Block::Text(part)
                    } else {
                        Block::text(text)
                    }
                }
                Block::Reasoning(part) => {
                    let mut part = if first_emission {
                        std::mem::take(part)
                    } else {
                        mpx_model::ReasoningBlock::omitted()
                    };
                    part.append_text(&text);
                    Block::Reasoning(part)
                }
                Block::Refusal(mpx_model::RefusalBlock {
                    text: target,
                    extensions,
                    ..
                }) => {
                    let text = if first_emission {
                        target.push_str(&text);
                        std::mem::take(target)
                    } else {
                        text
                    };
                    Block::Refusal(mpx_model::RefusalBlock {
                        text,
                        // Part fields such as a signature go out once.
                        extensions: if first_emission {
                            std::mem::take(extensions)
                        } else {
                            Extensions::new()
                        },
                    })
                }
                _ => return Err(mismatched_delta(index, "text kind")),
            }
        };
        let part =
            encode_part(&block, "stream.content", Target::Response, cx)?.ok_or_else(|| {
                Error::InvalidRequest {
                    protocol: Some(PROTOCOL),
                    message: "text stream delta was unexpectedly omitted".to_owned(),
                }
            })?;
        self.part_frame(part, cx).map(|frame| vec![frame])
    }

    fn flush_block(&mut self, index: u32, cx: &CodecContext) -> Result<Vec<SseEvent>> {
        let Some(open) = self.open.remove(&index) else {
            return Ok(Vec::new());
        };
        self.flush_entry(&open, cx)
    }

    fn flush_all(&mut self, cx: &CodecContext) -> Result<Vec<SseEvent>> {
        let entries = std::mem::take(&mut self.open);
        let mut frames = Vec::new();
        for (_, open) in entries {
            frames.extend(self.flush_entry(&open, cx)?);
        }
        Ok(frames)
    }

    fn flush_entry(&mut self, open: &EncoderBlock, cx: &CodecContext) -> Result<Vec<SseEvent>> {
        if open.emitted {
            return Ok(Vec::new());
        }
        let Some(part) = encode_part(&open.block, "stream.content", Target::Response, cx)? else {
            return Ok(Vec::new());
        };
        // A Responses item can contain only encrypted reasoning, with no thought text to send.
        if part.text.as_deref() == Some("")
            && part.extra.is_empty()
            && open
                .block
                .as_reasoning()
                .and_then(mpx_model::ReasoningBlock::seal)
                .is_some_and(|seal| seal.protocol == Protocol::Responses)
        {
            return Ok(Vec::new());
        }
        Ok(vec![self.part_frame(part, cx)?])
    }

    fn part_frame(&mut self, part: Part, cx: &CodecContext) -> Result<SseEvent> {
        let extra = self.take_response_extra(cx)?;
        let response = response_chunk(
            vec![part],
            None,
            None,
            nonempty(&self.model),
            nonempty(&self.id),
            extra,
        );
        crate::sse::json_data(PROTOCOL, &response)
    }

    fn final_frame(&mut self, cx: &CodecContext) -> Result<SseEvent> {
        self.finished = true;
        let usage = match &self.usage {
            Some(usage) => Some(encode_usage(usage, cx)?),
            None => None,
        };
        let finish_reason = self
            .stop_reason
            .as_ref()
            .map(|reason| encode_finish_reason(reason, &mut self.candidate_fields));
        let mut response = response_chunk(
            Vec::new(),
            finish_reason,
            usage,
            nonempty(&self.model),
            nonempty(&self.id),
            self.take_response_extra(cx)?,
        );
        response.prompt_feedback = prompt_feedback(std::mem::take(&mut self.feedback_fields));
        if let Some(candidate) = response.candidates.first_mut() {
            candidate.extra = std::mem::take(&mut self.candidate_fields);
            if !candidate.extra.contains_key(GROUNDING_METADATA)
                && let Some(grounding) = grounding_metadata(&self.searches)
            {
                candidate
                    .extra
                    .insert(GROUNDING_METADATA.to_owned(), grounding);
            }
            if let Some(token) = self.continuation_token.take() {
                candidate
                    .extra
                    .insert(CONTINUATION_TOKEN_FIELD.to_owned(), token);
            }
        }
        crate::sse::json_data(PROTOCOL, &response)
    }

    fn take_response_extra(&mut self, cx: &CodecContext) -> Result<Map<String, Value>> {
        std::mem::take(&mut self.extensions)
            .response_header_wire_for(PROTOCOL, cx, "stream.extra")
            .map(response_fields)
    }
}

fn mismatched_delta(index: u32, kind: &str) -> Error {
    Error::InvalidRequest {
        protocol: Some(PROTOCOL),
        message: format!("{kind} delta does not match open block {index}"),
    }
}
