use serde_json::{Map, Value};

use crate::json::nonempty;
use crate::{
    AdapterContext, BlockDelta, ContentBlock, DiagnosticKind, Error, Extra, Protocol, Result,
    SseEvent, StopReason, StreamDecoder, StreamEncoder, StreamEvent, ToolArguments, Usage,
};

use super::{
    CONTINUATION_TOKEN_FIELD,
    conversion::{
        GROUNDING_METADATA, Origin, PROMPT_FEEDBACK, Target, decode_blocks,
        decode_error_from_value, decode_safety, decode_usage, encode_error_value,
        encode_finish_reason, encode_part, encode_safety, encode_seal, encode_usage,
        grounding_block, grounding_metadata, normalized_stop_reason, prompt_feedback,
        prompt_feedback_fields, response_chunk, response_extras, response_fields,
        retain_finish_reason, take_candidate_extra, take_continuation_token,
    },
    wire::{GenerateContentResponse, Part, PromptFeedback},
};

const PROTOCOL: Protocol = Protocol::GenerateContent;

#[derive(Debug, Default)]
pub(super) struct GeminiStreamDecoder {
    started: bool,
    stopped: bool,
    next_index: u32,
    open: Option<OpenKind>,
    saw_tool_call: bool,
    pending_usage: Option<Usage>,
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
    fn decode(&mut self, frame: SseEvent, cx: &AdapterContext) -> Result<Vec<StreamEvent>> {
        if self.stopped {
            return Ok(Vec::new());
        }
        if frame.data.trim().is_empty() {
            return Ok(vec![StreamEvent::Ping]);
        }
        if crate::sse::is_done(&frame) {
            return Ok(self.terminal_events());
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
            return Ok(vec![decode_error_from_value(value)?]);
        }
        let wire: GenerateContentResponse =
            serde_json::from_value(value).map_err(|error| Error::json(PROTOCOL, error))?;
        self.decode_response(wire, cx)
    }

    fn finish(&mut self, _cx: &AdapterContext) -> Result<Vec<StreamEvent>> {
        if self.stopped {
            Ok(Vec::new())
        } else {
            Err(Error::Interrupted {
                message: "Gemini stream ended before its finish reason".to_owned(),
            })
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
            events.push(StreamEvent::Usage { usage });
        }
        events.push(StreamEvent::MessageStop {
            stop_reason: crate::response::normalize_tool_stop_reason(
                StopReason::EndTurn,
                self.saw_tool_call,
            ),
        });
        self.stopped = true;
        events
    }

    fn decode_response(
        &mut self,
        mut wire: GenerateContentResponse,
        cx: &AdapterContext,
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
                id: wire.response_id.clone().unwrap_or_default(),
                model: wire.model_version.clone().unwrap_or_default(),
                extra: response_extras(std::mem::take(&mut wire.extra), Map::new(), Map::new()),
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
            retain_finish_reason(finish_reason.as_ref(), &mut candidate.extra);
            let search = grounding_block(&candidate.extra);
            let mut fields = Map::new();
            if let Some(token) = take_continuation_token(&mut candidate.extra) {
                fields.insert(CONTINUATION_TOKEN_FIELD.to_owned(), token);
            }
            if let Some(extra) = response_extras(fields, candidate.extra, feedback) {
                events.push(StreamEvent::ResponseMetadata { extra });
            }
            if !candidate.safety_ratings.is_empty() {
                events.push(StreamEvent::Safety {
                    ratings: decode_safety(candidate.safety_ratings),
                });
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
        } else if let Some(extra) = response_extras(Map::new(), Map::new(), feedback) {
            events.push(StreamEvent::ResponseMetadata { extra });
        }

        let usage = wire.usage_metadata.map(|usage| decode_usage(Some(usage)));
        let finishing = finish_reason.is_some() || blocked || empty_reply;
        if finishing {
            close_open(&mut self.open, &mut events);
            if let Some(usage) = usage.or_else(|| self.pending_usage.take()) {
                events.push(StreamEvent::Usage { usage });
            }
        } else if usage.is_some() {
            self.pending_usage = usage;
        }
        if finishing {
            let stop_reason =
                normalized_stop_reason(finish_reason.as_ref(), blocked, self.saw_tool_call);
            events.push(StreamEvent::MessageStop { stop_reason });
            self.stopped = true;
        }
        Ok(events)
    }

    fn emit_block(&mut self, block: ContentBlock, events: &mut Vec<StreamEvent>) {
        match block {
            ContentBlock::Text { text, extra } => {
                let code = extra.as_ref().is_some_and(|extra| {
                    ["executableCode", "codeExecutionResult"]
                        .iter()
                        .any(|key| extra.fields.contains_key(*key))
                });
                if extra.is_some() {
                    // A signed (or otherwise annotated) text part keeps its
                    // own fields, so it opens a block of its own.
                    close_open(&mut self.open, events);
                }
                self.emit_streaming_text(StreamingKind::Text, text, extra, None, events);
                if code {
                    // Rendered code execution is one whole part.
                    close_open(&mut self.open, events);
                }
            }
            ContentBlock::Reasoning {
                text,
                summary,
                seal,
                redacted,
                extra,
            } => {
                let mut text = text;
                if !summary.is_empty() {
                    if !text.is_empty() {
                        text.push('\n');
                    }
                    text.push_str(&summary.join("\n"));
                }
                self.emit_streaming_text(StreamingKind::Reasoning, text, extra, seal, events);
                if redacted && let Some(open) = self.open {
                    events.push(StreamEvent::BlockDelta {
                        index: open.index,
                        delta: BlockDelta::Redacted,
                    });
                }
            }
            ContentBlock::Refusal { text, extra } => {
                self.emit_streaming_text(StreamingKind::Refusal, text, extra, None, events);
            }
            ContentBlock::ToolCall {
                executor,
                id,
                name,
                arguments,
                seal,
                extra,
            } => {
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
                    block: ContentBlock::ToolCall {
                        executor,
                        id: id.into(),
                        name,
                        arguments: ToolArguments::new(""),
                        seal,
                        extra,
                    },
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
        extra: Option<Extra>,
        seal: Option<crate::ReasoningSeal>,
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
                    StreamingKind::Text => ContentBlock::Text {
                        text: String::new(),
                        extra,
                    },
                    StreamingKind::Reasoning => ContentBlock::Reasoning {
                        text: String::new(),
                        summary: Vec::new(),
                        seal: seal.clone(),
                        redacted: false,
                        extra,
                    },
                    StreamingKind::Refusal => ContentBlock::Refusal {
                        text: String::new(),
                        extra,
                    },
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
    extra: Option<Extra>,
    continuation_token: Option<Value>,
    candidate_fields: Map<String, Value>,
    feedback_fields: Map<String, Value>,
    safety: Vec<crate::SafetyRating>,
    searches: Vec<ContentBlock>,
    open: Option<EncoderBlock>,
    usage: Option<Usage>,
    stop_reason: Option<StopReason>,
    finished: bool,
    errored: bool,
}

#[derive(Debug)]
struct EncoderBlock {
    index: u32,
    block: ContentBlock,
    emitted: bool,
}

impl StreamEncoder for GeminiStreamEncoder {
    fn encode(&mut self, event: StreamEvent, cx: &AdapterContext) -> Result<Vec<SseEvent>> {
        match event {
            StreamEvent::MessageStart {
                id,
                model,
                mut extra,
                ..
            } => {
                let frames = self.flush_open(cx)?;
                self.id = id;
                self.model = model;
                self.continuation_token = None;
                self.candidate_fields.clear();
                self.feedback_fields.clear();
                self.safety.clear();
                self.searches.clear();
                if let Some(extra) = extra.as_mut().filter(|extra| extra.protocol == PROTOCOL) {
                    self.continuation_token = take_continuation_token(&mut extra.fields);
                    self.candidate_fields = take_candidate_extra(extra);
                    self.feedback_fields = extra.take_sub_object(PROMPT_FEEDBACK);
                }
                self.extra = extra;
                Ok(frames)
            }
            StreamEvent::BlockStart { index, mut block } => {
                let frames = self.flush_open(cx)?;
                if matches!(block, ContentBlock::WebSearchResult { .. }) {
                    // Gemini reports searches as the candidate's groundingMetadata.
                    self.searches.push(block);
                    return Ok(frames);
                }
                crate::openai_responses::strip_block_bookkeeping(&mut block);
                if let ContentBlock::ToolCall { arguments, .. } = &mut block
                    && arguments.as_str() == "{}"
                {
                    arguments.as_mut_string().clear();
                }
                self.open = Some(EncoderBlock {
                    index,
                    block,
                    emitted: false,
                });
                Ok(frames)
            }
            StreamEvent::BlockDelta { index, delta } => self.encode_delta(index, &delta, cx),
            StreamEvent::BlockStop { index } => {
                if self.open.as_ref().is_some_and(|open| open.index == index) {
                    self.flush_open(cx)
                } else {
                    Ok(Vec::new())
                }
            }
            StreamEvent::UsageUpdate { usage } => {
                self.usage
                    .get_or_insert_with(Usage::default)
                    .apply_update(&usage);
                Ok(Vec::new())
            }
            StreamEvent::Usage { usage } => {
                self.usage = Some(usage);
                Ok(Vec::new())
            }
            StreamEvent::MessageStop { stop_reason } => {
                let mut frames = self.flush_open(cx)?;
                self.stop_reason = Some(stop_reason);
                if !self.finished && !self.errored {
                    frames.push(self.final_frame(cx)?);
                }
                Ok(frames)
            }
            StreamEvent::Error { error } => {
                self.errored = true;
                self.finished = true;
                Ok(vec![crate::sse::json_data(
                    PROTOCOL,
                    &encode_error_value(&error),
                )?])
            }
            StreamEvent::ResponseMetadata { mut extra } if extra.protocol == PROTOCOL => {
                if let Some(token) = extra.fields.remove(CONTINUATION_TOKEN_FIELD) {
                    self.continuation_token = Some(token);
                }
                self.candidate_fields
                    .extend(take_candidate_extra(&mut extra));
                self.feedback_fields
                    .extend(extra.take_sub_object(PROMPT_FEEDBACK));
                Ok(Vec::new())
            }
            StreamEvent::Safety { ratings } => {
                self.safety = ratings;
                Ok(Vec::new())
            }
            StreamEvent::ResponseMetadata { .. }
            | StreamEvent::ResponseId { .. }
            | StreamEvent::ServiceTier { .. } => Ok(Vec::new()),
            // Gemini streams have no keepalive event, and an empty `data:`
            // frame breaks clients that parse every event as JSON.
            StreamEvent::Ping => Ok(Vec::new()),
        }
    }

    fn finish(&mut self, cx: &AdapterContext) -> Result<Vec<SseEvent>> {
        if self.finished {
            return Ok(Vec::new());
        }
        let mut frames = self.flush_open(cx)?;
        if !self.errored {
            frames.push(self.final_frame(cx)?);
        }
        Ok(frames)
    }
}

impl GeminiStreamEncoder {
    fn encode_delta(
        &mut self,
        index: u32,
        delta: &BlockDelta,
        cx: &AdapterContext,
    ) -> Result<Vec<SseEvent>> {
        if self.open.as_ref().is_none_or(|open| open.index != index) {
            return Err(Error::InvalidRequest {
                protocol: PROTOCOL,
                message: format!("stream delta references unopened block {index}"),
            });
        }
        match delta {
            BlockDelta::ScoredText { text, refusal, .. } => {
                cx.diagnose(
                    DiagnosticKind::Dropped,
                    PROTOCOL,
                    "stream.logprobs",
                    "token scores are unavailable in this Gemini encoding",
                )?;
                let kind = if *refusal {
                    StreamingKind::Refusal
                } else {
                    StreamingKind::Text
                };
                self.emit_text_delta(index, text.clone(), kind, cx)
            }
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
            BlockDelta::Reasoning(text) | BlockDelta::ReasoningSummary(text) => {
                self.emit_text_delta(index, text.clone(), StreamingKind::Reasoning, cx)
            }
            BlockDelta::Refusal(text) => {
                self.emit_text_delta(index, text.clone(), StreamingKind::Refusal, cx)
            }
            BlockDelta::ToolArguments(arguments) => {
                if let Some(open) = &mut self.open
                    && let ContentBlock::ToolCall {
                        arguments: target, ..
                    } = &mut open.block
                {
                    target.as_mut_string().push_str(arguments);
                    return Ok(Vec::new());
                }
                Err(mismatched_delta(index, "tool arguments"))
            }
            BlockDelta::Seal(seal) => {
                let open = self
                    .open
                    .as_mut()
                    .ok_or_else(|| mismatched_delta(index, "seal"))?;
                let should_emit =
                    open.emitted && matches!(open.block, ContentBlock::Reasoning { .. });
                let (ContentBlock::Reasoning { seal: target, .. }
                | ContentBlock::ToolCall { seal: target, .. }) = &mut open.block
                else {
                    return Err(mismatched_delta(index, "seal"));
                };
                if target.as_ref() == Some(seal) {
                    return Ok(Vec::new());
                }
                *target = Some(seal.clone());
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
                if let Some(open) = &mut self.open
                    && let ContentBlock::Reasoning { redacted, .. } = &mut open.block
                {
                    *redacted = true;
                    return Ok(Vec::new());
                }
                Err(mismatched_delta(index, "redaction"))
            }
            BlockDelta::Native {
                protocol: PROTOCOL,
                json,
            } => {
                let part = <Part as serde::Deserialize>::deserialize(json)
                    .map_err(|error| Error::json(PROTOCOL, error))?;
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
        cx: &AdapterContext,
    ) -> Result<Vec<SseEvent>> {
        let block = {
            let open = self
                .open
                .as_mut()
                .ok_or_else(|| mismatched_delta(index, "text"))?;
            let matches = matches!(
                (&open.block, kind),
                (ContentBlock::Text { .. }, StreamingKind::Text)
                    | (ContentBlock::Reasoning { .. }, StreamingKind::Reasoning)
                    | (ContentBlock::Refusal { .. }, StreamingKind::Refusal)
            );
            if !matches {
                return Err(mismatched_delta(index, "text kind"));
            }
            let first_emission = !open.emitted;
            open.emitted = true;
            match &mut open.block {
                ContentBlock::Text {
                    text: target,
                    extra,
                } => {
                    target.push_str(&text);
                    ContentBlock::Text {
                        text: if first_emission { target.clone() } else { text },
                        // Part fields such as a signature go out once.
                        extra: if first_emission { extra.clone() } else { None },
                    }
                }
                ContentBlock::Reasoning {
                    text: target,
                    summary,
                    seal,
                    redacted,
                    extra,
                } => {
                    target.push_str(&text);
                    ContentBlock::Reasoning {
                        text: if first_emission { target.clone() } else { text },
                        summary: if first_emission {
                            summary.clone()
                        } else {
                            Vec::new()
                        },
                        seal: if first_emission { seal.clone() } else { None },
                        redacted: *redacted,
                        extra: if first_emission { extra.clone() } else { None },
                    }
                }
                ContentBlock::Refusal {
                    text: target,
                    extra,
                } => {
                    target.push_str(&text);
                    ContentBlock::Refusal {
                        text: if first_emission { target.clone() } else { text },
                        // Part fields such as a signature go out once.
                        extra: if first_emission { extra.clone() } else { None },
                    }
                }
                _ => return Err(mismatched_delta(index, "text kind")),
            }
        };
        let part =
            encode_part(&block, "stream.content", Target::Response, cx)?.ok_or_else(|| {
                Error::InvalidRequest {
                    protocol: PROTOCOL,
                    message: "text stream delta was unexpectedly omitted".to_owned(),
                }
            })?;
        self.part_frame(part, cx).map(|frame| vec![frame])
    }

    fn flush_open(&mut self, cx: &AdapterContext) -> Result<Vec<SseEvent>> {
        let Some(open) = self.open.take() else {
            return Ok(Vec::new());
        };
        if open.emitted {
            return Ok(Vec::new());
        }
        let Some(part) = encode_part(&open.block, "stream.content", Target::Response, cx)? else {
            return Ok(Vec::new());
        };
        // A Responses item can contain only encrypted reasoning, with no thought text to send.
        if part.text.as_deref() == Some("")
            && part.extra.is_empty()
            && matches!(
                &open.block,
                ContentBlock::Reasoning { seal: Some(seal), .. }
                    if seal.protocol == Protocol::Responses
            )
        {
            return Ok(Vec::new());
        }
        Ok(vec![self.part_frame(part, cx)?])
    }

    fn part_frame(&mut self, part: Part, cx: &AdapterContext) -> Result<SseEvent> {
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

    fn final_frame(&mut self, cx: &AdapterContext) -> Result<SseEvent> {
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
            candidate.safety_ratings = encode_safety(&self.safety, cx)?;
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

    fn take_response_extra(&mut self, cx: &AdapterContext) -> Result<Map<String, Value>> {
        Extra::response_header_for(self.extra.take().as_ref(), PROTOCOL, cx, "stream.extra")
            .map(|extra| response_fields(extra.fields))
    }
}

fn mismatched_delta(index: u32, kind: &str) -> Error {
    Error::InvalidRequest {
        protocol: PROTOCOL,
        message: format!("{kind} delta does not match open block {index}"),
    }
}
