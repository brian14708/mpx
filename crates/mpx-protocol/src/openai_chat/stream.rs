use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

use crate::{
    AdapterContext, BlockDelta, ClientContext, ContentBlock, DiagnosticKind, Error, Protocol,
    ReasoningSeal, Result, SseEvent, StopReason, StreamDecoder, StreamEncoder, StreamEvent,
    ToolArguments, ToolCallId, Usage, response::normalize_tool_stop_reason,
    tool::unique_tool_call_id,
};

use super::{
    adapter::{
        decode_reasoning_block, decode_usage, delta_for_native, encode_usage, error_envelope,
        hidden_tool_call, make_extra, put_custom_call, put_thought_signature,
        reasoning_details_text, same_extra, split_response_extra, stream_error, take_custom_call,
        take_thought_signature,
    },
    wire::{
        ChunkWire, DeltaToolCallWire, DeltaWire, FinishReason, FunctionCallWire, StreamChoiceWire,
        ToolCallKind, UsageWire, WireRole,
    },
};

#[derive(Debug, Default)]
pub(crate) struct ChatStreamDecoder {
    started: bool,
    service_tier: Option<String>,
    stopped: bool,
    next_block: u32,
    ordinary: Option<OrdinaryBlock>,
    calls: Vec<StreamCall>,
    live: Option<usize>,
    last_wire_index: Option<u32>,
    saw_tool_calls: bool,
    saw_output: bool,
    early_usage: bool,
    choice_index: Option<u32>,
    pending_stop: Option<StopReason>,
    pending_usage: Option<Usage>,
}

#[derive(Debug)]
struct OrdinaryBlock {
    index: u32,
    kind: OrdinaryKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OrdinaryKind {
    Text,
    Reasoning,
    Refusal,
}

/// One streamed tool call.
///
/// A call streams live while it is the only one in progress. A call whose
/// fragments interleave with the live call's (index 0, 1, 0, 1), or which has
/// no name yet, is held and released whole, in index order, at the finish.
#[derive(Debug)]
struct StreamCall {
    wire_index: u32,
    wire_id: Option<String>,
    id: String,
    name: String,
    arguments: String,
    custom: bool,
    extra: Map<String, Value>,
    seal: Option<ReasoningSeal>,
    state: CallState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CallState {
    Held,
    Live(u32),
    Done,
}

/// Keys that never carry content: they must not open a native block, which
/// would also close and fragment the open text block.
const NO_CONTENT_KEYS: &[&str] = &[
    "logprobs",
    "reasoning_details",
    "extra_content",
    "obfuscation",
];

/// Removes null values, keys without content, and empty legacy calls.
fn meaningful_extra(mut fields: Map<String, Value>) -> Map<String, Value> {
    fields.retain(|key, value| {
        if value.is_null() || NO_CONTENT_KEYS.contains(&key.as_str()) {
            return false;
        }
        if key == "function_call" {
            let empty = |field: &str| {
                value
                    .get(field)
                    .is_none_or(|value| value.is_null() || value.as_str() == Some(""))
            };
            return !(empty("name") && empty("arguments"));
        }
        true
    });
    fields
}

/// Splits delta content into text and thinking.
///
/// Mistral sends typed parts: `[{"type":"thinking","thinking":[{"type":"text",
/// "text":"..."}]}, {"type":"text","text":"ok"}]`.
fn content_text(content: Value) -> (String, String) {
    match content {
        Value::String(text) => (text, String::new()),
        Value::Array(parts) => {
            let mut text = String::new();
            let mut thinking = String::new();
            for part in parts {
                match part.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        text.push_str(part.get("text").and_then(Value::as_str).unwrap_or_default());
                    }
                    Some("thinking") => match part.get("thinking") {
                        Some(Value::String(value)) => thinking.push_str(value),
                        Some(Value::Array(inner)) => {
                            for value in inner {
                                thinking.push_str(
                                    value
                                        .get("text")
                                        .and_then(Value::as_str)
                                        .unwrap_or_default(),
                                );
                            }
                        }
                        _ => {}
                    },
                    _ => {}
                }
            }
            (text, thinking)
        }
        _ => (String::new(), String::new()),
    }
}

fn json_complete(arguments: &str) -> bool {
    serde_json::from_str::<serde::de::IgnoredAny>(arguments).is_ok()
}

impl ChatStreamDecoder {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    const fn next_index(&mut self) -> u32 {
        let index = self.next_block;
        self.next_block = self.next_block.saturating_add(1);
        index
    }

    fn ensure_started(&mut self, chunk: &mut ChunkWire, events: &mut Vec<StreamEvent>) {
        let service_tier = crate::json::take_str(&mut chunk.extra, "service_tier");
        if !self.started {
            self.started = true;
            let mut extra = chunk.extra.clone();
            if let Some(object) = &chunk.object {
                extra.insert("object".to_owned(), Value::String(object.clone()));
            }
            extra.insert("created".to_owned(), Value::from(chunk.created));
            events.push(StreamEvent::MessageStart {
                id: chunk.id.clone(),
                model: chunk.model.clone(),
                extra: super::adapter::response_extras(extra, Map::new(), Map::new()),
            });
        }
        if service_tier.is_some() && service_tier != self.service_tier {
            self.service_tier.clone_from(&service_tier);
            events.push(StreamEvent::ServiceTier { service_tier });
        }
    }

    fn close_ordinary(&mut self, events: &mut Vec<StreamEvent>) {
        if let Some(ordinary) = self.ordinary.take() {
            events.push(StreamEvent::BlockStop {
                index: ordinary.index,
            });
        }
    }

    fn close_live(&mut self, events: &mut Vec<StreamEvent>) {
        if let Some(live) = self.live.take()
            && let Some(call) = self.calls.get_mut(live)
            && let CallState::Live(index) = call.state
        {
            call.state = CallState::Done;
            events.push(StreamEvent::BlockStop { index });
        }
    }

    /// Closes every block, releasing held calls whole in index order.
    fn close_all(&mut self, events: &mut Vec<StreamEvent>) {
        self.close_ordinary(events);
        self.close_live(events);
        let mut held: Vec<usize> = (0..self.calls.len())
            .filter(|&position| self.calls[position].state == CallState::Held)
            .collect();
        held.sort_by_key(|&position| self.calls[position].wire_index);
        for position in held {
            if self.calls[position].name.is_empty() {
                // A call that never named a function runs nowhere.
                self.calls[position].state = CallState::Done;
                continue;
            }
            self.start_call(position, events);
            self.close_live(events);
        }
    }

    fn terminate(&mut self, events: &mut Vec<StreamEvent>) {
        if self.stopped {
            return;
        }
        if self.pending_stop.is_none() && !self.saw_output {
            self.stopped = true;
            events.push(StreamEvent::Error {
                error: crate::ApiError::new(
                    crate::ApiErrorKind::BadResponse,
                    "Chat Completions stream ended without output or a finish reason",
                ),
            });
            return;
        }
        self.close_all(events);
        if let Some(usage) = self.pending_usage.take() {
            events.push(StreamEvent::Usage { usage });
        }
        // A `tool_calls` finish whose calls were all dropped ends the turn.
        let stop_reason = normalize_tool_stop_reason(
            self.pending_stop.take().unwrap_or(StopReason::EndTurn),
            self.saw_tool_calls,
        );
        events.push(StreamEvent::MessageStop { stop_reason });
        self.stopped = true;
    }

    fn ordinary_block(&mut self, kind: OrdinaryKind, text: String, events: &mut Vec<StreamEvent>) {
        self.ordinary_block_with_scores(kind, text, Vec::new(), events);
    }

    fn ordinary_block_with_scores(
        &mut self,
        kind: OrdinaryKind,
        text: String,
        scores: Vec<crate::TokenLogprob>,
        events: &mut Vec<StreamEvent>,
    ) {
        if text.is_empty() && scores.is_empty() {
            return;
        }
        self.saw_output = true;
        if self
            .ordinary
            .as_ref()
            .is_some_and(|block| block.kind != kind)
        {
            self.close_ordinary(events);
        }
        let index = if let Some(block) = &self.ordinary {
            block.index
        } else {
            let index = self.next_index();
            let block = match kind {
                OrdinaryKind::Text => ContentBlock::text(""),
                OrdinaryKind::Reasoning => ContentBlock::reasoning(),
                OrdinaryKind::Refusal => ContentBlock::Refusal {
                    text: String::new(),
                    extra: None,
                },
            };
            events.push(StreamEvent::BlockStart { index, block });
            self.ordinary = Some(OrdinaryBlock { index, kind });
            index
        };
        let delta = match kind {
            OrdinaryKind::Text => BlockDelta::Text(text),
            OrdinaryKind::Reasoning => BlockDelta::Reasoning(text),
            OrdinaryKind::Refusal => BlockDelta::Refusal(text),
        };
        events.push(StreamEvent::BlockDelta {
            index,
            delta: delta.with_scores(scores),
        });
    }

    fn reasoning_value(&mut self, value: Value, events: &mut Vec<StreamEvent>) {
        let ContentBlock::Reasoning {
            text,
            summary,
            redacted,
            extra,
            ..
        } = decode_reasoning_block(value)
        else {
            return;
        };
        if text.is_empty() && summary.is_empty() && !redacted && extra.is_none() {
            return;
        }
        if self
            .ordinary
            .as_ref()
            .is_some_and(|block| block.kind != OrdinaryKind::Reasoning)
        {
            self.close_ordinary(events);
        }
        let index = if let Some(block) = &self.ordinary {
            block.index
        } else {
            let index = self.next_index();
            events.push(StreamEvent::BlockStart {
                index,
                block: ContentBlock::Reasoning {
                    text: String::new(),
                    summary: Vec::new(),
                    seal: None,
                    redacted: false,
                    extra,
                },
            });
            self.ordinary = Some(OrdinaryBlock {
                index,
                kind: OrdinaryKind::Reasoning,
            });
            index
        };
        self.saw_output |= !text.is_empty() || !summary.is_empty() || redacted;
        if !text.is_empty() {
            events.push(StreamEvent::BlockDelta {
                index,
                delta: BlockDelta::Reasoning(text),
            });
        }
        if !summary.is_empty() {
            events.push(StreamEvent::BlockDelta {
                index,
                delta: BlockDelta::ReasoningSummary(summary.join("\n")),
            });
        }
        if redacted {
            events.push(StreamEvent::BlockDelta {
                index,
                delta: BlockDelta::Redacted,
            });
        }
    }

    /// Opens a held call as the live block, with its arguments so far.
    fn start_call(&mut self, position: usize, events: &mut Vec<StreamEvent>) {
        let index = self.next_index();
        let call = &mut self.calls[position];
        call.state = CallState::Live(index);
        events.push(StreamEvent::BlockStart {
            index,
            block: ContentBlock::ToolCall {
                executor: crate::ToolExecutor::Client,
                id: ToolCallId::new(call.id.clone()),
                name: call.name.clone(),
                arguments: if call.custom {
                    ToolArguments::text("")
                } else {
                    ToolArguments::new("")
                },
                seal: call.seal.clone(),
                extra: make_extra(call.extra.clone()),
            },
        });
        if !call.arguments.is_empty() {
            events.push(StreamEvent::BlockDelta {
                index,
                delta: BlockDelta::ToolArguments(call.arguments.clone()),
            });
        }
        self.live = Some(position);
        self.saw_tool_calls = true;
        self.saw_output = true;
    }

    /// Starts a held call when it is named and no other call is in progress.
    fn try_start(&mut self, position: usize, events: &mut Vec<StreamEvent>) {
        let call = &self.calls[position];
        if call.state != CallState::Held || call.name.is_empty() {
            return;
        }
        let earlier_held = self.calls[..position]
            .iter()
            .any(|call| call.state == CallState::Held);
        if earlier_held {
            return;
        }
        if let Some(live) = self.live {
            if self.calls[live].custom || !json_complete(&self.calls[live].arguments) {
                return;
            }
            self.close_live(events);
        }
        self.start_call(position, events);
    }

    fn wire_index(&self, call: &DeltaToolCallWire, wire_id: Option<&String>) -> u32 {
        if let Some(index) = call.index {
            return index;
        }
        // Gemini's OpenAI-compatible stream omits `index`.
        if let Some(id) = wire_id {
            if let Some(known) = self
                .calls
                .iter()
                .find(|known| known.wire_id.as_ref() == Some(id))
            {
                return known.wire_index;
            }
            return self
                .calls
                .iter()
                .map(|known| known.wire_index.saturating_add(1))
                .max()
                .unwrap_or(0);
        }
        self.last_wire_index.unwrap_or(0)
    }

    fn tool_call(&mut self, call: DeltaToolCallWire, events: &mut Vec<StreamEvent>) {
        self.close_ordinary(events);
        let wire_id = call.id.clone().filter(|id| !id.is_empty());
        let wire_index = self.wire_index(&call, wire_id.as_ref());
        self.last_wire_index = Some(wire_index);
        let mut extra = call.extra;
        extra.extend(call.function.extra);
        let seal = take_thought_signature(&mut extra);
        let custom = call.kind == Some(ToolCallKind::Custom) || extra.contains_key("custom");
        let (name, arguments) = if custom {
            take_custom_call(&mut extra)
        } else {
            (call.function.name, call.function.arguments)
        };
        let name = name.filter(|name| !name.is_empty());
        let arguments = arguments.unwrap_or_default();
        let existing = self
            .calls
            .iter()
            .rposition(|known| known.wire_index == wire_index)
            .filter(|&position| {
                let known = &self.calls[position].wire_id;
                wire_id.is_none() || known.is_none() || known == &wire_id
            });
        let position = if let Some(position) = existing {
            let known = &mut self.calls[position];
            if known.state == CallState::Held {
                known.custom |= custom;
                if known.name.is_empty()
                    && let Some(name) = name
                {
                    known.name = name;
                }
                if known.seal.is_none() {
                    known.seal = seal;
                }
            }
            if known.wire_id.is_none() {
                known.wire_id = wire_id;
            }
            match known.state {
                CallState::Live(index) => {
                    known.arguments.push_str(&arguments);
                    if !arguments.is_empty() {
                        events.push(StreamEvent::BlockDelta {
                            index,
                            delta: BlockDelta::ToolArguments(arguments),
                        });
                    }
                }
                CallState::Held => known.arguments.push_str(&arguments),
                CallState::Done => {}
            }
            position
        } else {
            self.calls.push(StreamCall {
                wire_index,
                id: wire_id.clone().unwrap_or_else(unique_tool_call_id),
                wire_id,
                name: name.unwrap_or_default(),
                arguments,
                custom,
                extra,
                seal,
                state: CallState::Held,
            });
            self.calls.len() - 1
        };
        self.try_start(position, events);
    }

    fn native(fields: Map<String, Value>, next_index: u32, events: &mut Vec<StreamEvent>) {
        let (block, delta) = delta_for_native(fields);
        events.push(StreamEvent::BlockStart {
            index: next_index,
            block,
        });
        events.push(StreamEvent::BlockDelta {
            index: next_index,
            delta,
        });
        events.push(StreamEvent::BlockStop { index: next_index });
    }

    fn decode_delta(
        &mut self,
        delta: DeltaWire,
        scores: Option<&Value>,
        events: &mut Vec<StreamEvent>,
    ) {
        let (text, thinking) = delta.content.map(content_text).unwrap_or_default();
        let reasoning_content = delta.reasoning_content.filter(|text| !text.is_empty());
        // Some relays send the same thought under both names.
        let reasoning = delta.reasoning.filter(|value| match value {
            Value::String(text) => !text.is_empty() && reasoning_content.as_ref() != Some(text),
            value => !value.is_null(),
        });
        let details = if reasoning_content.is_none() && reasoning.is_none() {
            delta
                .reasoning_details
                .as_ref()
                .map(reasoning_details_text)
                .unwrap_or_default()
        } else {
            String::new()
        };
        if let Some(text) = reasoning_content {
            self.ordinary_block(OrdinaryKind::Reasoning, text, events);
        }
        if let Some(reasoning) = reasoning {
            self.reasoning_value(reasoning, events);
        }
        self.ordinary_block(OrdinaryKind::Reasoning, details, events);
        self.ordinary_block(OrdinaryKind::Reasoning, thinking, events);
        self.ordinary_block_with_scores(
            OrdinaryKind::Text,
            text,
            crate::logprobs::scores(scores.and_then(|value| value.get("content"))),
            events,
        );
        self.ordinary_block_with_scores(
            OrdinaryKind::Refusal,
            delta.refusal.unwrap_or_default(),
            crate::logprobs::scores(scores.and_then(|value| value.get("refusal"))),
            events,
        );
        for call in delta.tool_calls {
            self.tool_call(call, events);
        }
        let extra = meaningful_extra(delta.extra);
        if !extra.is_empty() {
            self.close_ordinary(events);
            let index = self.next_index();
            Self::native(extra, index, events);
        }
    }
}

impl StreamDecoder for ChatStreamDecoder {
    fn decode(&mut self, frame: SseEvent, cx: &AdapterContext) -> Result<Vec<StreamEvent>> {
        if self.stopped {
            return Ok(Vec::new());
        }
        if crate::sse::is_done(&frame) {
            let mut events = Vec::new();
            self.terminate(&mut events);
            return Ok(events);
        }
        if frame.data.is_empty() || crate::sse::event_name(&frame) == Some("ping") {
            return Ok(vec![StreamEvent::Ping]);
        }
        let mut chunk: ChunkWire =
            crate::json::from_slice(Protocol::ChatCompletions, frame.data.as_bytes())?;
        if let Some(error) = stream_error(&chunk) {
            self.stopped = true;
            return Ok(vec![StreamEvent::Error { error }]);
        }
        let mut events = Vec::new();
        self.ensure_started(&mut chunk, &mut events);

        if self.choice_index.is_none() {
            self.choice_index = chunk.choices.first().and_then(|choice| choice.index);
        }
        let selected = self
            .choice_index
            .and_then(|selected| {
                chunk
                    .choices
                    .iter()
                    .position(|choice| choice.index == Some(selected))
            })
            .or_else(|| {
                chunk
                    .choices
                    .first()
                    .filter(|choice| choice.index.is_none())
                    .map(|_| 0)
            });
        for (position, choice) in chunk.choices.into_iter().enumerate() {
            if selected != Some(position) {
                let index = choice
                    .index
                    .map_or_else(|| position.to_string(), |index| index.to_string());
                cx.diagnose(
                    DiagnosticKind::Dropped,
                    Protocol::ChatCompletions,
                    format!("choices[{index}]"),
                    "the model response can represent only one choice",
                )?;
                continue;
            }
            self.decode_delta(choice.delta, choice.extra.get("logprobs"), &mut events);
            let extra = meaningful_extra(choice.extra);
            if !extra.is_empty() {
                self.close_ordinary(&mut events);
                let index = self.next_index();
                Self::native(extra, index, &mut events);
            }
            // Some vendors send `"finish_reason": ""` on every unfinished chunk.
            if let Some(finish) = choice
                .finish_reason
                .filter(|finish| !finish.as_str().is_empty())
            {
                self.pending_stop = Some(StopReason::from(&finish));
                self.close_all(&mut events);
            }
        }

        if let Some(usage) = chunk.usage {
            let usage = decode_usage(Some(usage));
            if self.pending_stop.is_some() {
                self.pending_usage = Some(usage);
                self.terminate(&mut events);
            } else {
                // Usage before the finish (or before content) does not end
                // the stream; its prompt counts are reported once, early.
                if !self.early_usage
                    && (usage.input_tokens != 0
                        || usage.cached_input_tokens.is_some()
                        || !usage.cache_writes.is_empty())
                {
                    self.early_usage = true;
                    events.push(StreamEvent::Usage {
                        usage: Usage {
                            input_tokens: usage.input_tokens,
                            cached_input_tokens: usage.cached_input_tokens,
                            cache_writes: usage.cache_writes.clone(),
                            ..Usage::default()
                        },
                    });
                }
                self.pending_usage = Some(usage);
            }
        }
        Ok(events)
    }

    fn finish(&mut self, _cx: &AdapterContext) -> Result<Vec<StreamEvent>> {
        if !self.stopped && self.pending_stop.is_none() {
            return Err(Error::Interrupted {
                message: "Chat Completions stream ended before a finish reason or [DONE]"
                    .to_owned(),
            });
        }
        let mut events = Vec::new();
        self.terminate(&mut events);
        Ok(events)
    }
}

#[derive(Debug)]
pub(crate) struct ChatStreamEncoder {
    include_usage: bool,
    id: String,
    model: String,
    service_tier: Option<String>,
    created: u64,
    started: bool,
    stop_emitted: bool,
    done_emitted: bool,
    next_tool: u32,
    tools: BTreeMap<u32, (u32, bool)>,
    hidden: BTreeSet<u32>,
    saw_tool_calls: bool,
    pending_usage: Option<Usage>,
}

impl ChatStreamEncoder {
    pub(crate) fn new(client: &ClientContext) -> Self {
        Self {
            include_usage: client.include_usage(),
            id: "chatcmpl-0".to_owned(),
            model: String::new(),
            service_tier: None,
            created: 0,
            started: false,
            stop_emitted: false,
            done_emitted: false,
            next_tool: 0,
            tools: BTreeMap::new(),
            hidden: BTreeSet::new(),
            saw_tool_calls: false,
            pending_usage: None,
        }
    }

    fn start(
        &mut self,
        id: String,
        model: String,
        extra: Option<&crate::Extra>,
        cx: &AdapterContext,
    ) -> Result<Vec<SseEvent>> {
        if self.started {
            return Ok(Vec::new());
        }
        self.started = true;
        if !id.is_empty() {
            self.id = id;
        }
        self.model = model;
        let extra = split_response_extra(extra, cx)?;
        self.created = extra
            .created
            .filter(|created| *created != 0)
            .unwrap_or_else(crate::translator::unix_now);
        self.chunk_with(
            DeltaWire {
                role: Some(WireRole::Assistant),
                extra: extra.message.unwrap_or_default(),
                ..DeltaWire::default()
            },
            None,
            None,
            extra.fields,
            extra.choice,
        )
        .map(|frame| vec![frame])
    }

    fn ensure_started(&mut self, cx: &AdapterContext) -> Result<Vec<SseEvent>> {
        self.start(String::new(), String::new(), None, cx)
    }

    fn chunk(
        &self,
        delta: DeltaWire,
        finish_reason: Option<FinishReason>,
        usage: Option<UsageWire>,
        extra: Map<String, Value>,
    ) -> Result<SseEvent> {
        self.chunk_with(delta, finish_reason, usage, extra, Map::new())
    }

    fn chunk_with(
        &self,
        delta: DeltaWire,
        finish_reason: Option<FinishReason>,
        usage: Option<UsageWire>,
        mut extra: Map<String, Value>,
        choice_extra: Map<String, Value>,
    ) -> Result<SseEvent> {
        if let Some(tier) = &self.service_tier {
            extra.insert("service_tier".to_owned(), Value::String(tier.clone()));
        }
        let has_finish = finish_reason.is_some();
        let chunk = ChunkWire {
            id: self.id.clone(),
            object: Some("chat.completion.chunk".to_owned()),
            created: self.created,
            model: self.model.clone(),
            choices: if has_finish || usage.is_none() {
                vec![StreamChoiceWire {
                    index: Some(0),
                    delta,
                    finish_reason,
                    extra: choice_extra,
                }]
            } else {
                Vec::new()
            },
            usage,
            extra,
        };
        crate::sse::json_data(Protocol::ChatCompletions, &chunk)
    }

    fn text_chunk(&self, text: String) -> Result<SseEvent> {
        self.chunk(
            DeltaWire {
                content: Some(Value::String(text)),
                ..DeltaWire::default()
            },
            None,
            None,
            Map::new(),
        )
    }

    fn terminal(&mut self, reason: &StopReason, cx: &AdapterContext) -> Result<Vec<SseEvent>> {
        if self.stop_emitted {
            return Ok(Vec::new());
        }
        self.stop_emitted = true;
        let finish = match FinishReason::from(reason) {
            FinishReason::ToolCalls if !self.saw_tool_calls => FinishReason::Stop,
            finish => finish,
        };
        let mut frames = vec![self.chunk(DeltaWire::default(), Some(finish), None, Map::new())?];
        if self.include_usage {
            let usage = self.pending_usage.take().unwrap_or_default();
            frames.push(self.chunk(
                DeltaWire::default(),
                None,
                Some(encode_usage(&usage, cx)?),
                Map::new(),
            )?);
        }
        Ok(frames)
    }

    #[allow(clippy::too_many_arguments)]
    fn tool_start(
        &mut self,
        upstream_index: u32,
        id: &ToolCallId,
        name: &str,
        arguments: &ToolArguments,
        seal: Option<&ReasoningSeal>,
        extra: Option<&crate::Extra>,
        cx: &AdapterContext,
    ) -> Result<Vec<SseEvent>> {
        let client_index = self.next_tool;
        self.next_tool = self.next_tool.saturating_add(1);
        let custom = arguments.is_text();
        self.tools.insert(upstream_index, (client_index, custom));
        self.saw_tool_calls = true;
        let id = if id.as_str().is_empty() {
            unique_tool_call_id()
        } else {
            id.as_str().to_owned()
        };
        let mut extra = same_extra(extra, cx, "tool_call.extra")?;
        put_thought_signature(&mut extra, seal);
        let (kind, function) = if custom {
            put_custom_call(&mut extra, Some(name), Some(arguments.as_str()));
            (ToolCallKind::Custom, FunctionCallWire::default())
        } else {
            (
                ToolCallKind::Function,
                FunctionCallWire {
                    name: Some(name.to_owned()),
                    arguments: (!arguments.is_trivial()).then(|| arguments.as_str().to_owned()),
                    extra: Map::new(),
                },
            )
        };
        self.chunk(
            DeltaWire {
                tool_calls: vec![DeltaToolCallWire {
                    index: Some(client_index),
                    id: Some(id),
                    kind: Some(kind),
                    function,
                    extra,
                }],
                ..DeltaWire::default()
            },
            None,
            None,
            Map::new(),
        )
        .map(|frame| vec![frame])
    }

    fn unsupported(&self, kind: &str, cx: &AdapterContext) -> Result<Vec<SseEvent>> {
        if !cx.options.content_fallbacks {
            cx.diagnose(
                DiagnosticKind::Dropped,
                Protocol::ChatCompletions,
                "stream.block",
                format!("{kind} blocks cannot be represented in a Chat Completions stream"),
            )?;
            return Ok(Vec::new());
        }
        cx.diagnose(
            DiagnosticKind::Fallback,
            Protocol::ChatCompletions,
            "stream.block",
            format!("{kind} block became descriptive text"),
        )?;
        self.text_chunk(format!("[Unsupported {kind} content]"))
            .map(|frame| vec![frame])
    }

    fn block_start(
        &mut self,
        index: u32,
        block: &ContentBlock,
        cx: &AdapterContext,
    ) -> Result<Vec<SseEvent>> {
        Ok(match block {
            ContentBlock::Json { value, .. } => vec![self.text_chunk(value.to_string())?],
            ContentBlock::Text { text, .. } if !text.is_empty() => {
                vec![self.text_chunk(text.clone())?]
            }
            ContentBlock::Reasoning { text, summary, .. }
                if !text.is_empty() || !summary.is_empty() =>
            {
                let text = if summary.is_empty() {
                    text.clone()
                } else {
                    format!("{text}{}", summary.join("\n"))
                };
                vec![self.chunk(
                    DeltaWire {
                        reasoning_content: Some(text),
                        ..DeltaWire::default()
                    },
                    None,
                    None,
                    Map::new(),
                )?]
            }
            ContentBlock::Refusal { text, .. } if !text.is_empty() => vec![self.chunk(
                DeltaWire {
                    refusal: Some(text.clone()),
                    ..DeltaWire::default()
                },
                None,
                None,
                Map::new(),
            )?],
            ContentBlock::ToolCall { name, .. } if hidden_tool_call(name, block) => {
                // Server tools run on the provider; a client must not run them.
                self.hidden.insert(index);
                Vec::new()
            }
            ContentBlock::ToolCall {
                id,
                name,
                arguments,
                seal,
                extra,
                ..
            } => self.tool_start(
                index,
                id,
                name,
                arguments,
                seal.as_ref(),
                extra.as_ref(),
                cx,
            )?,
            ContentBlock::WebSearchResult { extra, .. }
                if extra
                    .as_ref()
                    .is_some_and(|extra| extra.protocol == Protocol::Messages) =>
            {
                // The result of an Anthropic server tool, which the client never saw.
                Vec::new()
            }
            ContentBlock::Text { .. }
            | ContentBlock::Reasoning { .. }
            | ContentBlock::Refusal { .. }
            | ContentBlock::Native {
                protocol: Protocol::ChatCompletions,
                ..
            } => Vec::new(),
            other => self.unsupported(other.kind(), cx)?,
        })
    }

    fn block_delta(
        &mut self,
        index: u32,
        delta: &BlockDelta,
        cx: &AdapterContext,
    ) -> Result<Vec<SseEvent>> {
        let mut frames = Vec::new();
        let wire_delta = match delta {
            BlockDelta::ScoredText {
                text,
                refusal,
                logprobs,
            } => {
                let mut wire = DeltaWire::default();
                let key = if *refusal {
                    wire.refusal = Some(text.clone());
                    "refusal"
                } else {
                    wire.content = Some(Value::String(text.clone()));
                    "content"
                };
                let extra =
                    Map::from_iter([("logprobs".to_owned(), serde_json::json!({(key):logprobs}))]);
                return Ok(vec![self.chunk_with(
                    wire,
                    None,
                    None,
                    Map::new(),
                    extra,
                )?]);
            }
            BlockDelta::Text(text) => DeltaWire {
                content: Some(Value::String(text.clone())),
                ..DeltaWire::default()
            },
            BlockDelta::Reasoning(text) | BlockDelta::ReasoningSummary(text) => DeltaWire {
                reasoning_content: Some(text.clone()),
                ..DeltaWire::default()
            },
            BlockDelta::Refusal(text) => DeltaWire {
                refusal: Some(text.clone()),
                ..DeltaWire::default()
            },
            BlockDelta::ToolArguments(_) if self.hidden.contains(&index) => return Ok(frames),
            BlockDelta::ToolArguments(arguments) => {
                let (client_index, custom) = if let Some(tool) = self.tools.get(&index) {
                    *tool
                } else {
                    let start = self.tool_start(
                        index,
                        &ToolCallId::new(""),
                        "",
                        &ToolArguments::new(""),
                        None,
                        None,
                        cx,
                    )?;
                    frames.extend(start);
                    self.tools.get(&index).copied().unwrap_or_default()
                };
                let mut call = DeltaToolCallWire {
                    index: Some(client_index),
                    ..DeltaToolCallWire::default()
                };
                if custom {
                    put_custom_call(&mut call.extra, None, Some(arguments));
                } else {
                    call.function.arguments = Some(arguments.clone());
                }
                DeltaWire {
                    tool_calls: vec![call],
                    ..DeltaWire::default()
                }
            }
            BlockDelta::Native { protocol, json } if *protocol == Protocol::ChatCompletions => {
                if let Ok(delta) = <DeltaWire as serde::Deserialize>::deserialize(json) {
                    delta
                } else {
                    cx.diagnose(
                        DiagnosticKind::Dropped,
                        Protocol::ChatCompletions,
                        "stream.delta",
                        "native delta is not a Chat Completions delta object",
                    )?;
                    return Ok(frames);
                }
            }
            BlockDelta::Seal(_) if self.hidden.contains(&index) => return Ok(frames),
            BlockDelta::Native { .. }
            | BlockDelta::Annotation(_)
            | BlockDelta::Seal(_)
            | BlockDelta::Redacted => {
                cx.diagnose(
                    DiagnosticKind::Dropped,
                    Protocol::ChatCompletions,
                    "stream.delta",
                    "delta cannot be represented by Chat Completions",
                )?;
                return Ok(frames);
            }
        };
        frames.push(self.chunk(wire_delta, None, None, Map::new())?);
        Ok(frames)
    }
}

impl StreamEncoder for ChatStreamEncoder {
    fn encode(&mut self, event: StreamEvent, cx: &AdapterContext) -> Result<Vec<SseEvent>> {
        // Nothing follows the finish chunk: a keepalive there would land
        // after the client considers the stream complete.
        if self.done_emitted || self.stop_emitted {
            return Ok(Vec::new());
        }
        match &event {
            StreamEvent::MessageStart { id, model, extra } => {
                self.start(id.clone(), model.clone(), extra.as_ref(), cx)
            }
            StreamEvent::BlockStart { index, block } => {
                let mut frames = self.ensure_started(cx)?;
                frames.extend(self.block_start(*index, block, cx)?);
                Ok(frames)
            }
            StreamEvent::BlockDelta { index, delta } => {
                let mut frames = self.ensure_started(cx)?;
                frames.extend(self.block_delta(*index, delta, cx)?);
                Ok(frames)
            }
            StreamEvent::BlockStop { index } => {
                self.tools.remove(index);
                Ok(Vec::new())
            }
            StreamEvent::UsageUpdate { usage } => {
                self.pending_usage
                    .get_or_insert_with(Usage::default)
                    .apply_update(usage);
                Ok(Vec::new())
            }
            StreamEvent::Usage { usage } => {
                self.pending_usage
                    .get_or_insert_with(Usage::default)
                    .merge_nonzero(usage);
                Ok(Vec::new())
            }
            StreamEvent::MessageStop { stop_reason } => {
                let mut frames = self.ensure_started(cx)?;
                frames.extend(self.terminal(stop_reason, cx)?);
                Ok(frames)
            }
            StreamEvent::Error { error } => {
                self.done_emitted = true;
                Ok(vec![crate::sse::json_data(
                    Protocol::ChatCompletions,
                    &error_envelope(error),
                )?])
            }
            StreamEvent::ServiceTier { service_tier } => {
                self.service_tier.clone_from(service_tier);
                Ok(Vec::new())
            }
            StreamEvent::Safety { .. }
            | StreamEvent::ResponseMetadata { .. }
            | StreamEvent::ResponseId { .. } => Ok(Vec::new()),
            // An SSE comment: clients that JSON-parse every data event
            // would fail on an empty `data:` field.
            StreamEvent::Ping => Ok(vec![crate::sse::comment("ping")]),
        }
    }

    fn finish(&mut self, cx: &AdapterContext) -> Result<Vec<SseEvent>> {
        if self.done_emitted {
            return Ok(Vec::new());
        }
        self.done_emitted = true;
        let mut frames = self.ensure_started(cx)?;
        if !self.stop_emitted {
            let reason = normalize_tool_stop_reason(StopReason::EndTurn, self.saw_tool_calls);
            frames.extend(self.terminal(&reason, cx)?);
        }
        frames.push(crate::sse::done());
        Ok(frames)
    }
}
