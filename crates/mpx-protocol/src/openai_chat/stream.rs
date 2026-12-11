use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

use crate::{
    AdapterContext, BlockDelta, ClientContext, ContentBlock, DiagnosticKind, Error, Extensions,
    Protocol, ReasoningSeal, Result, SseEvent, StopReason, StreamDecoder, StreamEncoder,
    StreamEvent, ToolArguments, ToolCallId, Usage, response::normalize_tool_stop_reason,
    tool::unique_tool_call_id,
};

use super::{
    adapter::{
        decode_usage, delta_for_native, encode_usage, error_envelope, has_thought_signature,
        hidden_tool_call, make_extra, put_custom_call, same_extra, split_response_extra,
        stream_error, strip_thought_signature, take_custom_call,
    },
    wire::{
        ChatObject, ChunkWire, DeltaToolCallWire, DeltaWire, FinishReason, FunctionCallWire,
        StreamChoiceWire, ToolCallKind, UsageWire, WireRole,
    },
};

#[derive(Debug, Default)]
pub(crate) struct ChatStreamDecoder {
    started: bool,
    service_tier: Option<crate::EnumToken<crate::ServiceTier>>,
    stopped: bool,
    next_block: u32,
    ordinary: Option<OrdinaryBlock>,
    calls: Vec<StreamCall>,
    live: Option<usize>,
    saw_tool_calls: bool,
    saw_output: bool,
    early_usage: bool,
    choice_index: Option<u32>,
    pending_stop: Option<crate::EnumToken<StopReason>>,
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
    wire_index: Option<u32>,
    wire_id: Option<String>,
    id: String,
    name: String,
    arguments: String,
    json_tracker: JsonTracker,
    custom: bool,
    extra: Map<String, Value>,
    state: CallState,
}

#[derive(Debug, Default)]
struct JsonTracker {
    depth: usize,
    in_string: bool,
    escaped: bool,
    started: bool,
    dirty: bool,
    complete: bool,
}

impl JsonTracker {
    fn feed(&mut self, delta: &str) {
        if delta.is_empty() {
            return;
        }
        self.dirty = true;
        for byte in delta.bytes() {
            if self.in_string {
                if self.escaped {
                    self.escaped = false;
                } else if byte == b'\\' {
                    self.escaped = true;
                } else if byte == b'"' {
                    self.in_string = false;
                }
                continue;
            }
            match byte {
                b' ' | b'\t' | b'\r' | b'\n' => {}
                b'"' => {
                    self.started = true;
                    self.in_string = true;
                }
                b'{' | b'[' => {
                    self.started = true;
                    self.depth = self.depth.saturating_add(1);
                }
                b'}' | b']' => {
                    self.started = true;
                    self.depth = self.depth.saturating_sub(1);
                }
                _ => {
                    self.started = true;
                }
            }
        }
    }

    fn is_complete(&mut self, arguments: &str) -> bool {
        if !self.started || self.in_string || self.depth > 0 {
            self.complete = false;
            self.dirty = false;
            return false;
        }
        if self.dirty {
            self.complete = json_complete(arguments);
            self.dirty = false;
        }
        self.complete
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CallState {
    Held,
    Live(u32),
    Done,
}

/// Keys that never carry content: they must not open a native block, which
/// would also close and fragment the open text block.
const NO_CONTENT_KEYS: &[&str] = &["logprobs", "extra_content", "obfuscation"];

/// Drops fields that add no content to a streaming delta.
fn meaningful_extra(mut fields: Map<String, Value>) -> Map<String, Value> {
    fields.retain(|key, value| !value.is_null() && !NO_CONTENT_KEYS.contains(&key.as_str()));
    fields
}

const RETIRED_FIELDS: &[&str] = &["reasoning", "reasoning_details", "function_call"];

fn retired_field(fields: &Map<String, Value>) -> Option<&'static str> {
    RETIRED_FIELDS
        .iter()
        .copied()
        .find(|field| fields.contains_key(*field))
        .or_else(|| {
            has_thought_signature(fields).then_some("extra_content.google.thought_signature")
        })
}

/// Rejects retired fields before flattened extras can be preserved or replayed.
fn validate_stream_fields(fields: &Map<String, Value>, path: &str) -> Result<()> {
    if let Some(field) = retired_field(fields) {
        return Err(Error::Protocol {
            protocol: Protocol::ChatCompletions,
            message: format!("{path}.{field} is not supported in Chat Completions streams"),
        });
    }
    Ok(())
}

fn scrub_stream_fields(
    fields: &mut Map<String, Value>,
    path: &str,
    cx: &AdapterContext,
) -> Result<()> {
    if let Some(field) = retired_field(fields) {
        cx.diagnose(
            DiagnosticKind::Dropped,
            Protocol::ChatCompletions,
            path,
            format!("retired Chat stream field {field} was omitted"),
        )?;
        for field in RETIRED_FIELDS {
            fields.remove(*field);
        }
        strip_thought_signature(fields);
    }
    Ok(())
}

fn validate_delta(delta: &DeltaWire, path: &str) -> Result<()> {
    validate_stream_fields(&delta.extra, path)?;
    if matches!(
        delta.extra.get("type").and_then(Value::as_str),
        Some("thinking" | "reasoning" | "reasoning_content" | "video_url")
    ) {
        return Err(Error::Protocol {
            protocol: Protocol::ChatCompletions,
            message: format!("{path} contains a retired Chat content part"),
        });
    }
    for (position, call) in delta.tool_calls.iter().enumerate() {
        if !call.extra.is_empty() {
            validate_stream_fields(&call.extra, &format!("{path}.tool_calls[{position}]"))?;
        }
        if !call.function.extra.is_empty() {
            validate_stream_fields(
                &call.function.extra,
                &format!("{path}.tool_calls[{position}].function"),
            )?;
        }
    }
    Ok(())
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
        let service_tier = crate::json::take_str(&mut chunk.extra, "service_tier")
            .map(crate::EnumToken::parse_text);
        if !self.started {
            self.started = true;
            let mut extra = chunk.extra.clone();
            if let Some(object) = &chunk.object {
                extra.insert("object".to_owned(), Value::String(object.to_string()));
            }
            extra.insert("created".to_owned(), Value::from(chunk.created));
            events.push(StreamEvent::MessageStart {
                protocol: Some(Protocol::ChatCompletions),
                id: chunk.id.clone(),
                model: chunk.model.clone(),
                extensions: super::adapter::response_extras(extra, Map::new(), Map::new()),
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
        held.sort_by_key(|&position| {
            let index = self.calls[position].wire_index;
            (index.is_none(), index)
        });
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
                error: Box::new(crate::ApiError::new(
                    crate::ApiErrorKind::BadResponse,
                    "Chat Completions stream ended without output or a finish reason",
                )),
            });
            return;
        }
        self.close_all(events);
        if let Some(usage) = self.pending_usage.take() {
            events.push(StreamEvent::Usage { usage });
        }
        // A `tool_calls` finish whose calls were all dropped ends the turn.
        let stop_reason = self.pending_stop.take().map_or_else(
            || crate::response::inferred_stop_reason(self.saw_tool_calls),
            |reason| normalize_tool_stop_reason(reason, self.saw_tool_calls),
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
                    extensions: Extensions::new(),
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
                    ToolArguments::json("")
                },
                seal: None,
                extensions: make_extra(call.extra.clone()),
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
            let live_call = &mut self.calls[live];
            if live_call.custom || !live_call.json_tracker.is_complete(&live_call.arguments) {
                return;
            }
            self.close_live(events);
        }
        self.start_call(position, events);
    }

    fn tool_call(&mut self, call: DeltaToolCallWire, events: &mut Vec<StreamEvent>) {
        self.close_ordinary(events);
        let wire_id = call.id.filter(|id| !id.is_empty());
        let wire_index = call.index;
        let mut extra = call.extra;
        extra.extend(call.function.extra);
        let custom = call.kind == Some(ToolCallKind::Custom) || extra.contains_key("custom");
        let (name, arguments) = if custom {
            take_custom_call(&mut extra)
        } else {
            (call.function.name, call.function.arguments)
        };
        let name = name.filter(|name| !name.is_empty());
        let arguments = arguments.unwrap_or_default();
        let existing = match (wire_index, &wire_id) {
            (Some(_), _) => {
                let indexed = self
                    .calls
                    .iter()
                    .rposition(|known| known.wire_index == wire_index)
                    .filter(|&position| {
                        let known = &self.calls[position].wire_id;
                        wire_id.is_none() || known.is_none() || known == &wire_id
                    });
                indexed.or_else(|| {
                    if self
                        .calls
                        .iter()
                        .any(|known| known.wire_index == wire_index)
                    {
                        return None;
                    }
                    wire_id.as_ref().and_then(|id| {
                        self.calls.iter().rposition(|known| {
                            known.wire_id.as_ref() == Some(id) && known.wire_index.is_none()
                        })
                    })
                })
            }
            (None, Some(_)) => self
                .calls
                .iter()
                .rposition(|known| known.wire_id == wire_id),
            // With neither identifier, a named fragment starts a new call.
            (None, None) if name.is_none() => self
                .calls
                .len()
                .checked_sub(1)
                .filter(|&last| self.calls[last].wire_index.is_none()),
            (None, None) => None,
        };
        let position = if let Some(position) = existing {
            let known = &mut self.calls[position];
            if known.state == CallState::Held {
                known.custom |= custom;
                if known.name.is_empty()
                    && let Some(name) = name
                {
                    known.name = name;
                }
            }
            if known.wire_id.is_none() {
                known.wire_id = wire_id;
            }
            if known.wire_index.is_none() {
                known.wire_index = wire_index;
            }
            match known.state {
                CallState::Live(index) => {
                    known.json_tracker.feed(&arguments);
                    known.arguments.push_str(&arguments);
                    if !arguments.is_empty() {
                        events.push(StreamEvent::BlockDelta {
                            index,
                            delta: BlockDelta::ToolArguments(arguments),
                        });
                    }
                }
                CallState::Held => {
                    known.json_tracker.feed(&arguments);
                    known.arguments.push_str(&arguments);
                }
                CallState::Done => {}
            }
            position
        } else {
            let mut json_tracker = JsonTracker::default();
            json_tracker.feed(&arguments);
            self.calls.push(StreamCall {
                wire_index,
                id: wire_id.clone().unwrap_or_else(unique_tool_call_id),
                wire_id,
                name: name.unwrap_or_default(),
                arguments,
                json_tracker,
                custom,
                extra,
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
        self.ordinary_block(
            OrdinaryKind::Reasoning,
            delta.reasoning_content.unwrap_or_default(),
            events,
        );
        self.ordinary_block_with_scores(
            OrdinaryKind::Text,
            delta.content.unwrap_or_default(),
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
    fn decode(
        &mut self,
        frame: SseEvent,
        cx: &AdapterContext,
        out: &mut Vec<StreamEvent>,
    ) -> Result<()> {
        if self.stopped {
            return Ok(());
        }
        if crate::sse::is_done(&frame) {
            self.terminate(out);
            return Ok(());
        }
        if frame.data.is_empty() || crate::sse::event_name(&frame) == Some("ping") {
            out.push(StreamEvent::Ping);
            return Ok(());
        }
        let mut chunk: ChunkWire = crate::json::from_str(Protocol::ChatCompletions, &frame.data)?;
        if let Some(error) = stream_error(&chunk) {
            self.stopped = true;
            out.push(StreamEvent::Error {
                error: Box::new(error),
            });
            return Ok(());
        }
        validate_stream_fields(&chunk.extra, "chunk")?;
        for (position, choice) in chunk.choices.iter().enumerate() {
            let path = format!("choices[{position}]");
            validate_stream_fields(&choice.extra, &path)?;
            validate_delta(&choice.delta, &format!("{path}.delta"))?;
        }
        self.ensure_started(&mut chunk, out);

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
            self.decode_delta(choice.delta, choice.extra.get("logprobs"), out);
            let extra = meaningful_extra(choice.extra);
            if !extra.is_empty() {
                self.close_ordinary(out);
                let index = self.next_index();
                Self::native(extra, index, out);
            }
            // Some vendors send `"finish_reason": ""` on every unfinished chunk.
            if let Some(finish) = choice
                .finish_reason
                .filter(|finish| !finish.as_ref().is_empty())
            {
                self.pending_stop = Some((&finish).into());
                self.close_all(out);
            }
        }

        if let Some(usage) = chunk.usage {
            let usage = decode_usage(Some(usage));
            if self.pending_stop.is_some() {
                self.pending_usage = Some(usage);
                self.terminate(out);
            } else {
                // Usage before the finish (or before content) does not end
                // the stream; its prompt counts are reported once, early.
                if !self.early_usage
                    && (usage.input_tokens.is_some()
                        || usage.cached_input_tokens.is_some()
                        || !usage.cache_writes.is_empty())
                {
                    self.early_usage = true;
                    out.push(StreamEvent::UsageUpdate {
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
        Ok(())
    }

    fn finish(&mut self, _cx: &AdapterContext, out: &mut Vec<StreamEvent>) -> Result<()> {
        if !self.stopped && self.pending_stop.is_none() {
            return Err(Error::Interrupted {
                message: "Chat Completions stream ended before a finish reason or [DONE]"
                    .to_owned(),
            });
        }
        self.terminate(out);
        Ok(())
    }
}

#[derive(Debug)]
pub(crate) struct ChatStreamEncoder {
    include_usage: bool,
    source_protocol: Option<Protocol>,
    id: String,
    model: String,
    service_tier: Option<crate::EnumToken<crate::ServiceTier>>,
    object: ChatObject,
    created: u64,
    started: bool,
    stop_emitted: bool,
    done_emitted: bool,
    next_tool: u32,
    tools: BTreeMap<u32, (u32, bool, bool)>,
    hidden: BTreeSet<u32>,
    saw_tool_calls: bool,
    pending_usage: Option<Usage>,
}

impl ChatStreamEncoder {
    pub(crate) fn new(client: &ClientContext) -> Self {
        Self {
            include_usage: client.include_usage(),
            source_protocol: None,
            id: "chatcmpl-0".to_owned(),
            model: String::new(),
            service_tier: None,
            object: ChatObject::Chunk,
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
        protocol: Option<Protocol>,
        id: String,
        model: String,
        extensions: &Extensions,
        cx: &AdapterContext,
    ) -> Result<Vec<SseEvent>> {
        if self.started {
            return Ok(Vec::new());
        }
        self.started = true;
        self.source_protocol = protocol;
        if !id.is_empty() {
            self.id = id;
        }
        self.model = model;
        let mut extra = split_response_extra(extensions, cx)?;
        if let Some(object @ ChatObject::Other(_)) = extra.object.take() {
            self.object = object;
        }
        let mut message = extra.message.take().unwrap_or_default();
        scrub_stream_fields(&mut message, "stream.delta", cx)?;
        scrub_stream_fields(&mut extra.choice, "stream.choice", cx)?;
        scrub_stream_fields(&mut extra.fields, "stream.chunk", cx)?;
        // Buffered response message extras become the first delta and must
        // satisfy the stream contract, even if supplied by the model layer.
        message.remove("role");
        let mut delta = Self::native_delta(&Value::Object(message), cx)?.unwrap_or_default();
        delta.role = Some(WireRole::Assistant);
        self.created = extra
            .created
            .filter(|created| *created != 0)
            .unwrap_or_else(crate::translator::unix_now);
        self.chunk_with(delta, None, None, extra.fields, extra.choice)
            .map(|frame| vec![frame])
    }

    fn ensure_started(&mut self, cx: &AdapterContext) -> Result<Vec<SseEvent>> {
        self.start(None, String::new(), String::new(), &Extensions::new(), cx)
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
            extra.insert(
                "service_tier".to_owned(),
                Value::String(tier.wire_text().to_owned()),
            );
        }
        let has_finish = finish_reason.is_some();
        let chunk = ChunkWire {
            id: self.id.clone(),
            object: Some(self.object.clone()),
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
                content: Some(text),
                ..DeltaWire::default()
            },
            None,
            None,
            Map::new(),
        )
    }

    fn terminal(
        &mut self,
        reason: &crate::EnumToken<StopReason>,
        cx: &AdapterContext,
    ) -> Result<Vec<SseEvent>> {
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
        extensions: &Extensions,
        cx: &AdapterContext,
    ) -> Result<Vec<SseEvent>> {
        let client_index = self.next_tool;
        self.next_tool = self.next_tool.saturating_add(1);
        let custom = arguments.is_text();
        let args_emitted = custom || !arguments.is_trivial();
        self.hidden.remove(&upstream_index);
        self.tools
            .insert(upstream_index, (client_index, custom, args_emitted));
        self.saw_tool_calls = true;
        let id = if id.as_str().is_empty() {
            unique_tool_call_id()
        } else {
            id.as_str().to_owned()
        };
        let mut extra = same_extra(extensions, cx, "tool_call.extra")?;
        scrub_stream_fields(&mut extra, "tool_call.extra", cx)?;
        if seal.is_some() {
            cx.diagnose(
                DiagnosticKind::Dropped,
                Protocol::ChatCompletions,
                "stream.tool_call.seal",
                "tool-call reasoning seal was omitted",
            )?;
        }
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
            ContentBlock::Reasoning {
                text,
                summary,
                seal,
                redacted,
                extensions,
            } => {
                if seal.is_some() || *redacted || extensions.has_wire_payload_fields() {
                    cx.diagnose(
                        DiagnosticKind::Dropped,
                        Protocol::ChatCompletions,
                        "stream.block.reasoning",
                        "reasoning seals, redaction state, and extensions were omitted",
                    )?;
                }
                if *redacted || (text.is_empty() && summary.is_empty()) {
                    return Ok(Vec::new());
                }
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
                extensions,
                ..
            } => self.tool_start(
                index,
                id,
                &crate::openai_responses::flat_call_name(name, extensions),
                arguments,
                seal.as_deref(),
                extensions,
                cx,
            )?,
            ContentBlock::WebSearchResult { .. }
                if self.source_protocol == Some(Protocol::Messages) =>
            {
                // The result of an Anthropic server tool, which the client never saw.
                Vec::new()
            }
            ContentBlock::Text { .. }
            | ContentBlock::Refusal { .. }
            | ContentBlock::Native {
                protocol: Protocol::ChatCompletions,
                ..
            } => Vec::new(),
            other => self.unsupported(other.kind(), cx)?,
        })
    }

    fn native_delta(json: &Value, cx: &AdapterContext) -> Result<Option<DeltaWire>> {
        if json.is_object()
            && let Ok(delta) = <DeltaWire as serde::Deserialize>::deserialize(json)
            && validate_delta(&delta, "stream.delta").is_ok()
        {
            return Ok(Some(delta));
        }
        cx.diagnose(
            DiagnosticKind::Dropped,
            Protocol::ChatCompletions,
            "stream.delta",
            "native delta is not a supported Chat Completions delta object",
        )?;
        Ok(None)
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
                    wire.content = Some(text.clone());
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
                content: Some(text.clone()),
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
                let (client_index, custom) = if let Some(tool) = self.tools.get_mut(&index) {
                    if !arguments.is_empty() {
                        tool.2 = true;
                    }
                    (tool.0, tool.1)
                } else {
                    let start = self.tool_start(
                        index,
                        &ToolCallId::new(""),
                        "",
                        &ToolArguments::json(""),
                        None,
                        &Extensions::new(),
                        cx,
                    )?;
                    frames.extend(start);
                    if let Some(tool) = self.tools.get_mut(&index) {
                        if !arguments.is_empty() {
                            tool.2 = true;
                        }
                        (tool.0, tool.1)
                    } else {
                        (0, false)
                    }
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
                let Some(delta) = Self::native_delta(json, cx)? else {
                    return Ok(frames);
                };
                delta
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
    fn encode(
        &mut self,
        event: StreamEvent,
        cx: &AdapterContext,
        out: &mut Vec<SseEvent>,
    ) -> Result<()> {
        // Nothing follows the finish chunk: a keepalive there would land
        // after the client considers the stream complete.
        if self.done_emitted || self.stop_emitted {
            return Ok(());
        }
        match &event {
            StreamEvent::MessageStart {
                protocol,
                id,
                model,
                extensions,
            } => {
                out.extend(self.start(*protocol, id.clone(), model.clone(), extensions, cx)?);
            }
            StreamEvent::BlockStart { index, block } => {
                out.extend(self.ensure_started(cx)?);
                out.extend(self.block_start(*index, block, cx)?);
            }
            StreamEvent::BlockDelta { index, delta } => {
                out.extend(self.ensure_started(cx)?);
                out.extend(self.block_delta(*index, delta, cx)?);
            }
            StreamEvent::BlockStop { index } => {
                self.hidden.remove(index);
                if let Some((client_index, false, false)) = self.tools.remove(index) {
                    let mut call = DeltaToolCallWire {
                        index: Some(client_index),
                        ..DeltaToolCallWire::default()
                    };
                    call.function.arguments = Some("{}".to_owned());
                    let frame = self.chunk(
                        DeltaWire {
                            tool_calls: vec![call],
                            ..DeltaWire::default()
                        },
                        None,
                        None,
                        Map::new(),
                    )?;
                    out.push(frame);
                }
            }
            StreamEvent::UsageUpdate { usage } => {
                self.pending_usage
                    .get_or_insert_with(Usage::default)
                    .apply_update(usage);
            }
            StreamEvent::Usage { usage } => {
                self.pending_usage = Some(usage.clone());
            }
            StreamEvent::MessageStop { stop_reason } => {
                out.extend(self.ensure_started(cx)?);
                out.extend(self.terminal(stop_reason, cx)?);
            }
            StreamEvent::Error { error } => {
                self.done_emitted = true;
                out.push(crate::sse::json_data(
                    Protocol::ChatCompletions,
                    &error_envelope(error),
                )?);
            }
            StreamEvent::ServiceTier { service_tier } => {
                self.service_tier.clone_from(service_tier);
            }
            StreamEvent::ResponseMetadata { .. } | StreamEvent::ResponseId { .. } => {}
            // An SSE comment: clients that JSON-parse every data event
            // would fail on an empty `data:` field.
            StreamEvent::Ping => out.push(crate::sse::comment("ping")),
        }
        Ok(())
    }

    fn finish(&mut self, cx: &AdapterContext, out: &mut Vec<SseEvent>) -> Result<()> {
        if self.done_emitted {
            return Ok(());
        }
        self.done_emitted = true;
        out.extend(self.ensure_started(cx)?);
        if !self.stop_emitted {
            let reason = crate::response::inferred_stop_reason(self.saw_tool_calls);
            out.extend(self.terminal(&reason, cx)?);
        }
        out.push(crate::sse::done());
        Ok(())
    }
}
