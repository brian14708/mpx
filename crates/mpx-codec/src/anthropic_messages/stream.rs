use crate::error::ApiErrorDetails as _;
use serde_with::{DeserializeFromStr, SerializeDisplay};
use std::collections::{HashMap, HashSet, VecDeque};
use strum::{AsRefStr, Display, EnumString};

use serde_json::{Value, json};

use crate::{
    ClientContext, CodecContext, Result, SseEvent, StreamDecoder, StreamEncoder,
    anthropic_messages::{
        codec, policy, signature,
        wire::{self, MessagesResponse, WireUsage},
    },
    response::normalize_tool_stop_reason,
};
use mpx_model::{
    ApiError, Block, BlockDelta, Extensions, Protocol, StopReason, StreamEvent, ToolExecutor, Usage,
};

#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    AsRefStr,
    Display,
    EnumString,
    SerializeDisplay,
    DeserializeFromStr,
)]
#[strum(serialize_all = "snake_case")]
enum EventKind {
    MessageStart,
    MessageDelta,
    MessageStop,
    ContentBlockStart,
    ContentBlockDelta,
    ContentBlockStop,
    Ping,
    Error,
}

#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    AsRefStr,
    Display,
    EnumString,
    SerializeDisplay,
    DeserializeFromStr,
)]
enum DeltaKind {
    #[strum(to_string = "text_delta")]
    Text,
    #[strum(to_string = "thinking_delta")]
    Thinking,
    #[strum(to_string = "signature_delta")]
    Signature,
    #[strum(to_string = "citations_delta")]
    Citation,
    #[strum(to_string = "input_json_delta")]
    InputJson,
}

/// Stateful Anthropic SSE decoder.
#[derive(Debug)]
pub(crate) struct MessagesStreamDecoder {
    stop_reason: Option<mpx_model::EnumToken<StopReason>>,
    saw_tool_call: bool,
    stopped: bool,
    complete_arguments: HashSet<u32>,
    empty_inputs: HashSet<u32>,
    signatures: HashMap<u32, String>,
}

impl MessagesStreamDecoder {
    pub(crate) fn new() -> Self {
        Self {
            stop_reason: None,
            saw_tool_call: false,
            stopped: false,
            complete_arguments: HashSet::new(),
            empty_inputs: HashSet::new(),
            signatures: HashMap::new(),
        }
    }

    fn terminal_events(&mut self) -> Vec<StreamEvent> {
        if self.stopped {
            return Vec::new();
        }
        self.stopped = true;
        vec![StreamEvent::MessageStop {
            stop_reason: self.stop_reason.take().map_or_else(
                || crate::response::inferred_stop_reason(self.saw_tool_call),
                |reason| normalize_tool_stop_reason(reason, self.saw_tool_call),
            ),
        }]
    }
}

/// Moves `key` out of an owned event, leaving `null` behind.
fn take_field(value: &mut Value, key: &str) -> Value {
    value.get_mut(key).map_or(Value::Null, Value::take)
}

/// Moves a string field out of an owned delta, or returns an empty string.
fn take_text(value: &mut Value, key: &str) -> String {
    match take_field(value, key) {
        Value::String(text) => text,
        _ => String::new(),
    }
}

impl StreamDecoder for MessagesStreamDecoder {
    #[expect(
        clippy::too_many_lines,
        reason = "stream decoding is a single state machine over SSE event kinds"
    )]
    fn decode(
        &mut self,
        frame: SseEvent,
        cx: &CodecContext,
        out: &mut Vec<StreamEvent>,
    ) -> Result<()> {
        if crate::sse::is_done(&frame) {
            return Ok(());
        }
        let mut value: Value =
            serde_json::from_str(&frame.data).map_err(|error| crate::Error::Protocol {
                protocol: Protocol::Messages,
                message: format!("invalid SSE JSON: {error}"),
            })?;
        let Some(kind) = crate::sse::event_name(&frame)
            .or_else(|| value.get("type").and_then(Value::as_str))
            .and_then(|value| value.parse::<EventKind>().ok())
        else {
            return Ok(());
        };
        match kind {
            EventKind::MessageStart => {
                let message = take_field(&mut value, "message");
                let response: MessagesResponse =
                    serde_json::from_value(message).map_err(|error| wire::json_error(&error))?;
                out.push(StreamEvent::MessageStart {
                    id: response.id.into(),
                    model: response.model,
                    protocol: Some(Protocol::Messages),
                    extensions: wire::extra_fields(response.extra),
                });
                // Input usage is known from the start; report it so encoders
                // can carry it in their own opening event.
                if let Some(usage) = response.usage {
                    push_usage(out, usage);
                }
            }
            EventKind::ContentBlockStart => {
                let index = event_index(&value)?;
                let mut block = codec::decode_block(take_field(&mut value, "content_block"), cx)?;
                crate::tool::resolve_reply_id(&mut block, Protocol::Messages, cx)?;
                self.saw_tool_call |=
                    block.as_tool_call().map(|call| call.executor) == Some(ToolExecutor::Client);
                if let Block::ToolCall(call) = &mut block {
                    // Messages uses an empty input object until the first JSON fragment.
                    if call.arguments.as_str() == "{}" {
                        self.empty_inputs.insert(index);
                        call.arguments = mpx_model::ToolArguments::json("");
                    } else if !call.arguments.as_str().is_empty() {
                        self.complete_arguments.insert(index);
                    }
                }
                out.push(StreamEvent::BlockStart { index, block });
            }
            EventKind::ContentBlockDelta => {
                let index = event_index(&value)?;
                let mut delta = take_field(&mut value, "delta");
                let kind = delta
                    .get("type")
                    .and_then(Value::as_str)
                    .and_then(|value| value.parse::<DeltaKind>().ok());
                let delta = match kind {
                    Some(DeltaKind::Citation) if delta["citation"].is_object() => {
                        let Value::Object(fields) = take_field(&mut delta, "citation") else {
                            unreachable!()
                        };
                        BlockDelta::Annotation(crate::annotation_wire::decode(
                            Protocol::Messages,
                            None,
                            fields,
                        ))
                    }
                    Some(DeltaKind::Text) => BlockDelta::Text(take_text(&mut delta, "text")),
                    Some(DeltaKind::Thinking) => {
                        BlockDelta::Reasoning(take_text(&mut delta, "thinking"))
                    }
                    Some(DeltaKind::Signature) => {
                        self.signatures
                            .entry(index)
                            .or_default()
                            .push_str(&take_text(&mut delta, "signature"));
                        return Ok(());
                    }
                    Some(DeltaKind::InputJson) if self.complete_arguments.contains(&index) => {
                        return Ok(());
                    }
                    Some(DeltaKind::InputJson) => {
                        let text = take_text(&mut delta, "partial_json");
                        if !text.is_empty() {
                            self.empty_inputs.remove(&index);
                        }
                        BlockDelta::ToolArguments(text)
                    }
                    _ => BlockDelta::Native {
                        protocol: Protocol::Messages,
                        json: delta,
                    },
                };
                out.push(StreamEvent::BlockDelta { index, delta });
            }
            EventKind::ContentBlockStop => {
                let index = event_index(&value)?;
                self.complete_arguments.remove(&index);
                if self.empty_inputs.remove(&index) {
                    out.push(StreamEvent::BlockDelta {
                        index,
                        delta: BlockDelta::ToolArguments("{}".into()),
                    });
                }
                if let Some(signature) = self.signatures.remove(&index)
                    && !signature.is_empty()
                {
                    out.push(StreamEvent::BlockDelta {
                        index,
                        delta: BlockDelta::Seal(Box::new(signature::decode_signature(signature)?)),
                    });
                }
                out.push(StreamEvent::BlockStop { index });
            }
            EventKind::MessageDelta => {
                if let Some(wire_reason) = value
                    .pointer("/delta/stop_reason")
                    .and_then(Value::as_str)
                    .and_then(|reason| reason.parse::<wire::StopReason>().ok())
                {
                    self.stop_reason = Some((&wire_reason).into());
                }
                if let Some(usage) = value.get_mut("usage").map(Value::take) {
                    push_usage(
                        out,
                        serde_json::from_value(usage).map_err(|error| wire::json_error(&error))?,
                    );
                }
                if let Value::Object(mut fields) = take_field(&mut value, "delta") {
                    fields.remove("stop_reason");
                    if !fields.is_empty() {
                        out.push(StreamEvent::ResponseMetadata {
                            extensions: wire::extra_fields(fields),
                        });
                    }
                }
            }
            EventKind::MessageStop => out.extend(self.terminal_events()),
            EventKind::Ping => out.push(StreamEvent::Ping),
            EventKind::Error => {
                self.stopped = true;
                let error = value.get("error").unwrap_or(&value);
                let code = error.get("type").and_then(Value::as_str);
                let message = error
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("upstream stream error")
                    .to_owned();
                let kind = crate::error::classify(&value, mpx_model::ApiErrorKind::Upstream);
                out.push(StreamEvent::Error {
                    error: Box::new(
                        ApiError::new(kind, message)
                            .with_code(code)
                            .with_details(&value),
                    ),
                });
            }
        }
        Ok(())
    }

    fn finish(&mut self, _cx: &CodecContext, _out: &mut Vec<StreamEvent>) -> Result<()> {
        if self.stopped {
            Ok(())
        } else {
            Err(crate::Error::interrupted(
                "Messages stream ended before message_stop",
            ))
        }
    }
}

fn push_usage(events: &mut Vec<StreamEvent>, mut usage: WireUsage) {
    let service_tier = crate::json::take_str(&mut usage.extra, "service_tier")
        .map(mpx_model::EnumToken::parse_text);
    if service_tier.is_some() {
        events.push(StreamEvent::ServiceTier { service_tier });
    }
    events.push(StreamEvent::UsageUpdate {
        usage: codec::decode_usage(usage),
    });
}

fn event_index(value: &Value) -> Result<u32> {
    let index = value.get("index").and_then(Value::as_u64).unwrap_or(0);
    u32::try_from(index).map_err(|_| crate::Error::Protocol {
        protocol: Protocol::Messages,
        message: format!("content block index {index} exceeds u32"),
    })
}

/// Stateful Anthropic SSE encoder with interleaving serialization.
#[expect(
    clippy::struct_excessive_bools,
    reason = "the encoder tracks independent flags for interleaved content blocks"
)]
#[derive(Debug)]
pub(crate) struct MessagesStreamEncoder {
    indices: HashMap<u32, u32>,
    next_index: u32,
    active: Option<u32>,
    active_thinking: bool,
    active_has_responses_seal: bool,
    expects_thinking: bool,
    /// Foreign seal for the active thinking block, sent before its stop.
    foreign_signature: Option<String>,
    pending: VecDeque<(u32, Vec<StreamEvent>)>,
    usage: Usage,
    stopped: bool,
    saw_tool_call: bool,
    final_delta: serde_json::Map<String, Value>,
    /// Whether `message_start` was sent.
    started: bool,
    service_tier: Option<mpx_model::EnumToken<mpx_model::ServiceTier>>,
    /// A received start held until its input usage is known.
    pending_start: Option<(String, String, Extensions)>,
    /// The client's requested model, for a synthesized `message_start`.
    model: String,
}

impl MessagesStreamEncoder {
    pub(crate) fn new(client: &ClientContext) -> Self {
        Self {
            indices: HashMap::new(),
            next_index: 0,
            active: None,
            active_thinking: false,
            active_has_responses_seal: false,
            expects_thinking: false,
            foreign_signature: None,
            pending: VecDeque::new(),
            usage: Usage::default(),
            stopped: false,
            saw_tool_call: false,
            final_delta: serde_json::Map::new(),
            started: false,
            service_tier: None,
            pending_start: None,
            model: client.request_model().to_owned(),
        }
    }

    /// Emits `message_start` if it has not been sent, synthesizing one when
    /// the upstream never started a message.
    fn ensure_started(&mut self) -> Vec<SseEvent> {
        if self.started {
            return Vec::new();
        }
        self.started = true;
        let (id, model, extensions) = self
            .pending_start
            .take()
            .unwrap_or_else(|| (String::new(), self.model.clone(), Extensions::new()));
        let mut usage = codec::encode_usage(&self.usage, self.service_tier.as_ref());
        // Messages clients require both opening counters. These placeholders
        // are only for the wire shape, not authoritative usage in message_delta.
        if let Value::Object(fields) = &mut usage {
            fields.entry("input_tokens").or_insert(json!(0));
            fields.entry("output_tokens").or_insert(json!(0));
        }
        let mut message = json!({"id":policy::message_id(&id),"type":"message","role":"assistant","model":model,"content":[],"stop_reason":null,"stop_sequence":null,"usage":usage});
        if let Some(fields) = extensions.wire(Protocol::Messages)
            && let Value::Object(map) = &mut message
        {
            for (key, value) in fields {
                if matches!(key.as_str(), "stop_sequence" | "stop_details") {
                    self.final_delta.insert(key.clone(), value.clone());
                } else {
                    map.entry(key.clone()).or_insert_with(|| value.clone());
                }
            }
        }
        vec![frame(EventKind::MessageStart, json!({"message":message}))]
    }

    fn process(&mut self, event: StreamEvent, cx: &CodecContext) -> Result<Vec<SseEvent>> {
        if let StreamEvent::BlockStart { index, .. }
        | StreamEvent::BlockDelta { index, .. }
        | StreamEvent::BlockStop { index } = &event
            && self.active.is_some_and(|active| active != *index)
        {
            if let Some((_, events)) = self
                .pending
                .iter_mut()
                .find(|(queued, _)| *queued == *index)
            {
                events.push(event);
            } else {
                self.pending.push_back((*index, vec![event]));
            }
            return Ok(Vec::new());
        }
        self.encode_now(&event, cx)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "stream encoding is a single state machine over normalized events"
    )]
    fn encode_now(&mut self, event: &StreamEvent, cx: &CodecContext) -> Result<Vec<SseEvent>> {
        match event {
            StreamEvent::MessageStart {
                id,
                model,
                extensions,
                ..
            } => {
                if !self.started {
                    self.final_delta.clear();
                    // Held until the next event so input usage reported right
                    // after the start can be carried in it.
                    self.pending_start =
                        Some((id.as_str().to_owned(), model.clone(), extensions.clone()));
                }
                Ok(Vec::new())
            }
            StreamEvent::BlockStart {
                index,
                block:
                    Block::WebSearchResult(mpx_model::WebSearchResultBlock {
                        call_id: None,
                        query,
                        results,
                        ..
                    }),
            } => {
                // Anthropic pairs every search result with the call it answers.
                let call_index = self.next_index;
                self.next_index = self.next_index.saturating_add(1);
                let id = codec::server_tool_use_id();
                let input = query
                    .as_ref()
                    .map_or_else(|| json!({}), |query| json!({"query": query}));
                let client_index = self.client_index(*index);
                self.active = Some(*index);
                Ok(vec![
                    frame(
                        EventKind::ContentBlockStart,
                        json!({"index":call_index,"content_block":codec::search_call_block(&id, None)}),
                    ),
                    frame(
                        EventKind::ContentBlockDelta,
                        json!({"index":call_index,"delta":{"type":DeltaKind::InputJson,"partial_json":input.to_string()}}),
                    ),
                    frame(EventKind::ContentBlockStop, json!({"index":call_index})),
                    frame(
                        EventKind::ContentBlockStart,
                        json!({"index":client_index,"content_block":codec::search_result_block(&id, results)}),
                    ),
                ])
            }
            StreamEvent::BlockStart { index, block } => {
                let content = match block {
                    Block::ToolCall(mpx_model::ToolCallBlock {
                        id,
                        name,
                        arguments,
                        seal,
                        extensions,
                        ..
                    }) => {
                        let executor = block
                            .as_tool_call()
                            .map(|call| call.executor)
                            .unwrap_or_default();
                        self.saw_tool_call |= executor == ToolExecutor::Client;
                        if arguments.as_str().is_empty() {
                            Some(codec::encode_tool_use(
                                id,
                                name,
                                &json!({}),
                                seal.as_deref(),
                                extensions,
                                executor,
                                cx,
                            )?)
                        } else {
                            codec::encode_block(block, cx)?
                        }
                    }
                    _ => codec::encode_block(block, cx)?,
                };
                let Some(mut content) = content else {
                    return Ok(Vec::new());
                };
                self.active_thinking = content["type"] == "thinking";
                if let Some(seal) = block
                    .as_reasoning()
                    .and_then(mpx_model::ReasoningBlock::seal)
                    && signature::is_foreign_seal(seal)
                {
                    self.active_has_responses_seal = codec::carries_reasoning(seal);
                    if let Some(Value::String(signature)) = content.get_mut("signature") {
                        self.foreign_signature = Some(std::mem::take(signature));
                    }
                }
                if block.as_tool_call().map(|call| call.executor) == Some(ToolExecutor::Client)
                    && std::mem::take(&mut self.expects_thinking)
                {
                    codec::mark_thinking_replay(&mut content, cx)?;
                }
                let client_index = self.client_index(*index);
                self.active = Some(*index);
                Ok(vec![frame(
                    EventKind::ContentBlockStart,
                    json!({"index":client_index,"content_block":content}),
                )])
            }
            StreamEvent::BlockDelta { index, delta } => {
                let Some(&client_index) = self.indices.get(index) else {
                    return Ok(Vec::new());
                };
                let (kind, body) = match delta {
                    BlockDelta::Text(text) | BlockDelta::Refusal(text) => {
                        (DeltaKind::Text, json!({"text":text}))
                    }
                    BlockDelta::Reasoning(text) | BlockDelta::SummaryPart { text, .. } => {
                        (DeltaKind::Thinking, json!({"thinking":text}))
                    }
                    BlockDelta::ToolArguments(text) => {
                        (DeltaKind::InputJson, json!({"partial_json":text}))
                    }
                    BlockDelta::Seal(seal)
                        if self.active_thinking && seal.protocol == Protocol::Messages =>
                    {
                        self.active_has_responses_seal = false;
                        self.foreign_signature = None;
                        (DeltaKind::Signature, json!({"signature":seal.value}))
                    }
                    BlockDelta::Seal(seal) if self.active_thinking => {
                        self.active_has_responses_seal = codec::carries_reasoning(seal);
                        self.foreign_signature = signature::is_foreign_seal(seal)
                            .then(|| signature::wrap_foreign_seal(seal, &Extensions::new()));
                        return Ok(Vec::new());
                    }
                    BlockDelta::Seal(_) => {
                        cx.diagnose(
                            mpx_model::DiagnosticKind::Dropped,
                            Protocol::Messages,
                            "stream.content.signature",
                            "reasoning seal arrived after the tool-call ID or block was emitted",
                        )?;
                        return Ok(Vec::new());
                    }
                    BlockDelta::Redacted => return Ok(Vec::new()),
                    BlockDelta::Native { protocol, json } if *protocol == Protocol::Messages => {
                        return Ok(vec![frame(
                            EventKind::ContentBlockDelta,
                            json!({"index":client_index,"delta":json}),
                        )]);
                    }
                    BlockDelta::Annotation(annotation)
                        if annotation.protocol == Protocol::Messages =>
                    {
                        (
                            DeltaKind::Citation,
                            json!({"citation":crate::annotation_wire::encode(annotation)}),
                        )
                    }
                    BlockDelta::Annotation(_) | BlockDelta::Native { .. } => {
                        return Ok(Vec::new());
                    }
                };
                let mut delta = body;
                delta["type"] = json!(kind);
                Ok(vec![frame(
                    EventKind::ContentBlockDelta,
                    json!({"index":client_index,"delta":delta}),
                )])
            }
            StreamEvent::BlockStop { index } => {
                let Some(client_index) = self.indices.remove(index) else {
                    return Ok(Vec::new());
                };
                if self.active == Some(*index) {
                    self.active = None;
                    self.active_thinking = false;
                    self.expects_thinking |= std::mem::take(&mut self.active_has_responses_seal);
                }
                let mut frames = Vec::new();
                if let Some(signature) = self.foreign_signature.take() {
                    frames.push(frame(
                        EventKind::ContentBlockDelta,
                        json!({"index":client_index,"delta":{"type":DeltaKind::Signature,"signature":signature}}),
                    ));
                }
                frames.push(frame(
                    EventKind::ContentBlockStop,
                    json!({"index":client_index}),
                ));
                Ok(frames)
            }
            StreamEvent::ServiceTier { service_tier } => {
                self.service_tier.clone_from(service_tier);
                Ok(Vec::new())
            }
            StreamEvent::UsageUpdate { usage } => {
                self.usage.apply_update(usage);
                Ok(Vec::new())
            }
            StreamEvent::Usage { usage } => {
                self.usage.clone_from(usage);
                Ok(Vec::new())
            }
            StreamEvent::MessageStop { stop_reason } => {
                let mut frames = self.close_open_and_pending(cx)?;
                let reason = normalize_tool_stop_reason(stop_reason.clone(), self.saw_tool_call);
                self.stopped = true;
                frames.extend([
                    frame(
                        EventKind::MessageDelta,
                        json!({"delta":self.final_delta(&reason),"usage":codec::encode_usage(&self.usage, self.service_tier.as_ref())}),
                    ),
                    frame(EventKind::MessageStop, json!({})),
                ]);
                Ok(frames)
            }
            StreamEvent::Error { error } => {
                self.stopped = true;
                Ok(vec![frame(EventKind::Error, policy::error_body(error))])
            }
            StreamEvent::ResponseMetadata { extensions } => {
                if let Some(fields) = extensions.wire(Protocol::Messages) {
                    self.final_delta.extend(fields.clone());
                }
                Ok(Vec::new())
            }
            StreamEvent::BlockMetadata { .. }
            | StreamEvent::ResponseId { .. }
            | StreamEvent::Citations { .. } => Ok(Vec::new()),
            // SDKs reject any event before message_start, so a keepalive
            // before it is an SSE comment.
            StreamEvent::Ping if !self.started => Ok(vec![crate::sse::comment("ping")]),
            StreamEvent::Ping => Ok(vec![frame(EventKind::Ping, json!({}))]),
        }
    }

    fn final_delta(
        &mut self,
        reason: &mpx_model::EnumToken<StopReason>,
    ) -> serde_json::Map<String, Value> {
        let mut delta = std::mem::take(&mut self.final_delta);
        delta.insert(
            "stop_reason".to_owned(),
            json!(wire::StopReason::from(reason)),
        );
        delta.entry("stop_sequence").or_insert(Value::Null);
        delta
    }

    fn client_index(&mut self, upstream: u32) -> u32 {
        *self.indices.entry(upstream).or_insert_with(|| {
            let index = self.next_index;
            self.next_index = self.next_index.saturating_add(1);
            index
        })
    }

    fn close_open_and_pending(&mut self, cx: &CodecContext) -> Result<Vec<SseEvent>> {
        let mut frames = Vec::new();
        loop {
            if let Some(active) = self.active {
                frames.extend(self.encode_now(&StreamEvent::BlockStop { index: active }, cx)?);
            }
            let drained = self.drain_pending(cx)?;
            let progressed = !drained.is_empty();
            frames.extend(drained);
            if self.active.is_none() && (self.pending.is_empty() || !progressed) {
                break;
            }
        }
        Ok(frames)
    }

    fn drain_pending(&mut self, cx: &CodecContext) -> Result<Vec<SseEvent>> {
        let mut frames = Vec::new();
        while self.active.is_none()
            && let Some((_, events)) = self.pending.pop_front()
        {
            for event in events {
                frames.extend(self.encode_now(&event, cx)?);
            }
        }
        Ok(frames)
    }

    fn terminal_frames(&mut self) -> Vec<SseEvent> {
        self.stopped = true;
        let reason = crate::response::inferred_stop_reason(self.saw_tool_call);
        vec![
            frame(
                EventKind::MessageDelta,
                json!({"delta":self.final_delta(&reason),"usage":codec::encode_usage(&self.usage, self.service_tier.as_ref())}),
            ),
            frame(EventKind::MessageStop, json!({})),
        ]
    }
}

impl StreamEncoder for MessagesStreamEncoder {
    fn encode(
        &mut self,
        mut event: StreamEvent,
        cx: &CodecContext,
        out: &mut Vec<SseEvent>,
    ) -> Result<()> {
        if self.stopped {
            return Ok(());
        }
        if let StreamEvent::BlockStart { block, .. } = &mut event {
            crate::openai_responses::strip_block_bookkeeping(block);
        }
        let needs_start = match &event {
            StreamEvent::MessageStart { .. }
            | StreamEvent::ServiceTier { .. }
            | StreamEvent::Usage { .. }
            | StreamEvent::UsageUpdate { .. }
            | StreamEvent::ResponseId { .. }
            | StreamEvent::BlockMetadata { .. }
            | StreamEvent::ResponseMetadata { .. } => false,
            StreamEvent::Ping | StreamEvent::Error { .. } => self.pending_start.is_some(),
            _ => true,
        };
        if needs_start {
            out.extend(self.ensure_started());
        }
        out.extend(self.process(event, cx)?);
        if self.active.is_none() {
            out.extend(self.drain_pending(cx)?);
        }
        Ok(())
    }

    fn finish(&mut self, cx: &CodecContext, out: &mut Vec<SseEvent>) -> Result<()> {
        if !self.stopped {
            out.extend(self.ensure_started());
            out.extend(self.close_open_and_pending(cx)?);
            out.extend(self.terminal_frames());
        }
        Ok(())
    }
}

fn frame(event: EventKind, mut value: Value) -> SseEvent {
    value["type"] = json!(event);
    crate::sse::named(event.as_ref(), value.to_string())
}
