use std::collections::{HashMap, HashSet, VecDeque};

use serde_json::{Value, json};

use crate::{
    AdapterContext, ApiError, BlockDelta, ClientContext, ContentBlock, Protocol, Result, SseEvent,
    StopReason, StreamDecoder, StreamEncoder, StreamEvent, ToolExecutor, Usage,
    anthropic_messages::{
        adapter, policy, signature,
        wire::{self, MessagesResponse, WireUsage},
    },
    response::normalize_tool_stop_reason,
};

/// Stateful Anthropic SSE decoder.
#[derive(Debug)]
pub(crate) struct MessagesStreamDecoder {
    stop_reason: StopReason,
    saw_tool_call: bool,
    stopped: bool,
    complete_arguments: HashSet<u32>,
    signatures: HashMap<u32, String>,
}

impl MessagesStreamDecoder {
    pub(crate) fn new() -> Self {
        Self {
            stop_reason: StopReason::EndTurn,
            saw_tool_call: false,
            stopped: false,
            complete_arguments: HashSet::new(),
            signatures: HashMap::new(),
        }
    }

    fn terminal_events(&mut self) -> Vec<StreamEvent> {
        if self.stopped {
            return Vec::new();
        }
        self.stopped = true;
        vec![StreamEvent::MessageStop {
            stop_reason: normalize_tool_stop_reason(self.stop_reason.clone(), self.saw_tool_call),
        }]
    }
}

/// Delta types decoded into typed `BlockDelta`s; others pass through natively.
const DELTA_KINDS: [&str; 4] = [
    "text_delta",
    "thinking_delta",
    "signature_delta",
    "input_json_delta",
];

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
    fn decode(&mut self, frame: SseEvent, cx: &AdapterContext) -> Result<Vec<StreamEvent>> {
        if crate::sse::is_done(&frame) {
            return Ok(Vec::new());
        }
        let mut value: Value =
            serde_json::from_str(&frame.data).map_err(|error| crate::Error::Protocol {
                protocol: Protocol::Messages,
                message: format!("invalid SSE JSON: {error}"),
            })?;
        let kind = crate::sse::event_name(&frame)
            .or_else(|| value.get("type").and_then(Value::as_str))
            .unwrap_or_default();
        match kind {
            "message_start" => {
                let message = take_field(&mut value, "message");
                let response: MessagesResponse =
                    serde_json::from_value(message).map_err(wire::json_error)?;
                let mut events = vec![StreamEvent::MessageStart {
                    id: response.id,
                    model: response.model,
                    extra: wire::extra_fields(response.extra),
                }];
                // Input usage is known from the start; report it so encoders
                // can carry it in their own opening event.
                if let Some(usage) = response.usage {
                    push_usage(&mut events, usage);
                }
                Ok(events)
            }
            "content_block_start" => {
                let index = event_index(&value)?;
                let block = adapter::decode_block(take_field(&mut value, "content_block"), cx)?;
                self.saw_tool_call |= block.tool_executor() == Some(ToolExecutor::Client);
                if let ContentBlock::ToolCall { arguments, .. } = &block
                    && !arguments.is_trivial()
                {
                    self.complete_arguments.insert(index);
                }
                Ok(vec![StreamEvent::BlockStart { index, block }])
            }
            "content_block_delta" => {
                let index = event_index(&value)?;
                let mut delta = take_field(&mut value, "delta");
                let kind = delta
                    .get("type")
                    .and_then(Value::as_str)
                    .and_then(|kind| DELTA_KINDS.into_iter().find(|known| *known == kind))
                    .unwrap_or_default();
                let delta = match kind {
                    "text_delta" => BlockDelta::Text(take_text(&mut delta, "text")),
                    "thinking_delta" => BlockDelta::Reasoning(take_text(&mut delta, "thinking")),
                    "signature_delta" => {
                        self.signatures
                            .entry(index)
                            .or_default()
                            .push_str(&take_text(&mut delta, "signature"));
                        return Ok(Vec::new());
                    }
                    "input_json_delta" if self.complete_arguments.contains(&index) => {
                        return Ok(Vec::new());
                    }
                    "input_json_delta" => {
                        BlockDelta::ToolArguments(take_text(&mut delta, "partial_json"))
                    }
                    _ => BlockDelta::Native {
                        protocol: Protocol::Messages,
                        json: delta,
                    },
                };
                Ok(vec![StreamEvent::BlockDelta { index, delta }])
            }
            "content_block_stop" => {
                let index = event_index(&value)?;
                let mut events = Vec::new();
                if let Some(signature) = self.signatures.remove(&index)
                    && !signature.is_empty()
                {
                    events.push(StreamEvent::BlockDelta {
                        index,
                        delta: BlockDelta::Seal(signature::decode_signature(signature)?),
                    });
                }
                events.push(StreamEvent::BlockStop { index });
                Ok(events)
            }
            "message_delta" => {
                if let Some(reason) = value.pointer("/delta/stop_reason").and_then(Value::as_str) {
                    let wire_reason = wire::StopReason::from(reason.to_owned());
                    self.stop_reason = (&wire_reason).into();
                }
                let mut events = Vec::new();
                if let Some(usage) = value.get_mut("usage").map(Value::take) {
                    push_usage(
                        &mut events,
                        serde_json::from_value(usage).map_err(wire::json_error)?,
                    );
                }
                if let Value::Object(mut fields) = take_field(&mut value, "delta") {
                    fields.remove("stop_reason");
                    if !fields.is_empty() {
                        events.push(StreamEvent::ResponseMetadata {
                            extra: crate::Extra::from_fields(Protocol::Messages, fields),
                        });
                    }
                }
                Ok(events)
            }
            "message_stop" => Ok(self.terminal_events()),
            "ping" => Ok(vec![StreamEvent::Ping]),
            "error" => {
                let error = value.get("error").unwrap_or(&value);
                let code = error.get("type").and_then(Value::as_str);
                let message = error
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("upstream stream error")
                    .to_owned();
                let kind = crate::ApiErrorKind::classify(&value, crate::ApiErrorKind::Upstream);
                Ok(vec![StreamEvent::Error {
                    error: ApiError::new(kind, message)
                        .with_code(code)
                        .with_details(&value),
                }])
            }
            _ => Ok(Vec::new()),
        }
    }

    fn finish(&mut self, _cx: &AdapterContext) -> Result<Vec<StreamEvent>> {
        if self.stopped {
            Ok(Vec::new())
        } else {
            Err(crate::Error::Interrupted {
                message: "Messages stream ended before message_stop".to_owned(),
            })
        }
    }
}

fn push_usage(events: &mut Vec<StreamEvent>, mut usage: WireUsage) {
    let service_tier = crate::json::take_str(&mut usage.extra, "service_tier");
    if service_tier.is_some() {
        events.push(StreamEvent::ServiceTier { service_tier });
    }
    events.push(StreamEvent::UsageUpdate {
        usage: adapter::decode_usage(usage),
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
    service_tier: Option<String>,
    /// A received start held until its input usage is known.
    pending_start: Option<(String, String, Option<crate::Extra>)>,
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
        let (id, model, extra) = self
            .pending_start
            .take()
            .unwrap_or_else(|| (String::new(), self.model.clone(), None));
        let mut usage = adapter::encode_usage(&self.usage, self.service_tier.as_deref());
        // Messages clients require both opening counters. These placeholders
        // are only for the wire shape, not authoritative usage in message_delta.
        if let Value::Object(fields) = &mut usage {
            fields.entry("input_tokens").or_insert(json!(0));
            fields.entry("output_tokens").or_insert(json!(0));
        }
        let mut message = json!({"id":policy::message_id(&id),"type":"message","role":"assistant","model":model,"content":[],"stop_reason":null,"stop_sequence":null,"usage":usage});
        if let Some(extra) = extra
            .as_ref()
            .filter(|extra| extra.protocol == Protocol::Messages)
            && let Value::Object(map) = &mut message
        {
            for (key, value) in &extra.fields {
                if matches!(key.as_str(), "stop_sequence" | "stop_details") {
                    self.final_delta.insert(key.clone(), value.clone());
                } else {
                    map.entry(key.clone()).or_insert_with(|| value.clone());
                }
            }
        }
        vec![frame(
            "message_start",
            json!({"type":"message_start","message":message}),
        )]
    }

    fn process(&mut self, event: StreamEvent, cx: &AdapterContext) -> Result<Vec<SseEvent>> {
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

    fn encode_now(&mut self, event: &StreamEvent, cx: &AdapterContext) -> Result<Vec<SseEvent>> {
        match event {
            StreamEvent::MessageStart { id, model, extra } => {
                if !self.started {
                    self.final_delta.clear();
                    // Held until the next event so input usage reported right
                    // after the start can be carried in it.
                    self.pending_start = Some((id.clone(), model.clone(), extra.clone()));
                }
                Ok(Vec::new())
            }
            StreamEvent::BlockStart {
                index,
                block:
                    ContentBlock::WebSearchResult {
                        query,
                        results,
                        extra,
                    },
            } if adapter::native_search_call_id(extra.as_ref()).is_none() => {
                // Anthropic pairs every search result with the call it answers.
                let call_index = self.next_index;
                self.next_index = self.next_index.saturating_add(1);
                let id = adapter::server_tool_use_id();
                let input = query
                    .as_ref()
                    .map_or_else(|| json!({}), |query| json!({"query": query}));
                let client_index = self.client_index(*index);
                self.active = Some(*index);
                Ok(vec![
                    frame(
                        "content_block_start",
                        json!({"type":"content_block_start","index":call_index,"content_block":adapter::search_call_block(&id, None)}),
                    ),
                    frame(
                        "content_block_delta",
                        json!({"type":"content_block_delta","index":call_index,"delta":{"type":"input_json_delta","partial_json":input.to_string()}}),
                    ),
                    frame(
                        "content_block_stop",
                        json!({"type":"content_block_stop","index":call_index}),
                    ),
                    frame(
                        "content_block_start",
                        json!({"type":"content_block_start","index":client_index,"content_block":adapter::search_result_block(&id, results)}),
                    ),
                ])
            }
            StreamEvent::BlockStart { index, block } => {
                let content = match block {
                    ContentBlock::ToolCall {
                        id,
                        name,
                        arguments,
                        seal,
                        extra,
                        ..
                    } => {
                        let executor = block.tool_executor().unwrap_or_default();
                        self.saw_tool_call |= executor == ToolExecutor::Client;
                        if arguments.as_str().is_empty() {
                            Some(adapter::encode_tool_use(
                                id,
                                name,
                                json!({}),
                                seal.as_ref(),
                                extra.as_ref(),
                                executor,
                                cx,
                            )?)
                        } else {
                            adapter::encode_block(block, cx)?
                        }
                    }
                    _ => adapter::encode_block(block, cx)?,
                };
                let Some(mut content) = content else {
                    return Ok(Vec::new());
                };
                self.active_thinking = content["type"] == "thinking";
                if let ContentBlock::Reasoning {
                    seal: Some(seal), ..
                } = block
                    && signature::is_foreign_seal(seal)
                {
                    self.active_has_responses_seal = adapter::carries_reasoning(seal);
                    if let Some(Value::String(signature)) = content.get_mut("signature") {
                        self.foreign_signature = Some(std::mem::take(signature));
                    }
                }
                if block.tool_executor() == Some(ToolExecutor::Client)
                    && std::mem::take(&mut self.expects_thinking)
                {
                    adapter::mark_thinking_replay(&mut content, cx)?;
                }
                let client_index = self.client_index(*index);
                self.active = Some(*index);
                Ok(vec![frame(
                    "content_block_start",
                    json!({"type":"content_block_start","index":client_index,"content_block":content}),
                )])
            }
            StreamEvent::BlockDelta { index, delta } => {
                let Some(&client_index) = self.indices.get(index) else {
                    return Ok(Vec::new());
                };
                let (kind, body) = match delta {
                    BlockDelta::ScoredText { text, .. } => {
                        cx.diagnose(
                            crate::DiagnosticKind::Dropped,
                            Protocol::Messages,
                            "stream.logprobs",
                            "Messages cannot represent token scores",
                        )?;
                        ("text_delta", json!({"text":text}))
                    }
                    BlockDelta::Text(text) => ("text_delta", json!({"text":text})),
                    BlockDelta::Reasoning(text) | BlockDelta::ReasoningSummary(text) => {
                        ("thinking_delta", json!({"thinking":text}))
                    }
                    BlockDelta::ToolArguments(text) => {
                        ("input_json_delta", json!({"partial_json":text}))
                    }
                    BlockDelta::Seal(seal)
                        if self.active_thinking && seal.protocol == Protocol::Messages =>
                    {
                        self.active_has_responses_seal = false;
                        self.foreign_signature = None;
                        ("signature_delta", json!({"signature":seal.value}))
                    }
                    BlockDelta::Seal(seal) if self.active_thinking => {
                        self.active_has_responses_seal = adapter::carries_reasoning(seal);
                        self.foreign_signature = signature::is_foreign_seal(seal)
                            .then(|| signature::wrap_foreign_seal(seal, None));
                        return Ok(Vec::new());
                    }
                    BlockDelta::Seal(_) => {
                        cx.diagnose(
                            crate::DiagnosticKind::Dropped,
                            Protocol::Messages,
                            "stream.content.signature",
                            "reasoning seal arrived after the tool-call ID or block was emitted",
                        )?;
                        return Ok(Vec::new());
                    }
                    BlockDelta::Redacted => return Ok(Vec::new()),
                    BlockDelta::Refusal(text) => ("text_delta", json!({"text":text})),
                    BlockDelta::Native { protocol, json } if *protocol == Protocol::Messages => {
                        return Ok(vec![frame(
                            "content_block_delta",
                            json!({"type":"content_block_delta","index":client_index,"delta":json}),
                        )]);
                    }
                    BlockDelta::Annotation(_) | BlockDelta::Native { .. } => {
                        return Ok(Vec::new());
                    }
                };
                let mut delta = body;
                delta["type"] = Value::String(kind.to_owned());
                Ok(vec![frame(
                    "content_block_delta",
                    json!({"type":"content_block_delta","index":client_index,"delta":delta}),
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
                        "content_block_delta",
                        json!({"type":"content_block_delta","index":client_index,"delta":{"type":"signature_delta","signature":signature}}),
                    ));
                }
                frames.push(frame(
                    "content_block_stop",
                    json!({"type":"content_block_stop","index":client_index}),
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
                let reason = normalize_tool_stop_reason(stop_reason.clone(), self.saw_tool_call);
                self.stopped = true;
                Ok(vec![
                    frame(
                        "message_delta",
                        json!({"type":"message_delta","delta":self.final_delta(&reason),"usage":adapter::encode_usage(&self.usage, self.service_tier.as_deref())}),
                    ),
                    frame("message_stop", json!({"type":"message_stop"})),
                ])
            }
            StreamEvent::Error { error } => {
                self.stopped = true;
                Ok(vec![frame("error", policy::error_body(error))])
            }
            StreamEvent::Safety { .. } => Ok(Vec::new()),
            StreamEvent::ResponseMetadata { extra } if extra.protocol == Protocol::Messages => {
                self.final_delta.extend(extra.fields.clone());
                Ok(Vec::new())
            }
            StreamEvent::ResponseMetadata { .. } | StreamEvent::ResponseId { .. } => Ok(Vec::new()),
            // SDKs reject any event before message_start, so a keepalive
            // before it is an SSE comment.
            StreamEvent::Ping if !self.started => Ok(vec![crate::sse::comment("ping")]),
            StreamEvent::Ping => Ok(vec![frame("ping", json!({"type":"ping"}))]),
        }
    }

    fn final_delta(&mut self, reason: &StopReason) -> serde_json::Map<String, Value> {
        let mut delta = std::mem::take(&mut self.final_delta);
        delta.insert(
            "stop_reason".to_owned(),
            json!(wire::StopReason::from(reason).as_str()),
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

    fn drain_pending(&mut self, cx: &AdapterContext) -> Result<Vec<SseEvent>> {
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
        let reason = normalize_tool_stop_reason(StopReason::EndTurn, self.saw_tool_call);
        vec![
            frame(
                "message_delta",
                json!({"type":"message_delta","delta":self.final_delta(&reason),"usage":adapter::encode_usage(&self.usage, self.service_tier.as_deref())}),
            ),
            frame("message_stop", json!({"type":"message_stop"})),
        ]
    }
}

impl StreamEncoder for MessagesStreamEncoder {
    fn encode(&mut self, mut event: StreamEvent, cx: &AdapterContext) -> Result<Vec<SseEvent>> {
        if self.stopped {
            return Ok(Vec::new());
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
            | StreamEvent::ResponseMetadata { .. }
            | StreamEvent::Safety { .. } => false,
            StreamEvent::Ping | StreamEvent::Error { .. } => self.pending_start.is_some(),
            _ => true,
        };
        let mut frames = if needs_start {
            self.ensure_started()
        } else {
            Vec::new()
        };
        frames.extend(self.process(event, cx)?);
        if self.active.is_none() {
            frames.extend(self.drain_pending(cx)?);
        }
        Ok(frames)
    }

    fn finish(&mut self, _cx: &AdapterContext) -> Result<Vec<SseEvent>> {
        if self.stopped {
            Ok(Vec::new())
        } else {
            let mut frames = self.ensure_started();
            frames.extend(self.terminal_frames());
            Ok(frames)
        }
    }
}

fn frame(event: &str, value: Value) -> SseEvent {
    crate::sse::named(event, value.to_string())
}
