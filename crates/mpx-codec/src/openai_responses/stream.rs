use crate::error::ApiErrorDetails as _;
use serde_with::{DeserializeFromStr, SerializeDisplay};
use std::collections::{BTreeMap, HashMap, HashSet};
use strum::{AsRefStr, Display, EnumString};

use serde_json::{Map, Value, json};

use crate::{
    ClientContext, CodecContext, Result, SseEvent, StreamDecoder, StreamEncoder,
    openai_responses::{
        ResponseEcho,
        codec::{self, DecodedItem, MESSAGE_PART, MessagePart},
        wire::{self, ResponsesUsage},
    },
    response::normalize_tool_stop_reason,
};
use mpx_model::{
    ApiError, ApiErrorKind, Block, BlockDelta, Extensions, ModelResponse, Protocol, ReasoningSeal,
    StopReason, StreamEvent, TextAnnotation, Usage,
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
    #[strum(to_string = "response.completed")]
    Completed,
    #[strum(to_string = "response.content_part.added")]
    ContentPartAdded,
    #[strum(to_string = "response.content_part.done")]
    ContentPartDone,
    #[strum(to_string = "response.created")]
    Created,
    #[strum(to_string = "response.custom_tool_call_input.delta")]
    CustomToolCallInputDelta,
    #[strum(to_string = "response.custom_tool_call_input.done")]
    CustomToolCallInputDone,
    #[strum(to_string = "response.error")]
    ResponseError,
    #[strum(to_string = "response.failed")]
    Failed,
    #[strum(to_string = "response.function_call_arguments.delta")]
    FunctionCallArgumentsDelta,
    #[strum(to_string = "response.function_call_arguments.done")]
    FunctionCallArgumentsDone,
    #[strum(to_string = "response.in_progress")]
    InProgress,
    #[strum(to_string = "response.incomplete")]
    Incomplete,
    #[strum(to_string = "response.output_item.added")]
    OutputItemAdded,
    #[strum(to_string = "response.output_item.done")]
    OutputItemDone,
    #[strum(to_string = "response.output_text.delta")]
    OutputTextDelta,
    #[strum(to_string = "response.output_text.done")]
    OutputTextDone,
    #[strum(to_string = "response.reasoning_summary_part.added")]
    ReasoningSummaryPartAdded,
    #[strum(to_string = "response.reasoning_summary_part.done")]
    ReasoningSummaryPartDone,
    #[strum(to_string = "response.reasoning_summary_text.delta")]
    ReasoningSummaryTextDelta,
    #[strum(to_string = "response.reasoning_summary_text.done")]
    ReasoningSummaryTextDone,
    #[strum(to_string = "response.reasoning_text.delta")]
    ReasoningTextDelta,
    #[strum(to_string = "response.reasoning_text.done")]
    ReasoningTextDone,
    #[strum(to_string = "response.refusal.delta")]
    RefusalDelta,
    #[strum(to_string = "response.refusal.done")]
    RefusalDone,
    #[strum(to_string = "response.web_search_call.completed")]
    WebSearchCallCompleted,
    #[strum(to_string = "response.output_text.annotation.added")]
    AnnotationAdded,
    Error,
}

/// Removes wire bookkeeping used only to replay a Responses stream.
pub(crate) fn strip_block_bookkeeping(block: &mut Block) {
    let tool_call = matches!(block, Block::ToolCall(_));
    let Some(extensions) = block.extensions_mut() else {
        return;
    };
    extensions.remove_namespace(MESSAGE_PART);
    extensions.retain_wire_fields(Protocol::Responses, |key, value| match key.as_str() {
        "internal_chat_message_metadata_passthrough" => false,
        "metadata" => !value
            .as_object()
            .is_some_and(|metadata| metadata.len() == 1 && metadata.contains_key("turn_id")),
        "annotations" | "logprobs" => !value.as_array().is_some_and(Vec::is_empty),
        "status" => !tool_call || !matches!(value.as_str(), Some("in_progress" | "completed")),
        // The actual call ID is modeled separately. Block events may carry it too.
        "id" if tool_call => !value.is_string(),
        _ => true,
    });
}

/// Keep a hosted result or a tool call with an incomplete identity in place
/// until the provider supplies the final item, even if another output starts.
#[derive(Debug)]
struct PendingItem {
    item: Value,
    ready: bool,
    following: Vec<StreamEvent>,
}

impl PendingItem {
    fn needs_tool_identity(item: &Value) -> bool {
        matches!(
            item.get("type").and_then(Value::as_str),
            Some("function_call" | "custom_tool_call")
        ) && ["name", "call_id"].iter().any(|key| {
            item.get(*key)
                .and_then(Value::as_str)
                .is_none_or(str::is_empty)
        })
    }

    const fn new(item: Value) -> Self {
        Self {
            item,
            ready: false,
            following: Vec::new(),
        }
    }

    fn update(&mut self, item: Value) {
        if matches!(
            self.item.get("type").and_then(Value::as_str),
            Some("function_call" | "custom_tool_call")
        ) && let Some(fields) = self.item.as_object_mut()
        {
            let Value::Object(mut incoming) = item else {
                return;
            };
            // Metadata-only snapshots can contain placeholders. Retain the
            // identity and arguments already supplied by earlier fragments.
            for key in ["id", "name", "call_id", "arguments", "input"] {
                if incoming.get(key).is_some_and(|v| v.is_null() || v == "")
                    && fields.contains_key(key)
                {
                    incoming.remove(key);
                }
            }
            // Use the same reconciliation as calls whose opening was present.
            if let Some(streamed) = fields.get("arguments").and_then(Value::as_str)
                && let Some(done) = incoming.get("arguments").and_then(Value::as_str)
                && pick_arguments(streamed, done) == streamed
            {
                incoming.remove("arguments");
            }
            fields.extend(incoming);
        } else {
            self.item = item;
        }
    }
}

/// Stateful Responses named-event decoder.
#[derive(Debug, Default)]
pub(crate) struct ResponsesStreamDecoder {
    indices: HashMap<(u32, Option<u32>), u32>,
    started: HashSet<u32>,
    closed: HashSet<u32>,
    text: HashMap<u32, String>,
    summaries: HashMap<(u32, u32), String>,
    response_started: bool,
    service_tier: Option<mpx_model::EnumToken<mpx_model::ServiceTier>>,
    messages: HashMap<u32, Map<String, Value>>,
    closed_messages: HashSet<u32>,
    pending: BTreeMap<u32, PendingItem>,
    arguments: HashMap<u32, String>,
    held: HashMap<u32, (String, JsonWhole)>,
    saw_tool_call: bool,
    stopped: bool,
}

impl ResponsesStreamDecoder {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    fn tool_input_event(
        &mut self,
        kind: EventKind,
        output: u32,
        value: &Value,
        cx: &CodecContext,
    ) -> Result<Vec<StreamEvent>> {
        let index = self.index(output, None);
        if self.closed.contains(&index) {
            return Ok(Vec::new());
        }
        let custom = matches!(
            kind,
            EventKind::CustomToolCallInputDelta | EventKind::CustomToolCallInputDone
        );
        let done = matches!(
            kind,
            EventKind::FunctionCallArgumentsDone | EventKind::CustomToolCallInputDone
        );
        let key = if custom { "input" } else { "arguments" };
        let Some(text) = value
            .get(if done { key } else { "delta" })
            .and_then(Value::as_str)
        else {
            return Ok(Vec::new());
        };
        if !self.started.contains(&index) {
            // A delta has no reliable call ID or name. Opening an anonymous
            // block here would leave a second call when the snapshot arrives.
            let pending = self.pending.entry(output).or_insert_with(|| {
                let ty = if custom {
                    "custom_tool_call"
                } else {
                    "function_call"
                };
                PendingItem::new(json!({"type":ty}))
            });
            if !pending.ready
                && let Some(fields) = pending.item.as_object_mut()
            {
                for (from, to) in [("item_id", "id"), ("name", "name"), ("call_id", "call_id")] {
                    if let Some(v) = value
                        .get(from)
                        .and_then(Value::as_str)
                        .filter(|v| !v.is_empty())
                    {
                        fields.insert(to.into(), v.into());
                    }
                }
                let args = fields.entry(key).or_insert(Value::Null);
                if let Value::String(args) = args {
                    if !done {
                        args.push_str(text);
                    } else if custom {
                        if !text.is_empty() {
                            text.clone_into(args);
                        }
                    } else {
                        *args = pick_arguments(args, text).to_owned();
                    }
                } else {
                    *args = Value::String(text.to_owned());
                }
            }
            return Ok(Vec::new());
        }
        if done {
            return self.reconcile_arguments(index, text, custom, cx);
        }
        if !custom {
            return Ok(self.arguments_delta(index, text));
        }
        self.arguments.entry(index).or_default().push_str(text);
        Ok(vec![StreamEvent::BlockDelta {
            index,
            delta: BlockDelta::ToolArguments(text.to_owned()),
        }])
    }

    /// Streams a function call's argument delta, holding back a delta that
    /// completes the JSON so the done events can still replace it.
    fn arguments_delta(&mut self, index: u32, delta: &str) -> Vec<StreamEvent> {
        let (held, whole) = self.held.entry(index).or_default();
        if whole.feed(delta) {
            held.push_str(delta);
            return Vec::new();
        }
        let text = std::mem::take(held) + delta;
        if text.is_empty() {
            return Vec::new();
        }
        self.arguments.entry(index).or_default().push_str(&text);
        vec![StreamEvent::BlockDelta {
            index,
            delta: BlockDelta::ToolArguments(text),
        }]
    }

    /// Ends a call's arguments with what its done events give, preferring
    /// them where the streamed deltas diverged or fell short.
    fn reconcile_arguments(
        &mut self,
        index: u32,
        done: &str,
        custom: bool,
        cx: &CodecContext,
    ) -> Result<Vec<StreamEvent>> {
        let mut sent = self.arguments.remove(&index).unwrap_or_default();
        let held = self
            .held
            .remove(&index)
            .map_or_else(String::new, |(held, _)| held);
        let streamed = format!("{sent}{held}");
        let chosen = if custom {
            done
        } else {
            pick_arguments(&streamed, done)
        };
        let rest = if let Some(rest) = chosen.strip_prefix(sent.as_str()) {
            rest.to_owned()
        } else {
            cx.diagnose(
                mpx_model::DiagnosticKind::Approximated,
                Protocol::Responses,
                "output.arguments",
                "done arguments diverged from streamed deltas",
            )?;
            held
        };
        sent.push_str(&rest);
        self.arguments.insert(index, sent);
        Ok(if rest.is_empty() {
            Vec::new()
        } else {
            vec![StreamEvent::BlockDelta {
                index,
                delta: BlockDelta::ToolArguments(rest),
            }]
        })
    }

    fn index(&mut self, output: u32, content: Option<u32>) -> u32 {
        let next = u32::try_from(self.indices.len()).expect("response event indices fit in u32");
        *self.indices.entry((output, content)).or_insert(next)
    }

    fn start_response(&mut self, mut response: Map<String, Value>, events: &mut Vec<StreamEvent>) {
        self.response_started = true;
        let id = wire::take_string(&mut response, "id").unwrap_or_default();
        let model = wire::take_string(&mut response, "model").unwrap_or_default();
        let service_tier = crate::json::take_str(&mut response, "service_tier");
        for field in ["output", "usage", "status", "error"] {
            response.remove(field);
        }
        events.push(StreamEvent::MessageStart {
            protocol: Some(Protocol::Responses),
            id: id.into(),
            model,
            extensions: wire::extra_fields(response),
        });
        events.extend(self.update_service_tier(service_tier.as_deref()));
    }

    fn update_service_tier(&mut self, tier: Option<&str>) -> Option<StreamEvent> {
        let tier = tier?;
        if self.service_tier.as_ref().map(mpx_model::EnumToken::text) == Some(tier) {
            return None;
        }
        let service_tier = Some(tier.into());
        self.service_tier.clone_from(&service_tier);
        Some(StreamEvent::ServiceTier { service_tier })
    }

    fn decode_part(&self, output: u32, content: u32, part: Value) -> (Block, Vec<TextAnnotation>) {
        let (mut block, pending) = codec::decode_stream_part(part);
        if let Some(extensions) = block.extensions_mut() {
            extensions.insert_namespace(
                MESSAGE_PART,
                codec::message_part(output, content, self.messages.get(&output), None),
            );
        }
        (block, pending)
    }

    fn start_part(
        &mut self,
        output: u32,
        content: u32,
        part: Value,
        events: &mut Vec<StreamEvent>,
    ) {
        let index = self.index(output, Some(content));
        if self.closed.contains(&index) || !self.started.insert(index) {
            return;
        }
        let (block, pending) = self.decode_part(output, content, part);
        match &block {
            Block::Text(part) => {
                self.text.insert(index, part.text().to_owned());
            }
            Block::Refusal(part) => {
                self.text.insert(index, part.text.clone());
            }
            _ => {}
        }
        Self::push_part_start(events, index, block, pending);
    }

    fn push_part_start(
        events: &mut Vec<StreamEvent>,
        index: u32,
        block: Block,
        pending: Vec<TextAnnotation>,
    ) {
        events.push(StreamEvent::BlockStart { index, block });
        events.extend(annotation_deltas(index, pending));
    }

    /// Some relays omit the part-added event or supply the last suffix only
    /// on the text-done event. Open the part once and emit just the suffix.
    fn text_event(
        &mut self,
        kind: EventKind,
        output: u32,
        content: u32,
        value: &Value,
        cx: &CodecContext,
    ) -> Result<Vec<StreamEvent>> {
        let index = self.index(output, Some(content));
        if self.closed.contains(&index) {
            return Ok(Vec::new());
        }
        let refusal = matches!(kind, EventKind::RefusalDelta | EventKind::RefusalDone);
        let mut events = Vec::new();
        if !self.started.contains(&index) {
            let part = if refusal {
                json!({"type":"refusal"})
            } else {
                json!({"type":"output_text"})
            };
            self.start_part(output, content, part, &mut events);
        }
        if kind == EventKind::AnnotationAdded {
            if let Some(fields) = value["annotation"].as_object() {
                let position = value["annotation_index"]
                    .as_u64()
                    .and_then(|i| usize::try_from(i).ok());
                let annotation =
                    crate::annotation_wire::decode(Protocol::Responses, position, fields.clone());
                events.extend(annotation_deltas(index, [annotation]));
            }
            return Ok(events);
        }
        let field = match kind {
            EventKind::RefusalDone => "refusal",
            EventKind::OutputTextDone => "text",
            _ => "delta",
        };
        if let Some(text) = value[field].as_str() {
            events.extend(self.part_delta(index, text, kind, cx)?);
        }
        Ok(events)
    }

    fn part_delta(
        &mut self,
        index: u32,
        text: &str,
        kind: EventKind,
        cx: &CodecContext,
    ) -> Result<Option<StreamEvent>> {
        let sent = self.text.entry(index).or_default();
        let suffix = if matches!(kind, EventKind::OutputTextDone | EventKind::RefusalDone) {
            let Some(rest) = text.strip_prefix(sent.as_str()) else {
                cx.diagnose(
                    mpx_model::DiagnosticKind::Approximated,
                    Protocol::Responses,
                    "output.content",
                    "final content diverged from streamed text",
                )?;
                return Ok(None);
            };
            rest
        } else {
            text
        };
        if suffix.is_empty() {
            return Ok(None);
        }
        sent.push_str(suffix);
        let delta = if matches!(kind, EventKind::RefusalDelta | EventKind::RefusalDone) {
            BlockDelta::Refusal(suffix.to_owned())
        } else {
            BlockDelta::Text(suffix.to_owned())
        };
        Ok(Some(StreamEvent::BlockDelta { index, delta }))
    }

    fn finish_part(
        &mut self,
        output: u32,
        content: u32,
        part: Value,
        cx: &CodecContext,
    ) -> Result<Vec<StreamEvent>> {
        let index = self.index(output, Some(content));
        if !self.closed.insert(index) {
            return Ok(Vec::new());
        }
        let mut events = Vec::new();
        if part.is_object() {
            if self.started.insert(index) {
                let (block, pending) = self.decode_part(output, content, part);
                let (block, delta) = block.into_stream_block();
                Self::push_part_start(&mut events, index, block, pending);
                events.extend(delta.map(|delta| StreamEvent::BlockDelta { index, delta }));
            } else {
                // The final part can supply annotations or logprobs absent at start.
                let (block, pending) = codec::decode_stream_part(part);
                if let Some(extensions) = block.extensions().filter(|ext| !ext.is_empty()) {
                    events.push(StreamEvent::BlockMetadata {
                        index,
                        extensions: extensions.clone(),
                    });
                }
                match block {
                    Block::Text(text) => {
                        events.extend(self.part_delta(
                            index,
                            text.text(),
                            EventKind::OutputTextDone,
                            cx,
                        )?);
                        let (_, annotations, _) = text.into_parts();
                        events.extend(annotation_deltas(
                            index,
                            annotations.into_iter().chain(pending),
                        ));
                    }
                    Block::Refusal(part) => events.extend(self.part_delta(
                        index,
                        &part.text,
                        EventKind::RefusalDone,
                        cx,
                    )?),
                    _ => {}
                }
            }
        }
        self.text.remove(&index);
        events.push(StreamEvent::BlockStop { index });
        Ok(events)
    }

    fn finish_output_item(
        &mut self,
        output: u32,
        item: Value,
        terminal: bool,
        cx: &CodecContext,
    ) -> Result<Vec<StreamEvent>> {
        // A few relays surface an empty reasoning content part as its own
        // output item. It is bookkeeping for the surrounding reasoning block
        // and must not become a standalone native block in captured responses.
        if codec::is_empty_reasoning_text_item(&item) {
            return Ok(Vec::new());
        }
        if let Some(pending) = self.pending.get_mut(&output) {
            pending.update(item);
            pending.ready = terminal || !PendingItem::needs_tool_identity(&pending.item);
            return Ok(Vec::new());
        }
        // Some relays send only an item-done frame with an item ID. Wait
        // for the terminal snapshot before falling back to it as the call ID.
        if !terminal && PendingItem::needs_tool_identity(&item) {
            let index = self.index(output, None);
            if !self.started.contains(&index) && !self.closed.contains(&index) {
                self.pending.insert(output, PendingItem::new(item));
                return Ok(Vec::new());
            }
        }
        self.finish_item(output, item, cx)
    }

    fn drain_pending(
        &mut self,
        terminal: bool,
        cx: &CodecContext,
        out: &mut Vec<StreamEvent>,
    ) -> Result<()> {
        // Some streams omit both the item-done event and the final snapshot.
        // Only in that case use the original item from the added event.
        while let Some(first) = self.pending.first_entry() {
            if !first.get().ready && !terminal {
                break;
            }
            let (output, entry) = first.remove_entry();
            out.extend(self.finish_item(output, entry.item, cx)?);
            out.extend(entry.following);
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "item finalization keeps output phase transitions together"
    )]
    fn finish_item(
        &mut self,
        output: u32,
        item: Value,
        cx: &CodecContext,
    ) -> Result<Vec<StreamEvent>> {
        let mut events = Vec::new();
        if codec::is_empty_reasoning_text_item(&item) {
            return Ok(events);
        }
        if item.get("type").is_none_or(|kind| kind == "message")
            && let Value::Object(mut fields) = item
        {
            if !self.closed_messages.insert(output) {
                return Ok(events);
            }
            let parts = match fields.remove("content") {
                Some(Value::Array(parts)) => parts,
                Some(Value::String(text)) => vec![json!({"type":"output_text","text":text})],
                _ => Vec::new(),
            };
            let mut count = parts.len();
            if parts.is_empty() && !self.indices.contains_key(&(output, Some(0))) {
                fields.insert("content".into(), Value::Array(parts));
                let index = self.index(output, None);
                events.push(StreamEvent::BlockStart {
                    index,
                    block: Block::native(Protocol::Responses, Value::Object(fields), vec![]),
                });
                events.push(StreamEvent::BlockStop { index });
                return Ok(events);
            }
            fields.remove("type");
            fields.remove("role");
            self.messages.entry(output).or_default().extend(fields);
            for (part_index, part) in (0_u32..).zip(parts) {
                events.extend(self.finish_part(output, part_index, part, cx)?);
            }
            // A relay can close an item with only its metadata. Close any
            // remaining streamed parts before announcing the message boundary.
            while let Ok(next) = u32::try_from(count)
                && self.indices.contains_key(&(output, Some(next)))
            {
                events.extend(self.finish_part(output, next, Value::Null, cx)?);
                count += 1;
            }
            if let Some(&index) = self.indices.get(&(output, Some(0))) {
                events.push(StreamEvent::BlockMetadata {
                    index,
                    extensions: Extensions::new().with_namespace(
                        MESSAGE_PART,
                        codec::message_part(
                            output,
                            0,
                            self.messages.remove(&output).as_ref(),
                            Some(count),
                        ),
                    ),
                });
            }
            return Ok(events);
        }
        let index = self.index(output, None);
        if !self.closed.insert(index) {
            return Ok(events);
        }
        let DecodedItem(_, blocks, _) = codec::decode_item(item);
        for mut block in blocks {
            self.saw_tool_call |= block.as_tool_call().map(|call| call.executor)
                == Some(mpx_model::ToolExecutor::Client);
            if self.started.insert(index) {
                crate::tool::resolve_reply_id(&mut block, Protocol::Responses, cx)?;
                let (start, delta) = block.into_stream_block();
                events.push(StreamEvent::BlockStart {
                    index,
                    block: start,
                });
                if let Some(delta) = delta {
                    events.push(StreamEvent::BlockDelta { index, delta });
                }
            } else {
                if let Some(extensions) = block.extensions().filter(|ext| !ext.is_empty()) {
                    events.push(StreamEvent::BlockMetadata {
                        index,
                        extensions: extensions.clone(),
                    });
                }
                match block {
                    Block::ToolCall(mpx_model::ToolCallBlock { arguments, .. }) => {
                        events.extend(self.reconcile_arguments(
                            index,
                            arguments.as_str(),
                            arguments.is_text(),
                            cx,
                        )?);
                    }
                    Block::Reasoning(part) => {
                        let (reasoning, seal, _) = part.into_parts();
                        let (text, summary) = reasoning.parts();
                        if reasoning.is_redacted() {
                            events.push(StreamEvent::BlockDelta {
                                index,
                                delta: BlockDelta::Redacted,
                            });
                        } else {
                            for (part, value) in (0u32..).zip(summary) {
                                if !value.extensions.is_empty() {
                                    events.push(StreamEvent::BlockDelta {
                                        index,
                                        delta: BlockDelta::SummaryPart {
                                            index: part,
                                            text: String::new(),
                                            extensions: value.extensions.clone(),
                                        },
                                    });
                                }
                                if let Some(event) =
                                    self.finish_reasoning(index, Some(part), &value.text, cx)?
                                {
                                    events.push(event);
                                }
                            }
                            if !text.is_empty()
                                && let Some(event) = self.finish_reasoning(index, None, text, cx)?
                            {
                                events.push(event);
                            }
                        }
                        if let Some(seal) = seal {
                            events.push(StreamEvent::BlockDelta {
                                index,
                                delta: BlockDelta::Seal(seal),
                            });
                        }
                    }
                    _ => {}
                }
            }
            events.push(StreamEvent::BlockStop { index });
        }
        Ok(events)
    }

    // A reasoning fragment can arrive without an item-added event. Register
    // the block now so the final item supplies a suffix and seal only.
    fn start_reasoning(&mut self, index: u32) -> Vec<StreamEvent> {
        if self.started.insert(index) {
            vec![StreamEvent::BlockStart {
                index,
                block: Block::Reasoning(mpx_model::ReasoningBlock::omitted()),
            }]
        } else {
            Vec::new()
        }
    }

    // A done event can be the only source of a part, or supply a suffix
    // after a truncated set of deltas. Never duplicate the streamed prefix.
    fn finish_reasoning(
        &mut self,
        index: u32,
        part: Option<u32>,
        done: &str,
        cx: &CodecContext,
    ) -> Result<Option<StreamEvent>> {
        let sent = match part {
            Some(part) => self.summaries.get(&(index, part)),
            None => self.text.get(&index),
        };
        let Some(rest) = done.strip_prefix(sent.map_or("", String::as_str)) else {
            cx.diagnose(
                mpx_model::DiagnosticKind::Approximated,
                Protocol::Responses,
                "output.reasoning",
                "final reasoning diverged from streamed deltas",
            )?;
            return Ok(None);
        };
        if rest.is_empty() && sent.is_some() {
            return Ok(None);
        }
        let delta = if let Some(part) = part {
            self.summaries.insert((index, part), done.to_owned());
            BlockDelta::SummaryPart {
                extensions: Extensions::new(),
                index: part,
                text: rest.to_owned(),
            }
        } else {
            self.text.insert(index, done.to_owned());
            BlockDelta::Reasoning(rest.to_owned())
        };
        Ok(Some(StreamEvent::BlockDelta { index, delta }))
    }

    fn item_start(item: Value, index: u32) -> Vec<StreamEvent> {
        let DecodedItem(_, blocks, _) = codec::decode_item(item);
        blocks
            .into_iter()
            .map(|block| StreamEvent::BlockStart { index, block })
            .collect()
    }
}

impl ResponsesStreamDecoder {
    #[expect(
        clippy::too_many_lines,
        reason = "frame decoding is a single state machine over Responses event kinds"
    )]
    fn decode_frame(&mut self, frame: &SseEvent, cx: &CodecContext) -> Result<Vec<StreamEvent>> {
        if self.stopped || crate::sse::is_done(frame) {
            return Ok(Vec::new());
        }
        let mut value: Value =
            serde_json::from_str(&frame.data).map_err(|error| crate::Error::Protocol {
                protocol: Protocol::Responses,
                message: format!("invalid SSE JSON: {error}"),
            })?;
        let Some(kind) = crate::sse::event_name(frame)
            .or_else(|| value.get("type").and_then(Value::as_str))
            .and_then(|value| value.parse::<EventKind>().ok())
        else {
            return Ok(Vec::new());
        };
        let output = event_index(&value, "output_index").unwrap_or_default();
        let content = event_index(&value, "content_index");
        if matches!(
            kind,
            EventKind::ContentPartAdded
                | EventKind::ContentPartDone
                | EventKind::OutputTextDelta
                | EventKind::RefusalDelta
                | EventKind::OutputTextDone
                | EventKind::RefusalDone
                | EventKind::AnnotationAdded
        ) && let Some(id) = value.get("item_id").and_then(Value::as_str)
        {
            self.messages
                .entry(output)
                .or_default()
                .entry("id")
                .or_insert_with(|| json!(id));
        }
        match kind {
            EventKind::Created => {
                let mut events = Vec::new();
                if let Some(Value::Object(response)) = value.get_mut("response").map(Value::take) {
                    self.start_response(response, &mut events);
                }
                Ok(events)
            }
            EventKind::InProgress => Ok(self
                .update_service_tier(
                    value
                        .pointer("/response/service_tier")
                        .and_then(Value::as_str),
                )
                .into_iter()
                .collect()),
            EventKind::OutputItemAdded => {
                let item = value.get_mut("item").map_or(Value::Null, Value::take);
                if codec::is_empty_reasoning_text_item(&item) {
                    return Ok(Vec::new());
                }
                let index = self.index(output, None);
                if item.get("type").is_none_or(|kind| kind == "message")
                    && let Value::Object(mut fields) = item
                {
                    for key in ["type", "role", "content", "status"] {
                        fields.remove(key);
                    }
                    self.messages.insert(output, fields);
                    return Ok(Vec::new());
                }
                match item.get("type").and_then(Value::as_str) {
                    Some("function_call" | "custom_tool_call") => {
                        if let Some(pending) = self.pending.get_mut(&output) {
                            pending.update(item);
                            return Ok(Vec::new());
                        }
                        if PendingItem::needs_tool_identity(&item) {
                            self.pending.insert(output, PendingItem::new(item));
                            return Ok(Vec::new());
                        }
                        self.saw_tool_call = true;
                    }
                    Some("reasoning") => {}
                    _ => {
                        self.pending
                            .entry(output)
                            .or_insert_with(|| PendingItem::new(item));
                        return Ok(Vec::new());
                    }
                }
                if self.started.contains(&index) || self.closed.contains(&index) {
                    return Ok(Vec::new());
                }
                let events = Self::item_start(item, index);
                if let Some(StreamEvent::BlockStart {
                    block: Block::Reasoning(part),
                    ..
                }) = events.first()
                {
                    let (text, summary) = part.content().parts();
                    self.text.insert(index, text.to_owned());
                    for (i, part) in (0u32..).zip(summary) {
                        self.summaries.insert((index, i), part.text.clone());
                    }
                }
                if !events.is_empty() {
                    self.started.insert(index);
                }
                if let Some(StreamEvent::BlockStart {
                    block: Block::ToolCall(mpx_model::ToolCallBlock { arguments, .. }),
                    ..
                }) = events.first()
                {
                    self.arguments.insert(index, arguments.as_str().to_owned());
                }
                Ok(events)
            }
            EventKind::ContentPartAdded => {
                let part = value.get_mut("part").map_or(Value::Null, Value::take);
                let mut events = Vec::new();
                self.start_part(output, content.unwrap_or_default(), part, &mut events);
                Ok(events)
            }
            EventKind::OutputTextDelta
            | EventKind::RefusalDelta
            | EventKind::OutputTextDone
            | EventKind::RefusalDone
            | EventKind::AnnotationAdded => {
                self.text_event(kind, output, content.unwrap_or_default(), &value, cx)
            }
            EventKind::ReasoningTextDelta | EventKind::ReasoningSummaryTextDelta => {
                let index = self.index(output, None);
                if self.closed.contains(&index) {
                    return Ok(Vec::new());
                }
                let mut events = self.start_reasoning(index);
                let text = value
                    .get("delta")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                let delta = if kind == EventKind::ReasoningTextDelta {
                    self.text.entry(index).or_default().push_str(&text);
                    BlockDelta::Reasoning(text)
                } else {
                    let part = event_index(&value, "summary_index").unwrap_or_default();
                    self.summaries
                        .entry((index, part))
                        .or_default()
                        .push_str(&text);
                    BlockDelta::SummaryPart {
                        extensions: Extensions::new(),
                        index: part,
                        text,
                    }
                };
                events.push(StreamEvent::BlockDelta { index, delta });
                Ok(events)
            }
            EventKind::ReasoningTextDone
            | EventKind::ReasoningSummaryTextDone
            | EventKind::ReasoningSummaryPartAdded
            | EventKind::ReasoningSummaryPartDone => {
                let index = self.index(output, None);
                if self.closed.contains(&index) {
                    return Ok(Vec::new());
                }
                let mut events = self.start_reasoning(index);
                let part = (kind != EventKind::ReasoningTextDone)
                    .then(|| event_index(&value, "summary_index").unwrap_or_default());
                if let Some(part) = part
                    && let Some(Value::Object(fields)) = value.get_mut("part")
                {
                    fields.remove("type");
                    let text = fields.remove("text");
                    let extensions = wire::extra_fields(std::mem::take(fields));
                    if !extensions.is_empty() {
                        events.push(StreamEvent::BlockDelta {
                            index,
                            delta: BlockDelta::SummaryPart {
                                index: part,
                                text: String::new(),
                                extensions,
                            },
                        });
                    }
                    if let Some(Value::String(done)) = text
                        && (kind != EventKind::ReasoningSummaryPartAdded
                            || !self.summaries.contains_key(&(index, part)))
                    {
                        events.extend(self.finish_reasoning(index, Some(part), &done, cx)?);
                    }
                } else if let Some(done) = value.get("text").and_then(Value::as_str) {
                    events.extend(self.finish_reasoning(index, part, done, cx)?);
                }
                Ok(events)
            }
            EventKind::FunctionCallArgumentsDelta
            | EventKind::FunctionCallArgumentsDone
            | EventKind::CustomToolCallInputDelta
            | EventKind::CustomToolCallInputDone => self.tool_input_event(kind, output, &value, cx),
            EventKind::ContentPartDone => self.finish_part(
                output,
                content.unwrap_or_default(),
                value.get_mut("part").map_or(Value::Null, Value::take),
                cx,
            ),
            EventKind::OutputItemDone => {
                let item = value.get_mut("item").map_or(Value::Null, Value::take);
                self.finish_output_item(output, item, false, cx)
            }
            EventKind::Completed | EventKind::Incomplete => {
                let incomplete = kind == EventKind::Incomplete;
                let mut response = value.get_mut("response").map_or(Value::Null, Value::take);
                // Moved out so starting the response and finishing items need no copy.
                let output_items = response
                    .as_object_mut()
                    .and_then(|fields| fields.remove("output"));
                let usage = response
                    .get("usage")
                    .filter(|value| !value.is_null())
                    .cloned()
                    .map(|usage| {
                        serde_json::from_value::<ResponsesUsage>(usage)
                            .map_err(|error| wire::json_error(&error))
                    })
                    .transpose()?
                    .map(codec::decode_usage)
                    .unwrap_or_default();
                let mut events = Vec::new();
                if !self.response_started
                    && let Some(response) = response.as_object()
                {
                    self.start_response(response.clone(), &mut events);
                }
                events.extend(
                    self.update_service_tier(response.get("service_tier").and_then(Value::as_str)),
                );
                if let Some(Value::Array(items)) = output_items {
                    for (index, item) in (0_u32..).zip(items) {
                        events.extend(self.finish_output_item(index, item, true, cx)?);
                        self.drain_pending(false, cx, &mut events)?;
                    }
                }
                self.drain_pending(true, cx, &mut events)?;
                let mut remaining_held: Vec<u32> = self.held.keys().copied().collect();
                remaining_held.sort_unstable();
                for index in remaining_held {
                    if let Some((held, _)) = self.held.remove(&index)
                        && !held.is_empty()
                    {
                        self.arguments.entry(index).or_default().push_str(&held);
                        events.push(StreamEvent::BlockDelta {
                            index,
                            delta: BlockDelta::ToolArguments(held),
                        });
                    }
                }
                let mut unclosed: Vec<u32> = self
                    .started
                    .iter()
                    .copied()
                    .filter(|index| !self.closed.contains(index))
                    .collect();
                unclosed.sort_unstable();
                for index in unclosed {
                    self.closed.insert(index);
                    events.push(StreamEvent::BlockStop { index });
                }
                if let Some(details) = response
                    .get("incomplete_details")
                    .filter(|value| value.is_object())
                {
                    events.push(StreamEvent::ResponseMetadata {
                        extensions: Extensions::from_wire_fields(
                            Protocol::Responses,
                            [("incomplete_details", details.clone())],
                        ),
                    });
                }
                let reason = if !incomplete
                    && response.get("status").and_then(Value::as_str) == Some("completed")
                {
                    mpx_model::EnumToken::with_text(StopReason::EndTurn, "completed")
                } else {
                    codec::stop_reason(incomplete, response.get("incomplete_details"))
                };
                let reason = normalize_tool_stop_reason(reason, self.saw_tool_call);
                self.stopped = true;
                events.extend([
                    StreamEvent::Usage { usage },
                    StreamEvent::MessageStop {
                        stop_reason: reason,
                    },
                ]);
                Ok(events)
            }
            EventKind::Failed | EventKind::ResponseError | EventKind::Error => {
                let error = value
                    .pointer("/response/error")
                    .or_else(|| value.get("error"))
                    .unwrap_or(&value);
                self.stopped = true;
                let message = error
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("Responses stream failed")
                    .to_owned();
                let code = error.get("code").and_then(Value::as_str).map(str::to_owned);
                let mut events: Vec<_> = self
                    .update_service_tier(
                        value
                            .pointer("/response/service_tier")
                            .and_then(Value::as_str),
                    )
                    .into_iter()
                    .collect();
                events.push(StreamEvent::Error {
                    error: Box::new(
                        ApiError::new(
                            crate::error::classify(error, ApiErrorKind::Upstream),
                            message,
                        )
                        .with_code(code)
                        .with_details(error),
                    ),
                });
                Ok(events)
            }
            EventKind::WebSearchCallCompleted => Ok(Vec::new()),
        }
    }
}

impl StreamDecoder for ResponsesStreamDecoder {
    fn decode(
        &mut self,
        frame: SseEvent,
        cx: &CodecContext,
        out: &mut Vec<StreamEvent>,
    ) -> Result<()> {
        let events = self.decode_frame(&frame, cx)?;
        self.drain_pending(self.stopped, cx, out)?;
        if let Some(mut last) = self.pending.last_entry() {
            last.get_mut().following.extend(events);
        } else {
            out.extend(events);
        }
        Ok(())
    }

    fn finish(&mut self, _cx: &CodecContext, _out: &mut Vec<StreamEvent>) -> Result<()> {
        if self.stopped {
            Ok(())
        } else {
            Err(crate::Error::interrupted(
                "Responses stream ended before its terminal event",
            ))
        }
    }
}

fn annotation_deltas(
    index: u32,
    annotations: impl IntoIterator<Item = TextAnnotation>,
) -> impl Iterator<Item = StreamEvent> {
    annotations
        .into_iter()
        .map(move |annotation| StreamEvent::BlockDelta {
            index,
            delta: BlockDelta::Annotation(annotation),
        })
}

fn event_index(value: &Value, field: &str) -> Option<u32> {
    u32::try_from(value.get(field)?.as_u64()?).ok()
}

/// Builds a JSON object from owned values; `json!` would deep-copy them
/// through the serializer.
fn json_object<const N: usize>(fields: [(&str, Value); N]) -> Value {
    Value::Object(
        fields
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value))
            .collect(),
    )
}

/// Follows streamed JSON text for whether it is a whole object or array.
#[derive(Debug, Default)]
struct JsonWhole {
    depth: i64,
    string: bool,
    escape: bool,
    began: bool,
}

impl JsonWhole {
    fn feed(&mut self, text: &str) -> bool {
        for byte in text.bytes() {
            if self.escape {
                self.escape = false;
            } else if self.string {
                match byte {
                    b'\\' => self.escape = true,
                    b'"' => self.string = false,
                    _ => {}
                }
            } else {
                match byte {
                    b'"' => {
                        self.string = true;
                        if self.depth == 0 {
                            self.began = false;
                        }
                    }
                    b'{' | b'[' => {
                        self.depth += 1;
                        self.began = true;
                    }
                    b'}' | b']' => self.depth -= 1,
                    b' ' | b'\t' | b'\n' | b'\r' => {}
                    _ if self.depth == 0 => self.began = false,
                    _ => {}
                }
            }
        }
        self.began && self.depth == 0 && !self.string
    }
}

/// Returns the fuller of a call's streamed and done arguments, JSON first.
fn pick_arguments<'a>(streamed: &'a str, done: &'a str) -> &'a str {
    let (trimmed_streamed, trimmed_done) = (streamed.trim(), done.trim());
    let valid = |text: &str| serde_json::from_str::<serde::de::IgnoredAny>(text).is_ok();
    let (streamed_valid, done_valid) = (valid(trimmed_streamed), valid(trimmed_done));
    if done_valid && (!streamed_valid || trimmed_done.len() > trimmed_streamed.len()) {
        done
    } else if streamed_valid || trimmed_done.is_empty() {
        streamed
    } else {
        done
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ItemKind {
    Text,
    Refusal,
    Reasoning,
    Function,
    Custom,
    Search,
    Other,
}

impl ItemKind {
    const fn tool_call_type(self) -> wire::ToolCallKind {
        match self {
            Self::Custom => wire::ToolCallKind::Custom,
            Self::Search => wire::ToolCallKind::Search,
            Self::Function => wire::ToolCallKind::Function,
            _ => unreachable!(),
        }
    }
}

#[derive(Debug)]
struct OpenItem {
    output_index: u32,
    item_id: String,
    content_index: u32,
    parent: Option<u32>,
    kind: ItemKind,
    /// Text, reasoning text, or arguments as received.
    text: String,
    /// Reasoning shown to the client as its summary.
    shown: BTreeMap<u32, mpx_model::ReasoningSummary>,
    /// Whether reasoning comes from another protocol and shows as a summary.
    foreign: bool,
    foreign_text_index: Option<u32>,
    seal: Option<ReasoningSeal>,
    redacted: bool,
    call_id: Option<mpx_model::ToolCallId>,
    name: Option<String>,
    extensions: Extensions,
    part_extra: Map<String, Value>,
    annotations: Vec<TextAnnotation>,
    other: Option<Value>,
}

#[derive(Debug)]
struct MessageItem {
    output_index: u32,
    id: String,
    fields: Map<String, Value>,
    count: Option<usize>,
    parts: BTreeMap<u32, Value>,
}

/// A Responses event waiting for its sequence number.
#[derive(Debug)]
struct Frame {
    kind: EventKind,
    value: Value,
}

/// Most events held behind a message whose phase is not yet known.
const HELD_MOST: usize = 512;

/// Stateful Responses lifecycle encoder.
#[derive(Debug)]
pub(crate) struct ResponsesStreamEncoder {
    echo: Option<ResponseEcho>,
    source_protocol: Option<Protocol>,
    response_id: String,
    model: String,
    service_tier: Option<mpx_model::EnumToken<mpx_model::ServiceTier>>,
    extensions: Extensions,
    usage: Usage,
    sequence: u64,
    started: bool,
    next_output: u32,
    open: HashMap<u32, OpenItem>,
    completed_items: BTreeMap<u32, Value>,
    messages: BTreeMap<u32, MessageItem>,
    /// A message's done event, and what followed it, until its phase is known.
    held: Option<Vec<Frame>>,
    stopped: bool,
}

impl ResponsesStreamEncoder {
    pub(crate) fn new(client: &ClientContext) -> Self {
        Self {
            echo: client.responses_echo().cloned(),
            source_protocol: None,
            response_id: String::new(),
            model: String::new(),
            service_tier: None,
            extensions: Extensions::new(),
            usage: Usage::default(),
            sequence: 0,
            started: false,
            next_output: 0,
            open: HashMap::new(),
            completed_items: BTreeMap::new(),
            messages: BTreeMap::new(),
            held: None,
            stopped: false,
        }
    }

    const fn event(kind: EventKind, value: Value) -> Frame {
        Frame { kind, value }
    }

    /// Numbers frames as they are sent, holding a message's done event
    /// until what follows says its phase.
    fn send(&mut self, frames: Vec<Frame>) -> Vec<SseEvent> {
        let mut output = Vec::new();
        for frame in frames {
            self.route(frame, &mut output);
        }
        output
            .into_iter()
            .map(|Frame { kind, mut value }| {
                value["type"] = json!(kind);
                value["sequence_number"] = json!(self.sequence);
                self.sequence = self.sequence.saturating_add(1);
                crate::sse::named(kind.as_ref(), value.to_string())
            })
            .collect()
    }

    fn route(&mut self, frame: Frame, output: &mut Vec<Frame>) {
        let Some(held) = &mut self.held else {
            if frame.kind == EventKind::OutputItemDone && codec::unphased(&frame.value["item"]) {
                self.held = Some(vec![frame]);
            } else {
                output.push(frame);
            }
            return;
        };
        match frame.kind {
            EventKind::OutputItemAdded
                if frame.value["item"]["type"].as_str() == Some("reasoning") =>
            {
                held.push(frame);
            }
            EventKind::OutputItemAdded => {
                self.release(Some(wire::MessagePhase::Commentary), output);
                self.route(frame, output);
                return;
            }
            EventKind::Completed => {
                self.release(Some(wire::MessagePhase::FinalAnswer), output);
                output.push(frame);
            }
            EventKind::Incomplete | EventKind::Failed => {
                self.release(None, output);
                output.push(frame);
            }
            // A keepalive held back would keep nothing alive.
            EventKind::InProgress => output.push(frame),
            _ => held.push(frame),
        }
        if self
            .held
            .as_ref()
            .is_some_and(|held| held.len() > HELD_MOST)
        {
            self.release(None, output);
        }
    }

    fn release(&mut self, phase: Option<wire::MessagePhase>, output: &mut Vec<Frame>) {
        let Some(mut held) = self.held.take() else {
            return;
        };
        if let (Some(phase), Some(first)) = (phase, held.first_mut()) {
            first.value["item"]["phase"] = json!(phase);
            if let Some(output_index) = event_index(&first.value, "output_index")
                && let Some(item) = self.completed_items.get_mut(&output_index)
            {
                item["phase"] = json!(phase);
            }
        }
        output.append(&mut held);
    }

    fn in_progress(&self, cx: &CodecContext) -> Result<Map<String, Value>> {
        let stop_reason = StopReason::EndTurn.into();
        let mut created = codec::response_header_parts(
            &self.response_id,
            &self.model,
            self.service_tier.as_ref(),
            &stop_reason,
            &self.extensions,
            self.echo.as_ref(),
            cx,
        )?;
        created.insert("status".to_owned(), Value::String("in_progress".to_owned()));
        created.insert("output".to_owned(), Value::Array(Vec::new()));
        created.insert("usage".to_owned(), Value::Null);
        Ok(created)
    }

    fn emit_created(&mut self, cx: &CodecContext) -> Result<Vec<Frame>> {
        self.started = true;
        let created = self.in_progress(cx)?;
        Ok(vec![
            Self::event(
                EventKind::Created,
                json!({"response":Value::Object(created.clone())}),
            ),
            Self::event(
                EventKind::InProgress,
                json!({"response":Value::Object(created)}),
            ),
        ])
    }

    fn created_frames(
        &mut self,
        protocol: Option<Protocol>,
        id: String,
        model: String,
        extensions: Extensions,
        cx: &CodecContext,
    ) -> Result<Vec<Frame>> {
        if self.started {
            return Ok(Vec::new());
        }
        self.source_protocol = protocol;
        self.response_id = id;
        self.model = model;
        self.extensions = extensions;
        self.emit_created(cx)
    }

    fn ensure_started(&mut self, cx: &CodecContext) -> Result<Vec<Frame>> {
        if self.started {
            return Ok(Vec::new());
        }
        self.emit_created(cx)
    }

    fn stop_open_items(&mut self, cx: &CodecContext) -> Result<Vec<Frame>> {
        let mut indices: Vec<(u32, u32)> = self
            .open
            .iter()
            .map(|(index, item)| (item.output_index, *index))
            .collect();
        indices.sort_unstable();
        let mut frames = Vec::new();
        for (_, index) in indices {
            frames.extend(self.stop_item(index, cx)?);
        }
        Ok(frames)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "item startup keeps provider-tool and content-block frame generation together"
    )]
    fn start_item(&mut self, index: u32, block: Block, cx: &CodecContext) -> Result<Vec<Frame>> {
        if block.as_tool_call().map(|call| call.executor) == Some(mpx_model::ToolExecutor::Provider)
        {
            // A provider-run search shows as its web_search_call result.
            return Ok(Vec::new());
        }
        let part = block.extensions().and_then(MessagePart::read);
        let parent = part.map(|part| part.output);
        let fields = part.and_then(|part| part.fields);
        let content_index = part.map_or(0, |part| part.index);
        let existing = parent.and_then(|key| self.messages.get(&key));
        let new_item = existing.is_none();
        let output_index = existing.map_or(self.next_output, |message| message.output_index);
        if new_item {
            self.next_output = self.next_output.saturating_add(1);
        }
        let original_id = block
            .extensions()
            .and_then(|ext| ext.wire_field(Protocol::Responses, "id"))
            .and_then(Value::as_str)
            .map(str::to_owned);
        let (kind, prefix) = match &block {
            Block::Reasoning(_) => (ItemKind::Reasoning, "rs"),
            Block::ToolCall(mpx_model::ToolCallBlock {
                arguments,
                extensions,
                ..
            }) => match codec::call_kind(arguments, extensions) {
                wire::ToolCallKind::Custom => (ItemKind::Custom, "ctc"),
                wire::ToolCallKind::Search => (ItemKind::Search, "tsc"),
                wire::ToolCallKind::Function => (ItemKind::Function, "fc"),
            },
            Block::Refusal(_) => (ItemKind::Refusal, "msg"),
            Block::Text(_) | Block::Json(_) => (ItemKind::Text, "msg"),
            Block::WebSearchResult(_) => (ItemKind::Other, "ws"),
            _ => (ItemKind::Other, "item"),
        };
        let item_id = existing
            .map(|message| message.id.clone())
            .or_else(|| {
                fields
                    .and_then(|fields| fields.get("id"))
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            })
            .or(original_id)
            .unwrap_or_else(|| codec::output_id(&self.response_id, prefix, output_index));
        if let Some(key) = parent {
            self.messages.entry(key).or_insert_with(|| MessageItem {
                output_index,
                id: item_id.clone(),
                fields: fields.cloned().unwrap_or_default(),
                count: part.and_then(|part| part.count),
                parts: BTreeMap::new(),
            });
        }
        let other = if kind == ItemKind::Other {
            let Some(mut item) = codec::encode_standalone_item(
                &block,
                self.source_protocol,
                cx,
                codec::ItemTarget::Response,
            )?
            else {
                cx.diagnose(
                    mpx_model::DiagnosticKind::Dropped,
                    Protocol::Responses,
                    "output",
                    "unsupported Responses output block",
                )?;
                return Ok(Vec::new());
            };
            if let Some(fields) = item.as_object_mut() {
                fields.entry("id").or_insert_with(|| json!(item_id));
            }
            Some(item)
        } else {
            None
        };
        let (call_id, name, mut tool_extensions) = match &block {
            Block::ToolCall(mpx_model::ToolCallBlock {
                id,
                name: mpx_model::ToolName { local: name, .. },
                extensions,
                ..
            }) => (
                Some(id.clone()),
                Some(name.clone()),
                extensions
                    .wire(Protocol::Responses)
                    .cloned()
                    .map_or_else(Extensions::new, |map| {
                        Extensions::from_wire(Protocol::Responses, map)
                    }),
            ),
            _ => (None, None, Extensions::new()),
        };
        if let Some((ns, _)) = block.as_tool_call().and_then(|call| call.name.qualified()) {
            tool_extensions.insert_wire_field(Protocol::Responses, "namespace", json!(ns));
        }
        let (seal, redacted, foreign) = match &block {
            Block::Reasoning(part) => (
                part.seal().cloned(),
                part.content().is_redacted(),
                !(self.source_protocol == Some(Protocol::Responses)
                    || part
                        .seal()
                        .is_some_and(|seal| seal.protocol == Protocol::Responses)),
            ),
            _ => (None, false, false),
        };
        let mut item = OpenItem {
            output_index,
            item_id: item_id.clone(),
            content_index,
            parent,
            kind,
            text: String::new(),
            shown: BTreeMap::new(),
            foreign_text_index: None,
            foreign,
            seal,
            redacted,
            call_id,
            name,
            extensions: if kind == ItemKind::Reasoning {
                block.extensions().cloned().unwrap_or_default()
            } else {
                tool_extensions.clone()
            },
            part_extra: if matches!(kind, ItemKind::Text | ItemKind::Refusal) {
                block.extensions().map_or_else(
                    || Ok(Map::new()),
                    |ext| codec::extra_map(ext, cx, "stream.content"),
                )?
            } else {
                Map::new()
            },
            annotations: Vec::new(),
            other: other.clone(),
        };
        let mut frames = Vec::new();
        match kind {
            ItemKind::Reasoning => {
                frames.push(Self::event(EventKind::OutputItemAdded, json!({"output_index":output_index,"item":{"id":item_id,"type":"reasoning","status":"in_progress","summary":[]}})));
            }
            ItemKind::Function | ItemKind::Custom | ItemKind::Search => {
                let Block::ToolCall(mpx_model::ToolCallBlock {
                    id,
                    name: mpx_model::ToolName { local: name, .. },
                    ..
                }) = &block
                else {
                    return Ok(frames);
                };
                let mut item =
                    codec::tool_call_item(kind.tool_call_type(), id.as_str(), name, None);
                item["id"] = json!(item_id);
                item["status"] = json!("in_progress");
                let item = codec::with_extra(item, &tool_extensions, cx, "stream.function_call")?;
                frames.push(Self::event(
                    EventKind::OutputItemAdded,
                    json!({"output_index":output_index,"item":item}),
                ));
            }
            ItemKind::Other => {
                if let Some(item) = other {
                    frames.push(Self::event(
                        EventKind::OutputItemAdded,
                        json!({"output_index":output_index,"item":item}),
                    ));
                }
            }
            ItemKind::Text | ItemKind::Refusal => {
                if new_item {
                    let mut item = json!({"id":item_id,"type":"message","status":"in_progress","role":"assistant","content":[]});
                    if let (Some(fields), Value::Object(object)) = (fields, &mut item) {
                        crate::json::merge_missing(object, fields.clone());
                    }
                    frames.push(Self::event(
                        EventKind::OutputItemAdded,
                        json!({"output_index":output_index,"item":item}),
                    ));
                }
                let part = if kind == ItemKind::Refusal {
                    json!({"type":"refusal","refusal":""})
                } else {
                    json!({"type":"output_text","text":"","annotations":[],"logprobs":[]})
                };
                frames.push(Self::event(EventKind::ContentPartAdded, json!({"item_id":item_id,"output_index":output_index,"content_index":content_index,"part":part})));
            }
        }
        let mut emit = |delta| Self::write_delta(&mut item, delta, &mut frames);
        match block {
            Block::Json(part) => emit(BlockDelta::Text(part.value.to_string())),
            Block::Text(part) => {
                let (text, mut annotations, _) = part.into_parts();
                emit(BlockDelta::Text(text));
                annotations.retain(|a| a.protocol == Protocol::Responses);
                item.annotations = annotations;
            }
            Block::Refusal(part) => emit(BlockDelta::Refusal(part.text)),
            Block::ToolCall(call) if !call.arguments.is_trivial() => {
                emit(BlockDelta::ToolArguments(call.arguments.into_string()));
            }
            Block::Reasoning(part) => {
                if let (mpx_model::ReasoningContent::Visible { text, summary }, _, _) =
                    part.into_parts()
                {
                    for (index, part) in (0u32..).zip(summary) {
                        emit(BlockDelta::SummaryPart {
                            index,
                            text: part.text,
                            extensions: part.extensions,
                        });
                    }
                    emit(BlockDelta::Reasoning(text));
                }
            }
            _ => {}
        }
        self.open.insert(index, item);
        Ok(frames)
    }

    fn write_delta(item: &mut OpenItem, delta: BlockDelta, frames: &mut Vec<Frame>) {
        let output_index = item.output_index;
        let content_index = item.content_index;
        let text = match delta {
            BlockDelta::Text(ref text)
            | BlockDelta::Reasoning(ref text)
            | BlockDelta::SummaryPart { ref text, .. }
            | BlockDelta::ToolArguments(ref text)
            | BlockDelta::Refusal(ref text) => text,
            BlockDelta::Seal(seal) => {
                item.seal = Some(*seal);
                return;
            }
            BlockDelta::Native { .. } => return,
            BlockDelta::Annotation(annotation) => {
                if item.kind == ItemKind::Text && annotation.protocol == Protocol::Responses {
                    annotation.insert_into(&mut item.annotations);
                }
                return;
            }
            BlockDelta::Redacted => {
                // Previously emitted deltas cannot be withdrawn. Do not repeat
                // their content in part, item or response completion frames.
                item.text.clear();
                item.shown.clear();
                item.redacted = true;
                return;
            }
        };
        let part = match delta {
            BlockDelta::SummaryPart { index, .. } => Some(index),
            _ => None,
        };
        if (text.is_empty() && part.is_none()) || item.redacted {
            return;
        }
        if part.is_none() {
            item.text.push_str(text);
        }
        if item.kind == ItemKind::Reasoning && (item.foreign || part.is_some()) {
            let part = part.unwrap_or_else(|| {
                *item
                    .foreign_text_index
                    .get_or_insert_with(|| u32::try_from(item.shown.len()).unwrap_or(u32::MAX))
            });
            let shown = item.shown.entry(part).or_insert_with(|| {
                frames.push(Self::event(
                    EventKind::ReasoningSummaryPartAdded,
                    json!({
                        "item_id": item.item_id,
                        "output_index": output_index,
                        "summary_index": part,
                        "part": {"type": "summary_text", "text": ""},
                    }),
                ));
                mpx_model::ReasoningSummary::default()
            });
            if let BlockDelta::SummaryPart { extensions, .. } = delta {
                shown.extensions.extend_from(extensions);
            }
            shown.text.push_str(text);
            frames.push(Self::event(
                EventKind::ReasoningSummaryTextDelta,
                json!({
                    "item_id": item.item_id,
                    "output_index": output_index,
                    "summary_index": part,
                    "delta": text,
                }),
            ));
            return;
        }
        let (kind, value) = match (item.kind, &delta) {
            (ItemKind::Text | ItemKind::Other, BlockDelta::Text(_)) => (
                EventKind::OutputTextDelta,
                json!({"item_id":item.item_id,"output_index":output_index,"content_index":content_index,"delta":text,"logprobs":[]}),
            ),
            (ItemKind::Refusal, _) => (
                EventKind::RefusalDelta,
                json!({"item_id":item.item_id,"output_index":output_index,"content_index":content_index,"delta":text}),
            ),
            (ItemKind::Reasoning, _) => (
                EventKind::ReasoningTextDelta,
                json!({"item_id":item.item_id,"output_index":output_index,"content_index":content_index,"delta":text}),
            ),
            (ItemKind::Function, _) => (
                EventKind::FunctionCallArgumentsDelta,
                json!({"item_id":item.item_id,"output_index":output_index,"delta":text}),
            ),
            (ItemKind::Custom, _) => (
                EventKind::CustomToolCallInputDelta,
                json!({"item_id":item.item_id,"output_index":output_index,"delta":text}),
            ),
            _ => return,
        };
        frames.push(Self::event(kind, value));
    }

    #[expect(
        clippy::too_many_lines,
        reason = "item shutdown keeps final frame selection and stream bookkeeping together"
    )]
    fn stop_item(&mut self, index: u32, cx: &CodecContext) -> Result<Vec<Frame>> {
        let Some(item) = self.open.remove(&index) else {
            return Ok(Vec::new());
        };
        let output_index = item.output_index;
        let item_id = item.item_id.clone();
        let content_index = item.content_index;
        let mut frames = Vec::new();
        let complete_item = match item.kind {
            ItemKind::Other => {
                let complete = item.other.unwrap_or_default();
                if complete["type"].as_str() == Some("web_search_call") {
                    frames.push(Self::event(
                        EventKind::WebSearchCallCompleted,
                        json!({"item_id":item_id,"output_index":output_index}),
                    ));
                }
                complete
            }
            ItemKind::Text | ItemKind::Refusal => {
                let mut part = item.part_extra;
                if !item.annotations.is_empty() {
                    let annotations = item
                        .annotations
                        .iter()
                        .map(crate::annotation_wire::encode)
                        .collect();
                    part.insert("annotations".into(), Value::Array(annotations));
                }
                let (done_kind, part_type, text_field) = if item.kind == ItemKind::Refusal {
                    (EventKind::RefusalDone, "refusal", "refusal")
                } else {
                    (EventKind::OutputTextDone, "output_text", "text")
                };
                part.insert("type".to_owned(), Value::String(part_type.to_owned()));
                part.insert(text_field.to_owned(), Value::String(item.text.clone()));
                codec::output_text_shape(&mut part);
                if item.kind == ItemKind::Text
                    && let Some(annotations) = part.get("annotations").and_then(Value::as_array)
                {
                    for (annotation_index, annotation) in annotations.iter().enumerate() {
                        frames.push(Self::event(
                            EventKind::AnnotationAdded,
                            json!({"item_id":item_id,"output_index":output_index,"content_index":content_index,"annotation_index":annotation_index,"annotation":annotation}),
                        ));
                    }
                }
                let part = Value::Object(part);
                let mut done = json!({"item_id":item_id,"output_index":output_index,"content_index":content_index,text_field:item.text});
                if item.kind == ItemKind::Text {
                    done["logprobs"] = part.get("logprobs").cloned().unwrap_or_else(|| json!([]));
                }
                frames.push(Self::event(done_kind, done));
                frames.push(Self::event(EventKind::ContentPartDone, json!({"item_id":item_id,"output_index":output_index,"content_index":content_index,"part":part})));
                if let Some(parent) = item.parent {
                    if let Some(message) = self.messages.get_mut(&parent) {
                        message.parts.insert(content_index, part);
                        if message.count == Some(message.parts.len()) {
                            frames.extend(self.stop_message(parent));
                        }
                    }
                    return Ok(frames);
                }
                json!({"id":item_id,"type":"message","status":"completed","role":"assistant","content":[part]})
            }
            ItemKind::Reasoning => {
                for (part, shown) in &item.shown {
                    frames.push(Self::event(
                        EventKind::ReasoningSummaryTextDone,
                        json!({
                            "item_id": item_id,
                            "output_index": output_index,
                            "summary_index": part,
                            "text": shown.text,
                        }),
                    ));
                    frames.push(Self::event(
                        EventKind::ReasoningSummaryPartDone,
                        json!({
                            "item_id": item_id,
                            "output_index": output_index,
                            "summary_index": part,
                            "part": codec::summary_part(shown),
                        }),
                    ));
                }
                let native_text = !item.foreign && !item.text.is_empty();
                if native_text {
                    frames.push(Self::event(EventKind::ReasoningTextDone, json!({"item_id":item_id,"output_index":output_index,"content_index":content_index,"text":item.text})));
                }
                let summary: Vec<mpx_model::ReasoningSummary> = item.shown.into_values().collect();
                let mut value = codec::reasoning_output_item(
                    &summary,
                    &item.text,
                    !item.foreign,
                    item.seal.as_ref(),
                    item.redacted,
                );

                value["id"] = json!(item_id);
                value["status"] = json!("completed");
                value
            }
            ItemKind::Function | ItemKind::Custom | ItemKind::Search => {
                // IDs and names are captured at item start, so parallel calls
                // cannot accidentally reuse the first call's identity.
                let call_id = item
                    .call_id
                    .map_or_else(String::new, mpx_model::ToolCallId::into_string);
                let name = item.name.unwrap_or_default();
                let mut value = codec::tool_call_item(
                    item.kind.tool_call_type(),
                    &call_id,
                    &name,
                    Some(&item.text),
                );
                value["id"] = json!(item_id);
                value["status"] = json!("completed");
                match item.kind {
                    ItemKind::Custom => frames.push(Self::event(
                        EventKind::CustomToolCallInputDone,
                        json!({"item_id":item_id,"output_index":output_index,"input":item.text}),
                    )),
                    ItemKind::Function => frames.push(Self::event(
                        EventKind::FunctionCallArgumentsDone,
                        json!({"item_id":item_id,"output_index":output_index,"arguments":codec::whole_arguments(&item.text)}),
                    )),
                    _ => {}
                }
                codec::with_extra(value, &item.extensions, cx, "stream.function_call")?
            }
        };
        frames.push(Self::event(
            EventKind::OutputItemDone,
            json_object([
                ("output_index", json!(output_index)),
                ("item", complete_item.clone()),
            ]),
        ));
        self.completed_items.insert(output_index, complete_item);
        Ok(frames)
    }

    fn stop_message(&mut self, parent: u32) -> Option<Frame> {
        let MessageItem {
            output_index,
            id,
            mut fields,
            parts,
            ..
        } = self.messages.remove(&parent)?;
        let content: Vec<_> = parts.into_values().collect();
        fields.entry("id").or_insert(Value::String(id));
        fields.entry("status").or_insert_with(|| json!("completed"));
        fields.insert("type".into(), json!("message"));
        fields.insert("role".into(), json!("assistant"));
        fields.insert("content".into(), Value::Array(content));
        let item = Value::Object(fields);
        self.completed_items.insert(output_index, item.clone());
        Some(Self::event(
            EventKind::OutputItemDone,
            json_object([("output_index", json!(output_index)), ("item", item)]),
        ))
    }

    fn stop_messages(&mut self) -> Vec<Frame> {
        let mut pending: Vec<_> = self
            .messages
            .iter()
            .map(|(&parent, item)| (item.output_index, parent))
            .collect();
        pending.sort_unstable_by_key(|(index, _)| *index);
        pending
            .into_iter()
            .filter_map(|(_, parent)| self.stop_message(parent))
            .collect()
    }

    fn final_frame(
        &mut self,
        reason: &mpx_model::EnumToken<StopReason>,
        cx: &CodecContext,
    ) -> Result<Frame> {
        self.stopped = true;
        let mut object = codec::response_header_parts(
            &self.response_id,
            &self.model,
            self.service_tier.as_ref(),
            reason,
            &self.extensions,
            self.echo.as_ref(),
            cx,
        )?;
        let mut output: Vec<Value> = std::mem::take(&mut self.completed_items)
            .into_values()
            .collect();
        let completed = !codec::is_incomplete(reason);
        codec::phase_output(&mut output, completed);
        object.insert("output".to_owned(), Value::Array(output));
        object.insert("error".to_owned(), Value::Null);
        object.insert("usage".to_owned(), codec::encode_usage(&self.usage));
        codec::apply_incomplete_details(reason, &mut object);
        let kind = if completed {
            EventKind::Completed
        } else {
            EventKind::Incomplete
        };
        Ok(Self::event(
            kind,
            json_object([("response", Value::Object(object))]),
        ))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "event encoding is a single state machine over normalized events"
    )]
    fn encode_frames(&mut self, event: StreamEvent, cx: &CodecContext) -> Result<Vec<Frame>> {
        match event {
            StreamEvent::MessageStart {
                protocol,
                id,
                model,
                extensions,
            } => self.created_frames(protocol, id.into_string(), model, extensions, cx),
            StreamEvent::BlockStart { index, block } => {
                let mut frames = self.ensure_started(cx)?;
                frames.extend(self.start_item(index, block, cx)?);
                Ok(frames)
            }
            StreamEvent::BlockDelta { index, delta } => {
                let mut frames = self.ensure_started(cx)?;
                if let Some(item) = self.open.get_mut(&index) {
                    Self::write_delta(item, delta, &mut frames);
                }
                Ok(frames)
            }
            StreamEvent::BlockStop { index } => {
                let mut frames = self.ensure_started(cx)?;
                frames.extend(self.stop_item(index, cx)?);
                Ok(frames)
            }
            StreamEvent::ServiceTier { service_tier } => {
                self.service_tier = service_tier;
                Ok(Vec::new())
            }
            StreamEvent::UsageUpdate { usage } => {
                self.usage.apply_update(&usage);
                Ok(Vec::new())
            }
            StreamEvent::Usage { usage } => {
                self.usage = usage;
                Ok(Vec::new())
            }
            StreamEvent::BlockMetadata { index, extensions } => {
                if let Some(part) = MessagePart::read(&extensions)
                    && let Some(message) = self.messages.get_mut(&part.output)
                {
                    if let Some(fields) = part.fields {
                        message.fields.clone_from(fields);
                    }
                    return Ok(self.stop_message(part.output).into_iter().collect());
                }
                if let Some(item) = self.open.get_mut(&index) {
                    if matches!(item.kind, ItemKind::Text | ItemKind::Refusal) {
                        item.part_extra.extend(codec::extra_map(
                            &extensions,
                            cx,
                            "stream.content",
                        )?);
                    } else {
                        item.extensions.extend_from(extensions);
                    }
                }
                Ok(Vec::new())
            }
            StreamEvent::ResponseMetadata { extensions }
                if self.source_protocol == Some(Protocol::Responses) =>
            {
                self.extensions.extend_from(extensions);
                Ok(Vec::new())
            }
            StreamEvent::Ping => {
                // Codex's idle timeout counts events, not SSE comments.
                let response = self.in_progress(cx)?;
                Ok(vec![Self::event(
                    EventKind::InProgress,
                    json_object([("response", Value::Object(response))]),
                )])
            }
            StreamEvent::ResponseMetadata { .. }
            | StreamEvent::ResponseId { .. }
            | StreamEvent::Citations { .. } => Ok(Vec::new()),
            StreamEvent::MessageStop { stop_reason } => {
                let mut frames = self.ensure_started(cx)?;
                frames.extend(self.stop_open_items(cx)?);
                frames.extend(self.stop_messages());
                frames.push(self.final_frame(&stop_reason, cx)?);
                Ok(frames)
            }
            StreamEvent::Error { error } => {
                let response = ModelResponse::builder()
                    .maybe_protocol(self.source_protocol)
                    .id(self.response_id.clone())
                    .model(self.model.clone())
                    .maybe_service_tier(self.service_tier.clone())
                    .build();
                let mut object = codec::response_header(&response, self.echo.as_ref(), cx)?;
                object.insert("status".to_owned(), Value::String("failed".to_owned()));
                object.insert(
                    "output".to_owned(),
                    Value::Array(
                        std::mem::take(&mut self.completed_items)
                            .into_values()
                            .collect(),
                    ),
                );
                let (_, code) = codec::error_type_code(&error);
                object.insert(
                    "error".to_owned(),
                    json!({"code":code,"message":error.message}),
                );
                self.stopped = true;
                Ok(vec![Self::event(
                    EventKind::Failed,
                    json_object([("response", Value::Object(object))]),
                )])
            }
        }
    }
}

impl StreamEncoder for ResponsesStreamEncoder {
    fn encode(
        &mut self,
        event: StreamEvent,
        cx: &CodecContext,
        out: &mut Vec<SseEvent>,
    ) -> Result<()> {
        if self.stopped {
            return Ok(());
        }
        if matches!(event, StreamEvent::Ping) && !self.started {
            out.push(crate::sse::comment("keepalive"));
            return Ok(());
        }
        let frames = self.encode_frames(event, cx)?;
        out.extend(self.send(frames));
        Ok(())
    }

    fn finish(&mut self, cx: &CodecContext, out: &mut Vec<SseEvent>) -> Result<()> {
        if !self.stopped {
            let mut frames = self.ensure_started(cx)?;
            frames.extend(self.stop_open_items(cx)?);
            frames.extend(self.stop_messages());
            frames.push(self.final_frame(&StopReason::EndTurn.into(), cx)?);
            out.extend(self.send(frames));
        }
        Ok(())
    }
}
