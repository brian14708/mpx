use serde_with::{DeserializeFromStr, SerializeDisplay};
use std::collections::{BTreeMap, HashMap, HashSet};
use strum::{AsRefStr, Display, EnumString};

use serde_json::{Value, json};

use crate::{
    AdapterContext, ApiError, ApiErrorKind, BlockDelta, ClientContext, ContentBlock, Extensions,
    ModelResponse, Protocol, ReasoningSeal, Result, SseEvent, StopReason, StreamDecoder,
    StreamEncoder, StreamEvent, Usage,
    openai_responses::{
        ResponseEcho,
        adapter::{self, DecodedItem},
        decode_text_annotation,
        wire::{self, ResponsesUsage},
    },
    response::normalize_tool_stop_reason,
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

pub(super) const MESSAGE_PART: &str = "_mpx_message_part";
pub(super) const MESSAGE_DONE: &str = "_mpx_message_done";

/// Removes wire bookkeeping used only to replay a Responses stream.
pub(crate) fn strip_block_bookkeeping(block: &mut ContentBlock) {
    let tool_call = matches!(block, ContentBlock::ToolCall { .. });
    let Some(extensions) = block.extensions_mut() else {
        return;
    };
    extensions.retain_wire_fields(Protocol::Responses, |key, value| match key.as_str() {
        "internal_chat_message_metadata_passthrough" | MESSAGE_PART => false,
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

/// Stateful Responses named-event decoder.
#[derive(Debug, Default)]
pub(crate) struct ResponsesStreamDecoder {
    indices: HashMap<(u32, Option<u32>), u32>,
    started: HashSet<u32>,
    closed: HashSet<u32>,
    text: HashMap<u32, String>,
    score_counts: HashMap<u32, usize>,
    response_started: bool,
    service_tier: Option<crate::EnumToken<crate::ServiceTier>>,
    message_ids: HashMap<u32, String>,
    closed_messages: HashSet<u32>,
    arguments: HashMap<u32, String>,
    held: HashMap<u32, (String, JsonWhole)>,
    saw_tool_call: bool,
    stopped: bool,
}

impl ResponsesStreamDecoder {
    pub(crate) fn new() -> Self {
        Self::default()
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
        cx: &AdapterContext,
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
                crate::DiagnosticKind::Approximated,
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

    fn start_response(
        &mut self,
        mut response: serde_json::Map<String, Value>,
        events: &mut Vec<StreamEvent>,
    ) {
        self.response_started = true;
        let id = wire::take_string(&mut response, "id").unwrap_or_default();
        let model = wire::take_string(&mut response, "model").unwrap_or_default();
        let service_tier = crate::json::take_str(&mut response, "service_tier");
        for field in ["output", "usage", "status", "error"] {
            response.remove(field);
        }
        events.push(StreamEvent::MessageStart {
            protocol: Some(Protocol::Responses),
            id,
            model,
            extensions: wire::extra_fields(response),
        });
        events.extend(self.update_service_tier(service_tier.as_deref()));
    }

    fn update_service_tier(&mut self, tier: Option<&str>) -> Option<StreamEvent> {
        let tier = tier?;
        if self.service_tier.as_ref().map(crate::EnumToken::text) == Some(tier) {
            return None;
        }
        let service_tier = Some(tier.into());
        self.service_tier.clone_from(&service_tier);
        Some(StreamEvent::ServiceTier { service_tier })
    }

    fn decode_part(&self, output: u32, content: u32, part: Value) -> ContentBlock {
        let mut block = adapter::decode_content_part(part);
        if let (
            Some(id),
            ContentBlock::Text { extensions, .. } | ContentBlock::Refusal { extensions, .. },
        ) = (self.message_ids.get(&output), &mut block)
        {
            extensions.insert_wire_field(
                Protocol::Responses,
                MESSAGE_PART,
                json!({"id":id,"index":content}),
            );
        }
        block
    }

    fn finish_part(
        &mut self,
        output: u32,
        content: u32,
        part: Value,
        cx: &AdapterContext,
    ) -> Result<Vec<StreamEvent>> {
        let index = self.index(output, Some(content));
        if !self.closed.insert(index) {
            return Ok(self.score_delta(index, part.get("logprobs")));
        }
        let mut events = Vec::new();
        if part.is_object() {
            let mut block = self.decode_part(output, content, part);
            let scores = self.unreported_scores(index, adapter::take_logprobs(&mut block));
            let (start, delta) = crate::response::stream_block(&block);
            if self.started.insert(index) {
                events.push(StreamEvent::BlockStart {
                    index,
                    block: start,
                });
            } else if let Some(annotations) = block
                .extensions()
                .and_then(|ext| ext.wire_field(Protocol::Responses, "annotations"))
                .and_then(Value::as_array)
            {
                for (annotation_index, annotation) in annotations.iter().enumerate() {
                    if let Some(fields) = annotation.as_object() {
                        events.push(StreamEvent::BlockDelta {
                            index,
                            delta: BlockDelta::Annotation(crate::TextAnnotation::new(
                                Protocol::Responses,
                                Some(annotation_index),
                                fields.clone(),
                            )),
                        });
                    }
                }
            }
            if let Some(BlockDelta::Text(text) | BlockDelta::Refusal(text)) = delta {
                let prefix = self.text.remove(&index).unwrap_or_default();
                if let Some(suffix) = text.strip_prefix(&prefix) {
                    if !suffix.is_empty() || !scores.is_empty() {
                        let delta = if matches!(block, ContentBlock::Refusal { .. }) {
                            BlockDelta::Refusal(suffix.to_owned())
                        } else {
                            BlockDelta::Text(suffix.to_owned())
                        };
                        events.push(StreamEvent::BlockDelta {
                            index,
                            delta: delta.with_scores(scores),
                        });
                    }
                } else {
                    cx.diagnose(
                        crate::DiagnosticKind::Approximated,
                        Protocol::Responses,
                        "output.content",
                        "final content diverged from streamed text",
                    )?;
                }
            }
        }
        events.push(StreamEvent::BlockStop { index });
        Ok(events)
    }

    fn unreported_scores(
        &mut self,
        index: u32,
        mut scores: Vec<crate::TokenLogprob>,
    ) -> Vec<crate::TokenLogprob> {
        if !scores.is_empty() {
            let sent = self.score_counts.entry(index).or_default();
            scores.drain(..(*sent).min(scores.len()));
            *sent += scores.len();
        }
        scores
    }

    fn score_delta(&mut self, index: u32, scores: Option<&Value>) -> Vec<StreamEvent> {
        let logprobs = self.unreported_scores(index, crate::logprobs::scores(scores));
        if logprobs.is_empty() {
            return Vec::new();
        }
        vec![StreamEvent::BlockDelta {
            index,
            delta: BlockDelta::ScoredText {
                text: String::new(),
                refusal: false,
                logprobs,
            },
        }]
    }

    fn finish_output_item(
        &mut self,
        output: u32,
        mut item: Value,
        cx: &AdapterContext,
    ) -> Result<Vec<StreamEvent>> {
        let mut events = Vec::new();
        if item.get("type").and_then(Value::as_str) == Some("message") {
            let first_done = self.closed_messages.insert(output);
            if let Some(id) = item.get("id").and_then(Value::as_str) {
                self.message_ids
                    .entry(output)
                    .or_insert_with(|| id.to_owned());
            }
            if let Some(Value::Array(parts)) = item.get_mut("content").map(Value::take) {
                for (part_index, part) in (0_u32..).zip(parts) {
                    events.extend(self.finish_part(output, part_index, part, cx)?);
                }
            }
            if first_done && let Some(id) = self.message_ids.get(&output) {
                events.push(StreamEvent::ResponseMetadata {
                    extensions: Extensions::from_wire_fields(
                        Protocol::Responses,
                        [(MESSAGE_DONE, json!(id))],
                    ),
                });
            }
            return Ok(events);
        }
        let index = self.index(output, None);
        if !self.closed.insert(index) {
            return Ok(events);
        }
        let DecodedItem(_, blocks, _) = adapter::decode_item(item);
        for block in blocks {
            self.saw_tool_call |= block.tool_executor() == Some(crate::ToolExecutor::Client);
            if self.started.insert(index) {
                let (start, delta) = crate::response::stream_block(&block);
                events.push(StreamEvent::BlockStart {
                    index,
                    block: start,
                });
                if let Some(delta) = delta {
                    events.push(StreamEvent::BlockDelta { index, delta });
                }
            } else {
                match block {
                    ContentBlock::ToolCall { arguments, .. } => {
                        events.extend(self.reconcile_arguments(
                            index,
                            arguments.as_str(),
                            arguments.is_text(),
                            cx,
                        )?);
                    }
                    ContentBlock::Reasoning {
                        seal: Some(seal), ..
                    } => {
                        events.push(StreamEvent::BlockDelta {
                            index,
                            delta: BlockDelta::Seal(seal),
                        });
                    }
                    _ => {}
                }
            }
            events.push(StreamEvent::BlockStop { index });
        }
        Ok(events)
    }

    fn item_start(item: Value, index: u32) -> Vec<StreamEvent> {
        let DecodedItem(_, blocks, _) = adapter::decode_item(item);
        blocks
            .into_iter()
            .map(|block| StreamEvent::BlockStart { index, block })
            .collect()
    }
}

impl ResponsesStreamDecoder {
    fn decode_frame(&mut self, frame: SseEvent, cx: &AdapterContext) -> Result<Vec<StreamEvent>> {
        if self.stopped || crate::sse::is_done(&frame) {
            return Ok(Vec::new());
        }
        let mut value: Value =
            serde_json::from_str(&frame.data).map_err(|error| crate::Error::Protocol {
                protocol: Protocol::Responses,
                message: format!("invalid SSE JSON: {error}"),
            })?;
        let Some(kind) = crate::sse::event_name(&frame)
            .or_else(|| value.get("type").and_then(Value::as_str))
            .and_then(|value| value.parse::<EventKind>().ok())
        else {
            return Ok(Vec::new());
        };
        let output = event_index(&value, "output_index").unwrap_or_default();
        let content = event_index(&value, "content_index");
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
                let index = self.index(output, None);
                let item = value.get_mut("item").map_or(Value::Null, Value::take);
                if item.get("type").and_then(Value::as_str) == Some("message") {
                    if let Some(id) = item.get("id").and_then(Value::as_str) {
                        self.message_ids
                            .entry(output)
                            .or_insert_with(|| id.to_owned());
                    }
                    return Ok(Vec::new());
                }
                if matches!(
                    item.get("type").and_then(Value::as_str),
                    Some("function_call" | "custom_tool_call")
                ) {
                    self.saw_tool_call = true;
                }
                let events = Self::item_start(item, index);
                if !events.is_empty() {
                    self.started.insert(index);
                }
                if let Some(StreamEvent::BlockStart {
                    block: ContentBlock::ToolCall { arguments, .. },
                    ..
                }) = events.first()
                {
                    self.arguments.insert(index, arguments.as_str().to_owned());
                }
                Ok(events)
            }
            EventKind::ContentPartAdded => {
                let content = content.unwrap_or_default();
                let index = self.index(output, Some(content));
                if let Some(id) = value.get("item_id").and_then(Value::as_str) {
                    self.message_ids
                        .entry(output)
                        .or_insert_with(|| id.to_owned());
                }
                let part = value.get_mut("part").map_or(Value::Null, Value::take);
                let block = self.decode_part(output, content, part);
                self.started.insert(index);
                match &block {
                    ContentBlock::Text { text, .. } | ContentBlock::Refusal { text, .. } => {
                        self.text.insert(index, text.clone());
                    }
                    _ => {}
                }
                Ok(vec![StreamEvent::BlockStart { index, block }])
            }
            EventKind::OutputTextDelta | EventKind::RefusalDelta => {
                let index = self.index(output, Some(content.unwrap_or_default()));
                let text = value
                    .get("delta")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                self.text.entry(index).or_default().push_str(text);
                let delta = if kind == EventKind::RefusalDelta {
                    BlockDelta::Refusal(text.to_owned())
                } else {
                    BlockDelta::Text(text.to_owned())
                };
                let scores = crate::logprobs::scores(value.get("logprobs"));
                if !scores.is_empty() {
                    *self.score_counts.entry(index).or_default() += scores.len();
                }
                Ok(vec![StreamEvent::BlockDelta {
                    index,
                    delta: delta.with_scores(scores),
                }])
            }
            EventKind::OutputTextDone => {
                let index = self.index(output, Some(content.unwrap_or_default()));
                if self.started.contains(&index) {
                    Ok(self.score_delta(index, value.get("logprobs")))
                } else {
                    Ok(Vec::new())
                }
            }
            EventKind::AnnotationAdded => {
                let index = self.index(output, Some(content.unwrap_or_default()));
                Ok(decode_text_annotation(&value)
                    .map(|annotation| StreamEvent::BlockDelta {
                        index,
                        delta: BlockDelta::Annotation(annotation),
                    })
                    .into_iter()
                    .collect())
            }
            EventKind::ReasoningTextDelta | EventKind::ReasoningSummaryTextDelta => {
                let index = self.index(output, None);
                let text = value
                    .get("delta")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                let delta = if kind == EventKind::ReasoningTextDelta {
                    BlockDelta::Reasoning(text)
                } else {
                    BlockDelta::ReasoningSummary(text)
                };
                Ok(vec![StreamEvent::BlockDelta { index, delta }])
            }
            EventKind::FunctionCallArgumentsDelta => {
                let index = self.index(output, None);
                let delta = value
                    .get("delta")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                Ok(self.arguments_delta(index, delta))
            }
            EventKind::FunctionCallArgumentsDone => {
                let index = self.index(output, None);
                match value.get("arguments").and_then(Value::as_str) {
                    Some(arguments) if self.started.contains(&index) => {
                        self.reconcile_arguments(index, arguments, false, cx)
                    }
                    _ => Ok(Vec::new()),
                }
            }
            EventKind::CustomToolCallInputDelta => {
                let index = self.index(output, None);
                let delta = value
                    .get("delta")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                self.arguments.entry(index).or_default().push_str(delta);
                Ok(vec![StreamEvent::BlockDelta {
                    index,
                    delta: BlockDelta::ToolArguments(delta.to_owned()),
                }])
            }
            EventKind::CustomToolCallInputDone => {
                let index = self.index(output, None);
                match value.get("input").and_then(Value::as_str) {
                    Some(input)
                        if self.started.contains(&index) && !self.closed.contains(&index) =>
                    {
                        self.reconcile_arguments(index, input, true, cx)
                    }
                    _ => Ok(Vec::new()),
                }
            }
            EventKind::ContentPartDone => self.finish_part(
                output,
                content.unwrap_or_default(),
                value.get_mut("part").map_or(Value::Null, Value::take),
                cx,
            ),
            EventKind::OutputItemDone => {
                let item = value.get_mut("item").map_or(Value::Null, Value::take);
                self.finish_output_item(output, item, cx)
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
                        serde_json::from_value::<ResponsesUsage>(usage).map_err(wire::json_error)
                    })
                    .transpose()?
                    .map(adapter::decode_usage)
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
                        events.extend(self.finish_output_item(index, item, cx)?);
                    }
                }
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
                    crate::EnumToken::with_text(StopReason::EndTurn, "completed")
                } else {
                    adapter::stop_reason(incomplete, response.get("incomplete_details"))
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
                            ApiErrorKind::classify(error, ApiErrorKind::Upstream),
                            message,
                        )
                        .with_code(code)
                        .with_details(error),
                    ),
                });
                Ok(events)
            }
            _ => Ok(Vec::new()),
        }
    }
}

impl StreamDecoder for ResponsesStreamDecoder {
    fn decode(
        &mut self,
        frame: SseEvent,
        cx: &AdapterContext,
        out: &mut Vec<StreamEvent>,
    ) -> Result<()> {
        out.extend(self.decode_frame(frame, cx)?);
        Ok(())
    }

    fn finish(&mut self, _cx: &AdapterContext, _out: &mut Vec<StreamEvent>) -> Result<()> {
        if self.stopped {
            Ok(())
        } else {
            Err(crate::Error::Interrupted {
                message: "Responses stream ended before its terminal event".to_owned(),
            })
        }
    }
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
    native_message: bool,
    kind: ItemKind,
    /// Text, reasoning text, or arguments as received.
    text: String,
    /// Reasoning shown to the client as its summary.
    shown: String,
    /// Whether reasoning comes from another protocol and shows as a summary.
    foreign: bool,
    seal: Option<ReasoningSeal>,
    redacted: bool,
    call_id: Option<crate::ToolCallId>,
    name: Option<String>,
    extensions: Extensions,
    part_extra: serde_json::Map<String, Value>,
    logprobs: Vec<crate::TokenLogprob>,
    other: Option<Value>,
}

#[derive(Debug)]
struct MessageItem {
    output_index: u32,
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
    service_tier: Option<crate::EnumToken<crate::ServiceTier>>,
    extensions: Extensions,
    usage: Usage,
    sequence: u64,
    started: bool,
    next_output: u32,
    open: HashMap<u32, OpenItem>,
    closed_text: HashMap<u32, (u32, u32, String)>,
    completed_items: BTreeMap<u32, Value>,
    messages: BTreeMap<String, MessageItem>,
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
            closed_text: HashMap::new(),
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
            if frame.kind == EventKind::OutputItemDone && adapter::unphased(&frame.value["item"]) {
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

    fn in_progress(&self, cx: &AdapterContext) -> Result<serde_json::Map<String, Value>> {
        let response = ModelResponse {
            protocol: self.source_protocol,
            id: self.response_id.clone(),
            model: self.model.clone(),
            service_tier: self.service_tier.clone(),
            extensions: self.extensions.clone(),
            ..ModelResponse::default()
        };
        let mut created = adapter::response_header(&response, self.echo.as_ref(), cx)?;
        created.insert("status".to_owned(), Value::String("in_progress".to_owned()));
        created.insert("output".to_owned(), Value::Array(Vec::new()));
        created.insert("usage".to_owned(), Value::Null);
        Ok(created)
    }

    fn created_frames(
        &mut self,
        protocol: Option<Protocol>,
        id: String,
        model: String,
        extensions: Extensions,
        cx: &AdapterContext,
    ) -> Result<Vec<Frame>> {
        if self.started {
            return Ok(Vec::new());
        }
        self.started = true;
        self.source_protocol = protocol;
        self.response_id = id;
        self.model = model;
        self.extensions = extensions;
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

    fn ensure_started(&mut self, cx: &AdapterContext) -> Result<Vec<Frame>> {
        if self.started {
            return Ok(Vec::new());
        }
        let protocol = self.source_protocol;
        let id = self.response_id.clone();
        let model = self.model.clone();
        let extensions = self.extensions.clone();
        self.created_frames(protocol, id, model, extensions, cx)
    }

    fn stop_open_items(&mut self, cx: &AdapterContext) -> Result<Vec<Frame>> {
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

    #[allow(clippy::too_many_lines)]
    fn start_item(
        &mut self,
        index: u32,
        block: &ContentBlock,
        cx: &AdapterContext,
    ) -> Result<Vec<Frame>> {
        if block.tool_executor() == Some(crate::ToolExecutor::Provider) {
            // A provider-run search shows as its web_search_call result.
            return Ok(Vec::new());
        }
        let parent = block
            .extensions()
            .and_then(|ext| ext.wire_field(Protocol::Responses, MESSAGE_PART));
        let parent_id = parent
            .and_then(|part| part.get("id"))
            .and_then(Value::as_str);
        let content_index = parent
            .and_then(|part| event_index(part, "index"))
            .unwrap_or_default();
        let existing = parent_id.and_then(|id| self.messages.get(id));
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
        let (kind, prefix) = match block {
            ContentBlock::Reasoning { .. } => (ItemKind::Reasoning, "rs"),
            ContentBlock::ToolCall {
                arguments,
                extensions,
                ..
            } => match adapter::call_kind(arguments, extensions) {
                wire::ToolCallKind::Custom => (ItemKind::Custom, "ctc"),
                wire::ToolCallKind::Search => (ItemKind::Search, "tsc"),
                wire::ToolCallKind::Function => (ItemKind::Function, "fc"),
            },
            ContentBlock::Refusal { .. } => (ItemKind::Refusal, "msg"),
            ContentBlock::Text { .. } | ContentBlock::Json { .. } => (ItemKind::Text, "msg"),
            ContentBlock::WebSearchResult { .. } => (ItemKind::Other, "ws"),
            _ => (ItemKind::Other, "item"),
        };
        let item_id = parent_id
            .map(str::to_owned)
            .or(original_id)
            .unwrap_or_else(|| adapter::output_id(&self.response_id, prefix, output_index));
        if let Some(id) = parent_id {
            self.messages
                .entry(id.to_owned())
                .or_insert_with(|| MessageItem {
                    output_index,
                    parts: BTreeMap::new(),
                });
        }
        let other = if kind == ItemKind::Other {
            let Some(mut item) = adapter::encode_standalone_item(
                block,
                self.source_protocol,
                cx,
                adapter::ItemTarget::Response,
            )?
            else {
                cx.diagnose(
                    crate::DiagnosticKind::Dropped,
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
        let (call_id, name, tool_extensions) = match block {
            ContentBlock::ToolCall {
                id,
                name,
                extensions,
                ..
            } => (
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
        let (seal, redacted, foreign) = match block {
            ContentBlock::Reasoning { seal, redacted, .. } => (
                seal.as_deref().cloned(),
                *redacted,
                !(self.source_protocol == Some(Protocol::Responses)
                    || seal
                        .as_ref()
                        .is_some_and(|seal| seal.protocol == Protocol::Responses)),
            ),
            _ => (None, false, false),
        };
        let item = OpenItem {
            output_index,
            item_id: item_id.clone(),
            content_index,
            native_message: parent_id.is_some(),
            kind,
            text: String::new(),
            shown: String::new(),
            foreign,
            seal,
            redacted,
            call_id,
            name,
            extensions: tool_extensions.clone(),
            logprobs: Vec::new(),
            part_extra: if matches!(kind, ItemKind::Text | ItemKind::Refusal) {
                block.extensions().map_or_else(
                    || Ok(serde_json::Map::new()),
                    |ext| adapter::extra_map(ext, cx, "stream.content"),
                )?
            } else {
                serde_json::Map::new()
            },
            other: other.clone(),
        };
        self.open.insert(index, item);
        let mut frames = Vec::new();
        match kind {
            ItemKind::Reasoning => {
                frames.push(Self::event(EventKind::OutputItemAdded, json!({"output_index":output_index,"item":{"id":item_id,"type":"reasoning","status":"in_progress","summary":[]}})));
            }
            ItemKind::Function | ItemKind::Custom | ItemKind::Search => {
                let ContentBlock::ToolCall { id, name, .. } = block else {
                    return Ok(frames);
                };
                let mut item =
                    adapter::tool_call_item(kind.tool_call_type(), id.as_str(), name, None);
                item["id"] = json!(item_id);
                item["status"] = json!("in_progress");
                let item =
                    adapter::with_extra(item, &tool_extensions, cx, "stream.function_call")?;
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
                    let item = json!({"id":item_id,"type":"message","status":"in_progress","role":"assistant","content":[]});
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
        let deltas = match block {
            ContentBlock::Json { value, .. } => vec![BlockDelta::Text(value.to_string())],
            ContentBlock::Text { text, .. } if !text.is_empty() => {
                vec![BlockDelta::Text(text.clone())]
            }
            ContentBlock::Refusal { text, .. } if !text.is_empty() => {
                vec![BlockDelta::Refusal(text.clone())]
            }
            ContentBlock::ToolCall { arguments, .. } if !arguments.is_trivial() => {
                vec![BlockDelta::ToolArguments(arguments.as_str().to_owned())]
            }
            ContentBlock::Reasoning { text, summary, .. } => {
                let mut deltas = Vec::new();
                if !summary.is_empty() {
                    deltas.push(BlockDelta::ReasoningSummary(summary.join("\n")));
                }
                if !text.is_empty() {
                    deltas.push(BlockDelta::Reasoning(text.clone()));
                }
                deltas
            }
            _ => Vec::new(),
        };
        for delta in &deltas {
            frames.extend(self.delta_item(index, delta));
        }
        Ok(frames)
    }

    fn delta_item(&mut self, index: u32, delta: &BlockDelta) -> Vec<Frame> {
        let Some(item) = self.open.get_mut(&index) else {
            if let BlockDelta::ScoredText { logprobs, .. } = delta
                && let Some((output, content, id)) = self.closed_text.get(&index)
            {
                let part = if let Some(message) = self.messages.get_mut(id) {
                    message.parts.get_mut(content)
                } else {
                    self.completed_items
                        .get_mut(output)
                        .and_then(|item| item["content"].get_mut(*content as usize))
                };
                if let Some(part) = part {
                    if !part["logprobs"].is_array() {
                        part["logprobs"] = json!([]);
                    }
                    if let Some(scores) = part["logprobs"].as_array_mut() {
                        scores.extend(logprobs.iter().map(|score| json!(score)));
                    }
                }
            }
            return Vec::new();
        };
        let output_index = item.output_index;
        let content_index = item.content_index;
        let mut scores = &[][..];
        let text = match delta {
            BlockDelta::ScoredText { text, logprobs, .. } => {
                if item.kind == ItemKind::Text {
                    item.logprobs.extend_from_slice(logprobs);
                    scores = logprobs;
                }
                text
            }
            BlockDelta::Text(text)
            | BlockDelta::Reasoning(text)
            | BlockDelta::ReasoningSummary(text)
            | BlockDelta::ToolArguments(text)
            | BlockDelta::Refusal(text) => text,
            BlockDelta::Seal(seal) => {
                item.seal = Some((**seal).clone());
                return Vec::new();
            }
            BlockDelta::Annotation(_) | BlockDelta::Native { .. } => {
                if item.kind == ItemKind::Text
                    && let Some(annotation) = delta.text_annotation()
                    && annotation.protocol == Protocol::Responses
                {
                    annotation.insert_into(&mut item.part_extra);
                }
                return Vec::new();
            }
            BlockDelta::Redacted => {
                item.redacted = true;
                return Vec::new();
            }
        };
        if text.is_empty() && scores.is_empty() {
            return Vec::new();
        }
        let summarized = item.kind == ItemKind::Reasoning
            && (item.foreign || matches!(delta, BlockDelta::ReasoningSummary(_)));
        if !matches!(delta, BlockDelta::ReasoningSummary(_)) {
            item.text.push_str(text);
        }
        let mut frames = Vec::new();
        if summarized {
            // Reasoning a Responses client displays is its summary.
            if item.shown.is_empty() {
                frames.push(Self::event(EventKind::ReasoningSummaryPartAdded, json!({"item_id":item.item_id,"output_index":output_index,"summary_index":0,"part":{"type":"summary_text","text":""}})));
            }
            item.shown.push_str(text);
            frames.push(Self::event(EventKind::ReasoningSummaryTextDelta, json!({"item_id":item.item_id,"output_index":output_index,"summary_index":0,"delta":text})));
            return frames;
        }
        let (kind, value) = match (item.kind, delta) {
            (
                ItemKind::Text | ItemKind::Other,
                BlockDelta::Text(_) | BlockDelta::ScoredText { .. },
            ) => (
                EventKind::OutputTextDelta,
                json!({"item_id":item.item_id,"output_index":output_index,"content_index":content_index,"delta":text,"logprobs":scores}),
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
            _ => return frames,
        };
        frames.push(Self::event(kind, value));
        frames
    }

    #[allow(clippy::too_many_lines)]
    fn stop_item(&mut self, index: u32, cx: &AdapterContext) -> Result<Vec<Frame>> {
        let Some(item) = self.open.remove(&index) else {
            return Ok(Vec::new());
        };
        let output_index = item.output_index;
        let item_id = item.item_id.clone();
        let content_index = item.content_index;
        if item.kind == ItemKind::Text {
            self.closed_text
                .insert(index, (output_index, content_index, item_id.clone()));
        }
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
                let (done_kind, part_type, text_field) = if item.kind == ItemKind::Refusal {
                    (EventKind::RefusalDone, "refusal", "refusal")
                } else {
                    (EventKind::OutputTextDone, "output_text", "text")
                };
                part.insert("type".to_owned(), Value::String(part_type.to_owned()));
                part.insert(text_field.to_owned(), Value::String(item.text.clone()));
                if !item.logprobs.is_empty() {
                    part.insert("logprobs".to_owned(), json!(item.logprobs));
                }
                adapter::output_text_shape(&mut part);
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
                if item.native_message {
                    if let Some(message) = self.messages.get_mut(&item_id) {
                        message.parts.insert(content_index, part);
                    }
                    return Ok(frames);
                }
                json!({"id":item_id,"type":"message","status":"completed","role":"assistant","content":[part]})
            }
            ItemKind::Reasoning => {
                if !item.shown.is_empty() {
                    frames.push(Self::event(EventKind::ReasoningSummaryTextDone, json!({"item_id":item_id,"output_index":output_index,"summary_index":0,"text":item.shown})));
                    frames.push(Self::event(EventKind::ReasoningSummaryPartDone, json!({"item_id":item_id,"output_index":output_index,"summary_index":0,"part":{"type":"summary_text","text":item.shown}})));
                }
                let native_text = !item.foreign && !item.text.is_empty();
                if native_text {
                    frames.push(Self::event(EventKind::ReasoningTextDone, json!({"item_id":item_id,"output_index":output_index,"content_index":content_index,"text":item.text})));
                }
                let summary = if item.shown.is_empty() {
                    &[]
                } else {
                    std::slice::from_ref(&item.shown)
                };
                let mut value = adapter::reasoning_output_item(
                    summary,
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
                    .map_or_else(String::new, crate::ToolCallId::into_string);
                let name = item.name.unwrap_or_default();
                let mut value = adapter::tool_call_item(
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
                        json!({"item_id":item_id,"output_index":output_index,"arguments":adapter::whole_arguments(&item.text)}),
                    )),
                    _ => {}
                }
                adapter::with_extra(value, &item.extensions, cx, "stream.function_call")?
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

    fn stop_message(&mut self, id: &str) -> Option<Frame> {
        let MessageItem {
            output_index,
            parts,
        } = self.messages.remove(id)?;
        let content: Vec<_> = parts.into_values().collect();
        let item = json!({"id":id,"type":"message","status":"completed","role":"assistant","content":content});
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
            .map(|(id, item)| (item.output_index, id.clone()))
            .collect();
        pending.sort_unstable_by_key(|(index, _)| *index);
        pending
            .into_iter()
            .filter_map(|(_, id)| self.stop_message(&id))
            .collect()
    }

    fn final_frame(
        &mut self,
        reason: crate::EnumToken<StopReason>,
        cx: &AdapterContext,
    ) -> Result<Frame> {
        self.stopped = true;
        let response = ModelResponse {
            protocol: self.source_protocol,
            id: self.response_id.clone(),
            model: self.model.clone(),
            service_tier: self.service_tier.clone(),
            stop_reason: reason.clone(),
            usage: self.usage.clone(),
            extensions: self.extensions.clone(),
            ..ModelResponse::default()
        };
        let mut object = adapter::response_header(&response, self.echo.as_ref(), cx)?;
        let mut output: Vec<Value> = std::mem::take(&mut self.completed_items)
            .into_values()
            .collect();
        let completed = !adapter::is_incomplete(&reason);
        adapter::phase_output(&mut output, completed);
        object.insert("output".to_owned(), Value::Array(output));
        object.insert("error".to_owned(), Value::Null);
        object.insert("usage".to_owned(), adapter::encode_usage(&self.usage));
        adapter::apply_incomplete_details(&reason, &mut object);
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

    fn encode_frames(&mut self, event: StreamEvent, cx: &AdapterContext) -> Result<Vec<Frame>> {
        match event {
            StreamEvent::MessageStart {
                protocol,
                id,
                model,
                extensions,
            } => self.created_frames(protocol, id, model, extensions, cx),
            StreamEvent::BlockStart { index, block } => {
                let mut frames = self.ensure_started(cx)?;
                frames.extend(self.start_item(index, &block, cx)?);
                Ok(frames)
            }
            StreamEvent::BlockDelta { index, delta } => {
                let mut frames = self.ensure_started(cx)?;
                frames.extend(self.delta_item(index, &delta));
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
            StreamEvent::ResponseMetadata { extensions }
                if self.source_protocol == Some(Protocol::Responses) =>
            {
                if let Some(id) = extensions
                    .wire_field(Protocol::Responses, MESSAGE_DONE)
                    .and_then(Value::as_str)
                {
                    return Ok(self.stop_message(id).into_iter().collect());
                }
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
            StreamEvent::ResponseMetadata { .. } | StreamEvent::ResponseId { .. } => Ok(Vec::new()),
            StreamEvent::MessageStop { stop_reason } => {
                let mut frames = self.ensure_started(cx)?;
                frames.extend(self.stop_open_items(cx)?);
                frames.extend(self.stop_messages());
                frames.push(self.final_frame(stop_reason, cx)?);
                Ok(frames)
            }
            StreamEvent::Error { error } => {
                let response = ModelResponse {
                    protocol: self.source_protocol,
                    id: self.response_id.clone(),
                    model: self.model.clone(),
                    service_tier: self.service_tier.clone(),
                    ..ModelResponse::default()
                };
                let mut object = adapter::response_header(&response, self.echo.as_ref(), cx)?;
                object.insert("status".to_owned(), Value::String("failed".to_owned()));
                object.insert(
                    "output".to_owned(),
                    Value::Array(
                        std::mem::take(&mut self.completed_items)
                            .into_values()
                            .collect(),
                    ),
                );
                let (_, code) = adapter::error_type_code(&error);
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
        cx: &AdapterContext,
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

    fn finish(&mut self, cx: &AdapterContext, out: &mut Vec<SseEvent>) -> Result<()> {
        if !self.stopped {
            let mut frames = self.ensure_started(cx)?;
            frames.extend(self.stop_open_items(cx)?);
            frames.extend(self.stop_messages());
            frames.push(self.final_frame(StopReason::EndTurn.into(), cx)?);
            out.extend(self.send(frames));
        }
        Ok(())
    }
}
