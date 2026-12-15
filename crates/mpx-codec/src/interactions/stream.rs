use crate::extensions::WireFields as _;
use serde_with::{DeserializeFromStr, SerializeDisplay};
use std::collections::{BTreeMap, HashSet};
use strum::{AsRefStr, Display, EnumString};

use http::StatusCode;
use serde_json::{Value, json};

use crate::{CodecContext, Result, SseEvent, StreamDecoder, StreamEncoder};
use mpx_model::{
    Block, BlockDelta, DiagnosticKind, Extensions, Protocol, ReasoningSeal, StreamEvent, Usage,
};

use super::{
    CONTINUATION_TOKEN_FIELD, PROTOCOL,
    content::{decode_content, decode_step, encode_content, encode_step, is_step},
    invalid,
    response::{
        InteractionStatus, api_error, decode_usage, encode_usage, status_from_stop,
        stop_from_status,
    },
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
    #[strum(to_string = "interaction.created")]
    Created,
    #[strum(to_string = "interaction.completed")]
    Completed,
    #[strum(to_string = "interaction.status_update")]
    StatusUpdate,
    #[strum(to_string = "step.start")]
    StepStart,
    #[strum(to_string = "step.delta")]
    StepDelta,
    #[strum(to_string = "step.stop")]
    StepStop,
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
#[strum(serialize_all = "snake_case")]
enum DeltaKind {
    Text,
    #[strum(to_string = "arguments_delta")]
    Arguments,
    ThoughtSummary,
    ThoughtSignature,
    Image,
    Audio,
    Document,
    Video,
}

#[derive(Debug, Default)]
pub(super) struct Decoder {
    steps: BTreeMap<u32, Step>,
    next_block: u32,
    client_calls: HashSet<String>,
    started: bool,
    finished: bool,
}

#[derive(Debug, Default)]
struct Step {
    block: Option<u32>,
    model_output: bool,
    text_open: bool,
    empty_arguments: bool,
}

impl Step {
    fn close(self, out: &mut Vec<StreamEvent>) {
        let Some(index) = self.block else {
            return;
        };
        if self.empty_arguments {
            out.push(StreamEvent::BlockDelta {
                index,
                delta: BlockDelta::ToolArguments("{}".into()),
            });
        }
        out.push(StreamEvent::BlockStop { index });
    }
}

impl Decoder {
    fn start_block(&mut self, block: Block, events: &mut Vec<StreamEvent>) -> u32 {
        if let Some(call) = block.as_tool_call()
            && call.executor == mpx_model::ToolExecutor::Client
        {
            self.client_calls.insert(call.id.as_str().to_owned());
        }
        let index = self.next_block;
        self.next_block += 1;
        events.push(StreamEvent::BlockStart { index, block });
        index
    }

    fn open(&mut self, step: &mut Step, block: Block, events: &mut Vec<StreamEvent>) {
        if let Some(index) = step.block.take() {
            events.push(StreamEvent::BlockStop { index });
        }
        step.block = Some(self.start_block(block, events));
    }

    fn start_step(&mut self, wire_index: u32, value: Value) -> Result<Vec<StreamEvent>> {
        if self.steps.contains_key(&wire_index) {
            return Err(invalid(format!("step {wire_index} is already open")));
        }
        let mut step = Step {
            model_output: value["type"] == "model_output",
            ..Step::default()
        };
        let mut events = Vec::new();
        for mut block in decode_step(value)? {
            if let Block::ToolCall(call) = &mut block
                && call.arguments.as_str() == "{}"
            {
                step.empty_arguments = true;
                call.arguments = mpx_model::ToolArguments::json("");
            }
            step.text_open = matches!(block, Block::Text(_));
            self.open(&mut step, block, &mut events);
        }
        self.steps.insert(wire_index, step);
        Ok(events)
    }

    fn delta(&mut self, wire_index: u32, value: Value) -> Result<Vec<StreamEvent>> {
        let mut step = self
            .steps
            .remove(&wire_index)
            .ok_or_else(|| invalid(format!("step {wire_index} is not open")))?;
        let mut events = Vec::new();
        let delta = match value["type"]
            .as_str()
            .and_then(|value| value.parse::<DeltaKind>().ok())
        {
            Some(DeltaKind::Text) => {
                if !step.text_open {
                    self.open(&mut step, Block::text(""), &mut events);
                    step.text_open = true;
                }
                Some(BlockDelta::Text(delta_string(&value, "text")?))
            }
            Some(DeltaKind::Arguments) => Some(BlockDelta::ToolArguments(delta_string(
                &value,
                "arguments",
            )?)),
            Some(DeltaKind::ThoughtSummary) if value["content"]["type"] == "text" => {
                Some(BlockDelta::SummaryPart {
                    extensions: Extensions::new(),
                    index: 0,
                    text: delta_string(&value["content"], "text")?,
                })
            }
            Some(DeltaKind::ThoughtSignature) if value["signature"].is_string() => {
                Some(BlockDelta::Seal(Box::new(ReasoningSeal::new(
                    PROTOCOL,
                    delta_string(&value, "signature")?,
                ))))
            }
            Some(DeltaKind::Image | DeltaKind::Audio | DeltaKind::Document | DeltaKind::Video)
                if step.model_output =>
            {
                self.open(&mut step, decode_content(value)?, &mut events);
                step.text_open = false;
                None
            }
            _ => {
                if step.block.is_none() && step.model_output {
                    self.open(&mut step, Block::text(""), &mut events);
                    step.text_open = true;
                }
                Some(BlockDelta::Native {
                    protocol: PROTOCOL,
                    json: value,
                })
            }
        };
        if let Some(delta) = delta {
            if let BlockDelta::ToolArguments(text) = &delta
                && !text.is_empty()
            {
                step.empty_arguments = false;
            }
            let index = step
                .block
                .ok_or_else(|| invalid(format!("step {wire_index} has no open block")))?;
            events.push(StreamEvent::BlockDelta { index, delta });
        }
        self.steps.insert(wire_index, step);
        Ok(events)
    }

    fn completed(&mut self, interaction: &Value) -> Result<Vec<StreamEvent>> {
        let status = interaction["status"]
            .as_str()
            .ok_or_else(|| invalid("missing completion status"))?;
        let mut events = Vec::new();
        if !self.started {
            events.push(message_start(interaction));
            self.started = true;
        } else if let StreamEvent::MessageStart { id, extensions, .. } = message_start(interaction)
        {
            if !id.is_empty() {
                events.push(StreamEvent::ResponseId { id });
            }
            if !extensions.is_empty() {
                events.push(StreamEvent::ResponseMetadata { extensions });
            }
        }
        for step in core::mem::take(&mut self.steps).into_values() {
            step.close(&mut events);
        }
        // A terminal snapshot can repeat streamed steps and add a function
        // call that was never opened. Only emit each client call once.
        let streamed = self.next_block != 0;
        for key in ["steps", "outputs"] {
            for step in interaction[key].as_array().into_iter().flatten() {
                if step["type"] == "user_input"
                    || (streamed && step["type"] != "function_call")
                    || (step["type"] == "function_call"
                        && step["id"]
                            .as_str()
                            .is_some_and(|id| self.client_calls.contains(id)))
                {
                    continue;
                }
                let blocks = if key == "steps" {
                    decode_step(step.clone())?
                } else {
                    super::response::decode_output(step.clone())?
                };
                for block in blocks {
                    let index = self.start_block(block, &mut events);
                    events.push(StreamEvent::BlockStop { index });
                }
            }
        }
        if let Some(usage) = interaction["usage"].as_object() {
            events.push(StreamEvent::Usage {
                usage: decode_usage(usage.clone()),
            });
        }
        if matches!(status.parse(), Ok(InteractionStatus::Other(_))) {
            events.push(StreamEvent::ResponseMetadata {
                extensions: Extensions::from_wire_fields(PROTOCOL, [("status", json!(status))]),
            });
        }
        self.finished = true;
        events.push(StreamEvent::MessageStop {
            stop_reason: crate::response::normalize_tool_stop_reason(
                stop_from_status(status),
                !self.client_calls.is_empty(),
            ),
        });
        Ok(events)
    }
}

impl StreamDecoder for Decoder {
    fn decode(
        &mut self,
        frame: SseEvent,
        cx: &CodecContext,
        out: &mut Vec<StreamEvent>,
    ) -> Result<()> {
        if self.finished {
            return Ok(());
        }
        if frame.data.is_empty()
            || crate::sse::event_name(&frame).and_then(|value| value.parse::<EventKind>().ok())
                == Some(EventKind::Ping)
        {
            out.push(StreamEvent::Ping);
            return Ok(());
        }
        if crate::sse::is_done(&frame) {
            return self.finish(cx, out);
        }
        let mut value: Value = crate::json::from_str(PROTOCOL, &frame.data)?;
        match value["event_type"]
            .as_str()
            .or_else(|| crate::sse::event_name(&frame))
            .and_then(|value| value.parse::<EventKind>().ok())
        {
            Some(EventKind::Created) => {
                self.started = true;
                out.push(message_start(&value["interaction"]));
            }
            Some(EventKind::Completed) => out.extend(self.completed(&value["interaction"])?),
            Some(EventKind::StatusUpdate)
                if matches!(
                    value["status"]
                        .as_str()
                        .and_then(|status| status.parse::<InteractionStatus>().ok()),
                    Some(InteractionStatus::RequiresContinuation | InteractionStatus::Incomplete)
                ) && value[CONTINUATION_TOKEN_FIELD]
                    .as_str()
                    .is_some_and(|token| !token.is_empty()) =>
            {
                out.extend(self.completed(&json!({
                    "id": value["interaction_id"].take(),
                    "status": value["status"].take(),
                    CONTINUATION_TOKEN_FIELD: value[CONTINUATION_TOKEN_FIELD].take(),
                    "usage": value["usage"].take()
                }))?);
            }
            Some(EventKind::StepStart) => {
                out.extend(self.start_step(step_index(&value)?, value["step"].take())?);
            }
            Some(EventKind::StepDelta) => {
                out.extend(self.delta(step_index(&value)?, value["delta"].take())?);
            }
            Some(EventKind::StepStop) => {
                let index = step_index(&value)?;
                if let Some(step) = self.steps.remove(&index) {
                    step.close(out);
                }
                if let Some(usage) = value["usage"].as_object() {
                    out.push(StreamEvent::Usage {
                        usage: decode_usage(usage.clone()),
                    });
                }
            }
            Some(EventKind::Error) => {
                self.finished = true;
                out.push(StreamEvent::Error {
                    error: Box::new(api_error(&value["error"], StatusCode::BAD_GATEWAY)),
                });
            }
            Some(EventKind::Ping) => out.push(StreamEvent::Ping),
            _ => {}
        }
        Ok(())
    }

    fn finish(&mut self, _cx: &CodecContext, _out: &mut Vec<StreamEvent>) -> Result<()> {
        if self.finished {
            return Ok(());
        }
        Err(crate::Error::interrupted(
            "Interactions stream ended before interaction.completed",
        ))
    }
}

fn message_start(value: &Value) -> StreamEvent {
    let mut fields = value.as_object().cloned().unwrap_or_default();
    let id = super::content::string(&mut fields, "id").unwrap_or_default();
    let model = super::content::string(&mut fields, "model")
        .or_else(|| {
            fields
                .get("agent")
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .unwrap_or_default();
    fields.remove("status");
    fields.remove("usage");
    fields.remove("steps");
    fields.remove("outputs");
    StreamEvent::MessageStart {
        id: id.into(),
        model,
        protocol: Some(PROTOCOL),
        extensions: Extensions::from_wire(PROTOCOL, fields),
    }
}

fn delta_string(value: &Value, key: &str) -> Result<String> {
    value[key]
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| invalid(format!("expected string delta field `{key}`")))
}

fn step_index(value: &Value) -> Result<u32> {
    value["index"]
        .as_u64()
        .and_then(|value| u32::try_from(value).ok())
        .ok_or_else(|| invalid("expected a valid step index"))
}

#[derive(Debug, Default)]
pub(super) struct Encoder {
    id: mpx_model::ResponseId,
    model: String,
    metadata: Extensions,
    blocks: BTreeMap<u32, u32>,
    next_step: u32,
    usage: Option<Usage>,
    saw_tool_call: bool,
    started: bool,
    finished: bool,
}

impl Encoder {
    pub(super) fn new(model: String) -> Self {
        Self {
            model,
            ..Self::default()
        }
    }

    fn interaction(&self, status: &InteractionStatus, cx: &CodecContext) -> Result<Value> {
        let mut fields = self
            .metadata
            .response_header_wire_for(PROTOCOL, cx, "interaction")?;
        fields.insert("id".to_owned(), json!(self.id));
        fields.insert("status".to_owned(), json!(status));
        if !self.model.is_empty() && !fields.contains_key("agent") {
            fields.insert("model".to_owned(), json!(self.model));
        }
        Ok(Value::Object(fields))
    }

    fn start(&mut self, cx: &CodecContext) -> Result<Vec<SseEvent>> {
        if self.started {
            return Ok(Vec::new());
        }
        self.started = true;
        Ok(vec![frame(
            EventKind::Created,
            json!({"interaction": self.interaction(&InteractionStatus::InProgress, cx)?}),
        )])
    }

    fn start_block(
        &mut self,
        index: u32,
        block: &Block,
        cx: &CodecContext,
    ) -> Result<Vec<SseEvent>> {
        let mut frames = self.start(cx)?;
        let (step, delta) = if is_step(block) {
            let Some(mut step) = encode_step(block, cx)? else {
                return Ok(frames);
            };
            let delta = if let Block::ToolCall(mpx_model::ToolCallBlock { arguments, .. }) = block {
                self.saw_tool_call = true;
                step["arguments"] = json!({});
                (!arguments.is_trivial())
                    .then(|| json!({"type": DeltaKind::Arguments, "arguments": arguments.as_str()}))
            } else {
                None
            };
            (step, delta)
        } else {
            let Some(content) = encode_content(block, cx)? else {
                return Ok(frames);
            };
            let delta = (content["type"] != "text" || content["text"] != "").then_some(content);
            (json!({"type": "model_output"}), delta)
        };
        let wire_index = self.next_step;
        self.next_step += 1;
        self.blocks.insert(index, wire_index);
        frames.push(frame(
            EventKind::StepStart,
            json!({"index": wire_index, "step": step}),
        ));
        if let Some(delta) = delta {
            frames.push(delta_frame(wire_index, &delta));
        }
        Ok(frames)
    }
}

impl StreamEncoder for Encoder {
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
                extensions,
            } => {
                if !id.is_empty() {
                    self.id = id;
                }
                if !model.is_empty() {
                    self.model = model;
                }
                if !extensions.is_empty() {
                    self.metadata = extensions;
                }
                out.extend(self.start(cx)?);
            }
            StreamEvent::BlockStart { index, block } => {
                out.extend(self.start_block(index, &block, cx)?);
            }
            StreamEvent::BlockDelta { index, delta } => {
                let Some(index) = self.blocks.get(&index).copied() else {
                    return Ok(());
                };
                let value = match delta {
                    BlockDelta::Text(text) | BlockDelta::Refusal(text) => {
                        json!({"type": DeltaKind::Text, "text": text})
                    }
                    BlockDelta::Reasoning(text) | BlockDelta::SummaryPart { text, .. } => {
                        json!({"type": DeltaKind::ThoughtSummary, "content": {"type": DeltaKind::Text, "text": text}})
                    }
                    BlockDelta::ToolArguments(arguments) => {
                        json!({"type": DeltaKind::Arguments, "arguments": arguments})
                    }
                    BlockDelta::Seal(seal)
                        if matches!(seal.protocol, PROTOCOL | Protocol::GenerateContent) =>
                    {
                        json!({"type": DeltaKind::ThoughtSignature, "signature": seal.value})
                    }
                    BlockDelta::Native {
                        protocol: PROTOCOL,
                        json,
                    } => json,
                    BlockDelta::Redacted => return Ok(()),
                    _ => {
                        cx.diagnose(
                            DiagnosticKind::Dropped,
                            PROTOCOL,
                            "step.delta",
                            "delta belongs to another protocol",
                        )?;
                        return Ok(());
                    }
                };
                out.push(delta_frame(index, &value));
            }
            StreamEvent::BlockStop { index } => {
                if let Some(wire_index) = self.blocks.remove(&index) {
                    out.push(frame(EventKind::StepStop, json!({"index": wire_index})));
                }
            }
            StreamEvent::UsageUpdate { usage } => {
                self.usage
                    .get_or_insert_with(Usage::default)
                    .apply_update(&usage);
            }
            StreamEvent::Usage { usage } => {
                self.usage = Some(usage);
            }
            StreamEvent::ResponseId { id } => {
                self.id = id;
            }
            StreamEvent::BlockMetadata { .. }
            | StreamEvent::ServiceTier { .. }
            | StreamEvent::Citations { .. }
            | StreamEvent::Ping => {}
            StreamEvent::ResponseMetadata { extensions } => {
                self.metadata.extend_from(extensions);
            }
            StreamEvent::MessageStop { stop_reason } => {
                out.extend(self.finish_stream(&stop_reason, cx)?);
            }
            StreamEvent::Error { error } => {
                self.finished = true;
                out.push(frame(
                    EventKind::Error,
                    json!({"error": {
                        "code": error.code.as_deref().unwrap_or_else(|| error.kind.as_str()),
                        "message": error.message
                    }}),
                ));
            }
        }
        Ok(())
    }

    fn finish(&mut self, cx: &CodecContext, out: &mut Vec<SseEvent>) -> Result<()> {
        if self.finished {
            return Ok(());
        }
        let stop_reason = crate::response::inferred_stop_reason(self.saw_tool_call);
        out.extend(self.finish_stream(&stop_reason, cx)?);
        Ok(())
    }
}

impl Encoder {
    fn finish_stream(
        &mut self,
        stop_reason: &mpx_model::EnumToken<mpx_model::StopReason>,
        cx: &CodecContext,
    ) -> Result<Vec<SseEvent>> {
        let mut frames = self.start(cx)?;
        for index in core::mem::take(&mut self.blocks).into_values() {
            frames.push(frame(EventKind::StepStop, json!({"index": index})));
        }
        let status = status_from_stop(stop_reason, &self.metadata, cx)?;
        let mut interaction = self.interaction(&status, cx)?;
        if let Some(usage) = &self.usage {
            interaction["usage"] = encode_usage(usage, cx)?;
        }
        frames.push(frame(
            EventKind::Completed,
            json!({"interaction": interaction}),
        ));
        frames.push(crate::sse::named("done", crate::sse::DONE));
        self.finished = true;
        Ok(frames)
    }
}

fn frame(event: EventKind, mut value: Value) -> SseEvent {
    value["event_type"] = json!(event);
    crate::sse::named(event.as_ref(), value.to_string())
}

fn delta_frame(index: u32, value: &Value) -> SseEvent {
    frame(
        EventKind::StepDelta,
        json!({"index": index, "delta": value}),
    )
}
