use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
};

use mpx_graph::{CallOutcome, CallRecord, Error, MessageGraph, Result, Thread};
use mpx_model::{Block, Message, ModelResponse, Role, Tool, ToolArguments, ToolCallId};
use serde::Serialize;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use super::{ATIF_SCHEMA, AtifExporter, media};
use crate::{agent_from_user_agent, events};

impl AtifExporter<'_> {
    pub(super) fn project_atif(&self, thread: Thread<'_>) -> Result<ProjectedBranch> {
        let mut project = Projection::default();
        let mut agent = None;
        for entry in thread.calls() {
            let record = entry.envelope();
            if let Some((name, version)) =
                record.user_agent.as_deref().and_then(agent_from_user_agent)
            {
                agent = Some((name, version));
            }
            project.define_tools(&record.request.tools);
            let timestamp = self
                .timestamps
                .and_then(|timestamps| timestamps.get(entry.id()))
                .map(String::as_str);
            // Render the full captured replacement context in the audit history.
            if let Some(compaction) = entry.compaction() {
                let submitted = entry.submitted();
                let replacement = submitted
                    .get(..=compaction.context_end)
                    .ok_or(Error::Invalid("ATIF compaction positions"))?;
                project.compaction(
                    replacement
                        .iter()
                        .copied()
                        .filter(|message| !message.is_request_instruction()),
                    timestamp,
                );
            }
            project.submitted(entry.input().filter_map(|(index, message)| {
                (message.is_request_instruction()
                    || entry.compaction().is_none_or(|c| index > c.context_end))
                .then_some(message)
            }));
            if let Some(index) = project.outcome(record, self.graph)
                && let Some(timestamp) = timestamp
            {
                project.steps[index]["timestamp"] = json!(timestamp);
            }
        }
        let (name, version) = agent.unwrap_or(("unknown", "unknown"));
        let agent = json!({ "name": name, "version": version });
        Ok(project.document(self.graph.session(), thread.tip_id(), agent))
    }
}

fn tool_definition(tool: &Tool) -> Option<Value> {
    let wrapped = tool.custom_as_function();
    let Tool::Function {
        name,
        description,
        parameters,
        strict,
        ..
    } = wrapped.as_ref().unwrap_or(tool)
    else {
        return None;
    };
    let function = FunctionDefinition {
        name,
        description: description.as_deref(),
        parameters,
        strict: *strict,
    };
    Some(json!({ "type": "function", "function": function }))
}

#[derive(Serialize)]
struct FunctionDefinition<'a> {
    name: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    description: Option<&'a str>,
    #[serde(skip_serializing_if = "Value::is_null")]
    parameters: &'a Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    strict: Option<bool>,
}

#[derive(Debug)]
pub(super) struct ProjectedBranch {
    pub(super) document: Value,
    // A key with no position had more than one successful observation.
    launches: HashMap<LaunchPrompt, Option<ObservationIndex>>,
}

impl ProjectedBranch {
    pub(super) fn launch_observation(&self, launch: &LaunchPrompt) -> Option<ObservationIndex> {
        self.launches.get(launch).copied().flatten()
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ObservationIndex {
    pub(super) step: usize,
    pub(super) result: usize,
}

struct OutstandingCall {
    step: usize,
    local_id: String,
    launch: Option<LaunchPrompt>,
}

#[derive(Default)]
struct Projection {
    steps: Vec<Value>,
    outstanding: HashMap<String, Vec<OutstandingCall>>,
    launches: HashMap<LaunchPrompt, Option<ObservationIndex>>,
    tool_call_ids: HashSet<String>,
    tool_definitions: Vec<Value>,
    omitted_calls: bool,
}

impl Projection {
    fn document(mut self, session: &str, trajectory: &str, mut agent: Value) -> ProjectedBranch {
        self.set_default_model(&mut agent);
        if !self.tool_definitions.is_empty() {
            agent["tool_definitions"] = Value::Array(std::mem::take(&mut self.tool_definitions));
        }
        if self.steps.is_empty() {
            self.steps.push(json!({
                "step_id": 1,
                "source": "system",
                "message": "",
            }));
        }
        let document = Map::from_iter([
            ("schema_version".into(), ATIF_SCHEMA.into()),
            ("session_id".into(), session.into()),
            ("trajectory_id".into(), trajectory.into()),
            ("agent".into(), agent),
            ("final_metrics".into(), self.final_metrics()),
            ("steps".into(), Value::Array(self.steps)),
        ]);
        ProjectedBranch {
            document: Value::Object(document),
            launches: self.launches,
        }
    }

    fn define_tools(&mut self, tools: &[Tool]) {
        for definition in tools.iter().filter_map(tool_definition) {
            if !self.tool_definitions.contains(&definition) {
                self.tool_definitions.push(definition);
            }
        }
    }

    fn submitted<'a>(&mut self, submitted: impl Iterator<Item = &'a Message>) {
        for message in submitted {
            let role = message.role.value().copied().unwrap_or(Role::User);
            if let Some(step) = self.message(role, &message.content)
                && role == Role::Assistant
            {
                // Assistant turns supplied in the request are history. The
                // captured model reply is projected separately by outcome().
                self.steps[step]["is_copied_context"] = json!(true);
            }
        }
    }

    fn compaction<'a>(
        &mut self,
        replacement: impl Iterator<Item = &'a Message>,
        timestamp: Option<&str>,
    ) {
        self.outstanding.clear();
        let mut results = Vec::new();
        for message in replacement {
            let parts = message.content.iter().filter_map(|block| {
                block.native_compaction().map_or_else(
                    || content_part(block),
                    |item| {
                        item.summary
                            .map(|summary| ContentPart::Text(Cow::Borrowed(summary)))
                    },
                )
            });
            let content = render_content(parts.collect());
            if content != "" {
                results.push(json!({"content": content}));
            }
        }
        let mut step = json!({
            "step_id": self.steps.len() + 1,
            "source": "system",
            "message": "Context compacted",
            "observation": { "results": results },
            "extra": {
                "context_management": { "type": "compaction", "boundary": "replace" }
            }
        });
        if let Some(timestamp) = timestamp {
            step["timestamp"] = json!(timestamp);
        }
        self.steps.push(step);
    }

    fn message(&mut self, role: Role, blocks: &[Block]) -> Option<usize> {
        let source = match role {
            Role::Assistant => "agent",
            Role::System => "system",
            _ => "user",
        };
        let mut parts = Vec::new();
        let mut calls = Vec::new();
        let mut reasoning = Vec::new();
        let mut observations = Vec::new();
        for block in blocks {
            match block {
                Block::Reasoning(block) if source == "agent" => {
                    let (text, summary) = block.content().parts();
                    reasoning.extend(
                        std::iter::once(text)
                            .chain(summary.iter().map(|part| part.text.as_str()))
                            .filter(|line| !line.is_empty()),
                    );
                }
                Block::ToolCall(mpx_model::ToolCallBlock {
                    id,
                    name: mpx_model::ToolName { local: name, .. },
                    arguments,
                    ..
                }) if source == "agent" => {
                    calls.push(self.project_tool_call(id, name, arguments, calls.len()));
                }
                Block::ToolResult(mpx_model::ToolResultBlock {
                    call_id,
                    output,
                    status,
                    ..
                }) => {
                    let content = output.blocks();
                    if let Some(tools) = output.tools() {
                        self.define_tools(tools);
                    }
                    let mut result = json!({"content": render_content(content.iter().filter_map(content_part).collect())});
                    if let Some(call) = self.take_tool_call(call_id.as_str()) {
                        result["source_call_id"] = json!(call.local_id);
                        let observation = &mut self.steps[call.step]["observation"];
                        let result_index =
                            if let Some(existing) = observation["results"].as_array_mut() {
                                let index = existing.len();
                                existing.push(result);
                                index
                            } else {
                                *observation = json!({"results": [result]});
                                0
                            };
                        if !status.is_error()
                            && let Some(launch) = call.launch
                        {
                            self.launches
                                .entry(launch)
                                .and_modify(|position| *position = None)
                                .or_insert(Some(ObservationIndex {
                                    step: call.step,
                                    result: result_index,
                                }));
                        }
                    } else {
                        observations.push(result);
                    }
                }
                _ => parts.extend(content_part(block)),
            }
        }
        if parts.is_empty() && calls.is_empty() && reasoning.is_empty() && observations.is_empty() {
            return None;
        }
        let index = self.steps.len();
        let mut step = json!({"step_id": index + 1, "source": source, "message": null});
        step["message"] = render_content(parts);
        if !calls.is_empty() {
            step["tool_calls"] = Value::Array(calls);
        }
        if !reasoning.is_empty() {
            step["reasoning_content"] = Value::String(reasoning.join("\n"));
        }
        if !observations.is_empty() {
            step["observation"] = json!({"results": observations});
        }
        self.steps.push(step);
        Some(index)
    }

    fn project_tool_call(
        &mut self,
        id: &ToolCallId,
        name: &str,
        arguments: &ToolArguments,
        position: usize,
    ) -> Value {
        let local = self.tool_call_id(id.as_str(), position);
        let args = match arguments.value() {
            Ok(value @ Value::Object(_)) => value,
            _ => json!({"input": arguments.as_str()}),
        };
        let launch = Some(LaunchPrompt::from_tool_call(id.as_str(), name, &args));
        let call = json!({
            "tool_call_id": local,
            "function_name": name,
            "arguments": args,
        });
        self.outstanding
            .entry(id.as_str().to_owned())
            .or_default()
            .push(OutstandingCall {
                step: self.steps.len(),
                local_id: local,
                launch,
            });
        call
    }

    fn tool_call_id(&mut self, original: &str, position: usize) -> String {
        let mut id = original.to_owned();
        if id.is_empty() || !self.tool_call_ids.insert(id.clone()) {
            id = format!("mpx-{}-{}", self.steps.len() + 1, position + 1);
            while !self.tool_call_ids.insert(id.clone()) {
                id.push('-');
            }
        }
        id
    }

    fn take_tool_call(&mut self, id: &str) -> Option<OutstandingCall> {
        let calls = self.outstanding.get_mut(id)?;
        let (latest, earlier) = calls.split_last()?;
        if latest.step >= self.steps.len() || !earlier.is_empty() {
            return None;
        }
        calls.pop()
    }

    fn outcome(&mut self, record: &CallRecord, graph: &MessageGraph) -> Option<usize> {
        match &record.outcome {
            CallOutcome::Complete { response, reply } => {
                Some(self.response(reply.as_ref(), response, record, graph))
            }
            CallOutcome::Interrupted {
                partial: Some(response),
                ..
            } => Some(self.response(None, response, record, graph)),
            _ => {
                self.omitted_calls = true;
                None
            }
        }
    }

    fn response(
        &mut self,
        reply: Option<&Message>,
        response: &ModelResponse,
        record: &CallRecord,
        graph: &MessageGraph,
    ) -> usize {
        let blocks = reply.map_or(response.content.as_slice(), |message| {
            message.content.as_slice()
        });
        let index = self.message(Role::Assistant, blocks);
        let index = index.unwrap_or_else(|| {
            let index = self.steps.len();
            self.steps
                .push(json!({"step_id": index + 1, "source": "agent", "message": ""}));
            index
        });
        let step = &mut self.steps[index];
        if let Some(events) = events::payload(graph.events_for_call(&record.id)) {
            step["extra"][events::NAMESPACE] = Value::Array(events);
        }
        if let Some(calls) = step.get_mut("tool_calls").and_then(Value::as_array_mut) {
            // The v1 writer can rename repeated tool IDs. Match the original reply blocks.
            let tools = blocks
                .iter()
                .enumerate()
                .filter(|(_, block)| matches!(block, Block::ToolCall(_)));
            for (call, (index, _)) in calls.iter_mut().zip(tools) {
                if let Some(events) =
                    events::payload(graph.events_for_reply_block(&record.id, index))
                {
                    call["extra"][events::NAMESPACE] = Value::Array(events);
                }
            }
        }
        if !response.model.is_empty() {
            step["model_name"] = json!(response.model);
        }
        if let Some(effort) = record.request.reasoning_effort_label() {
            step["reasoning_effort"] = json!(effort);
        }
        if let Some(metrics) = response_metrics(response) {
            step["metrics"] = metrics;
        }
        step["llm_call_count"] = json!(1);
        index
    }

    fn set_default_model(&mut self, agent: &mut Value) {
        let Some(model) = self
            .steps
            .iter()
            .find_map(|step| step["model_name"].as_str())
        else {
            return;
        };
        agent["model_name"] = json!(model);
        for step in &mut self.steps {
            if step["model_name"] == agent["model_name"]
                && let Some(fields) = step.as_object_mut()
            {
                fields.remove("model_name");
            }
        }
    }

    fn final_metrics(&self) -> Value {
        let mut metrics = json!({"total_steps": self.steps.len()});
        if self.omitted_calls
            || !self
                .steps
                .iter()
                .any(|step| step.get("llm_call_count").is_some())
        {
            return metrics;
        }
        for (step_key, total_key) in [
            ("prompt_tokens", "total_prompt_tokens"),
            ("completion_tokens", "total_completion_tokens"),
            ("cached_tokens", "total_cached_tokens"),
        ] {
            if let Some(total) = self
                .steps
                .iter()
                .filter(|step| step.get("llm_call_count").is_some())
                .try_fold(0_u64, |sum, step| {
                    sum.checked_add(step["metrics"][step_key].as_u64()?)
                })
            {
                metrics[total_key] = json!(total);
            }
        }
        metrics
    }
}

fn response_metrics(response: &ModelResponse) -> Option<Value> {
    let usage = &response.usage;
    let prompt_tokens = usage.input_tokens.map(|_| usage.prompt_tokens());
    let mut metrics = Value::Null;
    for (field, count) in [
        ("prompt_tokens", prompt_tokens),
        ("completion_tokens", usage.output_tokens),
        ("cached_tokens", usage.cached_input_tokens),
    ] {
        if let Some(count) = count {
            metrics[field] = json!(count);
        }
    }
    (!metrics.is_null()).then_some(metrics)
}

enum ContentPart<'a> {
    Text(Cow<'a, str>),
    Media(Value),
}

fn content_part(block: &Block) -> Option<ContentPart<'_>> {
    match block {
        Block::Text(part) => Some(ContentPart::Text(Cow::Borrowed(part.text()))),
        Block::Refusal(mpx_model::RefusalBlock { text, .. }) => {
            Some(ContentPart::Text(Cow::Borrowed(text)))
        }
        Block::Json(mpx_model::JsonBlock { value, .. }) => {
            Some(ContentPart::Text(Cow::Owned(value.to_string())))
        }
        Block::Native(_) if block.is_empty_responses_reasoning_text() => None,
        Block::Native(mpx_model::NativeBlock { json, .. })
            if block.native_compaction().is_none() =>
        {
            Some(ContentPart::Text(Cow::Owned(json.to_string())))
        }
        Block::Image(mpx_model::ImageBlock { source, .. })
        | Block::Audio(mpx_model::AudioBlock { source, .. }) => {
            media::part(block.kind().into(), source).map(ContentPart::Media)
        }
        _ => None,
    }
}

fn render_content(parts: Vec<ContentPart<'_>>) -> Value {
    if parts
        .iter()
        .any(|part| matches!(part, ContentPart::Media(_)))
    {
        Value::Array(
            parts
                .into_iter()
                .map(|part| match part {
                    ContentPart::Text(text) => json!({"type": "text", "text": text}),
                    ContentPart::Media(media) => media,
                })
                .collect(),
        )
    } else {
        let texts: Vec<_> = parts
            .iter()
            .filter_map(|part| match part {
                ContentPart::Text(text) => Some(text.as_ref()),
                ContentPart::Media(_) => None,
            })
            .collect();
        Value::String(texts.join("\n"))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct LaunchPrompt {
    id: String,
    name: String,
    // Tool arguments can be large, so retain a stable compact comparison key.
    arguments: [u8; 32],
}

impl LaunchPrompt {
    fn from_tool_call(id: &str, name: &str, arguments: &Value) -> Self {
        let mut arguments = arguments.clone();
        arguments.sort_all_objects();
        Self {
            id: id.to_owned(),
            name: name.to_owned(),
            arguments: Sha256::digest(arguments.to_string().as_bytes()).into(),
        }
    }

    pub(super) fn from_block(block: &Block) -> Option<Self> {
        let Block::ToolCall(mpx_model::ToolCallBlock {
            id,
            name: mpx_model::ToolName { local: name, .. },
            arguments,
            ..
        }) = block
        else {
            return None;
        };
        Some(Self::from_tool_call(
            id.as_str(),
            name,
            &arguments.value().ok()?,
        ))
    }
}
