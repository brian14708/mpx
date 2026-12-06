use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
};

use mpx_graph::{CallOutcome, CallRecord, Error, Result, Thread};
use mpx_protocol::{ContentBlock, Message, ModelResponse, Role, Tool, ToolArguments, ToolCallId};
use serde::Serialize;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::trace::projection_offset;

use super::{ATIF_SCHEMA, AtifExporter, agent_from_user_agent, media};

impl AtifExporter<'_> {
    pub(super) fn project_atif(&self, thread: Thread<'_>) -> Result<ProjectedBranch> {
        let mut project = Projection::default();
        let mut agent = None;
        let snapshot = self.graph.snapshot();
        for entry in thread.calls() {
            let record = &snapshot
                .call_path(entry.id)
                .ok_or(Error::Invalid("missing branch call"))?
                .envelope;
            if let Some((name, version)) =
                record.user_agent.as_deref().and_then(agent_from_user_agent)
            {
                agent = Some((name, version));
            }
            project.define_tools(&record.request.tools);
            let submitted = snapshot.submitted(entry.id, projection_offset(&entry))?;
            let timestamp = self
                .timestamps
                .and_then(|timestamps| timestamps.get(entry.id))
                .map(String::as_str);
            project.submitted(
                submitted.into_iter().map(|node| &node.message),
                entry.compaction.map(|context| context.context_end),
                &record.request.instructions,
                timestamp,
            )?;
            if let Some(index) = project.outcome(record)
                && let Some(timestamp) = timestamp
            {
                project.steps[index]["timestamp"] = json!(timestamp);
            }
        }
        let (name, version) = agent.unwrap_or(("unknown", "unknown"));
        let agent = json!({ "name": name, "version": version });
        Ok(project.document(snapshot.session(), thread.tip(), agent))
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
    instructions: Vec<ContentBlock>,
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
        let definitions = tools.iter().flat_map(|tool| {
            tool_definition(tool).into_iter().chain(
                tool.namespace_members()
                    .filter_map(|member| tool_definition(&member)),
            )
        });
        for definition in definitions {
            if !self.tool_definitions.contains(&definition) {
                self.tool_definitions.push(definition);
            }
        }
    }

    fn submitted<'a>(
        &mut self,
        mut submitted: impl ExactSizeIterator<Item = &'a Message>,
        context_end: Option<usize>,
        instructions: &[ContentBlock],
        timestamp: Option<&str>,
    ) -> Result<()> {
        if let Some(end) = context_end {
            let count = end
                .checked_add(1)
                .filter(|&count| count <= submitted.len())
                .ok_or(Error::Invalid("ATIF compaction positions"))?;
            self.compaction(instructions, submitted.by_ref().take(count), timestamp);
        } else {
            self.update_instructions(instructions);
        }
        for message in submitted {
            if let Some(step) = self.message(message.role, &message.content)
                && message.role == Role::Assistant
            {
                // Assistant turns supplied in the request are history. The
                // captured model reply is projected separately by outcome().
                self.steps[step]["is_copied_context"] = json!(true);
            }
        }
        Ok(())
    }

    fn compaction<'a>(
        &mut self,
        instructions: &[ContentBlock],
        replacement: impl Iterator<Item = &'a Message>,
        timestamp: Option<&str>,
    ) {
        instructions.clone_into(&mut self.instructions);
        self.outstanding.clear();
        let mut results = Vec::new();
        let messages = std::iter::once(instructions)
            .chain(replacement.map(|message| message.content.as_slice()));
        for blocks in messages {
            let parts = blocks.iter().filter_map(|block| {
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

    fn update_instructions(&mut self, blocks: &[ContentBlock]) {
        if !blocks.is_empty() && self.instructions != blocks {
            blocks.clone_into(&mut self.instructions);
            let _ = self.message(Role::System, blocks);
        } else if blocks.is_empty() {
            blocks.clone_into(&mut self.instructions);
        }
    }

    fn message(&mut self, role: Role, blocks: &[ContentBlock]) -> Option<usize> {
        let source = match role {
            Role::Assistant => "agent",
            Role::System | Role::Developer => "system",
            _ => "user",
        };
        let mut parts = Vec::new();
        let mut calls = Vec::new();
        let mut reasoning = Vec::new();
        let mut observations = Vec::new();
        for block in blocks {
            match block {
                ContentBlock::Reasoning { text, summary, .. } if source == "agent" => {
                    reasoning.extend(
                        std::iter::once(text)
                            .chain(summary)
                            .map(String::as_str)
                            .filter(|line| !line.is_empty()),
                    );
                }
                ContentBlock::ToolCall {
                    id,
                    name,
                    arguments,
                    ..
                } if source == "agent" => {
                    calls.push(self.project_tool_call(id, name, arguments, calls.len()));
                }
                ContentBlock::ToolResult {
                    call_id,
                    content,
                    is_error,
                    discovered_tools,
                    ..
                } => {
                    if let Some(tools) = discovered_tools {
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
                        if !is_error && let Some(launch) = call.launch {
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

    fn outcome(&mut self, record: &CallRecord) -> Option<usize> {
        match &record.outcome {
            CallOutcome::Complete { response, reply } => {
                Some(self.response(reply.as_ref(), response, record))
            }
            CallOutcome::Interrupted {
                partial: Some(response),
                ..
            } => Some(self.response(None, response, record)),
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
        if !response.model.is_empty() {
            step["model_name"] = json!(response.model);
        }
        if let Some(effort) = record
            .request
            .reasoning
            .as_ref()
            .and_then(|reasoning| reasoning.effort.as_deref())
            .filter(|effort| !effort.is_empty())
        {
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
    if !response.logprobs.is_empty() {
        let scores: Vec<_> = response
            .logprobs
            .values()
            .flatten()
            .map(|score| score.logprob)
            .collect();
        if !scores.is_empty()
            && u64::try_from(scores.len()).ok() == usage.output_tokens
            && scores.iter().all(|score| score.is_finite())
        {
            metrics["logprobs"] = json!(scores);
        }
    }
    (!metrics.is_null()).then_some(metrics)
}

enum ContentPart<'a> {
    Text(Cow<'a, str>),
    Media(Value),
}

fn content_part(block: &ContentBlock) -> Option<ContentPart<'_>> {
    match block {
        ContentBlock::Text { text, .. } | ContentBlock::Refusal { text, .. } => {
            Some(ContentPart::Text(Cow::Borrowed(text)))
        }
        ContentBlock::Json { value, .. } => Some(ContentPart::Text(Cow::Owned(value.to_string()))),
        ContentBlock::Native { json, .. } if block.native_compaction().is_none() => {
            Some(ContentPart::Text(Cow::Owned(json.to_string())))
        }
        ContentBlock::Image { source, .. } | ContentBlock::Audio { source, .. } => {
            media::part(block.kind(), source).map(ContentPart::Media)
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

    pub(super) fn from_block(block: &ContentBlock) -> Option<Self> {
        let ContentBlock::ToolCall {
            id,
            name,
            arguments,
            ..
        } = block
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
