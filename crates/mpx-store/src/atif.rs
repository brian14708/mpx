use std::{
    borrow::Cow,
    collections::{HashMap, HashSet, hash_map::Entry},
    io,
};

use mpx_protocol::{ContentBlock, MediaSource, Message, ModelResponse, Role, Tool, Usage};
use serde::Serialize;
use serde_json::{Value, json};
use tokio::{
    io::{AsyncRead, AsyncReadExt as _},
    runtime::Handle,
};

use crate::{
    CallHeader, CallOutcome, CallRecord, CompactCall, Conversation, ConversationKey, Error,
    MessageNode, ReadLimits, Result, StoreBackend, StoredMessage, agent_from_user_agent,
    conversation::{remove_parent_cycles, resolve_parents},
    graph::digest_counted,
};

const ATIF_SCHEMA: &str = "ATIF-v1.8";
const MANIFEST_VERSION: u8 = 1;

/// Contents of a Harbor ATIF export.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AtifMode {
    /// Export one branch for viewing in Harbor.
    Branch,
    /// Include an MPX manifest for restoring the entire compact snapshot.
    Reversible,
}

impl Conversation {
    /// Export a selected branch as Harbor ATIF v1.8.
    ///
    /// # Errors
    /// Returns an error if the branch or any of its stored messages is invalid.
    pub fn atif(&self, call_id: &str, mode: AtifMode) -> Result<Value> {
        self.atif_with_limits(call_id, mode, ReadLimits::default())
    }

    /// Export ATIF with limits for projected steps, manifest rows, and encoded bytes.
    ///
    /// Set `limits.bytes` to `usize::MAX` to skip byte counting.
    ///
    /// # Errors
    /// Returns an error for an invalid branch or an exceeded limit.
    pub fn atif_with_limits(
        &self,
        call_id: &str,
        mode: AtifMode,
        mut limits: ReadLimits,
    ) -> Result<Value> {
        let (branch, external) = self.branch(call_id)?;
        let document = self.project_atif(
            branch.into_iter().map(|call| (call, None)),
            call_id,
            external,
            mode,
            limits,
            &mut ProjectionSizes::default(),
        )?;
        consume_budget(&mut limits.bytes, &document)?;
        Ok(document)
    }

    /// Export each captured conversation branch as a separate Harbor ATIF trajectory.
    ///
    /// Uses explicit continuations and replays of earlier complete replies to
    /// join successive calls. The latest branch comes first. Set `limits.bytes`
    /// to `usize::MAX` to skip byte counting.
    ///
    /// # Errors
    /// Returns an error if a captured path is invalid or the export exceeds the limits.
    pub fn atif_trajectories(&self, limits: ReadLimits) -> Result<Vec<Value>> {
        let mut documents = Vec::new();
        self.visit_atif_trajectories(limits, |document| {
            documents.push(document);
            Ok(())
        })?;
        Ok(documents)
    }

    /// Project and visit each trajectory in the same order and with the same limits as
    /// [`Self::atif_trajectories`].
    ///
    /// # Errors
    /// Returns an error for an invalid path, an exceeded limit, or a failed visitor.
    pub fn visit_atif_trajectories(
        &self,
        mut limits: ReadLimits,
        mut visit: impl FnMut(Value) -> Result<()>,
    ) -> Result<()> {
        self.check_row_limit(limits.rows)?;
        let mut calls: Vec<_> = self.calls.values().collect();
        calls.sort_unstable_by_key(|call| (call.header.sequence, call.header.id.as_str()));
        let mut parents = resolve_parents(calls.iter().map(|call| {
            (
                call.header.previous_response_id.as_deref(),
                call.header.response_id.as_deref(),
            )
        }));
        let replays = self.link_replayed_calls(&calls, &mut parents, limits.rows)?;
        remove_parent_cycles(&mut parents);
        let mut tips = vec![true; calls.len()];
        for &parent in parents.iter().flatten() {
            tips[parent] = false;
        }
        let mut sizes = ProjectionSizes::default();
        for tip in (0..calls.len()).rev().filter(|&index| tips[index]) {
            let mut branch = Vec::new();
            let mut position = tip;
            let external = loop {
                let parent = parents[position];
                let replayed = parent.and_then(|parent| {
                    (replays[position] == Some(parent)).then_some(calls[parent].header.length + 1)
                });
                branch.push((calls[position], replayed));
                let Some(parent) = parent else {
                    break calls[position].header.previous_response_id.as_deref();
                };
                position = parent;
            };
            let document = self.project_atif(
                branch.into_iter().rev(),
                &calls[tip].header.id,
                external,
                AtifMode::Branch,
                limits,
                &mut sizes,
            )?;
            consume_budget(&mut limits.bytes, &document)?;
            limits.rows = limits
                .rows
                .checked_sub(document["steps"].as_array().map_or(0, Vec::len))
                .ok_or(Error::Limit("ATIF projected steps"))?;
            visit(document)?;
        }
        Ok(())
    }

    fn link_replayed_calls(
        &self,
        calls: &[&CompactCall],
        parents: &mut [Option<usize>],
        mut rows: usize,
    ) -> Result<Vec<Option<usize>>> {
        let mut path_keys = HashMap::new();
        let mut pending = Vec::new();
        let mut replies = HashMap::new();
        let mut inferred = vec![None; calls.len()];
        for (index, call) in calls.iter().enumerate() {
            rows = rows
                .checked_sub(call.header.length)
                .ok_or(Error::Limit("ATIF history rows"))?;
            let prefix = self.index_replay_path(&call.header, &mut path_keys, &mut pending)?;
            if call.header.previous_response_id.is_none() {
                // The deepest matching reply is the one followed by the fewest new messages.
                let mut next = call.header.tip.as_deref();
                let parent = loop {
                    let Some(id) = next else { break None };
                    let node = &path_keys[id];
                    if let Some(&earlier) = replies.get(&node.key) {
                        break Some(earlier);
                    }
                    next = node.parent;
                };
                parents[index] = parent;
                inferred[index] = parent;
            }
            if let Some(reply) = call.envelope.outcome.reply()
                && reply
                    .content
                    .iter()
                    .any(|block| !matches!(block, ContentBlock::Reasoning { .. }))
            {
                replies.insert(replay_key(prefix, &reply)?, index);
            }
        }
        Ok(inferred)
    }

    fn index_replay_path<'a>(
        &'a self,
        header: &'a CallHeader,
        indexed: &mut HashMap<&'a str, ReplayNode<'a>>,
        pending: &mut Vec<(&'a str, &'a MessageNode)>,
    ) -> Result<[u8; 32]> {
        let mut next = header.tip.as_deref();
        let mut depth = 0;
        let mut key = [0_u8; 32];
        // An indexed ancestor already has a validated path and its canonical replay key.
        while let Some(id) = next {
            if let Some(node) = indexed.get(id) {
                depth = node.depth;
                key = node.key;
                break;
            }
            if pending.len() >= header.length {
                return Err(Error::Invalid("message path length or cycle"));
            }
            let node = self
                .nodes
                .get(id)
                .ok_or(Error::Invalid("missing message node"))?;
            pending.push((id, node));
            next = node.parent.as_deref();
        }
        if depth.checked_add(pending.len()) != Some(header.length) {
            return Err(Error::Invalid("message path length"));
        }
        for (id, node) in pending.drain(..).rev() {
            key = replay_key(key, node.message.message_view()?.as_ref())?;
            depth += 1;
            indexed.insert(
                id,
                ReplayNode {
                    parent: node.parent.as_deref(),
                    depth,
                    key,
                },
            );
        }
        Ok(key)
    }

    fn project_atif<'a>(
        &self,
        branch: impl IntoIterator<Item = (&'a CompactCall, Option<usize>)>,
        trajectory_id: &str,
        external: Option<&str>,
        mode: AtifMode,
        limits: ReadLimits,
        sizes: &mut ProjectionSizes,
    ) -> Result<Value> {
        let mut remaining = limits.bytes;
        let mut rows = limits.rows;
        let mut project = Projection::default();
        let mut agent = None;
        let mut seen_tools = HashSet::new();
        let mut tool_definitions = Vec::new();
        // The previous call's submitted path and reply. A continuation that resubmits them
        // replays history already projected, so only its new messages are steps.
        let mut previous_call = None;
        for (call, replayed_prefix) in branch {
            rows = rows
                .checked_sub(call.header.length.saturating_add(2))
                .ok_or(Error::Limit("ATIF projected steps"))?;
            consume_cached(&mut remaining, &mut sizes.envelopes, &call.envelope)?;
            let record = &call.envelope;
            agent = record
                .user_agent
                .as_deref()
                .and_then(agent_from_user_agent)
                .or(agent);
            for tool in &record.request.tools {
                if let Some(function) = FunctionDefinition::from_tool(tool)
                    && seen_tools.insert(function)
                {
                    tool_definitions.push(json!({ "type": "function", "function": function }));
                }
            }
            project.update_instructions(&record.request.instructions);
            let path = self.path_suffix(&call.header, replayed_prefix.unwrap_or_default())?;
            let skip = match replayed_prefix {
                Some(_) => 0,
                None => replayed_len(&path, previous_call)?,
            };
            for node in &path[skip..] {
                consume_cached(&mut remaining, &mut sizes.messages, &node.message)?;
                let message = node.message.message_view()?;
                project.message(message.role, &message.content);
            }
            previous_call = Some(call);
            match &record.outcome {
                CallOutcome::Complete { response, reply } => {
                    project.response(reply.as_ref(), response, record, "complete");
                }
                CallOutcome::Interrupted {
                    partial: Some(response),
                    ..
                } => project.response(None, response, record, "interrupted"),
                _ => project.omissions.push(record.id.clone()),
            }
        }
        let manifest = match mode {
            AtifMode::Branch => None,
            AtifMode::Reversible if self.resolved_branch.is_some() => {
                return Err(Error::Invalid(
                    "reversible ATIF requires a complete conversation",
                ));
            }
            AtifMode::Reversible => {
                self.check_row_limit(limits.rows)?;
                consume_budget(&mut remaining, self)?;
                Some(json!({ "version": MANIFEST_VERSION, "conversation": self }))
            }
        };
        let (name, version) = agent.unwrap_or(("unknown", "unknown"));
        let mut agent = json!({ "name": name, "version": version });
        if !tool_definitions.is_empty() {
            agent["tool_definitions"] = Value::Array(tool_definitions);
        }
        project.set_default_model(&mut agent);
        project.ensure_nonempty();
        let mut document = json!({
            "schema_version": ATIF_SCHEMA,
            "session_id": self.key.conversation,
            "trajectory_id": trajectory_id,
            "agent": agent,
            "final_metrics": project.final_metrics(),
            "steps": null,
        });
        document["steps"] = Value::Array(project.steps);
        if let Some(extra) =
            projection_extra(&project.omissions, project.losses, external, manifest)
        {
            document["extra"] = extra;
        }
        Ok(document)
    }
}

struct ReplayNode<'a> {
    parent: Option<&'a str>,
    depth: usize,
    key: [u8; 32],
}

fn projection_extra(
    omitted_calls: &[String],
    omitted_content: usize,
    external: Option<&str>,
    manifest: Option<Value>,
) -> Option<Value> {
    let mut extra = serde_json::Map::new();
    if !omitted_calls.is_empty() {
        extra.insert("omitted_calls".into(), json!(omitted_calls));
    }
    if omitted_content != 0 {
        extra.insert("omitted_content".into(), json!(omitted_content));
    }
    if let Some(id) = external {
        extra.insert("external_parent".into(), json!(id));
    }
    if let Some(manifest) = manifest {
        extra.insert("manifest".into(), manifest);
    }
    (!extra.is_empty()).then(|| json!({ "mpx": extra }))
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Serialize)]
struct FunctionDefinition<'a> {
    name: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    description: Option<&'a str>,
    #[serde(skip_serializing_if = "Value::is_null")]
    parameters: &'a Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    strict: Option<bool>,
}

impl<'a> FunctionDefinition<'a> {
    fn from_tool(tool: &'a Tool) -> Option<Self> {
        let Tool::Function {
            name,
            description,
            parameters,
            strict,
            ..
        } = tool
        else {
            return None;
        };
        Some(Self {
            name,
            description: description.as_deref(),
            parameters,
            strict: *strict,
        })
    }
}

// Agents can move cache hints and reserialize tool JSON when they replay a
// message. Sealed reasoning stays in the export but is not used for matching.
fn replay_key(parent: [u8; 32], message: &Message) -> Result<[u8; 32]> {
    fn comparable(block: &ContentBlock) -> Result<Value> {
        let mut value = serde_json::to_value(block)?;
        let fields = value
            .as_object_mut()
            .ok_or(Error::Invalid("content block shape"))?;
        fields.remove("extra");
        fields.remove("seal");
        match block {
            ContentBlock::ToolCall { arguments, .. } if !arguments.is_text() => {
                if let Ok(parsed) = arguments.value() {
                    fields.insert("arguments".to_owned(), parsed);
                }
            }
            ContentBlock::ToolResult { content, .. } => {
                fields.insert(
                    "content".to_owned(),
                    Value::Array(comparable_blocks(content)?),
                );
            }
            _ => {}
        }
        value.sort_all_objects();
        Ok(value)
    }

    fn comparable_blocks(blocks: &[ContentBlock]) -> Result<Vec<Value>> {
        blocks
            .iter()
            .filter(|block| !matches!(block, ContentBlock::Reasoning { .. }))
            .map(comparable)
            .collect()
    }

    digest_counted(&(parent, message.role, comparable_blocks(&message.content)?))
        .map(|(digest, _)| digest)
}

/// Length of the prefix of `path` that replays the previous call's path and reply.
fn replayed_len(path: &[&MessageNode], previous_call: Option<&CompactCall>) -> Result<usize> {
    let Some(previous_call) = previous_call else {
        return Ok(0);
    };
    let previous = &previous_call.header;
    let replayed = previous.length;
    if path.len() < replayed
        || (replayed > 0 && Some(path[replayed - 1].id.as_str()) != previous.tip.as_deref())
    {
        return Ok(0);
    }
    let Some(node) = path.get(replayed) else {
        return Ok(replayed);
    };
    let outcome = &previous_call.envelope.outcome;
    let previous_reply = outcome.reply().or_else(|| match outcome {
        CallOutcome::Interrupted {
            partial: Some(response),
            ..
        } => Some(Cow::Owned(response.to_message())),
        _ => None,
    });
    Ok(match previous_reply {
        Some(reply) if node.message.message_view()? == reply => replayed + 1,
        _ => replayed,
    })
}

fn consume_budget(remaining: &mut usize, value: &impl Serialize) -> Result<()> {
    if *remaining != usize::MAX {
        *remaining -=
            crate::encoded_size_within(value, *remaining).ok_or(Error::Limit("ATIF bytes"))?;
    }
    Ok(())
}

#[derive(Default)]
struct ProjectionSizes {
    envelopes: HashMap<*const CallRecord, usize>,
    messages: HashMap<*const StoredMessage, usize>,
}

// Values are borrowed from the same immutable snapshot for the lifetime of the cache.
fn consume_cached<T: Serialize>(
    remaining: &mut usize,
    sizes: &mut HashMap<*const T, usize>,
    value: &T,
) -> Result<()> {
    if *remaining == usize::MAX {
        return Ok(());
    }
    let bytes = match sizes.entry(std::ptr::from_ref(value)) {
        Entry::Occupied(entry) => *entry.get(),
        Entry::Vacant(entry) => *entry.insert(
            crate::encoded_size_within(value, *remaining).ok_or(Error::Limit("ATIF bytes"))?,
        ),
    };
    *remaining = remaining
        .checked_sub(bytes)
        .ok_or(Error::Limit("ATIF bytes"))?;
    Ok(())
}

/// Restore the compact manifest in an MPX-generated ATIF document.
///
/// The destination must be authorized by the host. Individual request logs
/// can be restored separately from MPX JSON Lines. Requires a Tokio runtime
/// for decoding and validating the manifest on a blocking worker.
///
/// # Errors
/// Returns an error for an invalid manifest, exceeded limits, a failed read or
/// restore, or an unavailable worker.
pub async fn restore_atif(
    backend: &dyn StoreBackend,
    destination: ConversationKey,
    reader: impl AsyncRead + Unpin,
    limits: ReadLimits,
) -> Result<()> {
    destination.validate()?;
    let runtime = Handle::try_current().map_err(io::Error::other)?;
    let mut data = Vec::new();
    reader
        .take((limits.bytes as u64).saturating_add(1))
        .read_to_end(&mut data)
        .await?;
    if data.len() > limits.bytes {
        return Err(Error::Limit("ATIF document"));
    }
    let conversation = runtime
        .spawn_blocking(move || {
            let mut document: Value = serde_json::from_slice(&data)?;
            if document["schema_version"] != ATIF_SCHEMA {
                return Err(Error::Invalid("ATIF schema version"));
            }
            let manifest = document
                .pointer_mut("/extra/mpx/manifest")
                .ok_or(Error::Invalid("MPX ATIF manifest"))?;
            if manifest["version"] != MANIFEST_VERSION {
                return Err(Error::Invalid("MPX ATIF manifest version"));
            }
            let mut conversation: Conversation =
                serde_json::from_value(manifest["conversation"].take())?;
            conversation.key = destination;
            conversation.validate(limits)?;
            Ok(conversation)
        })
        .await
        .map_err(io::Error::other)??;
    backend.restore(conversation, limits).await
}

#[derive(Default)]
struct Projection<'a> {
    steps: Vec<Value>,
    outstanding: HashMap<String, Vec<(usize, String)>>,
    tool_call_ids: HashSet<String>,
    instructions: &'a [ContentBlock],
    omissions: Vec<String>,
    losses: usize,
}

impl<'history> Projection<'history> {
    fn update_instructions(&mut self, blocks: &'history [ContentBlock]) {
        if !blocks.is_empty() && self.instructions != blocks {
            self.instructions = blocks;
            self.message(Role::System, blocks);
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
                    let local = self.tool_call_id(id.as_str(), calls.len());
                    let args = match arguments.value() {
                        Ok(value @ Value::Object(_)) => value,
                        _ => json!({"input": arguments.as_str()}),
                    };
                    let mut call =
                        json!({"tool_call_id": local, "function_name": name, "arguments": args});
                    if local != id.as_str() {
                        call["extra"]["mpx"]["original_tool_call_id"] = json!(id.as_str());
                    }
                    calls.push(call);
                    self.outstanding
                        .entry(id.as_str().to_owned())
                        .or_default()
                        .push((self.steps.len(), local));
                }
                ContentBlock::ToolResult {
                    call_id,
                    content,
                    is_error,
                    ..
                } => {
                    let mut result = self.observation(content, *is_error);
                    if let Some((index, id)) = self.take_tool_call(call_id.as_str()) {
                        result["source_call_id"] = json!(id);
                        let observation = &mut self.steps[index]["observation"];
                        if let Some(existing) = observation["results"].as_array_mut() {
                            existing.push(result);
                        } else {
                            *observation = json!({"results": [result]});
                        }
                    } else {
                        result["extra"]["mpx"]["original_tool_call_id"] = json!(call_id.as_str());
                        observations.push(result);
                    }
                }
                _ => self.content_part(block, &mut parts),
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

    fn observation(&mut self, blocks: &[ContentBlock], is_error: bool) -> Value {
        let mut parts = Vec::new();
        for block in blocks {
            self.content_part(block, &mut parts);
        }
        let mut result = json!({"content": render_content(parts)});
        if is_error {
            result["extra"]["mpx"]["is_error"] = json!(true);
        }
        result
    }

    fn content_part<'a>(&mut self, block: &'a ContentBlock, parts: &mut Vec<ContentPart<'a>>) {
        let part = match block {
            ContentBlock::Text { text, .. } | ContentBlock::Refusal { text, .. } => {
                Some(ContentPart::Text(Cow::Borrowed(text)))
            }
            ContentBlock::Json { value, .. } => {
                Some(ContentPart::Text(Cow::Owned(value.to_string())))
            }
            ContentBlock::Image { source, .. } => media_part("image", source),
            ContentBlock::Audio { source, .. } => media_part("audio", source),
            _ => None,
        };
        if let Some(part) = part {
            parts.push(part);
        } else {
            self.losses += 1;
        }
    }

    fn take_tool_call(&mut self, id: &str) -> Option<(usize, String)> {
        let calls = self.outstanding.get_mut(id)?;
        let (latest, earlier) = calls.split_last()?;
        let ambiguous = earlier.last().is_some_and(|call| call.0 == latest.0);
        if latest.0 >= self.steps.len() || ambiguous {
            return None;
        }
        calls.pop()
    }

    fn response(
        &mut self,
        reply: Option<&Message>,
        response: &ModelResponse,
        record: &CallRecord,
        outcome: &str,
    ) {
        let blocks = reply.map_or(response.content.as_slice(), |message| {
            message.content.as_slice()
        });
        let index = self.message(Role::Assistant, blocks).unwrap_or_else(|| {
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
        if let Some(metrics) = response_metrics(response, record) {
            step["metrics"] = metrics;
        }
        step["llm_call_count"] = json!(1);
        step["extra"]["mpx"]["call_id"] = json!(record.id);
        if outcome != "complete" {
            step["extra"]["mpx"]["outcome"] = json!(outcome);
        }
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

    fn ensure_nonempty(&mut self) {
        if self.steps.is_empty() {
            self.message(
                Role::System,
                &[ContentBlock::text("No message content was captured.")],
            );
        }
    }

    fn final_metrics(&self) -> Value {
        let mut metrics = json!({"total_steps": self.steps.len()});
        let measured_steps: Vec<_> = self
            .steps
            .iter()
            .filter(|step| step.get("llm_call_count").is_some())
            .collect();
        if measured_steps.is_empty() || !self.omissions.is_empty() {
            return metrics;
        }
        for (step_key, total_key) in [
            ("prompt_tokens", "total_prompt_tokens"),
            ("completion_tokens", "total_completion_tokens"),
            ("cached_tokens", "total_cached_tokens"),
        ] {
            if let Some(total) = measured_steps.iter().try_fold(0_u64, |sum, step| {
                sum.checked_add(step["metrics"][step_key].as_u64()?)
            }) {
                metrics[total_key] = json!(total);
            }
        }
        metrics
    }
}

fn response_metrics(response: &ModelResponse, record: &CallRecord) -> Option<Value> {
    let usage = &response.usage;
    if *usage == Usage::default() {
        return None;
    }
    let mut metrics = json!({
        "prompt_tokens": usage.prompt_tokens(),
        "completion_tokens": usage.output_tokens,
    });
    if let Some(cached) = usage.cached_input_tokens {
        metrics["cached_tokens"] = json!(cached);
    }
    if !usage.cache_writes.is_empty() {
        metrics["extra"]["cache_write_input_tokens"] = json!(usage.cache_creation_input());
    }
    if let Some(reasoning) = usage.reasoning_tokens {
        metrics["extra"]["reasoning_output_tokens"] = json!(reasoning);
    }
    if let Some(tokens) = &record.tokens {
        if !tokens.prompt_ids.is_empty()
            && u64::try_from(tokens.prompt_ids.len()).ok() == Some(usage.prompt_tokens())
        {
            metrics["prompt_token_ids"] = json!(tokens.prompt_ids);
        }
        if !tokens.sampled_ids.is_empty()
            && u64::try_from(tokens.sampled_ids.len()).ok() == usage.output_tokens
        {
            metrics["completion_token_ids"] = json!(tokens.sampled_ids);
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
    Some(metrics)
}

enum ContentPart<'a> {
    Text(Cow<'a, str>),
    Media(Value),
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

fn media_part<'a>(kind: &str, source: &'a MediaSource) -> Option<ContentPart<'a>> {
    let MediaSource::Url { url, .. } = source else {
        return None;
    };
    if !url.contains("://") {
        return None;
    }
    let media_type = source
        .effective_media_type()?
        .split(';')
        .next()?
        .trim()
        .to_ascii_lowercase();
    // Use Harbor's canonical MIME types for audio aliases.
    let media_type = match (kind, media_type.as_str()) {
        ("image", "image/jpeg" | "image/png" | "image/gif" | "image/webp")
        | (
            "audio",
            "audio/wav" | "audio/mpeg" | "audio/mp4" | "audio/aac" | "audio/ogg" | "audio/flac"
            | "audio/webm" | "audio/aiff",
        ) => media_type.as_str(),
        ("audio", "audio/mp3" | "audio/mpga" | "audio/x-mpeg") => "audio/mpeg",
        ("audio", "audio/x-wav" | "audio/wave" | "audio/vnd.wave") => "audio/wav",
        ("audio", "audio/x-m4a" | "audio/m4a") => "audio/mp4",
        ("audio", "audio/x-aac") => "audio/aac",
        ("audio", "audio/x-flac") => "audio/flac",
        ("audio", "audio/x-aiff") => "audio/aiff",
        _ => return None,
    };
    Some(ContentPart::Media(json!({
        "type": kind, "source": {"path": url, "media_type": media_type},
    })))
}
