use std::{borrow::Cow, collections::HashMap, io::Read};

use mpx_protocol::{ContentBlock, Message, ModelResponse, Role};
use serde_json::{Value, json};

use crate::{
    CallOutcome, CallTokens, Conversation, ConversationKey, Error, MessageNode, ReadLimits, Result,
    StoreBackend,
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
    /// # Errors
    /// Returns an error for an invalid branch or an exceeded limit.
    pub fn atif_with_limits(
        &self,
        call_id: &str,
        mode: AtifMode,
        limits: ReadLimits,
    ) -> Result<Value> {
        let (branch, external) = self.branch(call_id)?;
        let mut remaining = limits.bytes;
        let mut rows = limits.rows;
        let mut project = Projection::default();
        // The previous call's submitted path and reply. A continuation that resubmits them
        // replays history already projected, so only its new messages are steps.
        let mut previous_path: Vec<&str> = Vec::new();
        let mut previous_reply: Option<Message> = None;
        for call in branch {
            rows = rows
                .checked_sub(call.header.length.saturating_add(2))
                .ok_or(Error::Limit("ATIF projected steps"))?;
            consume_budget(&mut remaining, &call.envelope)?;
            let record = &call.envelope;
            if !record.request.instructions.is_empty()
                && project.instructions != record.request.instructions
            {
                project
                    .instructions
                    .clone_from(&record.request.instructions);
                project.message(Role::System, &record.request.instructions);
            }
            let path = self.path(&call.header)?;
            let replayed = replayed_len(&path, &previous_path, previous_reply.as_ref())?;
            for node in &path[replayed..] {
                consume_budget(&mut remaining, &node.message)?;
                let message = node.message.message()?;
                project.message(message.role, &message.content);
            }
            previous_path = path.iter().map(|node| node.id.as_str()).collect();
            let replay = match &record.outcome {
                CallOutcome::Complete { response, reply } => {
                    Some((reply.as_ref(), response, "complete"))
                }
                CallOutcome::Interrupted {
                    partial: Some(response),
                    ..
                } => Some((None, response, "interrupted")),
                _ => None,
            };
            previous_reply = record
                .outcome
                .reply()
                .map(Cow::into_owned)
                .or_else(|| replay.map(|(_, response, _)| response.to_message()));
            if let Some((reply, response, label)) = replay {
                project.response(reply, response, record.tokens.as_ref(), &record.id, label);
            } else {
                project.omissions.push(record.id.clone());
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
        let mut extra =
            json!({ "omitted_calls": project.omissions, "omitted_content": project.losses });
        if let Some(id) = external {
            extra["external_parent"] = json!(id);
        }
        if let Some(manifest) = manifest {
            extra["manifest"] = manifest;
        }
        let document = json!({
            "schema_version": ATIF_SCHEMA,
            "session_id": self.key.conversation,
            "agent": { "name": "mpx", "version": env!("CARGO_PKG_VERSION") },
            "steps": project.steps,
            "extra": { "mpx": extra }
        });
        if crate::encoded_size(&document)? > limits.bytes {
            return Err(Error::Limit("ATIF bytes"));
        }
        Ok(document)
    }
}

/// Length of the prefix of `path` that replays the previous call's path and reply.
fn replayed_len(
    path: &[&MessageNode],
    previous_path: &[&str],
    previous_reply: Option<&Message>,
) -> Result<usize> {
    if path.len() < previous_path.len()
        || !path
            .iter()
            .zip(previous_path)
            .all(|(node, id)| node.id == *id)
    {
        return Ok(0);
    }
    let replayed = previous_path.len();
    Ok(match (previous_reply, path.get(replayed)) {
        (Some(reply), Some(node)) if node.message.message()? == *reply => replayed + 1,
        _ => replayed,
    })
}

fn consume_budget(remaining: &mut usize, value: &impl serde::Serialize) -> Result<()> {
    *remaining -=
        crate::encoded_size_within(value, *remaining).ok_or(Error::Limit("ATIF bytes"))?;
    Ok(())
}

/// Restore the compact manifest in an MPX-generated ATIF document.
///
/// The destination must be authorized by the host. Individual request logs
/// can be restored separately from MPX JSON Lines.
///
/// # Errors
/// Returns an error for an invalid manifest, exceeded limits, or a failed restore.
pub async fn restore_atif(
    backend: &dyn StoreBackend,
    destination: ConversationKey,
    reader: impl Read,
    limits: ReadLimits,
) -> Result<()> {
    destination.validate()?;
    let mut data = Vec::new();
    reader
        .take((limits.bytes as u64).saturating_add(1))
        .read_to_end(&mut data)?;
    if data.len() > limits.bytes {
        return Err(Error::Limit("ATIF document"));
    }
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
    let mut conversation: Conversation = serde_json::from_value(manifest["conversation"].take())?;
    conversation.key = destination;
    conversation.validate(limits)?;
    backend.restore(conversation, limits).await
}

#[derive(Default)]
struct Projection {
    steps: Vec<Value>,
    outstanding: HashMap<String, Vec<(usize, String)>>,
    instructions: Vec<ContentBlock>,
    omissions: Vec<String>,
    losses: usize,
}

impl Projection {
    fn message(&mut self, role: Role, blocks: &[ContentBlock]) -> Option<usize> {
        let source = match role {
            Role::Assistant => "agent",
            Role::System | Role::Developer => "system",
            _ => "user",
        };
        let mut text = Vec::new();
        let mut calls = Vec::new();
        let mut reasoning = Vec::new();
        for block in blocks {
            match block {
                ContentBlock::Text { text: content, .. }
                | ContentBlock::Refusal { text: content, .. } => text.push(content.as_str()),
                ContentBlock::Reasoning { text, summary, .. } if source == "agent" => {
                    reasoning.extend(std::iter::once(text).chain(summary));
                }
                ContentBlock::ToolCall {
                    id,
                    name,
                    arguments,
                    ..
                } if source == "agent" => {
                    let local = format!("mpx-{}-{}", self.steps.len() + 1, calls.len() + 1);
                    let args = match arguments.value() {
                        Ok(value @ Value::Object(_)) => value,
                        _ => json!({"input": arguments.as_str()}),
                    };
                    calls.push(
                        json!({"tool_call_id": local, "function_name": name, "arguments": args}),
                    );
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
                    let (result, losses) = observation_text(content);
                    self.losses += losses;
                    if let Some((index, id)) = self.take_tool_call(call_id.as_str()) {
                        let result = json!({
                            "source_call_id": id,
                            "content": result,
                            "extra": {"mpx": {"is_error": is_error}},
                        });
                        let step = &mut self.steps[index];
                        let observation = &mut step["observation"];
                        if let Some(existing) = observation["results"].as_array_mut() {
                            existing.push(result);
                        } else {
                            *observation = json!({"results": [result]});
                        }
                    } else {
                        self.losses += 1;
                    }
                }
                _ => self.losses += 1,
            }
        }
        if text.is_empty() && calls.is_empty() && reasoning.is_empty() {
            return None;
        }
        let index = self.steps.len();
        let mut step = json!({"step_id": index + 1, "source": source, "message": text.join("\n")});
        if !calls.is_empty() {
            step["tool_calls"] = json!(calls);
        }
        if !reasoning.is_empty() {
            let lines: Vec<_> = reasoning.iter().map(|line| line.as_str()).collect();
            step["reasoning_content"] = json!(lines.join("\n"));
        }
        self.steps.push(step);
        Some(index)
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
        tokens: Option<&CallTokens>,
        id: &str,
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
        let usage = &response.usage;
        let mut metrics = json!({
            "prompt_tokens": usage.prompt_tokens(),
            "completion_tokens": usage.output_tokens,
        });
        if let Some(cached) = usage.cached_input_tokens {
            metrics["cached_tokens"] = json!(cached);
        }
        if let Some(tokens) = tokens {
            if u64::try_from(tokens.prompt_ids.len()).ok() == Some(usage.prompt_tokens()) {
                metrics["prompt_token_ids"] = json!(tokens.prompt_ids);
            }
            if u64::try_from(tokens.sampled_ids.len()).ok() == Some(usage.output_tokens) {
                metrics["completion_token_ids"] = json!(tokens.sampled_ids);
            }
        }
        step["metrics"] = metrics;
        step["extra"] = json!({"mpx": {"call_id": id, "outcome": outcome}});
    }
}

fn observation_text(blocks: &[ContentBlock]) -> (String, usize) {
    let mut parts = Vec::new();
    let mut losses = 0;
    for block in blocks {
        match block {
            ContentBlock::Text { text, .. } => parts.push(text.clone()),
            ContentBlock::Json { value, .. } => parts.push(value.to_string()),
            _ => losses += 1,
        }
    }
    (parts.join("\n"), losses)
}
