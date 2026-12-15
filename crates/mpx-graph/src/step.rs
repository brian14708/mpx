//! Consolidated steps and projection from resolved calls.

use std::collections::{HashMap, HashSet};

use bon::Builder;
use mpx_model::{
    Block, Citation, EnumToken, Extensions, Message, Protocol, Role, StopReason, Usage,
};
use serde::{Deserialize, Serialize};

use crate::{
    Action, CallOutcome, Compaction, Locator, ThreadCall, agents::command_failed,
    annotation::Annotations,
};

mod prompt;
use prompt::{PreviousPrompts, Prompt};

// Both developer and request-only instructions project as system steps.
// Preserve those distinctions when comparing or exporting their histories.
fn instruction_context(role: &str, request_only: bool) -> Extensions {
    let mut fields = serde_json::Map::new();
    if role != Role::System.as_str() {
        fields.insert("role".into(), role.into());
    }
    if request_only {
        fields.insert("request_only".into(), true.into());
    }
    Extensions::new().with_namespace("mpx.context", fields)
}

/// Origin role of a consolidated [`Step`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepSource {
    /// System instruction or compaction boundary.
    System,
    /// User turn.
    User,
    /// Assistant / model inference turn.
    Agent,
}

/// Interleaved content item inside a consolidated [`Step`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StepPart {
    /// A normalized content block (text, reasoning, JSON, media, refusal, or native).
    Block(Block),
    /// Positional marker referencing [`Action::action_id`] in [`Step::actions`].
    ActionRef {
        /// Identifier of the colocated action.
        action_id: String,
    },
}

/// One consolidated turn in a thread, linking interleaved content and colocated
/// actions back to MPX's boundary evidence.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Builder, Serialize, Deserialize)]
pub struct Step {
    /// 1-based contiguous step index within the projected thread.
    pub step_id: usize,
    /// Captured model call ID that produced or observed this step, when known.
    #[builder(into)]
    pub call_id: Option<String>,
    /// Verified native turn/interaction identifier, when resolved from headers or telemetry.
    #[builder(into)]
    pub turn_id: Option<String>,
    /// Turn source role.
    pub source: StepSource,
    /// Model identifier for agent turns, when known.
    #[builder(into)]
    pub model: Option<String>,
    /// Step start timestamp in Unix nanoseconds, when known.
    pub start_time_ns: Option<u64>,
    /// Step end timestamp in Unix nanoseconds, when known.
    pub end_time_ns: Option<u64>,
    /// Context replacement, present only on a compaction step.
    pub compaction: Option<Box<StepCompaction>>,
    /// Interleaved content blocks and positional action markers.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub content: Vec<StepPart>,
    /// Colocated tool actions invoked during this step.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub actions: Vec<Action>,
    /// Citations attached to this step.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub citations: Vec<Citation>,
    /// Normalized stop reason for agent turns, when observed.
    pub stop_reason: Option<EnumToken<StopReason>>,
    /// API failure reported for a failed or interrupted attempt.
    pub error: Option<Box<mpx_model::ApiError>>,
    /// Token usage for agent turns, when observed.
    pub usage: Option<Usage>,
    /// Namespaced step metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// What the client carried forward when it compacted the thread.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepCompaction {
    /// Locations in the original calls that establish the compaction.
    pub boundary: Compaction,
    /// Readable handoff text, when available.
    pub summary: Option<String>,
    /// Earlier user and system steps reused in the replacement, in input order.
    /// Each original occurrence can be matched once per reset. A client may
    /// bundle an earlier system instruction with fresh blocks in one message.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub replayed_step_ids: Vec<usize>,
}

#[derive(Default)]
struct ActionRegistry {
    used_ids: HashSet<String>,
    by_raw_id: HashMap<String, (usize, usize)>,
}

impl ActionRegistry {
    fn allocate(&mut self, raw_id: &str, step_id: usize, position: usize) -> String {
        let mut id = raw_id.to_owned();
        if id.is_empty() || !self.used_ids.insert(id.clone()) {
            id = format!("mpx-{step_id}-{}", position + 1);
            while !self.used_ids.insert(id.clone()) {
                id.push('-');
            }
        }
        id
    }

    fn register(&mut self, raw_id: &str, step_idx: usize, act_idx: usize) {
        self.by_raw_id
            .insert(raw_id.to_owned(), (step_idx, act_idx));
    }

    fn resolve_latest(&self, raw_id: &str) -> Option<(usize, usize)> {
        self.by_raw_id.get(raw_id).copied()
    }
}

/// Project a resolved history in capture order. Each context window has its
/// own outstanding actions and prompt occurrences. Step IDs span all windows.
pub(crate) fn project_steps(calls: &[ThreadCall<'_>], annotations: &Annotations) -> Vec<Step> {
    let mut projection = Projection::default();
    for &call in calls {
        let start = projection.steps.len();
        projection.input(call);
        // Failed and interrupted attempts retain a step and its annotations
        // without manufacturing an assistant message in the replay history.
        let blocks = call
            .envelope()
            .outcome
            .observed_blocks()
            .unwrap_or_default();
        projection.assistant(blocks.iter().enumerate(), call, None);
        annotations.apply(call.id(), &mut projection.steps[start..]);
    }
    projection.steps
}

#[derive(Default)]
struct Projection<'a> {
    steps: Vec<Step>,
    actions: ActionRegistry,
    prompts: Vec<(Prompt<'a>, usize)>,
}

impl<'a> Projection<'a> {
    fn input(&mut self, call: ThreadCall<'a>) {
        let mut input = call.input().peekable();
        if let Some(boundary) = call.compaction()
            && let Locator::Input { message, block, .. } = boundary.marker
        {
            let mut previous = if call.resets_context() {
                // Keep allocated IDs unique across the trajectory, but don't let a
                // result in the new context complete an action in the old one.
                self.actions.by_raw_id.clear();
                Some(PreviousPrompts::take(&mut self.prompts))
            } else {
                // An explicit continuation can submit new input before its checkpoint.
                while let Some((index, msg)) =
                    input.next_if(|(index, msg)| *index < message && !msg.is_request_instruction())
                {
                    self.submit(call, index, msg, None);
                }
                None
            };

            let marker = self.steps.len();
            self.steps.push(
                Step::builder()
                    .step_id(marker + 1)
                    .call_id(call.id())
                    .source(StepSource::System)
                    .build(),
            );
            let mut compaction = StepCompaction {
                boundary: boundary.clone(),
                summary: call.compaction_summary().map(str::to_owned),
                replayed_step_ids: Vec::new(),
            };
            while let Some((index, msg)) = input.next_if(|(index, msg)| {
                *index <= boundary.context_end && !msg.is_request_instruction()
            }) {
                if index == message {
                    self.submit(call, index, msg, block);
                } else if let Some(previous) = &mut previous
                    && let Some(prompt) = Prompt::new(msg)
                {
                    self.replace_prompt(prompt, previous, &mut compaction.replayed_step_ids);
                } else {
                    self.submit(call, index, msg, None);
                }
            }
            self.steps[marker].compaction = Some(Box::new(compaction));
        }
        for (index, message) in input {
            self.submit(call, index, message, None);
        }
    }

    fn submit(
        &mut self,
        call: ThreadCall<'a>,
        index: usize,
        message: &'a Message,
        summary_block: Option<usize>,
    ) {
        // A provider can put its checkpoint alongside ordinary content.
        let blocks = message
            .content
            .iter()
            .enumerate()
            .filter(|(i, _)| Some(*i) != summary_block);
        if summary_block.is_some() && message.content.len() == 1 {
            return;
        }
        let step_id = self.steps.len() + 1;
        if summary_block.is_none()
            && let Some(prompt) = Prompt::new(message)
        {
            self.push_prompt(prompt);
            return;
        }
        match message.role.value() {
            Some(Role::Assistant) => self.assistant(blocks, call, Some(index)),
            Some(Role::System) => self.steps.push(
                Step::builder()
                    .step_id(step_id)
                    .source(StepSource::System)
                    .extensions(instruction_context(
                        message.role.text(),
                        message.is_request_instruction(),
                    ))
                    .content(
                        blocks
                            .map(|(_, block)| StepPart::Block(block.clone()))
                            .collect(),
                    )
                    .build(),
            ),
            role => {
                // Both tool and user messages can contain results for an earlier action.
                let (content, actions) =
                    self.fold_tool_results(blocks, call, index, message.protocol);
                if content.is_empty() && actions.is_empty() {
                    return;
                }
                let source = if role == Some(&Role::Tool) {
                    StepSource::System
                } else {
                    StepSource::User
                };
                self.steps.push(
                    Step::builder()
                        .step_id(step_id)
                        .source(source)
                        .content(content)
                        .actions(actions)
                        .build(),
                );
            }
        }
    }

    fn assistant<'b>(
        &mut self,
        blocks: impl Iterator<Item = (usize, &'b Block)>,
        call: ThreadCall<'a>,
        input_message: Option<usize>,
    ) {
        let step_idx = self.steps.len();
        let step_id = step_idx + 1;
        let reply = input_message.is_none().then_some(call);
        let response = reply.and_then(|c| c.envelope().outcome.observed_response());
        let (stop_reason, error) = match reply.map(|c| &c.envelope().outcome) {
            Some(CallOutcome::Error { error }) => (None, Some(error)),
            Some(CallOutcome::Interrupted { error, .. }) => {
                (Some(StopReason::Incomplete.into()), error.as_ref())
            }
            _ => (response.map(|r| r.stop_reason.clone()), None),
        };
        let model = response
            .map(|r| r.model.as_str())
            .filter(|m| !m.is_empty())
            .or_else(|| {
                reply
                    .map(|c| c.envelope().request.model.as_str())
                    .filter(|m| !m.is_empty())
            });

        let mut content = Vec::with_capacity(blocks.size_hint().0);
        let mut actions = Vec::new();
        for (block_idx, block) in blocks {
            if block.is_empty_responses_reasoning_text() {
                continue;
            }
            if let Block::ToolCall(mpx_model::ToolCallBlock {
                id,
                name,
                arguments,
                executor,
                ..
            }) = block
            {
                let act_idx = actions.len();
                let action_id = self.actions.allocate(id.as_str(), step_id, act_idx);
                actions.push(
                    Action::builder()
                        .action_id(action_id.clone())
                        .executor(*executor)
                        .name(name.clone())
                        .arguments(arguments.clone())
                        .call_locator(input_message.map_or_else(
                            || Locator::Reply {
                                call: call.id().to_owned(),
                                block: Some(block_idx),
                            },
                            |message| Locator::Input {
                                call: call.id().to_owned(),
                                message,
                                block: Some(block_idx),
                            },
                        ))
                        .build(),
                );
                self.actions.register(id.as_str(), step_idx, act_idx);
                content.push(StepPart::ActionRef { action_id });
            } else {
                content.push(StepPart::Block(block.clone()));
            }
        }

        self.steps.push(
            Step::builder()
                .step_id(step_id)
                .maybe_call_id(reply.map(ThreadCall::id))
                .source(StepSource::Agent)
                .maybe_model(model)
                .content(content)
                .actions(actions)
                .citations(response.map_or_else(Vec::new, |r| r.citations.clone()))
                .maybe_stop_reason(stop_reason)
                .maybe_error(error.cloned().map(Box::new))
                .maybe_usage(response.map(|r| r.usage.clone()))
                .build(),
        );
    }

    fn fold_tool_results<'b>(
        &mut self,
        blocks: impl Iterator<Item = (usize, &'b Block)>,
        call: ThreadCall<'a>,
        message_index: usize,
        protocol: Option<Protocol>,
    ) -> (Vec<StepPart>, Vec<Action>) {
        let record = call.envelope();
        let protocol = protocol.or(record.request.protocol);
        let mut remaining = Vec::new();
        let mut unmatched_actions = Vec::new();
        for (index, block) in blocks {
            if let Block::ToolResult(mpx_model::ToolResultBlock {
                call_id,
                name,
                output,
                status,
                ..
            }) = block
            {
                let locator = Locator::Input {
                    call: call.id().to_owned(),
                    message: message_index,
                    block: Some(index),
                };
                let origin = self.actions.resolve_latest(call_id.as_str());
                let tool = origin.map_or_else(
                    || name.as_deref().unwrap_or("observation"),
                    |(step, action)| self.steps[step].actions[action].name.local.as_str(),
                );
                let errored = status.error_flag().max(command_failed(
                    record,
                    protocol,
                    tool,
                    output.blocks(),
                ));
                if let Some((step_idx, act_idx)) = origin {
                    let action = &mut self.steps[step_idx].actions[act_idx];
                    if action.result_locator.is_none() {
                        action.result_locator = Some(locator);
                    }
                    action.results.push(output.clone());
                    action.errored = action.errored.max(errored);
                } else {
                    let action_id = self.actions.allocate(
                        call_id.as_str(),
                        self.steps.len() + 1,
                        unmatched_actions.len(),
                    );
                    unmatched_actions.push(
                        Action::builder()
                            .action_id(action_id.clone())
                            .name(tool)
                            .results(vec![output.clone()])
                            .result_locator(locator)
                            .maybe_errored(errored)
                            .build(),
                    );
                    remaining.push(StepPart::ActionRef { action_id });
                }
                continue;
            }
            remaining.push(StepPart::Block(block.clone()));
        }
        (remaining, unmatched_actions)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CallOutcome, CallRecord, MessageGraph};
    use mpx_model::{ModelRequest, ModelResponse, ToolExecutor, ToolResultBlock};

    #[test]
    fn tool_results_join_their_action_without_displacing_text() {
        let prompt = Message::user("Run tests");
        let reply = ModelResponse::builder()
            .content([
                Block::text("Running pytest."),
                Block::tool_call("call_1", "Bash", r#"{"command":"pytest"}"#),
            ])
            .build();
        let result = Message::new(
            Role::Tool,
            [Block::ToolResult(ToolResultBlock::success(
                "call_1", "1 passed",
            ))],
        );
        let follow_up = [prompt.clone(), reply.to_message(), result];
        let first = CallRecord::builder()
            .id("c1")
            .sequence(1)
            .request(ModelRequest::new("test", [prompt]))
            .outcome(CallOutcome::complete(reply))
            .build();
        let second = CallRecord::builder()
            .id("c2")
            .sequence(2)
            .request(ModelRequest::new("test", follow_up))
            .outcome(CallOutcome::complete(
                ModelResponse::builder()
                    .content([Block::text("Done")])
                    .build(),
            ))
            .build();

        let graph = MessageGraph::from_calls("session", [first, second]).unwrap();
        let steps = graph.thread("c2").unwrap().steps();
        assert_eq!(steps.len(), 3);
        assert_eq!(
            steps[1].content,
            [
                StepPart::Block(Block::text("Running pytest.")),
                StepPart::ActionRef {
                    action_id: "call_1".into()
                }
            ]
        );
        let [action] = steps[1].actions.as_slice() else {
            panic!("expected one tool action")
        };
        assert_eq!(action.action_id, "call_1");
        assert_eq!(action.name, mpx_model::ToolName::new("Bash"));
        assert_eq!(action.executor, ToolExecutor::Client);
        assert_eq!(action.errored, Some(false));
        assert_eq!(action.results, [mpx_model::ToolOutput::text("1 passed")]);
        assert_eq!(
            action.call_locator,
            Some(Locator::Reply {
                call: "c1".into(),
                block: Some(1)
            })
        );
        assert_eq!(
            action.result_locator,
            Some(Locator::Input {
                call: "c2".into(),
                message: 2,
                block: Some(0)
            })
        );
    }
}
