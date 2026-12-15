//! Consolidated steps and projection from resolved calls.

use std::collections::{HashMap, HashSet};

use bon::Builder;
use mpx_protocol::{
    Citation, ContentBlock, EnumToken, Extensions, Message, Protocol, Role, StopReason, Usage,
};
use serde::{Deserialize, Serialize};

use crate::{Action, CallOutcome, Compaction, Locator, ThreadCall, agents::command_failed};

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
    Block(ContentBlock),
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
    /// Context compaction boundary associated with this step, if any.
    pub compaction: Option<Compaction>,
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
    /// Token usage for agent turns, when observed.
    pub usage: Option<Usage>,
    /// Namespaced step metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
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

/// Projects a thread's resolved call history into contiguous consolidated
/// [`Step`]s with colocated [`Action`]s.
///
/// Tool results from subsequent `Role::Tool` or `Role::User` messages are joined
/// onto the originating agent step's [`Action`] by `call_id`. Messages that
/// contain only already-joined tool results are folded into those actions rather
/// than emitted as empty user steps.
#[must_use]
pub(crate) fn project_steps(
    calls: &[ThreadCall<'_>],
    annotations: &crate::annotation::Annotations,
) -> Vec<Step> {
    let mut steps: Vec<Step> = Vec::new();
    let mut registry = ActionRegistry::default();
    for &call in calls {
        let from = steps.len();
        let mut submitted = call
            .projected_input(call.submitted_from)
            .expect("validated submitted suffix")
            .peekable();
        let summary = if let Some(compaction) = call.compaction
            && let Locator::Input { message, block, .. } = compaction.summary
        {
            if call.record().previous_response().is_some() {
                // A stateful request can submit new input before the checkpoint.
                while let Some((index, node)) = submitted.next_if(|(index, node)| {
                    *index < message && !node.message.is_request_instruction()
                }) {
                    project_submitted(
                        &node.message,
                        (call, index),
                        None,
                        &mut steps,
                        &mut registry,
                    );
                }
            } else {
                registry.by_raw_id.clear();
            }
            steps.push(
                Step::builder()
                    .step_id(steps.len() + 1)
                    .call_id(call.id)
                    .source(StepSource::System)
                    .compaction(compaction.clone())
                    .build(),
            );
            block.map(|block| (message, block))
        } else {
            None
        };
        for (message, node) in submitted {
            let summary_block = summary
                .filter(|&(summary_message, _)| summary_message == message)
                .map(|(_, block)| block);
            project_submitted(
                &node.message,
                (call, message),
                summary_block,
                &mut steps,
                &mut registry,
            );
        }
        if let Some(reply) = call.record().outcome.observed_reply() {
            let step = project_assistant_step(
                steps.len(),
                reply.content.iter().enumerate(),
                Some(call),
                &mut registry,
            );
            steps.push(step);
        }
        annotations.apply(call.id, &mut steps[from..]);
    }
    steps
}

fn project_submitted(
    message: &Message,
    input: (ThreadCall<'_>, usize),
    summary_block: Option<usize>,
    steps: &mut Vec<Step>,
    registry: &mut ActionRegistry,
) {
    let mut blocks = message
        .content
        .iter()
        .enumerate()
        .filter(|(index, _)| Some(*index) != summary_block)
        .peekable();
    if summary_block.is_some() && blocks.peek().is_none() {
        return;
    }
    match message.role.value().copied() {
        Some(Role::Assistant) => {
            let step = project_assistant_step(steps.len(), blocks, None, registry);
            steps.push(step);
        }
        Some(Role::System) => {
            steps.push(
                Step::builder()
                    .step_id(steps.len() + 1)
                    .source(StepSource::System)
                    .content(
                        blocks
                            .map(|(_, block)| StepPart::Block(block.clone()))
                            .collect(),
                    )
                    .build(),
            );
        }
        role => {
            // Both `Role::Tool` (OpenAI) and `Role::User` (Anthropic/Gemini)
            // can carry tool results; fold matched results onto their origin action.
            let fallback_source = if role == Some(Role::Tool) {
                StepSource::System
            } else {
                StepSource::User
            };
            let (remaining, unmatched_actions) = fold_tool_results(
                blocks,
                input,
                message.protocol,
                steps.len() + 1,
                steps,
                registry,
            );
            if !remaining.is_empty() || !unmatched_actions.is_empty() {
                steps.push(
                    Step::builder()
                        .step_id(steps.len() + 1)
                        .source(fallback_source)
                        .content(remaining)
                        .actions(unmatched_actions)
                        .build(),
                );
            }
        }
    }
}

fn project_assistant_step<'a>(
    step_idx: usize,
    blocks: impl Iterator<Item = (usize, &'a ContentBlock)>,
    call: Option<ThreadCall<'_>>,
    registry: &mut ActionRegistry,
) -> Step {
    let step_id = step_idx + 1;
    let call_id = call.map(|c| c.id.to_owned());
    let response = call.and_then(|c| match &c.record().outcome {
        CallOutcome::Complete { response, .. } => Some(response),
        CallOutcome::Interrupted {
            partial: Some(partial),
            ..
        } => Some(partial),
        _ => None,
    });

    let mut content = Vec::with_capacity(blocks.size_hint().0);
    let mut actions = Vec::new();
    for (block_idx, block) in blocks {
        if let ContentBlock::ToolCall {
            id,
            name,
            arguments,
            executor,
            ..
        } = block
        {
            let act_idx = actions.len();
            let action_id = registry.allocate(id.as_str(), step_id, act_idx);
            actions.push(
                Action::builder()
                    .action_id(action_id.clone())
                    .executor(*executor)
                    .name(name.clone())
                    .arguments(arguments.clone())
                    .maybe_call_locator(call_id.as_ref().map(|cid| Locator::Reply {
                        call: cid.clone(),
                        block: Some(block_idx),
                    }))
                    .build(),
            );
            registry.register(id.as_str(), step_idx, act_idx);
            content.push(StepPart::ActionRef { action_id });
        } else {
            content.push(StepPart::Block(block.clone()));
        }
    }

    Step::builder()
        .step_id(step_id)
        .maybe_call_id(call_id)
        .source(StepSource::Agent)
        .maybe_model(response.and_then(|r| (!r.model.is_empty()).then(|| r.model.clone())))
        .content(content)
        .actions(actions)
        .citations(response.map_or_else(Vec::new, |r| r.citations.clone()))
        .maybe_stop_reason(response.map(|r| r.stop_reason.clone()))
        .maybe_usage(response.map(|r| r.usage.clone()))
        .build()
}

fn fold_tool_results<'a>(
    blocks: impl Iterator<Item = (usize, &'a ContentBlock)>,
    (call, message_index): (ThreadCall<'_>, usize),
    protocol: Option<Protocol>,
    next_step_id: usize,
    steps: &mut [Step],
    registry: &mut ActionRegistry,
) -> (Vec<StepPart>, Vec<Action>) {
    let record = call.record();
    let protocol = protocol.or(record.request.protocol);
    let mut remaining = Vec::new();
    let mut unmatched_actions = Vec::new();
    for (index, block) in blocks {
        if let ContentBlock::ToolResult {
            call_id,
            name,
            content,
            is_error,
            ..
        } = block
        {
            let locator = Locator::Input {
                call: call.id.to_owned(),
                message: message_index,
                block: Some(index),
            };
            let origin = registry.resolve_latest(call_id.as_str());
            let tool = origin.map_or_else(
                || name.as_deref().unwrap_or("observation"),
                |(step, action)| steps[step].actions[action].name.as_str(),
            );
            let errored = (*is_error).max(command_failed(record, protocol, tool, content));
            if let Some((step_idx, act_idx)) = origin {
                let action = &mut steps[step_idx].actions[act_idx];
                if action.result_locator.is_none() {
                    action.result_locator = Some(locator);
                }
                action.output.extend(content.iter().cloned());
                action.errored = action.errored.max(errored);
            } else {
                let action_id =
                    registry.allocate(call_id.as_str(), next_step_id, unmatched_actions.len());
                unmatched_actions.push(
                    Action::builder()
                        .action_id(action_id.clone())
                        .name(tool)
                        .output(content.clone())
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

#[cfg(test)]
mod tests {

    use mpx_protocol::{ContentBlock, Message, ModelRequest, ModelResponse, Role, ToolExecutor};

    use super::*;
    use crate::{CallOutcome, CallRecord, MessageGraph};

    #[test]
    fn thread_steps_colocate_tool_calls_and_results_with_interleaved_markers() {
        let user_msg = Message::text(Role::User, "Run tests");
        let assistant_reply = ModelResponse::builder()
            .id("resp_1")
            .model("claude-sonnet-4-5")
            .content(vec![
                ContentBlock::text("Running pytest."),
                ContentBlock::tool_call("call_1", "Bash", r#"{"command":"pytest"}"#),
            ])
            .build();
        let tool_result_msg = Message::builder()
            .role(Role::Tool)
            .content(vec![ContentBlock::ToolResult {
                call_id: "call_1".into(),
                name: Some("Bash".to_owned()),
                content: vec![ContentBlock::text("1 passed")],
                discovered_tools: None,
                is_error: Some(false),
                extensions: Extensions::new(),
            }])
            .build();
        let final_reply = ModelResponse::builder()
            .id("resp_2")
            .model("claude-sonnet-4-5")
            .content(vec![ContentBlock::text("All tests pass.")])
            .build();

        let c1 = CallRecord::builder()
            .id("c1")
            .sequence(1)
            .request(
                ModelRequest::builder()
                    .model("claude-sonnet-4-5")
                    .messages(vec![user_msg.clone()])
                    .build(),
            )
            .outcome(CallOutcome::complete(assistant_reply.clone()))
            .build();
        let c2 = CallRecord::builder()
            .id("c2")
            .sequence(2)
            .request(
                ModelRequest::builder()
                    .model("claude-sonnet-4-5")
                    .messages(vec![
                        user_msg,
                        assistant_reply.to_message(),
                        tool_result_msg,
                    ])
                    .build(),
            )
            .outcome(CallOutcome::complete(final_reply))
            .build();

        let graph = MessageGraph::from_calls("sess-1", [c1, c2]).unwrap();
        let tip = graph.thread("c2").unwrap();
        let steps = tip.steps();
        assert_eq!(steps[0].step_id, 1);
        assert_eq!(steps.len(), 3);
        assert_eq!(steps[0].source, StepSource::User);
        assert_eq!(steps[1].source, StepSource::Agent);
        assert_eq!(steps[1].call_id.as_deref(), Some("c1"));
        assert_eq!(steps[1].content.len(), 2);
        assert!(matches!(
            &steps[1].content[1],
            StepPart::ActionRef { action_id } if action_id == "call_1"
        ));
        assert_eq!(steps[1].actions.len(), 1);
        let action = &steps[1].actions[0];
        assert_eq!(action.action_id, "call_1");
        assert_eq!(action.name, "Bash");
        assert_eq!(action.executor, ToolExecutor::Client);
        assert_eq!(action.errored, Some(false));
        assert_eq!(action.output, vec![ContentBlock::text("1 passed")]);
        assert_eq!(
            action.result_locator,
            Some(Locator::Input {
                call: "c2".into(),
                message: 2,
                block: Some(0),
            })
        );
        assert_eq!(
            action.call_locator,
            Some(Locator::Reply {
                call: "c1".to_owned(),
                block: Some(1),
            })
        );
        assert_eq!(steps[2].source, StepSource::Agent);
        assert_eq!(steps[2].call_id.as_deref(), Some("c2"));
    }
}
