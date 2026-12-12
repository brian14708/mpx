//! Consolidated steps and projection from resolved thread messages and calls.

use std::collections::{HashMap, HashSet};

use bon::Builder;
use mpx_protocol::{
    Citation, ContentBlock, EnumToken, ErrorInfo, Extensions, Message, Role, StopReason,
    TruncatedFields, Usage,
};
use serde::{Deserialize, Serialize};

use super::{Action, LineageReason, Provenance};
use crate::{CallOutcome, Compaction, Locator, ThreadCall};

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
    /// Source thread ID when this step was copied from a parent/ancestor thread.
    #[builder(into)]
    pub original_thread_id: Option<String>,
    /// Reason this step was copied from [`Self::original_thread_id`].
    pub original_reason: Option<LineageReason>,
    /// Turn source role.
    pub source: StepSource,
    /// Step-level agent override when different from [`super::Trajectory::agent`].
    #[builder(into)]
    pub agent_name: Option<String>,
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
    /// Structured step-level error when the turn failed.
    pub error: Option<ErrorInfo>,
    /// Normalized stop reason for agent turns, when observed.
    pub stop_reason: Option<EnumToken<StopReason>>,
    /// Token usage for agent turns, when observed.
    pub usage: Option<Usage>,
    /// Provenance of this consolidated step.
    #[builder(default)]
    pub provenance: Provenance,
    /// Local field-path truncation metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "TruncatedFields::is_empty")]
    pub truncated_fields: TruncatedFields,
    /// Namespaced step metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

struct ActionRegistry {
    used_ids: HashSet<String>,
    by_raw_id: HashMap<String, Vec<(usize, usize)>>,
}

impl ActionRegistry {
    fn new() -> Self {
        Self {
            used_ids: HashSet::new(),
            by_raw_id: HashMap::new(),
        }
    }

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
            .entry(raw_id.to_owned())
            .or_default()
            .push((step_idx, act_idx));
    }

    fn resolve_latest(&self, raw_id: &str) -> Option<(usize, usize)> {
        self.by_raw_id.get(raw_id)?.last().copied()
    }
}

/// Projects a thread's resolved calls and messages into contiguous consolidated
/// [`Step`]s with colocated [`Action`]s.
///
/// Tool results from subsequent `Role::Tool` or `Role::User` messages are joined
/// onto the originating agent step's [`Action`] by `call_id`. Messages that
/// contain only already-joined tool results are folded into those actions rather
/// than emitted as empty user steps.
#[must_use]
pub(crate) fn project_steps(calls: &[ThreadCall<'_>], messages: &[&Message]) -> Vec<Step> {
    let mut steps: Vec<Step> = Vec::new();
    let mut registry = ActionRegistry::new();
    let mut agent_calls = calls.iter();

    for message in messages {
        match message.role.value().copied() {
            Some(Role::Assistant) => {
                let call = agent_calls.next();
                if let Some(compaction) = call.and_then(|c| c.compaction) {
                    steps.push(
                        Step::builder()
                            .step_id(steps.len() + 1)
                            .maybe_call_id(call.map(|c| c.id.to_owned()))
                            .source(StepSource::System)
                            .compaction(compaction.clone())
                            .provenance(Provenance::Observed)
                            .build(),
                    );
                }
                let step = project_assistant_step(steps.len(), message, call, &mut registry);
                steps.push(step);
            }
            Some(Role::System) => {
                steps.push(
                    Step::builder()
                        .step_id(steps.len() + 1)
                        .source(StepSource::System)
                        .content(
                            message
                                .content
                                .iter()
                                .cloned()
                                .map(StepPart::Block)
                                .collect(),
                        )
                        .provenance(Provenance::Observed)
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
                let (remaining, unmatched_actions) =
                    fold_tool_results(message, steps.len() + 1, &mut steps, &mut registry);
                if !remaining.is_empty() || !unmatched_actions.is_empty() {
                    steps.push(
                        Step::builder()
                            .step_id(steps.len() + 1)
                            .source(fallback_source)
                            .content(remaining)
                            .actions(unmatched_actions)
                            .provenance(Provenance::Observed)
                            .build(),
                    );
                }
            }
        }
    }

    steps
}

fn project_assistant_step(
    step_idx: usize,
    message: &Message,
    call: Option<&ThreadCall<'_>>,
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

    let mut content = Vec::with_capacity(message.content.len());
    let mut actions = Vec::new();
    for (block_idx, block) in message.content.iter().enumerate() {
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
                    .provenance(Provenance::Observed)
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
        .provenance(Provenance::Observed)
        .build()
}

fn fold_tool_results(
    message: &Message,
    next_step_id: usize,
    steps: &mut [Step],
    registry: &mut ActionRegistry,
) -> (Vec<StepPart>, Vec<Action>) {
    let mut remaining = Vec::new();
    let mut unmatched_actions = Vec::new();
    for block in &message.content {
        if let ContentBlock::ToolResult {
            call_id,
            name,
            content,
            is_error,
            ..
        } = block
        {
            if let Some((step_idx, act_idx)) = registry.resolve_latest(call_id.as_str()) {
                let action = &mut steps[step_idx].actions[act_idx];
                action.output.extend(content.iter().cloned());
                action.errored |= *is_error;
            } else {
                let action_id =
                    registry.allocate(call_id.as_str(), next_step_id, unmatched_actions.len());
                unmatched_actions.push(
                    Action::builder()
                        .action_id(action_id.clone())
                        .name(name.clone().unwrap_or_else(|| "observation".to_owned()))
                        .output(content.clone())
                        .errored(*is_error)
                        .provenance(Provenance::Observed)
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
