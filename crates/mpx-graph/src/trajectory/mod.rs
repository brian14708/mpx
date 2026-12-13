//! Consolidated trajectory, lineage, provenance, and colocated action types.
//!
//! These types layer a semantic step/action view over MPX's evidence-first
//! [`crate::MessageGraph`] without discarding boundary links (`call_id` and
//! [`crate::Locator`]) or uncertainty ([`Provenance`]).

mod action;
mod context;
mod metadata;
mod step;

use bon::Builder;
use mpx_protocol::{EnumToken, Extensions, StopReason};
use serde::{Deserialize, Serialize};

use crate::Locator;

pub use action::{Action, ApprovalAuthority, ApprovalDecision, ApprovalInfo, CanonicalAction};
pub use context::{
    AgentMetadata, EnvironmentDefinition, McpServerDefinition, Principal, SandboxInfo,
    SkillDefinition, SubagentDefinition, VcsInfo,
};
pub use metadata::{
    ErrorInfo, TruncatedFields, TruncationInfo, TruncationStrategy, truncate_utf8_preview,
};
pub(crate) use step::project_steps;
pub use step::{Step, StepPart, StepSource};

/// Explicit provenance of a graph fact, lineage link, or execution detail.
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Provenance {
    /// Observed directly from bytes or metadata at a captured boundary.
    Observed,
    /// Explicitly supplied by the host or agent harness.
    Supplied,
    /// Inferred by MPX from captured evidence (for example launch-prompt matching).
    Inferred,
    /// Available evidence cannot establish the relationship or value.
    #[default]
    Unknown,
}

/// Why a branch or child trajectory diverged from its parent.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LineageReason {
    /// Delegated subagent or worker thread.
    Subagent,
    /// Session fork created by a user or harness.
    Fork,
    /// Backtrack/rewind branch.
    Rewind,
    /// Single-step generation retry or regeneration branch.
    Retry,
    /// Best-of-N candidate arm.
    Candidate,
    /// Auxiliary trajectory invoked to summarize or compact context.
    Compaction,
    /// Context rollover continuation.
    Continuation,
    /// Custom or harness-specific lineage reason.
    Other(String),
}

/// Unified lineage descriptor for a thread or branch.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct BranchLineage {
    /// Parent call identifier where this branch diverged or launched, when known.
    #[builder(into)]
    pub parent_call_id: Option<String>,
    /// Parent thread identifier, when established.
    #[builder(into)]
    pub parent_thread_id: Option<String>,
    /// Why this branch exists relative to its parent.
    pub reason: LineageReason,
    /// Evidence locator in the parent history (for example the launching tool call).
    pub anchor: Option<Locator>,
    /// Transitive ancestor thread IDs from root to direct parent.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ancestor_thread_ids: Vec<String>,
    /// Zero-based lineage depth (`0` for a root thread).
    #[builder(default)]
    pub depth: usize,
    /// Provenance of this lineage relationship.
    #[builder(default)]
    pub provenance: Provenance,
    /// Namespaced lineage metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Lifecycle status of a consolidated [`Trajectory`].
#[non_exhaustive]
#[derive(Debug, Default, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrajectoryStatus {
    /// Trajectory is still active or ended mid-tool-loop.
    #[default]
    Running,
    /// Trajectory completed normally.
    Completed,
    /// Trajectory ended with an error or refusal.
    Failed,
    /// Trajectory was cancelled or interrupted.
    Cancelled,
    /// Trajectory hit a step limit.
    MaxSteps,
    /// Trajectory hit a context-window limit.
    ContextLimit,
    /// Harness-specific terminal or active status.
    Other(String),
}

/// Consolidated in-memory trajectory projected from a [`crate::Thread`].
///
/// Mirrors the flat sibling-trajectory model needed for ATIF-v2.0 NDJSON
/// projections while keeping every step linked back to MPX boundary calls.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Builder, Serialize, Deserialize)]
pub struct Trajectory {
    /// Unique trajectory identifier within the session/export.
    #[builder(into)]
    pub trajectory_id: String,
    /// Optional correlating session identifier.
    #[builder(into)]
    pub session_id: Option<String>,
    /// Human-readable title, when available.
    #[builder(into)]
    pub title: Option<String>,
    /// Caller or actor identity, when supplied.
    pub principal: Option<Principal>,
    /// Derived or supplied trajectory lifecycle status.
    #[builder(default)]
    pub status: TrajectoryStatus,
    /// Fatal trajectory-level error, when failed or cancelled.
    pub error: Option<ErrorInfo>,
    /// Unified parent/ancestor lineage, when this trajectory is a child branch.
    pub lineage: Option<BranchLineage>,
    /// True in Delta Mode when unchanged shared prefix steps are omitted.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub parent_steps_excluded: bool,
    /// Starting 1-based `step_id` when [`Self::steps`] is non-empty.
    pub first_step_id: Option<usize>,
    /// Agent harness metadata, when observed or supplied.
    pub agent: Option<AgentMetadata>,
    /// Runtime environments associated with this trajectory.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub environments: Vec<EnvironmentDefinition>,
    /// Earliest step timestamp in Unix nanoseconds, when known.
    pub start_time_ns: Option<u64>,
    /// Latest step/action timestamp in Unix nanoseconds, when known.
    pub end_time_ns: Option<u64>,
    /// Contiguous consolidated steps in execution order.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub steps: Vec<Step>,
    /// Free-form tags attached to this trajectory.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    /// Human or harness notes.
    #[builder(into)]
    pub notes: Option<String>,
    /// Local field-path truncation metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "TruncatedFields::is_empty")]
    pub truncated_fields: TruncatedFields,
    /// Namespaced trajectory metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

impl Trajectory {
    /// Derives [`TrajectoryStatus`] from the last step's `stop_reason` when not
    /// explicitly supplied.
    #[must_use]
    pub fn derive_status(steps: &[Step]) -> TrajectoryStatus {
        let Some(last) = steps.last() else {
            return TrajectoryStatus::Running;
        };
        if last.source != StepSource::Agent {
            return TrajectoryStatus::Running;
        }
        match last.stop_reason.as_ref().and_then(EnumToken::value) {
            Some(StopReason::EndTurn | StopReason::StopSequence) => TrajectoryStatus::Completed,
            Some(StopReason::MaxTokens | StopReason::Refusal(_)) => TrajectoryStatus::Failed,
            Some(StopReason::Incomplete) => TrajectoryStatus::Cancelled,
            _ => TrajectoryStatus::Running,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use mpx_protocol::{ContentBlock, Message, ModelRequest, ModelResponse, Role, ToolExecutor};

    use super::*;
    use crate::{
        CallOutcome, CallRecord, MessageGraph, ThreadMetadata, ThreadRole, snapshot::Snapshot,
    };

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
                is_error: false,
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

        let graph = MessageGraph::from_snapshot(Snapshot::from_calls("sess-1", [c1, c2]).unwrap());
        let tip = graph.thread("c2").unwrap();
        let trajectory = tip.to_trajectory();

        assert_eq!(trajectory.session_id.as_deref(), Some("sess-1"));
        assert_eq!(trajectory.status, TrajectoryStatus::Completed);
        assert_eq!(trajectory.first_step_id, Some(1));
        assert_eq!(trajectory.steps.len(), 3);
        assert_eq!(trajectory.steps[0].source, StepSource::User);
        assert_eq!(trajectory.steps[1].source, StepSource::Agent);
        assert_eq!(trajectory.steps[1].call_id.as_deref(), Some("c1"));
        assert_eq!(trajectory.steps[1].content.len(), 2);
        assert!(matches!(
            &trajectory.steps[1].content[1],
            StepPart::ActionRef { action_id } if action_id == "call_1"
        ));
        assert_eq!(trajectory.steps[1].actions.len(), 1);
        let action = &trajectory.steps[1].actions[0];
        assert_eq!(action.action_id, "call_1");
        assert_eq!(action.name, "Bash");
        assert_eq!(action.executor, ToolExecutor::Client);
        assert!(!action.errored);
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
        assert_eq!(trajectory.steps[2].source, StepSource::Agent);
        assert_eq!(trajectory.steps[2].call_id.as_deref(), Some("c2"));
    }

    #[test]
    fn action_merge_from_enforces_sticky_error_and_time_bounds() {
        let mut base = Action::builder()
            .action_id("a1")
            .name("Bash")
            .start_time_ns(100)
            .end_time_ns(200)
            .output(vec![ContentBlock::text("line 1\n")])
            .provenance(Provenance::Observed)
            .build();
        let update = Action::builder()
            .action_id("a1")
            .name("")
            .end_time_ns(350)
            .output(vec![ContentBlock::text("line 2\n")])
            .error(
                ErrorInfo::builder()
                    .code("exit_1")
                    .message("failed")
                    .build(),
            )
            .provenance(Provenance::Supplied)
            .build();
        base.merge_from(update);
        assert!(base.errored);
        assert_eq!(base.start_time_ns, Some(100));
        assert_eq!(base.end_time_ns, Some(350));
        assert_eq!(base.output.len(), 2);
        assert_eq!(base.provenance, Provenance::Supplied);
    }

    #[test]
    fn thread_lineage_reports_delegated_parent_and_depth() {
        let root_call = CallRecord::builder()
            .id("root-1")
            .sequence(1)
            .thread(ThreadMetadata {
                id: "main".to_owned(),
                role: ThreadRole::User {
                    matches_session: true,
                },
                labels: BTreeMap::new(),
                extensions: Extensions::new(),
            })
            .request(
                ModelRequest::builder()
                    .model("m")
                    .messages(vec![Message::text(Role::User, "start")])
                    .build(),
            )
            .outcome(CallOutcome::complete(
                ModelResponse::builder()
                    .id("r1")
                    .model("m")
                    .content(vec![ContentBlock::text("delegating")])
                    .build(),
            ))
            .build();
        let child_call = CallRecord::builder()
            .id("child-1")
            .sequence(2)
            .thread(ThreadMetadata {
                id: "worker-1".to_owned(),
                role: ThreadRole::Delegated {
                    parent: "main".to_owned(),
                },
                labels: BTreeMap::new(),
                extensions: Extensions::new(),
            })
            .request(
                ModelRequest::builder()
                    .model("m")
                    .messages(vec![Message::text(Role::User, "work")])
                    .build(),
            )
            .outcome(CallOutcome::complete(
                ModelResponse::builder()
                    .id("r2")
                    .model("m")
                    .content(vec![ContentBlock::text("done")])
                    .build(),
            ))
            .build();

        let graph = MessageGraph::from_snapshot(
            Snapshot::from_calls("main", [root_call, child_call]).unwrap(),
        );
        let child = graph.thread("child-1").unwrap();
        let lineage = child.lineage().unwrap();
        assert_eq!(lineage.parent_thread_id.as_deref(), Some("main"));
        assert_eq!(lineage.parent_call_id.as_deref(), Some("root-1"));
        assert_eq!(lineage.reason, LineageReason::Subagent);
        assert_eq!(lineage.depth, 1);
        assert_eq!(lineage.ancestor_thread_ids, vec!["main".to_owned()]);
        assert_eq!(lineage.provenance, Provenance::Supplied);
    }
}
