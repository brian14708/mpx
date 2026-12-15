//! Tool calls, results, and approvals observed in a thread.

use bon::Builder;
use mpx_model::{Extensions, ToolArguments, ToolExecutor, ToolName, ToolOutput};
use serde::{Deserialize, Serialize};

use crate::Locator;

/// Human or policy approval decision for an action.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalDecision {
    /// Execution was approved.
    Approved,
    /// Execution was rejected.
    Rejected,
    /// Approval timed out.
    Timeout,
}

/// Who issued an approval decision.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalAuthority {
    /// An interactive user.
    User,
    /// An automated agent.
    Agent,
    /// A host policy engine.
    Policy,
}

/// Approval record attached to an executed [`Action`].
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct ApprovalInfo {
    /// Approval outcome.
    pub decision: ApprovalDecision,
    /// Issuing authority.
    pub authority: ApprovalAuthority,
    /// Optional human-readable rationale.
    #[builder(into)]
    pub reason: Option<String>,
    /// Optional reviewer identifier.
    #[builder(into)]
    pub reviewer: Option<String>,
    /// Decision timestamp in Unix nanoseconds, when supplied.
    pub decision_time_ns: Option<u64>,
    /// Namespaced approval metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Colocated tool invocation and result with boundary evidence links.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Builder, Serialize, Deserialize)]
pub struct Action {
    /// Tool call identifier unique within the step/trajectory.
    #[builder(into)]
    pub action_id: String,
    /// Execution plane for this action.
    #[builder(default)]
    pub executor: ToolExecutor,
    /// The local tool name and its declaration namespace, when known.
    #[builder(into)]
    pub name: ToolName,
    /// Exact invocation arguments.
    #[builder(default)]
    pub arguments: ToolArguments,
    /// Results in capture order, including empty results and discovered tools.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub results: Vec<ToolOutput>,
    /// True for failure, false for success, absent when status is unknown.
    pub errored: Option<bool>,
    /// Optional approval metadata.
    pub approval: Option<ApprovalInfo>,
    /// Execution start time in Unix nanoseconds, when supplied.
    pub start_time_ns: Option<u64>,
    /// Execution end time in Unix nanoseconds, when supplied.
    pub end_time_ns: Option<u64>,
    /// Boundary locator for the model's tool call request.
    pub call_locator: Option<Locator>,
    /// Boundary locator for the observed tool result, when present.
    pub result_locator: Option<Locator>,
    /// Namespaced action metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}
