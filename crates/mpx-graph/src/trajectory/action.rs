//! Colocated tool actions, approvals, and semantic canonical overlays.

use bon::Builder;
use mpx_protocol::{
    ContentBlock, ErrorInfo, Extensions, ToolArguments, ToolExecutor, TruncatedFields,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::Provenance;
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

/// Optional harness-agnostic semantic overlay for an [`Action`].
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CanonicalAction {
    /// Shell or terminal command invocation.
    ShellCommand {
        /// Command line text.
        command: String,
        /// Working directory, when known.
        cwd: Option<String>,
        /// Process exit code, when known.
        exit_code: Option<i32>,
    },
    /// Filesystem read operation.
    FileRead {
        /// Target file path.
        path: String,
    },
    /// Filesystem write or edit operation.
    FileWrite {
        /// Target file path.
        path: String,
    },
    /// Subagent or worker delegation.
    Subagent {
        /// Delegated thread or trajectory identifier, when resolved.
        thread_id: Option<String>,
        /// Optional external URI.
        uri: Option<String>,
        /// Subagent role or template name.
        role: Option<String>,
    },
    /// Background task status, poll, or cancellation.
    TaskStatus {
        /// Correlated background task identifier.
        task_id: String,
        /// Reported task status, when available.
        status: Option<String>,
    },
    /// MCP tool provenance when no more specific semantic variant applies.
    McpTool {
        /// Originating MCP server name.
        server: String,
        /// Tool name on the server.
        tool: String,
    },
    /// Domain-specific namespaced semantic action.
    Extension {
        /// Reverse-DNS or URI namespace.
        namespace: String,
        /// Schema-governed payload object.
        #[serde(default, skip_serializing_if = "Map::is_empty")]
        data: Map<String, Value>,
    },
}

/// Colocated tool invocation and result with boundary evidence links.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Builder, Serialize, Deserialize)]
pub struct Action {
    /// Tool call identifier unique within the step/trajectory.
    #[builder(into)]
    pub action_id: String,
    /// Enclosing action identifier for nested/batched sub-actions.
    #[builder(into)]
    pub parent_action_id: Option<String>,
    /// Execution plane for this action.
    #[builder(default)]
    pub executor: ToolExecutor,
    /// Target [`super::EnvironmentDefinition::name`] when multiple environments exist.
    #[builder(into)]
    pub environment_name: Option<String>,
    /// Raw tool or action name.
    #[builder(into)]
    pub name: String,
    /// Optional canonical resource URI or ARD URN.
    #[builder(into)]
    pub uri: Option<String>,
    /// Exact invocation arguments.
    #[builder(default)]
    pub arguments: ToolArguments,
    /// Observed or supplied multimodal output blocks.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub output: Vec<ContentBlock>,
    /// Whether execution reported an error.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub errored: bool,
    /// Structured action error, when available.
    pub error: Option<ErrorInfo>,
    /// Correlates background task launch, poll, and completion actions.
    #[builder(into)]
    pub task_id: Option<String>,
    /// True when this action spawned a background task that outlives the step.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub task_detached: bool,
    /// Optional approval metadata.
    pub approval: Option<ApprovalInfo>,
    /// Optional semantic normalization overlay.
    pub canonical: Option<CanonicalAction>,
    /// Execution start time in Unix nanoseconds, when supplied.
    pub start_time_ns: Option<u64>,
    /// Execution end time in Unix nanoseconds, when supplied.
    pub end_time_ns: Option<u64>,
    /// Boundary locator for the model's tool call request.
    pub call_locator: Option<Locator>,
    /// Boundary locator for the observed tool result, when present.
    pub result_locator: Option<Locator>,
    /// Provenance of the action's execution result.
    #[builder(default)]
    pub provenance: Provenance,
    /// Local field-path truncation metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "TruncatedFields::is_empty")]
    pub truncated_fields: TruncatedFields,
    /// Namespaced action metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

impl Action {
    /// Merges an incremental cooperative action update into `self` using
    /// deterministic consolidation rules:
    /// - `output` blocks append in encounter order.
    /// - `errored` is sticky, and setting `error` implies `errored = true`.
    /// - `start_time_ns` keeps the earliest timestamp; `end_time_ns` keeps the latest.
    /// - `extensions` replaces whole top-level namespaces.
    pub fn merge_from(&mut self, update: Self) {
        if self.parent_action_id.is_none() {
            self.parent_action_id = update.parent_action_id;
        }
        if update.executor != ToolExecutor::Client {
            self.executor = update.executor;
        }
        if update.environment_name.is_some() {
            self.environment_name = update.environment_name;
        }
        if !update.name.is_empty() && self.name.is_empty() {
            self.name = update.name;
        }
        if update.uri.is_some() {
            self.uri = update.uri;
        }
        self.output.extend(update.output);
        if update.error.is_some() {
            self.error = update.error;
            self.errored = true;
        }
        self.errored |= update.errored;
        if update.task_id.is_some() {
            self.task_id = update.task_id;
        }
        self.task_detached |= update.task_detached;
        if update.approval.is_some() {
            self.approval = update.approval;
        }
        if update.canonical.is_some() {
            self.canonical = update.canonical;
        }
        if let Some(start) = update.start_time_ns {
            self.start_time_ns = Some(self.start_time_ns.map_or(start, |cur| cur.min(start)));
        }
        if let Some(end) = update.end_time_ns {
            self.end_time_ns = Some(self.end_time_ns.map_or(end, |cur| cur.max(end)));
        }
        if self.result_locator.is_none() {
            self.result_locator = update.result_locator;
        }
        if update.provenance == Provenance::Supplied {
            self.provenance = Provenance::Supplied;
        }
        self.truncated_fields.extend(update.truncated_fields);
        self.extensions.merge_from(&update.extensions);
    }
}
