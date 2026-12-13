//! Reconstruct a session message graph from recorded model calls.

mod error;
mod lineage;
mod record;
mod resolver;
mod trajectory;

mod agents;
mod classifier;
mod graph;
pub mod snapshot;

pub use classifier::classify_call;
pub use error::{Error, Result};
pub use graph::{Delegation, MessageGraph, Thread, ThreadCall};
pub use lineage::{Compaction, CompactionBoundary, CompactionTrigger};
pub(crate) use lineage::{ObservedCall, ObservedMessageNode};
pub use record::{CallKind, CallOutcome, CallRecord, Locator, ThreadMetadata, ThreadRole};
pub(crate) use record::{THREAD_NAME_LABEL, ThreadLabels};
pub use trajectory::{
    Action, AgentMetadata, ApprovalAuthority, ApprovalDecision, ApprovalInfo, BranchLineage,
    CanonicalAction, EnvironmentDefinition, ErrorInfo, LineageReason, McpServerDefinition,
    Principal, Provenance, SandboxInfo, SkillDefinition, Step, StepPart, StepSource,
    SubagentDefinition, Trajectory, TrajectoryStatus, TruncatedFields, TruncationInfo,
    TruncationStrategy, VcsInfo, truncate_utf8_preview,
};
