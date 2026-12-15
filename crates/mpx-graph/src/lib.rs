//! Reconstruct a session message graph from recorded model calls.

mod action;
mod agents;
mod annotation;
mod classifier;
mod error;
mod event;
mod graph;
mod lineage;
mod metrics;
mod record;
mod resolver;
mod step;

pub use action::{Action, ApprovalAuthority, ApprovalDecision, ApprovalInfo};
pub use annotation::{AnnotationStats, Timing, Turn};
pub use classifier::classify_call;
pub use error::{Error, Result};
pub use event::{Annotation, Event, Fact, Signal, TraceContext};
pub use graph::{CallPath, Delegation, MessageGraph, MessageNode, Thread, ThreadCall};
pub use lineage::Compaction;
pub(crate) use lineage::{ObservedCall, ObservedMessageNode};
pub use metrics::CallMetrics;
pub use record::{
    CallKind, CallLinks, CallOutcome, CallRecord, Locator, ThreadMetadata, ThreadRole,
};
pub(crate) use record::{THREAD_NAME_LABEL, ThreadLabels};
pub use step::{Step, StepPart, StepSource};
