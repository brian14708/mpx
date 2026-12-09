//! Reconstruct a session message graph from recorded model calls.

mod error;
mod lineage;
mod record;
mod resolver;

mod agents;
mod classifier;
mod graph;
pub mod snapshot;

pub use classifier::classify_call;
pub use error::{Error, Result};
pub use graph::{MessageGraph, Thread, ThreadLink};
pub use lineage::{Compaction, ThreadCall};
pub(crate) use lineage::{ObservedCall, ObservedMessageNode};
pub use record::{
    CallKind, CallOutcome, CallRecord, Locator, THREAD_NAME_LABEL, ThreadLabels, ThreadMetadata,
};
