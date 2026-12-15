//! Harbor ATIF-v1.8 projection of a [`mpx_graph::MessageGraph`].

use std::collections::BTreeMap;

use mpx_graph::{Error, MessageGraph};
use serde_json::Value;

mod media;
mod projection;
mod trajectories;

#[cfg(test)]
mod tests;

/// Canonical schema version string for ATIF v1.8.
pub const SCHEMA_VERSION: &str = "ATIF-v1.8";

const ATIF_SCHEMA: &str = SCHEMA_VERSION;

/// Projects a single thread ending at call `id` into an ATIF-v1.8 JSON document.
///
/// # Errors
/// Returns an error if `id` is unknown or projection fails.
pub fn at_tip(graph: &MessageGraph, id: &str) -> mpx_graph::Result<Value> {
    let thread = graph.thread(id).ok_or(Error::Invalid("unknown call ID"))?;
    AtifExporter {
        graph,
        timestamps: None,
    }
    .project_atif(thread)
    .map(|branch| branch.document)
}

/// Visits every top-level tip in `graph`, including interrupted attempts,
/// embedding delegated subagents.
///
/// # Errors
/// Returns an error if projection or the visitor callback fails.
pub fn visit<E: From<Error>>(
    graph: &MessageGraph,
    timestamps: Option<&BTreeMap<String, String>>,
    visit: impl FnMut(Value) -> Result<(), E>,
) -> Result<(), E> {
    AtifExporter { graph, timestamps }.visit_tips(false, visit)
}

/// Visits the main thread's trajectories, including interrupted attempts.
/// Falls back to all tips when no main thread is identified.
///
/// # Errors
/// Returns an error if projection or the visitor callback fails.
pub fn visit_session<E: From<Error>>(
    graph: &MessageGraph,
    timestamps: Option<&BTreeMap<String, String>>,
    visit: impl FnMut(Value) -> Result<(), E>,
) -> Result<(), E> {
    AtifExporter { graph, timestamps }.visit_tips(true, visit)
}

#[derive(Clone, Copy)]
struct AtifExporter<'a> {
    graph: &'a MessageGraph,
    timestamps: Option<&'a BTreeMap<String, String>>,
}
