//! Harbor ATIF-v1.8 projection of a [`mpx_graph::MessageGraph`].

use std::collections::BTreeMap;

use mpx_graph::{Error, MessageGraph, ThreadCall};
use serde_json::Value;

mod media;
mod projection;
mod trajectories;

#[cfg(test)]
mod tests;

/// Canonical schema version string for ATIF v1.8.
pub const SCHEMA_VERSION: &str = "ATIF-v1.8";

const ATIF_SCHEMA: &str = SCHEMA_VERSION;

// Compacting calls render the full captured replacement context in the audit history.
const fn projection_offset(call: &ThreadCall<'_>) -> usize {
    if call.compaction.is_some() {
        0
    } else {
        call.submitted_from
    }
}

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

/// Visits every top-level tip trajectory in `graph`, embedding delegated subagents.
///
/// # Errors
/// Returns an error if projection or the visitor callback fails.
pub fn visit<E: From<Error>>(
    graph: &MessageGraph,
    timestamps: Option<&BTreeMap<String, String>>,
    visit: impl FnMut(Value) -> Result<(), E>,
) -> Result<(), E> {
    AtifExporter { graph, timestamps }.visit_tips(visit)
}

/// Visits the session's main thread trajectories (or all tips if no main thread is identified).
///
/// # Errors
/// Returns an error if projection or the visitor callback fails.
pub fn visit_session<E: From<Error>>(
    graph: &MessageGraph,
    timestamps: Option<&BTreeMap<String, String>>,
    visit: impl FnMut(Value) -> Result<(), E>,
) -> Result<(), E> {
    AtifExporter { graph, timestamps }.visit_main(visit)
}

#[derive(Clone, Copy)]
struct AtifExporter<'a> {
    graph: &'a MessageGraph,
    timestamps: Option<&'a BTreeMap<String, String>>,
}

/// Parses a `(name, version)` pair from the first `product/version` token of a `User-Agent` header.
#[must_use]
pub fn agent_from_user_agent(user_agent: &str) -> Option<(&str, &str)> {
    let (name, version) = user_agent
        .split_ascii_whitespace()
        .next()?
        .split_once('/')?;
    (!name.is_empty() && !version.is_empty()).then_some((name, version))
}
