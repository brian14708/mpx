//! Harbor ATIF projection of a message graph.

use std::collections::BTreeMap;

use mpx_graph::{Error, MessageGraph};
use serde_json::Value;

mod media;
mod projection;
mod trajectories;

#[cfg(test)]
mod tests;

const ATIF_SCHEMA: &str = "ATIF-v1.8";

#[cfg(test)]
pub(super) fn at_tip(graph: &MessageGraph, id: &str) -> mpx_graph::Result<Value> {
    let thread = graph.thread(id)?.ok_or(Error::Invalid("unknown call ID"))?;
    AtifExporter {
        graph,
        timestamps: None,
    }
    .project_atif(thread)
    .map(|branch| branch.document)
}

#[cfg(test)]
pub(super) fn visit<E: From<Error>>(
    graph: &MessageGraph,
    timestamps: Option<&BTreeMap<String, String>>,
    visit: impl FnMut(Value) -> Result<(), E>,
) -> Result<(), E> {
    AtifExporter { graph, timestamps }.visit_tips(visit)
}

pub(super) fn visit_session<E: From<Error>>(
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

pub(super) fn agent_from_user_agent(user_agent: &str) -> Option<(&str, &str)> {
    let (name, version) = user_agent
        .split_ascii_whitespace()
        .next()?
        .split_once('/')?;
    (!name.is_empty() && !version.is_empty()).then_some((name, version))
}
