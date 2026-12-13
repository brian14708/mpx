use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
};

use mpx_protocol::{Extensions, Message};
use serde::{Deserialize, Serialize};

use crate::{
    CallKind, Locator, Provenance, ThreadMetadata,
    agents::{Builtin, ThreadGraph},
};

/// An observed conversation turn.
#[derive(Debug)]
pub(crate) struct ObservedCall<'a> {
    /// Stable call identifier within the session.
    pub id: &'a str,
    /// Capture order. Equal sequences are ordered by call ID.
    pub sequence: u64,
    /// Purpose of the captured call.
    pub kind: CallKind,
    /// Namespace of the selected agent codec, when captured.
    pub agent: Option<&'a str>,
    /// Tip of the submitted message path.
    pub tip: Option<&'a str>,
    /// Length of the submitted message path.
    pub length: usize,
    /// Explicit continuation requested by the caller.
    pub previous_response_id: Option<&'a str>,
    /// Identifier of a complete response, when available.
    pub response_id: Option<&'a str>,
    /// Replayable assistant message from a complete response, when available.
    pub reply: Option<Cow<'a, Message>>,
    /// Whether the call ended before a complete response was captured.
    pub interrupted: bool,
    /// User-Agent observed at the gateway.
    pub user_agent: Option<&'a str>,
    /// Explicit thread metadata for the call, when available.
    pub thread: Option<Cow<'a, ThreadMetadata>>,
}

impl<'a> ObservedCall<'a> {
    pub(crate) fn client_namespace(&self, thread_id: Option<&str>) -> Option<&str> {
        self.agent.or_else(|| {
            Builtin::observed_client(thread_id, self.user_agent).map(Builtin::namespace)
        })
    }

    pub(crate) const fn order(&self) -> (u64, &'a str) {
        (self.sequence, self.id)
    }
}

/// A borrowed node in a submitted message path.
#[derive(Debug)]
pub(crate) struct ObservedMessageNode<'a> {
    /// Identifier of the preceding node in the submitted path.
    pub parent: Option<&'a str>,
    /// Observed normalized message.
    pub message: Cow<'a, Message>,
}

/// What triggered a context compaction event.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompactionTrigger {
    /// Context window limit reached.
    Limit,
    /// User-initiated compaction.
    Manual,
    /// Agent-initiated compaction.
    Agent,
    /// Subagent handoff summary.
    SubagentHandoff,
    /// Selective history pruning.
    Pruning,
    /// Context injection without eviction.
    Injection,
}

/// How a compaction step affects prior model-visible context.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompactionBoundary {
    /// Replaces prior history with a summary.
    Replace,
    /// Drops prior history without a summary.
    Truncate,
    /// Appends summary/context without evicting prior steps.
    Append,
}

/// Replacement context and its provenance, when available.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Compaction {
    /// Submitted message or block containing the summary or provider compaction item.
    pub summary: Locator,
    /// Inclusive zero-based index of the last replacement message in the submitted request.
    pub context_end: usize,
    /// Earlier reply that produced the summary, when known.
    pub source: Option<Locator>,
    /// What triggered this compaction, when known.
    #[serde(default)]
    pub trigger: Option<CompactionTrigger>,
    /// How this compaction alters prior context, when known.
    #[serde(default)]
    pub boundary: Option<CompactionBoundary>,
    /// Token count before compaction, when supplied or measured.
    #[serde(default)]
    pub tokens_before: Option<u64>,
    /// Token count after compaction, when supplied or measured.
    #[serde(default)]
    pub tokens_after: Option<u64>,
    /// Provenance of this compaction record.
    #[serde(default)]
    pub provenance: Provenance,
    /// Namespaced compaction metadata.
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

#[derive(Debug)]
pub(crate) struct Entry {
    pub(crate) id: String,
    pub(crate) submitted_from: usize,
    pub(crate) request_instructions: Vec<(usize, String)>,
    pub(crate) compaction: Option<Box<Compaction>>,
    pub(crate) kind: CallKind,
    pub(crate) parent: Option<usize>,
    pub(crate) previous_response_id: Option<String>,
    pub(crate) interrupted: bool,
}

/// Resolved call lineage within the message graph.
#[derive(Debug)]
pub(crate) struct Resolved {
    threads: ThreadGraph,
    entries: Vec<Entry>,
    indices: HashMap<String, usize>,
    roots: Vec<usize>,
    tips: Vec<usize>,
    thread_tips: HashMap<String, Vec<usize>>,
    unidentified_tips: HashMap<usize, Vec<usize>>,
}

impl Resolved {
    pub(crate) fn new(threads: ThreadGraph, entries: Vec<Entry>) -> Self {
        let indices = entries
            .iter()
            .enumerate()
            .map(|(index, entry)| (entry.id.clone(), index))
            .collect();
        let graphable: Vec<_> = entries
            .iter()
            .map(|entry| entry.kind != CallKind::Auxiliary && !entry.interrupted)
            .collect();
        let mut roots = Vec::with_capacity(entries.len());
        let mut is_tip = vec![true; entries.len()];
        for (index, entry) in entries.iter().enumerate() {
            if let Some(parent) = entry.parent {
                roots.push(roots[parent]);
            } else {
                roots.push(index);
            }
            if !graphable[index] {
                continue;
            }
            let mut parent = entry.parent;
            while let Some(index) = parent {
                if graphable[index] {
                    is_tip[index] = false;
                    break;
                }
                parent = entries[index].parent;
            }
        }
        let mut tips = Vec::new();
        let mut thread_tips = HashMap::<String, Vec<usize>>::new();
        let mut unidentified_tips = HashMap::<usize, Vec<usize>>::new();
        for (index, entry) in entries.iter().enumerate().rev() {
            if !is_tip[index] || !graphable[index] {
                continue;
            }
            tips.push(index);
            if let Some(id) = threads.thread_id_for_call(&entry.id) {
                thread_tips.entry(id.to_owned()).or_default().push(index);
            } else {
                unidentified_tips
                    .entry(roots[index])
                    .or_default()
                    .push(index);
            }
        }
        Self {
            threads,
            entries,
            indices,
            roots,
            tips,
            thread_tips,
            unidentified_tips,
        }
    }

    pub(crate) const fn thread_graph(&self) -> &ThreadGraph {
        &self.threads
    }

    pub(crate) fn entries(&self) -> &[Entry] {
        &self.entries
    }

    pub(crate) fn index(&self, id: &str) -> Option<usize> {
        self.indices.get(id).copied()
    }

    pub(crate) fn tip_indices(&self) -> &[usize] {
        &self.tips
    }

    pub(crate) fn tip_groups(&self) -> impl Iterator<Item = &[usize]> {
        self.thread_tips
            .values()
            .chain(self.unidentified_tips.values())
            .map(Vec::as_slice)
    }

    pub(crate) fn remove_tips(&mut self, removed: &HashSet<usize>) {
        if !removed.is_empty() {
            self.tips.retain(|tip| !removed.contains(tip));
            for group in self
                .thread_tips
                .values_mut()
                .chain(self.unidentified_tips.values_mut())
            {
                group.retain(|tip| !removed.contains(tip));
            }
        }
    }

    pub(crate) fn identified_tips(&self, id: &str) -> &[usize] {
        self.thread_tips.get(id).map_or(&[], Vec::as_slice)
    }

    pub(crate) fn thread_tips(&self, index: usize) -> &[usize] {
        self.threads
            .thread_id_for_call(&self.entries[index].id)
            .map_or_else(
                || {
                    self.unidentified_tips
                        .get(&self.roots[index])
                        .map_or(&[][..], Vec::as_slice)
                },
                |id| self.identified_tips(id),
            )
    }

    pub(crate) fn root(&self, index: usize) -> &Entry {
        &self.entries[self.roots[index]]
    }

    pub(crate) fn calls(&self, mut index: usize) -> Vec<&Entry> {
        let mut calls = Vec::new();
        loop {
            let entry = &self.entries[index];
            calls.push(entry);
            let Some(parent) = entry.parent else {
                break;
            };
            index = parent;
        }
        calls.reverse();
        calls
    }
}
