use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
};

use mpx_model::Message;
use serde::{Deserialize, Serialize};

use crate::{
    CallKind, CallLinks, Locator, ThreadMetadata,
    agents::{Agent, ThreadGraph, builtin},
};

/// An observed conversation turn.
#[derive(Debug)]
pub(crate) struct ObservedCall<'a> {
    /// Index into the original capture, before lineage sorting.
    pub call_index: usize,
    /// Stable call identifier within the session.
    pub id: &'a str,
    /// Capture order. Equal sequences are ordered by call ID.
    pub sequence: u64,
    /// Purpose of the captured call.
    pub kind: CallKind,
    /// Namespace of the selected agent codec, when captured.
    pub agent: Option<&'a str>,
    /// Correlation IDs observed when the gateway captured the call.
    pub links: &'a CallLinks,
    /// Tip of the submitted message path.
    pub tip: Option<&'a str>,
    /// Length of the submitted message path.
    pub length: usize,
    /// Client protocol in whose namespace response IDs are interpreted.
    pub protocol: Option<mpx_model::Protocol>,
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
        self.agent
            .or_else(|| builtin::observed_client(thread_id, self.user_agent).map(Agent::namespace))
    }

    pub(crate) fn turn_id(&self) -> Option<&'a str> {
        self.links.turn_id.as_deref().filter(|id| !id.is_empty())
    }

    pub(crate) const fn order(&self) -> (u64, &'a str) {
        (self.sequence, self.id)
    }
}

#[cfg(test)]
pub(crate) const fn call(id: &str, sequence: u64) -> ObservedCall<'_> {
    ObservedCall {
        call_index: 0,
        id,
        sequence,
        kind: CallKind::Turn,
        agent: None,
        links: &CallLinks {
            turn_id: None,
            client_request_id: None,
            response_scope: None,
            request_id: None,
            trace: None,
        },
        tip: None,
        length: 0,
        protocol: None,
        previous_response_id: None,
        response_id: None,
        reply: None,
        interrupted: false,
        user_agent: None,
        thread: None,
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

/// Replacement context inferred from a captured request and its history.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Compaction {
    /// Submitted block containing the handoff text or native compaction item.
    pub marker: Locator,
    /// Inclusive zero-based index of the last replacement message in the submitted request.
    pub context_end: usize,
    /// Earlier reply or submitted assistant block that supplied the summary, when known.
    pub source: Option<Locator>,
}

#[derive(Debug)]
pub(crate) struct Entry {
    pub(crate) call_index: usize,
    pub(crate) id: String,
    pub(crate) submitted_from: usize,
    pub(crate) request_instructions: Vec<(usize, String)>,
    pub(crate) compaction: Option<Box<Compaction>>,
    pub(crate) kind: CallKind,
    pub(crate) parent: Option<usize>,
    pub(crate) previous_response_id: Option<String>,
    pub(crate) interrupted: bool,
}

impl Entry {
    pub(crate) const fn resets_context(&self) -> bool {
        self.compaction.is_some() && self.previous_response_id.is_none()
    }
}

/// Select which terminal histories to show for a captured session.
#[derive(Debug, Clone, Copy, Default, Eq, PartialEq)]
pub enum TipPolicy {
    /// Show the most recent usable histories, skipping interrupted calls.
    #[default]
    Conversation,
    /// Include interruptions as terminal attempts, even without a partial reply.
    IncludeInterrupted,
}

#[derive(Debug, Default)]
struct TipIndex {
    tips: Vec<usize>,
    thread_tips: HashMap<String, Vec<usize>>,
    unidentified_tips: HashMap<usize, Vec<usize>>,
}

impl TipIndex {
    fn build(threads: &ThreadGraph, entries: &[Entry], roots: &[usize], policy: TipPolicy) -> Self {
        let visible = |e: &Entry| {
            e.kind != CallKind::Auxiliary
                && (policy == TipPolicy::IncludeInterrupted || !e.interrupted)
        };
        // Walk children before parents. An invisible call can still lead to
        // a visible descendant, including on paths shared by multiple tips.
        let mut has_descendant = vec![false; entries.len()];
        let mut result = Self::default();
        for (index, entry) in entries.iter().enumerate().rev() {
            let include = visible(entry);
            if let Some(parent) = entry.parent {
                has_descendant[parent] |= include || has_descendant[index];
            }
            if include && !has_descendant[index] {
                result.tips.push(index);
                if let Some(id) = threads.thread_id_for_call(&entry.id) {
                    result
                        .thread_tips
                        .entry(id.to_owned())
                        .or_default()
                        .push(index);
                } else {
                    result
                        .unidentified_tips
                        .entry(roots[index])
                        .or_default()
                        .push(index);
                }
            }
        }
        result
    }

    fn remove(&mut self, removed: &HashSet<usize>) {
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

/// Resolved call lineage within the message graph.
#[derive(Debug)]
pub(crate) struct Resolved {
    threads: ThreadGraph,
    entries: Vec<Entry>,
    indices: HashMap<String, usize>,
    roots: Vec<usize>,
    conversation: TipIndex,
    interrupted: Option<Box<TipIndex>>,
}

impl Resolved {
    pub(crate) fn new(threads: ThreadGraph, entries: Vec<Entry>) -> Self {
        let indices = entries
            .iter()
            .enumerate()
            .map(|(index, entry)| (entry.id.clone(), index))
            .collect();
        let mut roots = Vec::with_capacity(entries.len());
        for (index, entry) in entries.iter().enumerate() {
            roots.push(entry.parent.map_or(index, |parent| roots[parent]));
        }
        let conversation = TipIndex::build(&threads, &entries, &roots, TipPolicy::Conversation);
        let interrupted = entries.iter().any(|e| e.interrupted).then(|| {
            Box::new(TipIndex::build(
                &threads,
                &entries,
                &roots,
                TipPolicy::IncludeInterrupted,
            ))
        });
        Self {
            threads,
            entries,
            indices,
            roots,
            conversation,
            interrupted,
        }
    }

    fn tips_for(&self, policy: TipPolicy) -> &TipIndex {
        match policy {
            TipPolicy::Conversation => &self.conversation,
            TipPolicy::IncludeInterrupted => {
                self.interrupted.as_deref().unwrap_or(&self.conversation)
            }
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

    pub(crate) fn tip_indices(&self, policy: TipPolicy) -> &[usize] {
        &self.tips_for(policy).tips
    }

    pub(crate) fn tip_groups(&self) -> impl Iterator<Item = &[usize]> {
        self.conversation
            .thread_tips
            .values()
            .chain(self.conversation.unidentified_tips.values())
            .map(Vec::as_slice)
    }

    pub(crate) fn remove_tips(&mut self, removed: &HashSet<usize>) {
        if !removed.is_empty() {
            self.conversation.remove(removed);
            if let Some(tips) = &mut self.interrupted {
                tips.remove(removed);
            }
        }
    }

    pub(crate) fn identified_tips(&self, id: &str) -> &[usize] {
        self.conversation
            .thread_tips
            .get(id)
            .map_or(&[], Vec::as_slice)
    }

    pub(crate) fn thread_tips(&self, index: usize, policy: TipPolicy) -> &[usize] {
        let tips = self.tips_for(policy);
        self.threads
            .thread_id_for_call(&self.entries[index].id)
            .map_or_else(
                || tips.unidentified_tips.get(&self.roots[index]),
                |id| tips.thread_tips.get(id),
            )
            .map_or(&[], Vec::as_slice)
    }

    pub(crate) fn root(&self, index: usize) -> &Entry {
        &self.entries[self.roots[index]]
    }

    pub(crate) fn calls_rev(&self, index: usize) -> impl Iterator<Item = &Entry> {
        std::iter::successors(Some(&self.entries[index]), |entry| {
            entry.parent.map(|i| &self.entries[i])
        })
    }
}
