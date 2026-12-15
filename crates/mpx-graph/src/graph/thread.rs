use std::{collections::BTreeMap, fmt};

use mpx_model::{Block, Message};

use crate::{
    CallPath, CallRecord, Compaction, Locator, Step, agents::ThreadInfo, lineage::Entry,
    step::project_steps,
};

use super::{GraphMessage, MessageGraph};

static EMPTY_LABELS: BTreeMap<String, String> = BTreeMap::new();

/// One captured call in a resolved history.
///
/// [`Self::submitted`] returns every message in the request. [`Self::input`]
/// yields just the contribution to this history, with original message indices.
#[derive(Clone, Copy)]
pub struct ThreadCall<'a> {
    graph: &'a MessageGraph,
    path: &'a CallPath,
    entry: &'a Entry,
}

impl<'a> ThreadCall<'a> {
    fn new(graph: &'a MessageGraph, entry: &'a Entry) -> Self {
        Self {
            graph,
            path: &graph.calls[entry.call_index],
            entry,
        }
    }

    /// Stable identifier of the captured call.
    #[must_use]
    pub fn id(self) -> &'a str {
        &self.entry.id
    }

    /// Borrow the call metadata, request parameters, and outcome. The envelope's
    /// message list is empty because the inputs live in the shared graph.
    #[must_use]
    pub const fn envelope(self) -> &'a CallRecord {
        &self.path.envelope
    }

    /// Reconstruct the complete captured call, including its submitted messages.
    #[must_use]
    pub fn to_record(self) -> CallRecord {
        self.path.to_record(self.graph)
    }

    /// All original request messages in submission order, including replayed history.
    #[must_use]
    pub fn submitted(self) -> Vec<&'a Message> {
        self.path.messages(self.graph, 0).collect()
    }

    /// Number of leading submitted messages matched to earlier history.
    /// Request-only instructions in that prefix still apply to this call.
    #[must_use]
    pub const fn submitted_from(self) -> usize {
        self.entry.submitted_from
    }

    /// The compaction boundary in the original request, when one was detected.
    #[must_use]
    pub fn compaction(self) -> Option<&'a Compaction> {
        self.entry.compaction.as_deref()
    }

    /// The submitted handoff text, when the compaction exposes a readable summary.
    #[must_use]
    pub fn compaction_summary(self) -> Option<&'a str> {
        let Locator::Input {
            message,
            block: Some(block),
            ..
        } = self.compaction()?.marker
        else {
            return None;
        };
        let node = self.graph.submitted_node(self.id(), message)?;
        match node.message.content.get(block)? {
            Block::Text(text) if !text.text().is_empty() => Some(text.text()),
            block => block.native_compaction()?.summary,
        }
    }

    /// Whether this call starts a new context window.
    #[must_use]
    pub const fn resets_context(self) -> bool {
        self.entry.resets_context()
    }

    /// Input contributed to the active context, paired with zero-based indices
    /// in the original request. A reset contributes its whole replacement context.
    /// Request-only instructions come last, even when submitted before other input.
    pub fn input(self) -> impl Iterator<Item = (usize, &'a Message)> {
        let from = self.submitted_from();
        let instructions = self
            .entry
            .request_instructions
            .iter()
            .map(move |(index, id)| (*index, &self.graph.nodes[self.graph.node_index[id]].message));
        self.path
            .messages(self.graph, from)
            .enumerate()
            .filter(|(_, message)| !message.is_request_instruction())
            .map(move |(offset, message)| (from + offset, message))
            .chain(instructions)
    }
}

impl fmt::Debug for ThreadCall<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ThreadCall")
            .field("id", &self.id())
            .field("submitted_from", &self.submitted_from())
            .field("compaction", &self.compaction())
            .finish_non_exhaustive()
    }
}

/// A conversation thread viewed through a selected call.
#[derive(Clone, Copy)]
pub struct Thread<'a> {
    graph: &'a MessageGraph,
    index: usize,
}

impl<'a> Thread<'a> {
    pub(super) const fn new(graph: &'a MessageGraph, index: usize) -> Self {
        Self { graph, index }
    }

    pub(super) fn from_indices(
        graph: &'a MessageGraph,
        indices: &'a [usize],
    ) -> impl ExactSizeIterator<Item = Self> + 'a {
        indices.iter().map(move |&index| Self::new(graph, index))
    }

    /// ID of the call ending this history.
    #[must_use]
    pub fn tip_id(self) -> &'a str {
        &self.entry().id
    }

    fn entry(self) -> &'a Entry {
        &self.graph.resolved().lineage.entries()[self.index]
    }

    /// Selected call at the end of this history.
    #[must_use]
    pub fn tip(self) -> ThreadCall<'a> {
        ThreadCall::new(self.graph, self.entry())
    }

    /// First call in this history.
    #[must_use]
    pub fn root(self) -> ThreadCall<'a> {
        ThreadCall::new(self.graph, self.graph.resolved().lineage.root(self.index))
    }

    /// Calls in order from the root through the selected call.
    #[must_use]
    pub fn calls(self) -> Vec<ThreadCall<'a>> {
        let mut calls: Vec<_> = self.calls_rev().collect();
        calls.reverse();
        calls
    }

    /// Walk from the selected call back to the root without allocating.
    pub fn calls_rev(self) -> impl Iterator<Item = ThreadCall<'a>> + 'a {
        self.graph
            .resolved()
            .lineage
            .calls_rev(self.index)
            .map(move |entry| ThreadCall::new(self.graph, entry))
    }

    /// Unresolved response preceding the known history, including its namespace.
    #[must_use]
    pub fn external_parent(self) -> Option<crate::ResponseKey<'a>> {
        self.root().envelope().continuation_key()
    }

    /// Active context through the selected call's output.
    /// A reset replaces earlier messages. [`Self::steps`] preserves the full trajectory.
    #[must_use]
    pub fn messages(self) -> Vec<&'a Message> {
        let mut messages: Vec<_> = self.messages_rev().collect();
        messages.reverse();
        messages
    }

    /// Walk the active context from newest to oldest without allocating.
    /// Stops at the most recent context reset.
    pub fn messages_rev(self) -> impl Iterator<Item = &'a Message> + 'a {
        let resolved = self.graph.resolved();
        std::iter::successors(resolved.outputs[self.index], |&i| {
            resolved.messages[i].parent
        })
        .map(move |i| match &resolved.messages[i].message {
            GraphMessage::Submitted(node_idx) => &self.graph.nodes[*node_idx].message,
            GraphMessage::Reply(message) => message,
        })
    }

    /// Session-scoped thread identifier, when established.
    #[must_use]
    pub fn id(self) -> Option<&'a str> {
        self.info().map(|thread| thread.id)
    }

    /// Client-supplied name or inferred launch description.
    #[must_use]
    pub fn label(self) -> Option<&'a str> {
        self.info().and_then(ThreadInfo::label)
    }

    /// Client-supplied labels from the latest request that supplied a nonempty map.
    #[must_use]
    pub fn labels(self) -> &'a BTreeMap<String, String> {
        self.info().map_or(&EMPTY_LABELS, |thread| thread.labels)
    }

    /// Whether this is the session's identified main thread.
    #[must_use]
    pub fn is_main(self) -> bool {
        self.id()
            .is_some_and(|id| self.graph.resolved().lineage.thread_graph().main() == Some(id))
    }

    /// The delegating parent thread and launch locations for this worker, when known.
    #[must_use]
    pub fn delegation(self) -> Option<Delegation<'a>> {
        let parent = self.info()?.parent?;
        let lineage = &self.graph.resolved().lineage;
        let threads = lineage.thread_graph();
        let parent_id = parent.thread_id.as_str();
        let launch_call = parent.launches.first().map(Locator::call_id).filter(|&id| {
            threads.thread_id_for_call(id) == Some(parent_id)
                && parent.launches.iter().all(|launch| launch.call_id() == id)
        });
        let index = launch_call
            .and_then(|id| lineage.index(id))
            .or_else(|| lineage.identified_tips(parent_id).first().copied())
            .or_else(|| lineage.index(threads.latest_observed_call(parent_id)?))?;
        Some(Delegation {
            parent: Self::new(self.graph, index),
            launches: &parent.launches,
        })
    }

    /// Project the resolved call history, including earlier context windows, into
    /// contiguous [`Step`]s with colocated [`crate::Action`]s. Compactions link
    /// to earlier prompts carried forward into the next context window.
    ///
    /// Matching is limited to the replacement context. An identical new prompt
    /// inside that context can be indistinguishable from a copied one. Use
    /// [`ThreadCall::submitted`] to inspect every original input.
    #[must_use]
    pub fn steps(self) -> Vec<Step> {
        project_steps(&self.calls(), self.graph.annotations())
    }

    /// Native interaction timing without projecting the thread again.
    #[must_use]
    pub fn turn_timing(self, id: &str) -> Option<crate::Timing> {
        self.graph.annotations().turn_timing(id)
    }

    /// Verified interaction groups in first occurrence order.
    #[must_use]
    pub fn turns(self) -> Vec<crate::Turn> {
        self.graph.annotations().group(self.steps())
    }

    /// Terminal histories for this thread or, without an identity, this call-history root.
    ///
    /// Tips are ordered by descending capture order.
    pub fn tips(self) -> impl ExactSizeIterator<Item = Self> + 'a {
        self.tips_with_policy(crate::TipPolicy::Conversation)
    }

    /// Terminal histories in this group under the selected interruption policy.
    pub fn tips_with_policy(
        self,
        policy: crate::TipPolicy,
    ) -> impl ExactSizeIterator<Item = Self> + 'a {
        Self::from_indices(
            self.graph,
            self.graph
                .resolved()
                .lineage
                .thread_tips(self.index, policy),
        )
    }

    fn info(self) -> Option<ThreadInfo<'a>> {
        self.graph.resolved().lineage.thread_for_call(self.tip_id())
    }
}

/// The delegating parent thread and launch locations for a worker.
#[derive(Debug, Clone, Copy)]
pub struct Delegation<'a> {
    /// Parent view at the captured launch call when unique, otherwise at its newest tip
    /// or latest observed call.
    /// Use [`Thread::tips`] to see all terminal histories of this parent.
    pub parent: Thread<'a>,
    /// Captured launch locations, when available.
    pub launches: &'a [Locator],
}

impl fmt::Debug for Thread<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Thread")
            .field("tip", &self.tip_id())
            .finish_non_exhaustive()
    }
}
