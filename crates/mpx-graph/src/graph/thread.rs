use std::fmt;

use mpx_protocol::Message;

use crate::{Compaction, Locator, ThreadCall, agents::ThreadInfo, snapshot::Snapshot};

use super::{Graph, GraphMessage};

/// A conversation thread viewed through a selected call.
#[derive(Clone, Copy)]
pub struct Thread<'a> {
    snapshot: &'a Snapshot,
    graph: &'a Graph,
    index: usize,
}

impl<'a> Thread<'a> {
    pub(super) const fn new(snapshot: &'a Snapshot, graph: &'a Graph, index: usize) -> Self {
        Self {
            snapshot,
            graph,
            index,
        }
    }

    pub(super) fn from_indices(
        snapshot: &'a Snapshot,
        graph: &'a Graph,
        indices: &'a [usize],
    ) -> impl ExactSizeIterator<Item = Self> + 'a {
        indices
            .iter()
            .map(move |&index| Self::new(snapshot, graph, index))
    }

    /// ID of the call ending this history.
    #[must_use]
    pub fn tip(self) -> &'a str {
        &self.graph.lineage.entries()[self.index].id
    }

    /// Follow the preceding captured call, or the delegation at the start of this history.
    #[must_use]
    pub fn parent(self) -> Option<ThreadLink<'a>> {
        let entry = &self.graph.lineage.entries()[self.index];
        if let Some(index) = entry.parent {
            let previous = Self::new(self.snapshot, self.graph, index);
            return Some(entry.compaction.as_deref().map_or(
                ThreadLink::Continuation(previous),
                |compaction| ThreadLink::Compaction {
                    previous,
                    compaction,
                },
            ));
        }
        self.delegation()
    }

    /// First call in this history.
    #[must_use]
    pub fn root(self) -> ThreadCall<'a> {
        self.graph.lineage.root(self.index).call()
    }

    /// Calls in order from the root through the selected call.
    #[must_use]
    pub fn calls(self) -> Vec<ThreadCall<'a>> {
        self.graph.lineage.calls(self.index)
    }

    /// Unresolved response ID preceding the known history.
    #[must_use]
    pub fn external_parent(self) -> Option<&'a str> {
        self.graph
            .lineage
            .root(self.index)
            .previous_response_id
            .as_deref()
    }

    /// Resolved message path through the selected call's output.
    #[must_use]
    pub fn messages(self) -> Vec<&'a Message> {
        let mut messages = Vec::new();
        let mut next = self.graph.outputs[self.index];
        while let Some(index) = next {
            let node = &self.graph.messages[index];
            messages.push(match &node.message {
                GraphMessage::Submitted(id) => &self.snapshot.nodes[id.as_ref()].message,
                GraphMessage::Reply(message) => message,
            });
            next = node.parent;
        }
        messages.reverse();
        messages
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
    pub fn labels(self) -> Option<&'a crate::ThreadLabels> {
        self.info().map(|thread| thread.labels)
    }

    /// Whether this is the session's identified main thread.
    #[must_use]
    pub fn is_main(self) -> bool {
        self.id()
            .is_some_and(|id| self.graph.lineage.thread_graph().main() == Some(id))
    }

    /// The incoming [`ThreadLink::Delegation`] for this thread at any captured call.
    #[must_use]
    pub fn delegation(self) -> Option<ThreadLink<'a>> {
        let parent = self.info()?.parent?;
        let lineage = &self.graph.lineage;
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
        Some(ThreadLink::Delegation {
            parent: Self::new(self.snapshot, self.graph, index),
            launches: &parent.launches,
        })
    }

    /// Terminal histories for this thread or, without an identity, this call-history root.
    ///
    /// Tips are ordered by descending capture order.
    pub fn tips(self) -> impl ExactSizeIterator<Item = Self> + 'a {
        self.views(self.graph.lineage.thread_tips(self.index))
    }

    /// Terminal histories of threads delegated to by this thread.
    ///
    /// Scopes the view to direct workers in descending capture order.
    pub fn worker_tips(self) -> impl Iterator<Item = Self> + 'a {
        let parent = self.id();
        self.views(self.graph.lineage.tip_indices())
            .filter(move |worker| {
                parent.is_some_and(|id| {
                    worker
                        .info()
                        .and_then(|thread| thread.parent)
                        .is_some_and(|parent| parent.thread_id == id)
                })
            })
    }

    fn views(self, indices: &'a [usize]) -> impl ExactSizeIterator<Item = Self> + 'a {
        Self::from_indices(self.snapshot, self.graph, indices)
    }

    fn info(self) -> Option<ThreadInfo<'a>> {
        self.graph.lineage.thread_for_call(self.tip())
    }
}

/// A transition from the selected call toward its history or delegating thread.
#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
pub enum ThreadLink<'a> {
    /// The previous call in an ordinary continuation or replay.
    Continuation(Thread<'a>),
    /// The previous call across a context replacement.
    Compaction {
        /// The preceding resolved call in this thread.
        previous: Thread<'a>,
        /// The replacement context and its summary source, when known.
        compaction: &'a Compaction,
    },
    /// The thread that launched this worker.
    Delegation {
        /// Parent view at the captured launch call when unique, otherwise at its newest tip
        /// or latest observed call.
        /// Use [`Thread::tips`] to see all terminal histories of this parent.
        parent: Thread<'a>,
        /// Captured launch locations, when available.
        launches: &'a [Locator],
    },
}

impl<'a> ThreadLink<'a> {
    /// The thread view reached by following this link.
    #[must_use]
    pub const fn parent(self) -> Thread<'a> {
        match self {
            Self::Continuation(parent)
            | Self::Compaction {
                previous: parent, ..
            }
            | Self::Delegation { parent, .. } => parent,
        }
    }
}

impl fmt::Debug for Thread<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Thread")
            .field("tip", &self.tip())
            .finish_non_exhaustive()
    }
}
