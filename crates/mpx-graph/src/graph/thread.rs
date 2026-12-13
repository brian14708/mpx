use std::{collections::BTreeMap, fmt};

use mpx_protocol::Message;

use crate::{
    BranchLineage, CallRecord, Compaction, LineageReason, Locator, Provenance, Result, Step,
    Trajectory,
    agents::ThreadInfo,
    lineage::Entry,
    snapshot::{CallPath, MessageNode, Snapshot},
    trajectory::project_steps,
};

use super::{Graph, GraphMessage};

static EMPTY_LABELS: BTreeMap<String, String> = BTreeMap::new();

/// A call and its contribution to the thread's resolved history.
#[derive(Clone, Copy)]
pub struct ThreadCall<'a> {
    /// Call identifier.
    pub id: &'a str,
    /// End of the matched prefix in the original submitted path.
    /// Request-only instructions in that prefix still contribute to this call.
    pub submitted_from: usize,
    /// A replacement of the model-visible context at this call.
    pub compaction: Option<&'a Compaction>,
    snapshot: &'a Snapshot,
    path: &'a CallPath,
    request_instructions: &'a [(usize, String)],
}

impl<'a> ThreadCall<'a> {
    fn new(snapshot: &'a Snapshot, entry: &'a Entry) -> Self {
        let path = &snapshot.calls[&entry.id];
        Self {
            id: &entry.id,
            submitted_from: entry.submitted_from,
            compaction: entry.compaction.as_deref(),
            snapshot,
            path,
            request_instructions: &entry.request_instructions,
        }
    }

    /// Borrow the compact path and envelope for this call.
    #[must_use]
    pub const fn path(self) -> &'a CallPath {
        self.path
    }

    /// Borrow the call envelope (with messages stored in the shared snapshot path).
    #[must_use]
    pub const fn record(self) -> &'a CallRecord {
        &self.path.envelope
    }

    /// Read a suffix of this call's original submitted path in submission order.
    ///
    /// # Errors
    /// Returns an error if `from` exceeds the call's submitted message count.
    pub fn submitted(self, from: usize) -> Result<Vec<&'a MessageNode>> {
        self.snapshot
            .message_path(self.path.tip.as_deref(), self.path.length, from)
    }

    /// Project input from the given offset, paired with indices in the original request.
    /// All request-only instructions appear at the end, including those before the offset.
    ///
    /// # Errors
    /// Returns an error if `from` exceeds the call's submitted message count.
    ///
    /// # Panics
    /// Panics if a resolved instruction node is missing from the validated snapshot.
    pub fn projected_input(
        self,
        from: usize,
    ) -> Result<impl Iterator<Item = (usize, &'a MessageNode)>> {
        let instructions = self.request_instructions.iter().map(move |(index, id)| {
            (
                *index,
                self.snapshot.node(id).expect("validated instruction node"),
            )
        });
        Ok(self
            .submitted(from)?
            .into_iter()
            .enumerate()
            .filter(|(_, node)| !node.message.is_request_instruction())
            .map(move |(offset, node)| (from + offset, node))
            .chain(instructions))
    }
}

impl fmt::Debug for ThreadCall<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ThreadCall")
            .field("id", &self.id)
            .field("submitted_from", &self.submitted_from)
            .field("compaction", &self.compaction)
            .finish_non_exhaustive()
    }
}

impl PartialEq for ThreadCall<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
            && self.submitted_from == other.submitted_from
            && self.compaction == other.compaction
    }
}

impl Eq for ThreadCall<'_> {}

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

    /// First call in this history.
    #[must_use]
    pub fn root(self) -> ThreadCall<'a> {
        ThreadCall::new(self.snapshot, self.graph.lineage.root(self.index))
    }

    /// Calls in order from the root through the selected call.
    #[must_use]
    pub fn calls(self) -> Vec<ThreadCall<'a>> {
        self.graph
            .lineage
            .calls(self.index)
            .into_iter()
            .map(|entry| ThreadCall::new(self.snapshot, entry))
            .collect()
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
                GraphMessage::Submitted(node_idx) => &self.snapshot.nodes[*node_idx].message,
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
    pub fn labels(self) -> &'a BTreeMap<String, String> {
        self.info().map_or(&EMPTY_LABELS, |thread| thread.labels)
    }

    /// Whether this is the session's identified main thread.
    #[must_use]
    pub fn is_main(self) -> bool {
        self.id()
            .is_some_and(|id| self.graph.lineage.thread_graph().main() == Some(id))
    }

    /// The delegating parent thread and launch locations for this worker, when known.
    #[must_use]
    pub fn delegation(self) -> Option<Delegation<'a>> {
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
        Some(Delegation {
            parent: Self::new(self.snapshot, self.graph, index),
            launches: &parent.launches,
        })
    }

    /// Project the resolved call history, including earlier context windows, into
    /// contiguous [`Step`]s with colocated [`crate::Action`]s.
    #[must_use]
    pub fn steps(self) -> Vec<Step> {
        project_steps(&self.calls())
    }

    /// Project this thread into a consolidated [`Trajectory`] carrying steps,
    /// derived status, and unified lineage.
    #[must_use]
    pub fn to_trajectory(self) -> Trajectory {
        let steps = self.steps();
        let status = Trajectory::derive_status(&steps);
        let first_step_id = steps.first().map(|step| step.step_id);
        let session_id = self.snapshot.session();
        let trajectory_id = self.id().unwrap_or_else(|| self.tip()).to_owned();
        Trajectory::builder()
            .trajectory_id(trajectory_id)
            .maybe_session_id((!session_id.is_empty()).then(|| session_id.to_owned()))
            .maybe_title(self.label())
            .status(status)
            .maybe_lineage(self.lineage())
            .maybe_first_step_id(first_step_id)
            .steps(steps)
            .build()
    }

    /// Unified lineage descriptor for this thread when it has a resolved parent.
    #[must_use]
    pub fn lineage(self) -> Option<BranchLineage> {
        let delegation = self.delegation()?;
        let mut ancestors = Vec::new();
        let mut cursor = Some(delegation.parent);
        let mut guard = 0usize;
        while let Some(parent) = cursor {
            if guard > 64 {
                break;
            }
            guard += 1;
            if let Some(id) = parent.id() {
                ancestors.push(id.to_owned());
            }
            cursor = parent.delegation().map(|d| d.parent);
        }
        ancestors.reverse();
        let depth = ancestors.len().max(1);
        Some(
            BranchLineage::builder()
                .parent_call_id(delegation.parent.tip())
                .maybe_parent_thread_id(delegation.parent.id())
                .reason(LineageReason::Subagent)
                .maybe_anchor(delegation.launches.first().cloned())
                .ancestor_thread_ids(ancestors)
                .depth(depth)
                .provenance(if delegation.launches.is_empty() {
                    Provenance::Supplied
                } else {
                    Provenance::Inferred
                })
                .build(),
        )
    }

    /// Terminal histories for this thread or, without an identity, this call-history root.
    ///
    /// Tips are ordered by descending capture order.
    pub fn tips(self) -> impl ExactSizeIterator<Item = Self> + 'a {
        Self::from_indices(
            self.snapshot,
            self.graph,
            self.graph.lineage.thread_tips(self.index),
        )
    }

    fn info(self) -> Option<ThreadInfo<'a>> {
        self.graph.lineage.thread_for_call(self.tip())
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
            .field("tip", &self.tip())
            .finish_non_exhaustive()
    }
}
