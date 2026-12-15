//! Compact captures with shared submitted message paths.

use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap, hash_map::Entry},
    sync::OnceLock,
};

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use mpx_model::{Block, Message, ToolOutput};
use serde::{Deserialize, Serialize};

use super::MessageGraph;
use crate::{CallMetrics, CallRecord, Error, Event, ObservedCall, ObservedMessageNode, Result};

/// Owned, serializable evidence for a graph, without its indexes or derived histories.
///
/// Use [`MessageGraph::into_parts`] to export an existing graph and
/// [`MessageGraph::try_from`] to validate and restore a snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GraphParts {
    /// Session identifier.
    pub session: String,
    /// Shared submitted messages, in arbitrary order.
    pub nodes: Vec<MessageNode>,
    /// Captured paths, in arbitrary order. Each envelope carries its own sequence.
    pub calls: Vec<CallPath>,
    /// Runtime evidence in ingestion order.
    pub events: Vec<Event>,
    /// Measurements supplied separately from the events.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metrics: BTreeMap<String, CallMetrics>,
}

impl TryFrom<GraphParts> for MessageGraph {
    type Error = Error;

    fn try_from(parts: GraphParts) -> Result<Self> {
        Self::from_parts(parts.session, parts.nodes, parts.calls, parts.events)
            .map(|graph| graph.with_call_metrics(parts.metrics))
    }
}

// Equality compares captured evidence, independent of indexes and metric enrichment.
impl PartialEq for MessageGraph {
    fn eq(&self, other: &Self) -> bool {
        self.session == other.session
            && self.calls.len() == other.calls.len()
            && self
                .calls
                .iter()
                .all(|path| other.call_path(&path.envelope.id) == Some(path))
            && self.events.len() == other.events.len()
            && self.events.iter().all(|e| {
                other
                    .event_ids
                    .get(&e.id)
                    .is_some_and(|&i| other.events[i] == *e)
            })
            && self.node_index.len() == other.node_index.len()
            && self.node_index.iter().all(|(id, &idx)| {
                other
                    .node_index
                    .get(id)
                    .is_some_and(|&other_idx| self.nodes[idx] == other.nodes[other_idx])
            })
    }
}

impl MessageGraph {
    /// Start a session capture with no calls.
    #[must_use]
    pub fn new(session_id: impl Into<String>) -> Self {
        Self {
            session: session_id.into(),
            events: Vec::new(),
            event_ids: HashMap::new(),
            nodes: Vec::new(),
            node_index: BTreeMap::new(),
            recent_path: Vec::new(),
            calls: Vec::new(),
            call_index: HashMap::new(),
            capture_order: OnceLock::new(),
            annotations: OnceLock::new(),
            metrics: BTreeMap::new(),
            resolved: OnceLock::new(),
        }
    }

    /// Move the compact capture out of the graph without cloning any payloads.
    /// Use [`Self::call_paths`] for a borrowed view in capture order.
    #[must_use]
    pub fn into_parts(self) -> GraphParts {
        GraphParts {
            session: self.session,
            nodes: self.nodes,
            calls: self.calls,
            events: self.events,
            metrics: self.metrics,
        }
    }

    /// Restore a session from its shared message nodes, call paths, and events.
    /// Use [`Self::from_calls`] when you have complete call records.
    ///
    /// # Errors
    /// Returns an error for invalid, duplicate, or unreachable records.
    pub fn from_parts(
        session_id: impl Into<String>,
        nodes: impl IntoIterator<Item = MessageNode>,
        calls: impl IntoIterator<Item = CallPath>,
        events: impl IntoIterator<Item = Event>,
    ) -> Result<Self> {
        let mut graph = Self::new(session_id);
        for node in nodes {
            let idx = graph.nodes.len();
            if graph.node_index.insert(node.id.clone(), idx).is_some() {
                return Err(Error::Invalid("duplicate message node"));
            }
            graph.nodes.push(node);
        }
        for call in calls {
            graph.insert_path(call)?;
        }
        for event in events {
            graph.push_event(event)?;
        }
        graph.validate()?;
        Ok(graph)
    }

    /// Compact captured calls by sharing identical submitted prefixes.
    ///
    /// ```
    /// use mpx_graph::{CallRecord, MessageGraph};
    /// use mpx_model::{Message, ModelRequest, ModelResponse};
    ///
    /// fn main() -> mpx_graph::Result<()> {
    ///     let question = Message::user("What is six times seven?");
    ///     let first = CallRecord::new(
    ///         "a", 1, ModelRequest::new("model", [question.clone()]), ModelResponse::text("42"),
    ///     );
    ///     let follow_up = ModelRequest::new("model", [
    ///         question, Message::assistant("42"), Message::user("And twice that?"),
    ///     ]);
    ///     let second = CallRecord::new("b", 2, follow_up, ModelResponse::text("84"));
    ///
    ///     let graph = MessageGraph::from_calls("session", [second, first])?;
    ///     let thread = graph.main_or_latest().unwrap();
    ///     assert_eq!(thread.root().id(), "a");
    ///     assert_eq!(thread.tip_id(), "b");
    ///     assert_eq!(thread.messages().len(), 4);
    ///     assert_eq!(graph.call("b").unwrap().request.messages.len(), 3);
    ///     Ok(())
    /// }
    /// ```
    ///
    /// # Errors
    /// Returns an error for invalid or duplicate calls or unencodable messages.
    pub fn from_calls(
        session_id: impl Into<String>,
        records: impl IntoIterator<Item = CallRecord>,
    ) -> Result<Self> {
        let mut graph = Self::new(session_id);
        for record in records {
            graph.push_call(record)?;
        }
        Ok(graph)
    }

    /// Add one captured call, including a failed or interrupted call.
    ///
    /// # Errors
    /// Returns an error for an invalid or duplicate call or unencodable message.
    pub fn push_call(&mut self, mut record: CallRecord) -> Result<()> {
        if self.call_index.contains_key(&record.id) {
            return Err(Error::Invalid("duplicate call ID"));
        }
        record.validate()?;
        let submitted = std::mem::take(&mut record.request.messages);
        let length = submitted.len();
        let mut shared = 0;
        for (&index, message) in self.recent_path.iter().zip(&submitted) {
            if !self.nodes[index].matches(message)? {
                break;
            }
            shared += 1;
        }

        // Stage the suffix before changing any index. A failed encoding must
        // leave the existing paths and all derived views intact.
        let mut tip = self.recent_path[..shared]
            .last()
            .map(|&i| self.nodes[i].id.clone());
        let mut suffix = Vec::with_capacity(length - shared);
        for message in submitted.into_iter().skip(shared) {
            let node = MessageNode::new(tip, message)?;
            tip = Some(node.id.clone());
            suffix.push(node);
        }
        self.recent_path.truncate(shared);
        for node in suffix {
            let index = *self.node_index.entry(node.id.clone()).or_insert_with(|| {
                let index = self.nodes.len();
                self.nodes.push(node);
                index
            });
            self.recent_path.push(index);
        }
        self.insert_path(CallPath {
            tip,
            length,
            envelope: record,
        })
    }

    fn insert_path(&mut self, path: CallPath) -> Result<()> {
        let Entry::Vacant(entry) = self.call_index.entry(path.envelope.id.clone()) else {
            return Err(Error::Invalid("duplicate call ID"));
        };
        entry.insert(self.calls.len());
        self.calls.push(path);
        self.capture_order.take();
        self.annotations.take();
        self.resolved.take();
        Ok(())
    }

    /// Append evidence independently of call order.
    /// # Errors
    /// Rejects invalid events and conflicting duplicate identities.
    pub fn push_event(&mut self, event: Event) -> Result<()> {
        event.validate()?;
        if let Some(&i) = self.event_ids.get(&event.id) {
            return if self.events[i] == event {
                Ok(())
            } else {
                Err(Error::Invalid("conflicting runtime event"))
            };
        }
        self.event_ids.insert(event.id.clone(), self.events.len());
        self.events.push(event);
        self.annotations.take();
        Ok(())
    }

    /// All runtime observations in ingestion order.
    #[must_use]
    pub fn events(&self) -> &[Event] {
        &self.events
    }

    /// The session this capture represents.
    #[must_use]
    pub fn session(&self) -> &str {
        &self.session
    }

    /// Distinct submitted message nodes, ordered by ID.
    pub fn nodes(&self) -> impl ExactSizeIterator<Item = &MessageNode> {
        self.node_index.values().map(|&idx| &self.nodes[idx])
    }

    /// Complete records in capture order, with ties broken by call ID.
    ///
    /// Each record is reconstructed as you iterate. Use [`Self::call_paths`]
    /// to inspect metadata and outcomes without copying shared inputs.
    pub fn calls(&self) -> impl ExactSizeIterator<Item = CallRecord> + DoubleEndedIterator {
        self.call_paths().map(|path| path.to_record(self))
    }

    /// Borrow compact paths in the same capture order as [`Self::calls`].
    pub fn call_paths(&self) -> impl ExactSizeIterator<Item = &CallPath> + DoubleEndedIterator {
        let order = self.capture_order.get_or_init(|| {
            let mut indices: Vec<_> = (0..self.calls.len()).collect();
            indices.sort_unstable_by_key(|&i| {
                let record = &self.calls[i].envelope;
                (record.sequence, &record.id)
            });
            indices
        });
        order.iter().map(|&i| &self.calls[i])
    }

    /// Borrow the compact path and envelope for a captured call.
    #[must_use]
    pub fn call_path(&self, id: &str) -> Option<&CallPath> {
        self.call_index.get(id).map(|&i| &self.calls[i])
    }

    /// Reconstruct a captured call, including the original submitted messages.
    #[must_use]
    pub fn call(&self, id: &str) -> Option<CallRecord> {
        self.call_path(id).map(|path| path.to_record(self))
    }

    /// Consume the graph to recover one call without cloning its messages or outcome.
    /// Other calls and events are discarded, even if the requested ID is missing.
    /// Use [`Self::call`] to retain the graph for further queries.
    #[must_use]
    pub fn into_call(mut self, id: &str) -> Option<CallRecord> {
        let path = self.calls.swap_remove(*self.call_index.get(id)?);
        let mut record = path.envelope;
        let messages = &mut record.request.messages;
        messages.reserve(path.length);
        // A validated path visits each slot at most once, in reverse order.
        let mut nodes: Vec<_> = self.nodes.into_iter().map(Some).collect();
        let mut tip = path.tip;
        while let Some(id) = tip {
            let node = nodes[self.node_index[&id]].take()?;
            messages.push(node.message);
            tip = node.parent;
        }
        messages.reverse();
        Some(record)
    }

    /// The original submitted path for a call, in submission order.
    #[must_use]
    pub fn submitted_nodes(&self, id: &str) -> Option<Vec<&MessageNode>> {
        Some(self.call_path(id)?.nodes(self, 0))
    }

    /// Visit submitted messages newest first without allocating the full path.
    /// Use `take` to read only the latest inputs to a long conversation.
    pub fn submitted_nodes_rev<'a>(
        &'a self,
        id: &str,
    ) -> Option<impl ExactSizeIterator<Item = &'a MessageNode> + use<'a>> {
        Some(self.call_path(id)?.ancestors(self))
    }

    /// Look up one submitted node by call ID and zero-based request index.
    #[must_use]
    pub fn submitted_node(&self, id: &str, index: usize) -> Option<&MessageNode> {
        let path = self.call_path(id)?;
        let distance = path.length.checked_sub(1)?.checked_sub(index)?;
        path.ancestors(self).nth(distance)
    }

    /// Look up a shared message node by its stable ID.
    #[must_use]
    pub fn node(&self, id: &str) -> Option<&MessageNode> {
        self.node_index.get(id).map(|&idx| &self.nodes[idx])
    }

    /// Validate a compact graph before restoring it.
    ///
    /// # Errors
    /// Returns an error for invalid references, mismatched keys, or invalid calls.
    fn validate(&self) -> Result<()> {
        for (id, &idx) in &self.node_index {
            self.nodes[idx].validate_key(id)?;
        }
        // None marks a node on the current walk; Some stores its validated depth.
        let mut depths = HashMap::<&str, Option<usize>>::new();
        let mut path = Vec::new();
        for call in &self.calls {
            if !call.envelope.request.messages.is_empty() {
                return Err(Error::Invalid("call envelope mismatch"));
            }
            call.envelope.validate()?;

            let mut next = call.tip.as_deref();
            let mut depth = 0;
            while let Some(node) = next {
                match depths.entry(node) {
                    Entry::Occupied(entry) => {
                        depth = entry.get().ok_or(Error::Invalid("message path cycle"))?;
                        break;
                    }
                    Entry::Vacant(entry) => {
                        entry.insert(None);
                    }
                }
                path.push(node);
                next = self
                    .node(node)
                    .ok_or(Error::Invalid("missing message node"))?
                    .parent
                    .as_deref();
            }
            while let Some(node) = path.pop() {
                depth += 1;
                depths.insert(node, Some(depth));
            }
            if depth != call.length {
                return Err(Error::Invalid("call path length mismatch"));
            }
        }
        if depths.len() != self.nodes.len() {
            return Err(Error::Invalid("unreachable message node"));
        }
        Ok(())
    }
}

/// One submitted message and its link to the preceding message.
///
/// Calls share a node when they submit the same message after the same prefix.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct MessageNode {
    /// Stable key derived from the parent ID and normalized message.
    pub id: String,
    /// ID of the preceding node, if any.
    pub parent: Option<String>,
    /// Exact normalized message.
    pub message: Message,
}

impl MessageNode {
    pub(super) fn observe(&self) -> ObservedMessageNode<'_> {
        ObservedMessageNode {
            parent: self.parent.as_deref(),
            message: Cow::Borrowed(&self.message),
        }
    }

    fn new(parent: Option<String>, message: Message) -> Result<Self> {
        let id = Self::digest(parent.as_deref(), &message)?;
        Ok(Self {
            id,
            parent,
            message,
        })
    }

    fn digest(parent: Option<&str>, message: &Message) -> Result<String> {
        let mut canonical = serde_json::to_value(message)?;
        canonical.sort_all_objects();
        digest(&(parent, canonical))
    }

    // The parent is already known to match. Plain text, media and tool
    // strings have an unambiguous representation. JSON equality can conflate
    // 0.0 with -0.0, so check the stable key for other payloads.
    fn matches(&self, message: &Message) -> Result<bool> {
        fn plain(block: &Block) -> bool {
            match block {
                Block::Text(text) => text.annotations().is_empty(),
                Block::Image(_) | Block::Audio(_) | Block::File(_) | Block::Refusal(_) => true,
                Block::ToolCall(call) => call.seal.is_none(),
                Block::ToolResult(result) => matches!(&result.output,
                    ToolOutput::Content(parts) if parts.iter().all(plain)),
                _ => false,
            }
        }
        if self.message != *message {
            return Ok(false);
        }
        if !message.has_extensions() && message.content.iter().all(plain) {
            return Ok(true);
        }
        Ok(self.id == Self::digest(self.parent.as_deref(), message)?)
    }

    /// Check the key against the normalized message and its parent.
    ///
    /// # Errors
    /// Returns an error for an invalid message or mismatched identifier.
    fn validate_key(&self, id: &str) -> Result<()> {
        if id != self.id || self.id != Self::digest(self.parent.as_deref(), &self.message)? {
            return Err(Error::Invalid("message node key mismatch"));
        }
        Ok(())
    }
}

/// A call whose messages are stored in a shared path.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct CallPath {
    /// Tip of the submitted message path.
    pub tip: Option<String>,
    /// Number of submitted messages on that path.
    pub length: usize,
    /// Normalized call envelope with its messages stored in the shared path.
    pub envelope: CallRecord,
}

impl CallPath {
    pub(super) fn observe<'a>(
        &'a self,
        call_index: usize,
        agent: Option<&'a str>,
        kind: crate::CallKind,
    ) -> ObservedCall<'a> {
        ObservedCall {
            id: &self.envelope.id,
            sequence: self.envelope.sequence,
            call_index,
            kind,
            agent,
            links: &self.envelope.links,
            tip: self.tip.as_deref(),
            length: self.length,
            protocol: self.envelope.response_protocol(),
            previous_response_id: self
                .envelope
                .previous_response()
                .map(mpx_model::ResponseId::as_str),
            response_id: self
                .envelope
                .outcome
                .response_id()
                .map(mpx_model::ResponseId::as_str),
            reply: self.envelope.outcome.reply(),
            interrupted: matches!(
                self.envelope.outcome,
                crate::CallOutcome::Interrupted { .. }
            ),
            user_agent: self.envelope.user_agent.as_deref(),
            thread: self.envelope.thread.as_ref().map(Cow::Borrowed),
        }
    }

    // Paths are validated at construction and cannot be edited through the graph.
    fn ancestors<'a>(
        &self,
        graph: &'a MessageGraph,
    ) -> impl ExactSizeIterator<Item = &'a MessageNode> + use<'a> {
        let mut next = self.tip.as_deref().and_then(|id| graph.node(id));
        (0..self.length).map(move |_| {
            let node = next.expect("validated message path");
            next = node.parent.as_deref().and_then(|id| graph.node(id));
            node
        })
    }

    fn nodes<'a>(&self, graph: &'a MessageGraph, from: usize) -> Vec<&'a MessageNode> {
        let count = self.length - from;
        let mut nodes = Vec::with_capacity(count);
        nodes.extend(self.ancestors(graph).take(count));
        nodes.reverse();
        nodes
    }

    pub(super) fn messages<'a>(
        &self,
        graph: &'a MessageGraph,
        from: usize,
    ) -> impl ExactSizeIterator<Item = &'a Message> {
        self.nodes(graph, from)
            .into_iter()
            .map(|node| &node.message)
    }

    pub(super) fn to_record(&self, graph: &MessageGraph) -> CallRecord {
        let mut record = self.envelope.clone();
        record.request.messages.reserve(self.length);
        record
            .request
            .messages
            .extend(self.ancestors(graph).map(|node| node.message.clone()));
        record.request.messages.reverse();
        record
    }
}

fn digest(value: &impl Serialize) -> Result<String> {
    Ok(URL_SAFE_NO_PAD.encode(mpx_model::json::digest_counted(value)?.0))
}
