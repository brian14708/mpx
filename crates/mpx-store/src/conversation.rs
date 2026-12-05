//! Reconstructs conversation history from model calls supplied by an application.
//!
//! Use one graph per authorized conversation. Supply the
//! client-facing model request and response, including the response ID and the
//! reply the client can replay.
//! The graph serializes as a sequence of call records in capture order and rebuilds
//! its indexes on deserialization.
//!
//! Build records directly or capture them with the Tower gateway integration.
//!
//! ```
//! use mpx_protocol::{ContentBlock, Message, ModelRequest, ModelResponse, Role};
//! use mpx_store::{CallOutcome, CallRecord, conversation::ConversationGraph};
//!
//! let request = ModelRequest::builder()
//!     .model("example")
//!     .messages(vec![Message::text(Role::User, "Hello")])
//!     .build();
//! let response = ModelResponse::builder()
//!     .id("reply-1")
//!     .model("example")
//!     .content(vec![ContentBlock::text("Hi")])
//!     .build();
//! let call = CallRecord::builder()
//!     .id("call-1")
//!     .sequence(1)
//!     .request(request.clone())
//!     .outcome(CallOutcome::complete(response))
//!     .build();
//! let graph = ConversationGraph::from_records([call])?;
//! assert_eq!(graph.request("call-1"), Some(&request));
//! # Ok::<(), mpx_store::conversation::ConversationError>(())
//! ```

use std::{
    borrow::Cow,
    cmp::Reverse,
    collections::{BTreeMap, HashMap, HashSet},
};

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use mpx_protocol::{ContentBlock, Message, ModelRequest, ResponseId};

use crate::CallRecord;

/// An identifier local to the current graph. Inserting a late record can rebuild
/// the graph and reassign these IDs. Call IDs are stable across rebuilds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct MessageId(usize);

/// The history immediately preceding a message or call.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Parent {
    /// The start of a branch.
    Root,
    /// A message on a known branch.
    Message(MessageId),
    /// Unavailable or ambiguous history named by a response ID.
    External(ResponseId),
}

/// A message at a particular position in a conversation.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct MessageNode {
    /// Identifier within the graph.
    pub id: MessageId,
    /// History immediately before the message.
    pub parent: Parent,
    /// Message as observed in a request or replayable reply.
    pub message: Message,
}

/// A call and its position in the conversation.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Call {
    /// Original record supplied by the application.
    pub record: CallRecord,
    /// End of the call's input history.
    pub input: Parent,
    /// The replayable reply from a complete outcome.
    pub output: Option<MessageId>,
}

/// The known input history for a call in conversation order.
#[non_exhaustive]
#[derive(Debug)]
pub struct History<'a> {
    /// Known message nodes from the start of the branch through the call's input.
    pub messages: Vec<&'a MessageNode>,
    /// Response ID preceding the known messages, when its history is unavailable.
    pub external_parent: Option<&'a ResponseId>,
}

/// The position of a tool call within a message.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ToolCallLocation {
    /// Message containing the call.
    pub message: MessageId,
    /// Index into that message's content blocks.
    pub block_index: usize,
}

/// A record could not be added to a conversation graph.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ConversationError {
    /// The call ID already identifies a different record.
    #[error("conflicting records for call {id:?}")]
    ConflictingCall {
        /// Call ID shared by conflicting records.
        id: String,
    },
}

/// An in-memory conversation with branches and per-call request recovery.
///
/// Messages under the same parent are shared when their values are equal.
/// Each distinct call keeps its own record, including when its reply is shared.
#[derive(Debug, Default)]
pub struct ConversationGraph {
    nodes: Vec<MessageNode>,
    children: HashMap<Parent, Vec<MessageId>>,
    calls: BTreeMap<String, Call>,
    responses: HashMap<String, Option<MessageId>>,
    referenced_responses: HashSet<String>,
    latest: Option<(u64, String)>,
}

impl ConversationGraph {
    /// Starts an empty graph.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Rebuilds a graph from records in any order. Identical records for the same
    /// call are idempotent. Missing, ambiguous, and cyclic response references
    /// remain external.
    ///
    /// # Errors
    /// Returns an error when the same call ID has conflicting records.
    pub fn from_records(
        records: impl IntoIterator<Item = CallRecord>,
    ) -> Result<Self, ConversationError> {
        let mut unique = BTreeMap::new();
        for record in records {
            match unique.entry(record.id.clone()) {
                std::collections::btree_map::Entry::Vacant(entry) => {
                    entry.insert(record);
                }
                std::collections::btree_map::Entry::Occupied(entry) if entry.get() == &record => {}
                std::collections::btree_map::Entry::Occupied(_) => {
                    return Err(ConversationError::ConflictingCall { id: record.id });
                }
            }
        }
        Ok(Self::build(unique.into_values().collect()))
    }

    /// Adds an observation. Returns `false` when the same record is already present.
    /// A late record can resolve external parents and rebuild the affected view.
    ///
    /// # Errors
    /// Returns an error when the same call ID has a conflicting record.
    pub fn record(&mut self, record: CallRecord) -> Result<bool, ConversationError> {
        if let Some(existing) = self.call(&record.id) {
            return if existing.record == record {
                Ok(false)
            } else {
                Err(ConversationError::ConflictingCall { id: record.id })
            };
        }
        let out_of_order = self
            .latest
            .as_ref()
            .is_some_and(|(sequence, id)| record.order() < (*sequence, id.as_str()));
        let has_dependents = record
            .outcome
            .response_id()
            .is_some_and(|id| self.referenced_responses.contains(id));
        let self_reference = record
            .previous_response()
            .map(ResponseId::as_str)
            .is_some_and(|id| record.outcome.response_id() == Some(id));
        if out_of_order || has_dependents || self_reference {
            let mut records: Vec<_> = std::mem::take(&mut self.calls)
                .into_values()
                .map(|call| call.record)
                .collect();
            records.push(record);
            *self = Self::build(records);
        } else {
            self.append(record, true);
        }
        Ok(true)
    }

    /// Returns the messages in the current graph.
    #[must_use]
    pub fn nodes(&self) -> &[MessageNode] {
        &self.nodes
    }

    /// Gets a message by its graph-local identifier.
    #[must_use]
    pub fn node(&self, id: MessageId) -> Option<&MessageNode> {
        self.nodes.get(id.0)
    }

    /// Iterates over calls in call ID order.
    pub fn calls(&self) -> impl ExactSizeIterator<Item = &Call> {
        self.calls.values()
    }

    /// Gets a call by its stable identifier.
    #[must_use]
    pub fn call(&self, id: &str) -> Option<&Call> {
        self.calls.get(id)
    }

    /// Recovers the submitted model request, including its continuation reference.
    #[must_use]
    pub fn request(&self, id: &str) -> Option<&ModelRequest> {
        self.call(id).map(|call| &call.record.request)
    }

    /// Resolves the known history through the input of a call.
    #[must_use]
    pub fn history(&self, id: &str) -> Option<History<'_>> {
        let mut parent = &self.call(id)?.input;
        let mut messages = Vec::new();
        while let Parent::Message(id) = parent {
            let node = &self.nodes[id.0];
            messages.push(node);
            parent = &node.parent;
        }
        messages.reverse();
        let external_parent = match parent {
            Parent::External(id) => Some(id),
            _ => None,
        };
        Some(History {
            messages,
            external_parent,
        })
    }

    /// Select the eligible call with the most known input messages, including continuations.
    /// Ties favor the earliest capture order, then the smallest call ID.
    #[must_use]
    pub fn longest_history_call(&self, eligible: impl Fn(&Call) -> bool) -> Option<&Call> {
        let mut lengths = Vec::with_capacity(self.nodes.len());
        let length = |parent: &Parent, lengths: &[usize]| match parent {
            Parent::Message(id) => lengths[id.0],
            Parent::Root | Parent::External(_) => 0,
        };
        // A message's parent is interned before the message itself.
        for node in &self.nodes {
            lengths.push(length(&node.parent, &lengths) + 1);
        }
        self.calls()
            .filter(|call| eligible(call))
            .max_by_key(|call| (length(&call.input, &lengths), Reverse(call.record.order())))
    }

    /// Finds the nearest preceding call for a top-level tool result on its branch.
    /// Multiple calls with the same ID in that message leave the result ambiguous.
    #[must_use]
    pub fn tool_call_for_result(
        &self,
        message: MessageId,
        block_index: usize,
    ) -> Option<ToolCallLocation> {
        let mut node = self.node(message)?;
        let ContentBlock::ToolResult { call_id, .. } = node.message.content.get(block_index)?
        else {
            return None;
        };
        let mut preceding = &node.message.content[..block_index];
        loop {
            let mut calls = preceding.iter().enumerate().filter(
                |(_, block)| matches!(block, ContentBlock::ToolCall { id, .. } if id == call_id),
            );
            if let Some((block_index, _)) = calls.next() {
                return calls.next().is_none().then_some(ToolCallLocation {
                    message: node.id,
                    block_index,
                });
            }
            let Parent::Message(parent) = node.parent else {
                return None;
            };
            node = &self.nodes[parent.0];
            preceding = &node.message.content;
        }
    }

    fn build(mut records: Vec<CallRecord>) -> Self {
        records.sort_unstable_by(|left, right| left.order().cmp(&right.order()));
        let parents = resolve_parents(records.iter().map(|record| {
            (
                record.previous_response().map(ResponseId::as_str),
                record.outcome.response_id(),
            )
        }));

        let mut graph = Self::new();
        let mut records: Vec<_> = records.into_iter().map(Some).collect();
        let mut chain = Vec::new();
        for start in 0..records.len() {
            let mut next = Some(start);
            while let Some(index) = next {
                let Some(record) = records[index].take() else {
                    break;
                };
                chain.push((index, record));
                next = parents[index];
            }
            while let Some((index, record)) = chain.pop() {
                graph.append(record, parents[index].is_some());
            }
        }
        graph
    }

    fn append(&mut self, record: CallRecord, resolve_parent: bool) {
        let mut input = if let Some(previous) = record.previous_response() {
            self.referenced_responses
                .insert(previous.as_str().to_owned());
            match self.responses.get(previous.as_str()) {
                Some(Some(parent)) if resolve_parent => Parent::Message(*parent),
                _ => Parent::External(previous.clone()),
            }
        } else {
            Parent::Root
        };
        for message in &record.request.messages {
            input = Parent::Message(self.intern(input, Cow::Borrowed(message)));
        }
        let output = if let Some(reply) = record.outcome.reply() {
            let id = self.intern(input.clone(), reply);
            if let Some(response_id) = record.outcome.response_id() {
                self.responses
                    .entry(response_id.to_owned())
                    .and_modify(|entry| *entry = None)
                    .or_insert(Some(id));
            }
            Some(id)
        } else {
            None
        };
        if self
            .latest
            .as_ref()
            .is_none_or(|(sequence, id)| record.order() > (*sequence, id.as_str()))
        {
            self.latest = Some((record.sequence, record.id.clone()));
        }
        self.calls.insert(
            record.id.clone(),
            Call {
                record,
                input,
                output,
            },
        );
    }

    fn intern(&mut self, parent: Parent, message: Cow<'_, Message>) -> MessageId {
        let siblings = self.children.entry(parent.clone()).or_default();
        if let Some(&id) = siblings
            .iter()
            .find(|id| self.nodes[id.0].message == *message)
        {
            return id;
        }
        let id = MessageId(self.nodes.len());
        self.nodes.push(MessageNode {
            id,
            parent,
            message: message.into_owned(),
        });
        siblings.push(id);
        id
    }
}

/// Resolve each call’s (previous response ID, complete output response ID) pair.
/// Missing or duplicate response IDs and cyclic references remain unresolved.
#[must_use]
pub(crate) fn resolve_parents<Key: std::hash::Hash + Eq>(
    calls: impl IntoIterator<Item = (Option<Key>, Option<Key>)>,
) -> Vec<Option<usize>> {
    let mut responses = HashMap::new();
    let previous: Vec<_> = calls
        .into_iter()
        .enumerate()
        .map(|(index, (previous, response))| {
            if let Some(id) = response {
                responses
                    .entry(id)
                    .and_modify(|entry| *entry = None)
                    .or_insert(Some(index));
            }
            previous
        })
        .collect();
    let mut parents: Vec<_> = previous
        .into_iter()
        .map(|id| responses.get(&id?).copied().flatten())
        .collect();
    remove_parent_cycles(&mut parents);
    parents
}

pub(crate) fn remove_parent_cycles(parents: &mut [Option<usize>]) {
    let mut visited = vec![None; parents.len()];
    let mut path = Vec::new();
    for start in 0..parents.len() {
        let mut next = Some(start);
        while let Some(index) = next {
            if let Some((traversal, position)) = visited[index] {
                if traversal == start {
                    for &member in &path[position..] {
                        parents[member] = None;
                    }
                }
                break;
            }
            visited[index] = Some((start, path.len()));
            path.push(index);
            next = parents[index];
        }
        path.clear();
    }
}

impl Serialize for ConversationGraph {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut records: Vec<_> = self.calls().map(|call| &call.record).collect();
        records.sort_unstable_by(|left, right| left.order().cmp(&right.order()));
        records.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ConversationGraph {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Self::from_records(Vec::<CallRecord>::deserialize(deserializer)?)
            .map_err(serde::de::Error::custom)
    }
}
