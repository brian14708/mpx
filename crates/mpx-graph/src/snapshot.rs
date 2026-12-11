//! Compact captures with shared submitted message paths.

use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap, hash_map::Entry},
};

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use mpx_protocol::Message;
use serde::Serialize;

use crate::{CallRecord, Error, ObservedCall, ObservedMessageNode, Result};

/// One session's captured calls and their shared, exact submitted message paths.
#[derive(Debug, Clone)]
pub struct Snapshot {
    session: String,
    pub(crate) nodes: Vec<MessageNode>,
    pub(crate) node_index: BTreeMap<String, usize>,
    pub(crate) calls: BTreeMap<String, CallPath>,
}

impl PartialEq for Snapshot {
    fn eq(&self, other: &Self) -> bool {
        self.session == other.session
            && self.calls == other.calls
            && self.node_index.len() == other.node_index.len()
            && self.node_index.iter().all(|(id, &idx)| {
                other
                    .node_index
                    .get(id)
                    .is_some_and(|&other_idx| self.nodes[idx] == other.nodes[other_idx])
            })
    }
}

impl Snapshot {
    /// Start a session capture with no calls.
    #[must_use]
    pub fn empty(session_id: impl Into<String>) -> Self {
        Self {
            session: session_id.into(),
            nodes: Vec::new(),
            node_index: BTreeMap::new(),
            calls: BTreeMap::new(),
        }
    }

    /// Validate and index compact capture data.
    ///
    /// # Errors
    /// Returns an error for invalid, duplicate, or unreachable records.
    pub fn new(
        session_id: impl Into<String>,
        nodes: impl IntoIterator<Item = MessageNode>,
        calls: impl IntoIterator<Item = CallPath>,
    ) -> Result<Self> {
        let mut snapshot = Self::empty(session_id);
        for node in nodes {
            let idx = snapshot.nodes.len();
            if snapshot.node_index.insert(node.id.clone(), idx).is_some() {
                return Err(Error::Invalid("duplicate message node"));
            }
            snapshot.nodes.push(node);
        }
        for call in calls {
            if snapshot
                .calls
                .insert(call.envelope.id.clone(), call)
                .is_some()
            {
                return Err(Error::Invalid("duplicate call ID"));
            }
        }
        snapshot.validate()?;
        Ok(snapshot)
    }

    /// Compact captured calls by sharing identical submitted prefixes.
    ///
    /// # Errors
    /// Returns an error for invalid or duplicate calls or unencodable messages.
    pub fn from_calls(
        session_id: impl Into<String>,
        records: impl IntoIterator<Item = CallRecord>,
    ) -> Result<Self> {
        let mut snapshot = Self::empty(session_id);
        let mut nodes = HashMap::new();
        for record in records {
            snapshot.check_record(&record)?;
            let call = CallPath::split(record, |node| {
                nodes.entry(node.id.clone()).or_insert(node);
            })?;
            snapshot.calls.insert(call.envelope.id.clone(), call);
        }
        snapshot.nodes.reserve(nodes.len());
        for (id, node) in nodes {
            let idx = snapshot.nodes.len();
            snapshot.nodes.push(node);
            snapshot.node_index.insert(id, idx);
        }
        Ok(snapshot)
    }

    /// Add a completed call to the capture.
    ///
    /// # Errors
    /// Returns an error for an invalid or duplicate call or unencodable message.
    pub fn push(&mut self, record: CallRecord) -> Result<()> {
        self.check_record(&record)?;
        let mut nodes = Vec::with_capacity(record.request.messages.len());
        let call = CallPath::split(record, |node| nodes.push(node))?;
        for node in nodes {
            if let std::collections::btree_map::Entry::Vacant(entry) =
                self.node_index.entry(node.id.clone())
            {
                let idx = self.nodes.len();
                self.nodes.push(node);
                entry.insert(idx);
            }
        }
        self.calls.insert(call.envelope.id.clone(), call);
        Ok(())
    }

    fn check_record(&self, record: &CallRecord) -> Result<()> {
        if self.calls.contains_key(&record.id) {
            return Err(Error::Invalid("duplicate call ID"));
        }
        record.validate()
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

    /// Captured calls with compact submitted paths.
    pub fn calls(&self) -> impl ExactSizeIterator<Item = &CallPath> {
        self.calls.values()
    }

    /// Borrow the compact path and envelope for a captured call.
    #[must_use]
    pub fn call_path(&self, id: &str) -> Option<&CallPath> {
        self.calls.get(id)
    }

    /// Reconstruct a captured call, including the original submitted messages.
    #[must_use]
    pub fn call(&self, id: &str) -> Option<CallRecord> {
        self.call_path(id)
            .cloned()
            .map(|call| call.into_record(self))
    }

    /// Read a suffix of a call's original submitted path in submission order.
    ///
    /// # Errors
    /// Returns an error for an unknown call or invalid offset.
    pub fn submitted(&self, id: &str, from: usize) -> Result<Vec<&MessageNode>> {
        let call = self
            .call_path(id)
            .ok_or(Error::Invalid("unknown call ID"))?;
        self.message_path(call.tip.as_deref(), call.length, from)
    }

    pub(crate) fn node(&self, id: &str) -> Option<&MessageNode> {
        self.node_index.get(id).map(|&idx| &self.nodes[idx])
    }

    pub(crate) fn message_path(
        &self,
        next: Option<&str>,
        length: usize,
        prefix: usize,
    ) -> Result<Vec<&MessageNode>> {
        let length = length
            .checked_sub(prefix)
            .ok_or(Error::Invalid("message path prefix length"))?;
        let mut path = Vec::with_capacity(length);
        let mut next = next;
        while path.len() < length {
            let id = next.ok_or(Error::Invalid("message path length"))?;
            let node = self
                .node(id)
                .ok_or(Error::Invalid("missing message node"))?;
            path.push(node);
            next = node.parent.as_deref();
        }
        if next.is_some() != (prefix != 0) {
            return Err(Error::Invalid("message path length or cycle"));
        }
        path.reverse();
        Ok(path)
    }

    /// Validate a compact snapshot before restoring it.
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
        for (id, call) in &self.calls {
            if id.is_empty()
                || id != &call.envelope.id
                || !call.envelope.request.messages.is_empty()
            {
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
#[derive(Debug, Clone, PartialEq)]
pub struct MessageNode {
    /// Stable key derived from the parent ID and normalized message.
    pub id: String,
    /// ID of the preceding node, if any.
    pub parent: Option<String>,
    /// Exact normalized message.
    pub message: Message,
}

impl MessageNode {
    pub(crate) fn observe(&self) -> ObservedMessageNode<'_> {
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

    /// Check the key against the normalized message and its parent.
    ///
    /// # Errors
    /// Returns an error for an invalid message or mismatched identifier.
    pub(crate) fn validate_key(&self, id: &str) -> Result<()> {
        if id != self.id || self.id != Self::digest(self.parent.as_deref(), &self.message)? {
            return Err(Error::Invalid("message node key mismatch"));
        }
        Ok(())
    }
}

/// A call whose messages are stored in a shared path.
#[derive(Debug, Clone, PartialEq, serde::Deserialize, Serialize)]
pub struct CallPath {
    /// Tip of the submitted message path.
    pub tip: Option<String>,
    /// Number of submitted messages on that path.
    pub length: usize,
    /// Normalized call envelope with its messages stored in the shared path.
    pub envelope: CallRecord,
}

impl CallPath {
    pub(crate) fn observe(&self) -> ObservedCall<'_> {
        ObservedCall {
            id: &self.envelope.id,
            sequence: self.envelope.sequence,
            kind: self.envelope.kind,
            agent: self.envelope.agent.as_deref(),
            tip: self.tip.as_deref(),
            length: self.length,
            previous_response_id: self
                .envelope
                .previous_response()
                .map(mpx_protocol::ResponseId::as_str),
            response_id: self.envelope.outcome.response_id(),
            reply: self.envelope.outcome.reply(),
            interrupted: matches!(
                self.envelope.outcome,
                crate::CallOutcome::Interrupted { .. }
            ),
            user_agent: self.envelope.user_agent.as_deref(),
            thread: self.envelope.thread.as_ref().map(Cow::Borrowed),
        }
    }

    /// Reconstruct the originally submitted call using its shared message path.
    pub(crate) fn into_record(mut self, snapshot: &Snapshot) -> CallRecord {
        self.envelope.request.messages = snapshot
            .message_path(self.tip.as_deref(), self.length, 0)
            .expect("validated snapshot call path")
            .into_iter()
            .map(|node| node.message.clone())
            .collect();
        self.envelope
    }

    /// Build the compact envelope and submitted nodes of one call.
    ///
    /// # Errors
    /// Returns an error if a normalized message cannot be encoded.
    fn split(mut envelope: CallRecord, mut store: impl FnMut(MessageNode)) -> Result<Self> {
        let submitted = std::mem::take(&mut envelope.request.messages);
        let length = submitted.len();
        let mut tip = None;
        for message in submitted {
            let node = MessageNode::new(tip, message)?;
            tip = Some(node.id.clone());
            store(node);
        }
        Ok(Self {
            tip,
            length,
            envelope,
        })
    }
}

fn digest(value: &impl Serialize) -> Result<String> {
    Ok(URL_SAFE_NO_PAD.encode(mpx_protocol::json::digest_counted(value)?.0))
}
