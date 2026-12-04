use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap, HashSet},
};

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use mpx_protocol::{ContentBlock, Message, Role};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    CallRecord, ConversationKey, Error, ReadLimits, Result, conversation::resolve_parents,
};

/// Reversible representation of a normalized message.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StoredMessage {
    /// A plain ATIF text step with an exact inverse.
    Text {
        /// ATIF source, one of system, user, or agent.
        source: String,
        /// Text of the step.
        message: String,
    },
    /// An ATIF extension carrying the exact normalized message.
    Extended {
        /// MPX message including roles, ordered blocks, and provenance.
        mpx: Message,
    },
}

impl From<Message> for StoredMessage {
    fn from(message: Message) -> Self {
        let source = match message.role {
            Role::User => Some("user"),
            Role::Assistant => Some("agent"),
            Role::System => Some("system"),
            _ => None,
        };
        if let (Some(source), [ContentBlock::Text { text, extra: None }], None) =
            (source, message.content.as_slice(), &message.extra)
        {
            return Self::Text {
                source: source.to_owned(),
                message: text.clone(),
            };
        }
        Self::Extended { mpx: message }
    }
}

impl StoredMessage {
    /// Recover the original normalized message.
    ///
    /// # Errors
    /// Returns an error for an invalid text role.
    pub fn message(&self) -> Result<Message> {
        self.message_view().map(Cow::into_owned)
    }

    pub(crate) fn message_view(&self) -> Result<Cow<'_, Message>> {
        match self {
            Self::Text { source, message } => {
                let role = match source.as_str() {
                    "user" => Role::User,
                    "agent" => Role::Assistant,
                    "system" => Role::System,
                    _ => return Err(Error::Invalid("unknown ATIF message source")),
                };
                Ok(Cow::Owned(Message::text(role, message)))
            }
            Self::Extended { mpx } => Ok(Cow::Borrowed(mpx)),
        }
    }
}

/// An immutable message at a position in a submitted path.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MessageNode {
    /// Stable content-derived node key.
    pub id: String,
    /// Preceding node within the submitted path.
    pub parent: Option<String>,
    /// Exact reversible message representation.
    pub message: StoredMessage,
}

impl MessageNode {
    fn new(parent: Option<String>, message: StoredMessage) -> Result<Self> {
        let mut canonical = serde_json::to_value(&message)?;
        canonical.sort_all_objects();
        let id = digest(&(1_u8, &parent, canonical))?;
        Ok(Self {
            id,
            parent,
            message,
        })
    }
}

/// Compact details used to resolve continuations without decoding full calls.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CallHeader {
    /// Stable call ID.
    pub id: String,
    /// Ingress capture order.
    pub sequence: u64,
    /// Tip of the exact submitted message path.
    pub tip: Option<String>,
    /// Number of messages submitted by this call.
    pub length: usize,
    /// Response ID requested for continuation.
    pub previous_response_id: Option<String>,
    /// Complete response ID, when present.
    pub response_id: Option<String>,
}

#[cfg(feature = "sqlite")]
#[derive(Default)]
pub(crate) struct MessageInterner(HashMap<Option<String>, Vec<MessageNode>>);

#[cfg(feature = "sqlite")]
impl MessageInterner {
    pub(crate) fn split(&mut self, envelope: CallRecord) -> Result<CompactCall> {
        CompactCall::split_with(envelope, |parent, message| {
            let siblings = self.0.entry(parent.clone()).or_default();
            if let Some(node) = siblings.iter().find(|node| node.message == message) {
                return Ok(node.id.clone());
            }
            let node = MessageNode::new(parent, message)?;
            let id = node.id.clone();
            siblings.push(node);
            Ok(id)
        })
    }

    pub(crate) fn nodes(self) -> impl Iterator<Item = MessageNode> {
        self.0.into_values().flatten()
    }
}

/// A call whose messages are stored in a shared path.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompactCall {
    /// Path and continuation metadata.
    pub header: CallHeader,
    /// Normalized call envelope with an empty messages array.
    pub envelope: CallRecord,
}

impl CompactCall {
    /// Build the compact envelope and unique positions of one submitted call.
    ///
    /// # Errors
    /// Returns an error if a normalized message cannot be encoded.
    pub fn split(envelope: CallRecord) -> Result<(Self, Vec<MessageNode>)> {
        let mut nodes = Vec::with_capacity(envelope.request.messages.len());
        let call = Self::split_with(envelope, |parent, message| {
            let node = MessageNode::new(parent, message)?;
            let id = node.id.clone();
            nodes.push(node);
            Ok(id)
        })?;
        Ok((call, nodes))
    }

    fn split_with(
        mut envelope: CallRecord,
        mut store_node: impl FnMut(Option<String>, StoredMessage) -> Result<String>,
    ) -> Result<Self> {
        let submitted = std::mem::take(&mut envelope.request.messages);
        let length = submitted.len();
        let mut tip = None;
        for message in submitted {
            tip = Some(store_node(tip, StoredMessage::from(message))?);
        }
        let header = Self::header(&envelope, tip, length);
        Ok(Self { header, envelope })
    }

    fn header(envelope: &CallRecord, tip: Option<String>, length: usize) -> CallHeader {
        CallHeader {
            id: envelope.id.clone(),
            sequence: envelope.sequence,
            tip,
            length,
            previous_response_id: envelope.previous_response().map(ToString::to_string),
            response_id: envelope.outcome.response_id().map(str::to_owned),
        }
    }
}

/// A compact conversation snapshot with shared history and call envelopes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Conversation {
    /// Authorized scope from which the snapshot was read.
    pub key: ConversationKey,
    /// Nodes indexed by their stable IDs.
    pub nodes: BTreeMap<String, MessageNode>,
    /// Calls indexed by their stable IDs.
    pub calls: BTreeMap<String, CompactCall>,
    #[serde(skip)]
    pub(crate) resolved_branch: Option<ResolvedBranch>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ResolvedBranch {
    pub(crate) selected_call: String,
    pub(crate) call_ids: Vec<String>,
    pub(crate) external_parent: Option<String>,
}

impl Conversation {
    /// Start a compact conversation snapshot.
    #[must_use]
    pub const fn new(key: ConversationKey) -> Self {
        Self {
            key,
            nodes: BTreeMap::new(),
            calls: BTreeMap::new(),
            resolved_branch: None,
        }
    }

    /// Decode only the messages submitted by the selected call.
    ///
    /// # Errors
    /// Returns an error for an invalid stored path or message.
    pub fn call(&self, id: &str) -> Result<Option<CallRecord>> {
        self.calls
            .get(id)
            .map(|compact| {
                let mut call = compact.envelope.clone();
                call.request.messages = self
                    .path(&compact.header)?
                    .into_iter()
                    .map(|node| node.message.message())
                    .collect::<Result<_>>()?;
                Ok(call)
            })
            .transpose()
    }

    pub(crate) fn path(&self, header: &CallHeader) -> Result<Vec<&MessageNode>> {
        self.path_suffix(header, 0)
    }

    pub(crate) fn path_suffix(
        &self,
        header: &CallHeader,
        prefix: usize,
    ) -> Result<Vec<&MessageNode>> {
        let length = header
            .length
            .checked_sub(prefix)
            .ok_or(Error::Invalid("message path prefix length"))?;
        let mut path = Vec::new();
        let mut next = header.tip.as_deref();
        while path.len() < length {
            let id = next.ok_or(Error::Invalid("message path length"))?;
            let node = self
                .nodes
                .get(id)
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

    /// Select one branch, keeping only its calls and reachable message nodes.
    ///
    /// # Errors
    /// Returns an error if the call ID or a path reference is invalid.
    pub fn select_branch(&self, id: &str) -> Result<Self> {
        let (branch, external) = self.branch(id)?;
        let mut selected = Self::new(self.key.clone());
        for &call in &branch {
            selected.calls.insert(call.header.id.clone(), call.clone());
            let mut tip = call.header.tip.as_deref();
            while let Some(id) = tip {
                if selected.nodes.contains_key(id) {
                    break;
                }
                let node = self
                    .nodes
                    .get(id)
                    .ok_or(Error::Invalid("missing message node"))?;
                selected.nodes.insert(id.to_owned(), node.clone());
                tip = node.parent.as_deref();
            }
        }
        selected.resolved_branch = Some(ResolvedBranch {
            selected_call: id.to_owned(),
            call_ids: branch.iter().map(|call| call.header.id.clone()).collect(),
            external_parent: external.map(str::to_owned),
        });
        Ok(selected)
    }

    /// Get the ordered continuation calls and an unresolved parent response ID, if any.
    ///
    /// # Errors
    /// Returns an error if the call ID or branch references are invalid.
    pub fn branch(&self, id: &str) -> Result<(Vec<&CompactCall>, Option<&str>)> {
        if let Some(branch) = &self.resolved_branch
            && branch.selected_call == id
        {
            let calls = branch
                .call_ids
                .iter()
                .map(|id| {
                    self.calls
                        .get(id)
                        .ok_or(Error::Invalid("missing branch call"))
                })
                .collect::<Result<_>>()?;
            return Ok((calls, branch.external_parent.as_deref()));
        }
        let mut headers = Vec::with_capacity(self.calls.len());
        for (id, call) in &self.calls {
            if id != &call.header.id {
                return Err(Error::Invalid("call key mismatch"));
            }
            headers.push(&call.header);
        }
        let (branch, external) = branch_headers(&headers, id)?;
        Ok((
            branch
                .into_iter()
                .map(|header| &self.calls[&header.id])
                .collect(),
            external,
        ))
    }

    /// Validate a compact snapshot before restoring it.
    ///
    /// # Errors
    /// Returns an error for invalid references, mismatched keys, or exceeded limits.
    pub fn validate(&self, limits: ReadLimits) -> Result<()> {
        self.key.validate()?;
        self.check_row_limit(limits.rows)?;
        let mut bytes = 0_usize;
        let mut depths = HashMap::<&str, usize>::new();
        for (id, node) in &self.nodes {
            bytes += crate::encoded_size_within(node, limits.bytes - bytes)
                .ok_or(Error::Limit("conversation bytes"))?;
            if id != &node.id
                || *node
                    != MessageNode::new(
                        node.parent.clone(),
                        StoredMessage::from(node.message.message()?),
                    )?
            {
                return Err(Error::Invalid("message node key mismatch"));
            }
            if depths.contains_key(id.as_str()) {
                continue;
            }
            let mut pending = Vec::new();
            let mut visiting = HashSet::new();
            let mut key = Some(id.as_str());
            let mut depth = 0;
            while let Some(next) = key {
                if let Some(known) = depths.get(next) {
                    depth = *known;
                    break;
                }
                if !visiting.insert(next) {
                    return Err(Error::Invalid("message path cycle"));
                }
                pending.push(next);
                key = self
                    .nodes
                    .get(next)
                    .ok_or(Error::Invalid("missing message node"))?
                    .parent
                    .as_deref();
            }
            for node_id in pending.into_iter().rev() {
                depth += 1;
                depths.insert(node_id, depth);
            }
        }
        for (id, call) in &self.calls {
            crate::key_part(id)?;
            bytes += crate::encoded_size_within(call, limits.bytes - bytes)
                .ok_or(Error::Limit("conversation bytes"))?;
            let tip = call.header.tip.as_deref();
            let length = tip.map_or(Some(0), |tip| depths.get(tip).copied());
            if id != &call.header.id
                || !call.envelope.request.messages.is_empty()
                || length != Some(call.header.length)
                || call.header
                    != CompactCall::header(
                        &call.envelope,
                        call.header.tip.clone(),
                        call.header.length,
                    )
            {
                return Err(Error::Invalid("call envelope or path mismatch"));
            }
        }
        let mut reachable = HashSet::new();
        for call in self.calls.values() {
            let mut next = call.header.tip.as_deref();
            while let Some(id) = next {
                if !reachable.insert(id) {
                    break;
                }
                next = self.nodes[id].parent.as_deref();
            }
        }
        if reachable.len() != self.nodes.len() {
            return Err(Error::Invalid("unreachable message node"));
        }
        Ok(())
    }

    pub(crate) fn check_row_limit(&self, rows: usize) -> Result<()> {
        if self.nodes.len().saturating_add(self.calls.len()) > rows {
            return Err(Error::Limit("conversation rows"));
        }
        Ok(())
    }
}

pub(crate) fn branch_headers<'a>(
    calls: &[&'a CallHeader],
    id: &str,
) -> Result<(Vec<&'a CallHeader>, Option<&'a str>)> {
    let mut index = calls
        .binary_search_by_key(&id, |call| call.id.as_str())
        .map_err(|_| Error::Invalid("unknown call ID"))?;
    let parents = resolve_parents(calls.iter().map(|call| {
        (
            call.previous_response_id.as_deref(),
            call.response_id.as_deref(),
        )
    }));
    let mut branch = Vec::new();
    let external = loop {
        let call = calls[index];
        branch.push(call);
        if let Some(parent) = parents[index] {
            index = parent;
        } else {
            break call.previous_response_id.as_deref();
        }
    };
    branch.reverse();
    Ok((branch, external))
}

pub(crate) fn digest(value: &impl Serialize) -> Result<String> {
    digest_counted(value).map(|(digest, _)| URL_SAFE_NO_PAD.encode(digest))
}

/// Hash the serialized JSON with SHA-256 and return its encoded byte count.
///
/// # Errors
/// Returns an error if the value cannot be serialized as JSON.
pub fn digest_counted(value: &impl Serialize) -> Result<([u8; 32], usize)> {
    struct HashWriter(Sha256, usize);
    impl std::io::Write for HashWriter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.update(bytes);
            self.1 = self.1.saturating_add(bytes.len());
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let mut hash = std::io::BufWriter::new(HashWriter(Sha256::new(), 0));
    serde_json::to_writer(&mut hash, value)?;
    let hash = hash
        .into_inner()
        .map_err(std::io::IntoInnerError::into_error)?;
    Ok((hash.0.finalize().into(), hash.1))
}
