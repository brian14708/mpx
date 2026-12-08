//! Compact captures with shared submitted message paths.

use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap, hash_map::Entry},
};

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use mpx_protocol::Message;
use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::{CallRecord, Error, ObservedCall, ObservedMessageNode, Result};

/// One session's captured calls and their shared, exact submitted message paths.
#[derive(Debug, Clone, PartialEq)]
pub struct Snapshot {
    session: String,
    pub(crate) nodes: BTreeMap<String, MessageNode>,
    pub(crate) calls: BTreeMap<String, CallPath>,
}

impl Snapshot {
    /// Start a session capture with no calls.
    #[must_use]
    pub fn empty(session_id: impl Into<String>) -> Self {
        Self {
            session: session_id.into(),
            nodes: BTreeMap::new(),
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
            if snapshot.nodes.insert(node.id.clone(), node).is_some() {
                return Err(Error::Invalid("duplicate message node"));
            }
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
        snapshot.nodes = nodes.into_iter().collect();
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
            self.nodes.entry(node.id.clone()).or_insert(node);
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
        self.nodes.values()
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
    ///
    /// # Errors
    /// Returns an error for an invalid submitted path.
    pub fn call(&self, id: &str) -> Result<Option<CallRecord>> {
        self.call_path(id)
            .cloned()
            .map(|call| call.into_record(&self.nodes))
            .transpose()
    }

    /// Read a suffix of a call's original submitted path in submission order.
    ///
    /// # Errors
    /// Returns an error for an unknown call or invalid offset.
    pub fn submitted(&self, id: &str, from: usize) -> Result<Vec<&MessageNode>> {
        let call = self
            .call_path(id)
            .ok_or(Error::Invalid("unknown call ID"))?;
        message_path(&self.nodes, call.tip.as_deref(), call.length, from)
    }

    /// Validate a compact snapshot before restoring it.
    ///
    /// # Errors
    /// Returns an error for invalid references, mismatched keys, or invalid calls.
    fn validate(&self) -> Result<()> {
        for (id, node) in &self.nodes {
            node.validate_key(id)?;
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
                    .nodes
                    .get(node)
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
        let mut canonical = message_key_payload(message)?;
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

fn message_key_payload(message: &Message) -> Result<Value> {
    // The stored node IDs use the original JSON defaults, independently of the
    // compact IR written to new captures.
    let mut value = serde_json::to_value(message)?;
    let fields = value.as_object_mut().expect("serialized message");
    fill_extra(fields);
    let content = fields
        .entry("content")
        .or_insert_with(|| json!([]))
        .as_array_mut()
        .expect("serialized message content");
    fill_blocks(content);
    Ok(value)
}

fn fill_blocks(blocks: &mut [Value]) {
    for block in blocks {
        let fields = block.as_object_mut().expect("serialized content block");
        match fields["type"].as_str() {
            Some("native") => continue,
            Some("text" | "refusal") => {
                fields.entry("text").or_insert_with(|| json!(""));
            }
            Some("image" | "audio" | "file") => {
                if fields["type"] == "file" {
                    fill_nulls(fields, &["filename"]);
                }
                let source = fields
                    .get_mut("source")
                    .and_then(Value::as_object_mut)
                    .expect("serialized media source");
                if matches!(source["type"].as_str(), Some("file" | "url")) {
                    fill_nulls(source, &["media_type"]);
                }
            }
            Some("reasoning") => {
                fields.entry("text").or_insert_with(|| json!(""));
                fields.entry("summary").or_insert_with(|| json!([]));
                fields.entry("redacted").or_insert_with(|| json!(false));
                fill_nulls(fields, &["seal"]);
            }
            Some("tool_call") => {
                fill_nulls(fields, &["seal"]);
                let arguments = fields.get_mut("arguments").expect("serialized arguments");
                *arguments = match arguments.take() {
                    Value::String(text) => json!({"type": "json", "value": text}),
                    Value::Object(mut fields) => {
                        json!({"type": "text", "value": fields.remove("text").expect("serialized text arguments")})
                    }
                    _ => unreachable!("serialized arguments"),
                };
            }
            Some("tool_result") => {
                fill_nulls(fields, &["name"]);
                fields.entry("is_error").or_insert_with(|| json!(false));
                let content = fields
                    .entry("content")
                    .or_insert_with(|| json!([]))
                    .as_array_mut()
                    .expect("serialized tool result content");
                fill_blocks(content);
                if let Some(Value::Array(tools)) = fields.get_mut("discovered_tools") {
                    for tool in tools {
                        let tool = tool.as_object_mut().expect("serialized tool");
                        match tool["type"].as_str() {
                            Some("function") => {
                                fill_nulls(tool, &["description", "strict", "defer_loading"]);
                                fill_extra(tool);
                            }
                            Some("custom") => {
                                fill_nulls(tool, &["description", "format"]);
                                fill_extra(tool);
                            }
                            _ => fill_extra_fields(tool),
                        }
                    }
                }
            }
            Some("web_search_result") => {
                fill_nulls(fields, &["query"]);
                let results = fields
                    .entry("results")
                    .or_insert_with(|| json!([]))
                    .as_array_mut()
                    .expect("serialized search results");
                for result in results {
                    let result = result.as_object_mut().expect("serialized search result");
                    fill_nulls(result, &["title", "url", "text"]);
                    fill_extra(result);
                }
            }
            _ => {}
        }
        fill_extra(fields);
    }
}

fn fill_nulls(fields: &mut Map<String, Value>, keys: &[&str]) {
    for key in keys {
        fields.entry(*key).or_insert(Value::Null);
    }
}

fn fill_extra(fields: &mut Map<String, Value>) {
    // Unknown fields participate in message-node identity.
    fill_nulls(fields, &["extra"]);
    fill_extra_fields(fields);
}

fn fill_extra_fields(fields: &mut Map<String, Value>) {
    if let Some(Value::Object(extra)) = fields.get_mut("extra") {
        extra.entry("fields").or_insert_with(|| json!({}));
    }
}

/// Read the submitted suffix from a compact, shared message path.
///
/// # Errors
/// Returns an error for an invalid prefix, missing node, or inconsistent path length.
pub(crate) fn message_path<'a>(
    nodes: &'a BTreeMap<String, MessageNode>,
    next: Option<&str>,
    length: usize,
    prefix: usize,
) -> Result<Vec<&'a MessageNode>> {
    let length = length
        .checked_sub(prefix)
        .ok_or(Error::Invalid("message path prefix length"))?;
    let mut path = Vec::new();
    let mut next = next;
    while path.len() < length {
        let id = next.ok_or(Error::Invalid("message path length"))?;
        let node = nodes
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
            user_agent: self.envelope.user_agent.as_deref(),
            thread: self.envelope.thread.clone(),
        }
    }

    /// Reconstruct the originally submitted call using its shared message path.
    ///
    /// # Errors
    /// Returns an error for a missing node or an invalid path.
    pub(crate) fn into_record(
        mut self,
        nodes: &BTreeMap<String, MessageNode>,
    ) -> Result<CallRecord> {
        self.envelope.request.messages = message_path(nodes, self.tip.as_deref(), self.length, 0)?
            .into_iter()
            .map(|node| node.message.clone())
            .collect();
        Ok(self.envelope)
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
