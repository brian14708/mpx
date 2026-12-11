//! Content-addressed blobs, append-only cooperative runtime events, and
//! out-of-band namespaced extension records.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::{Error, Result, key_part};

/// A content-addressed payload stored in the blob store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredBlob {
    /// Content-addressed reference (`digest`, `media_type`, `size_bytes`, `filename`).
    pub reference: mpx_protocol::BlobReference,
    /// Uncompressed logical payload bytes.
    pub bytes: Vec<u8>,
}

/// Kind of cooperative runtime event appended alongside captured model calls.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuntimeEventKind {
    /// Tool/action execution start, output, approval, or completion event.
    Action,
    /// Explicit rewind, retry, or branch jump event.
    Branch,
    /// Runtime environment/sandbox/VCS metadata patch.
    Environment,
    /// Agent harness metadata patch.
    Agent,
    /// Session-level metadata patch.
    Session,
    /// Custom harness event kind.
    Custom(String),
}

impl RuntimeEventKind {
    /// Stable string tag stored in SQLite.
    #[must_use]
    pub const fn as_str(&self) -> &str {
        match self {
            Self::Action => "action",
            Self::Branch => "branch",
            Self::Environment => "environment",
            Self::Agent => "agent",
            Self::Session => "session",
            Self::Custom(name) => name.as_str(),
        }
    }
}

/// An append-only cooperative runtime event supplied by a host or agent harness.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeEvent {
    /// Event identifier unique within the conversation scope.
    pub event_id: String,
    /// Monotonic event sequence number within the scope.
    pub sequence: u64,
    /// Event timestamp in Unix nanoseconds.
    pub timestamp_ns: u64,
    /// Optional model call identifier correlated with this event.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub call_id: Option<String>,
    /// Optional action/tool-call identifier correlated with this event.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action_id: Option<String>,
    /// Event category.
    pub kind: RuntimeEventKind,
    /// Schema-governed event payload.
    pub payload: Value,
    /// Transport- or event-scoped namespaced extensions.
    #[serde(default, skip_serializing_if = "mpx_protocol::Extensions::is_empty")]
    pub extensions: mpx_protocol::Extensions,
}

impl RuntimeEvent {
    /// Validates identifiers on this runtime event.
    ///
    /// # Errors
    /// Returns an error if `event_id` or any optional ID is empty or oversized.
    pub fn validate(&self) -> Result<()> {
        key_part(&self.event_id)?;
        if let Some(call_id) = &self.call_id {
            key_part(call_id)?;
        }
        if let Some(action_id) = &self.action_id {
            key_part(action_id)?;
        }
        if let RuntimeEventKind::Custom(name) = &self.kind {
            key_part(name)?;
        }
        Ok(())
    }
}

/// Entity kind targeted by an out-of-band [`ExtensionRecord`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExtensionTarget {
    /// Targets the session/conversation as a whole.
    Session,
    /// Targets a gateway request by request ID.
    Request,
    /// Targets a normalized model call by call ID.
    Call,
    /// Targets a tool/action by action ID.
    Action,
}

impl ExtensionTarget {
    /// Stable SQLite column value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Session => "session",
            Self::Request => "request",
            Self::Call => "call",
            Self::Action => "action",
        }
    }
}

impl std::str::FromStr for ExtensionTarget {
    type Err = Error;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "session" => Ok(Self::Session),
            "request" => Ok(Self::Request),
            "call" => Ok(Self::Call),
            "action" => Ok(Self::Action),
            _ => Err(Error::Invalid("unknown extension target")),
        }
    }
}

/// Out-of-band namespaced extension record attached to a stored entity
/// (for example verifier grades, RL rewards, or human annotations).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtensionRecord {
    /// Entity kind being annotated.
    pub target: ExtensionTarget,
    /// Entity identifier (conversation ID, request ID, call ID, or action ID).
    pub target_id: String,
    /// Reverse-DNS or RFC 3986 URI namespace (for example `"io.mpx.eval"`).
    pub namespace: String,
    /// Last-updated timestamp in Unix nanoseconds.
    pub updated_at: u64,
    /// Schema-governed JSON object payload for this namespace.
    pub data: Map<String, Value>,
}

impl ExtensionRecord {
    /// Validates target ID and reverse-DNS/URI namespace.
    ///
    /// # Errors
    /// Returns an error for empty/oversized identifiers or an invalid namespace.
    pub fn validate(&self) -> Result<()> {
        key_part(&self.target_id)?;
        key_part(&self.namespace)?;
        if !mpx_protocol::Extensions::is_valid_namespace(&self.namespace) {
            return Err(Error::Invalid(
                "extension namespace must be reverse-DNS or URI",
            ));
        }
        Ok(())
    }
}
