//! Content-addressed blobs, append-only cooperative runtime events, and
//! out-of-band namespaced annotations.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::{Error, Result, key_part};

/// A sanitized OTLP protobuf batch stored alongside a conversation for replay.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OtlpArchive {
    /// Stable content-addressed archive identifier.
    pub id: String,
    /// Agent namespace (e.g. `"claude"`, `"codex"`, `"antigravity"`).
    pub agent: String,
    /// OTLP signal (`"logs"` or `"traces"`).
    pub signal: String,
    /// Uncompressed sanitized OTLP protobuf bytes.
    pub payload: Vec<u8>,
}

impl OtlpArchive {
    /// Validates identifiers and signal kind on this OTLP archive.
    ///
    /// # Errors
    /// Returns an error for invalid identifiers or unsupported signal names.
    pub fn validate(&self) -> Result<()> {
        key_part(&self.id)?;
        key_part(&self.agent)?;
        if !matches!(self.signal.as_str(), "logs" | "traces") {
            return Err(Error::Invalid("unknown OTLP archive signal"));
        }
        Ok(())
    }
}

/// Entity kind targeted by an out-of-band [`AnnotationRecord`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnnotationTarget {
    /// Targets the session/conversation as a whole.
    Session,
    /// Targets a gateway request by request ID.
    Request,
    /// Targets a normalized model call by call ID.
    Call,
    /// Targets a tool/action by action ID.
    Action,
}

impl AnnotationTarget {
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

impl std::str::FromStr for AnnotationTarget {
    type Err = Error;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "session" => Ok(Self::Session),
            "request" => Ok(Self::Request),
            "call" => Ok(Self::Call),
            "action" => Ok(Self::Action),
            _ => Err(Error::Invalid("unknown annotation target")),
        }
    }
}

/// Out-of-band namespaced annotation attached to a stored entity
/// (for example verifier grades, RL rewards, or human annotations).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnnotationRecord {
    /// Entity kind being annotated.
    pub target: AnnotationTarget,
    /// Entity identifier (conversation ID, request ID, call ID, or action ID).
    pub target_id: String,
    /// Reverse-DNS or RFC 3986 URI namespace (for example `"mpx.eval"`).
    pub namespace: String,
    /// Last-updated timestamp in Unix nanoseconds.
    pub updated_at: u64,
    /// Schema-governed JSON object payload for this namespace.
    pub data: Map<String, Value>,
}

impl AnnotationRecord {
    /// Validates target ID and reverse-DNS/URI namespace.
    ///
    /// # Errors
    /// Returns an error for empty/oversized identifiers or an invalid namespace.
    pub fn validate(&self) -> Result<()> {
        key_part(&self.target_id)?;
        key_part(&self.namespace)?;
        if !mpx_protocol::Extensions::is_valid_namespace(&self.namespace) {
            return Err(Error::Invalid(
                "annotation namespace must be reverse-DNS or URI",
            ));
        }
        Ok(())
    }
}
