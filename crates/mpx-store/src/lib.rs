//! Durable model request logs and conversation transcripts.
//!
//! Supply scopes from the application's authorization layer. Use a local
//! SQLite file shared across processes on one host or an application-provided
//! [`StoreBackend`].

pub mod agents;
mod atif;
mod call;
#[cfg(feature = "conformance")]
pub mod conformance;
pub mod conversation;
mod graph;
mod jsonl;
#[cfg(feature = "parquet")]
pub mod parquet;
mod recorder;

#[cfg(feature = "sqlite")]
mod sqlite;

pub use atif::{AtifMode, read_atif, restore_atif};
pub use call::{CallOutcome, CallRecord, CallTokens, agent_from_user_agent};
pub use graph::{
    CallHeader, CompactCall, Conversation, MessageNode, StoredMessage, digest_counted,
};
pub use jsonl::{import_jsonl, write_bundle};
pub use recorder::{Recorder, RecorderConfig, RecorderStats};
#[cfg(feature = "sqlite")]
pub use sqlite::{
    BodyAvailability, BodyPart, CapturedAttemptRequest, HttpExchange, Sqlite, SqliteChangeReader,
};

use std::{collections::BTreeMap, io::Write};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Current SQLite and Parquet schema version in `YYYYMMDD` format.
pub const SCHEMA_VERSION: i32 = 20_261_205;

const MAX_INGEST_BUNDLES: usize = 1024;
// A full-size gateway request can appear at both HTTP boundaries and in the
// normalized call. The two raw copies expand further when exported as base64.
const MAX_INGEST_BYTES: usize = 64 * 1024 * 1024;

/// A store or interchange failure.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The input violates the record or format contract.
    #[error("invalid store data: {0}")]
    Invalid(&'static str),
    /// A record already exists with different data.
    #[error("conflicting store record {0:?}")]
    Conflict(String),
    /// An input or query exceeded its configured bound.
    #[error("store limit exceeded: {0}")]
    Limit(&'static str),
    /// A worker is closed.
    #[error("store worker is closed")]
    Closed,
    /// A storage engine failed.
    #[error("storage error: {0}")]
    Backend(#[source] Box<dyn std::error::Error + Send + Sync>),
    /// An interchange record failed validation or decoding.
    #[error("JSON Lines record {line}: {source}")]
    Line {
        /// One-based line number.
        line: usize,
        /// Underlying error.
        #[source]
        source: Box<Self>,
    },
    /// JSON encoding or decoding failed.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    /// Reading or writing interchange data failed.
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

/// Result returned by the store.
pub type Result<T> = std::result::Result<T, Error>;

/// Current storage size, reusable space, and pending node cleanup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StorageStats {
    /// Bytes in the database file.
    pub database_bytes: u64,
    /// Bytes in the database write-ahead log.
    pub wal_bytes: u64,
    /// Bytes in free database pages available for reuse.
    pub free_bytes: u64,
    /// Durable queued node cleanup candidates.
    pub pending_nodes: u64,
}

/// Request metadata for list views and usage reports.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequestSummary {
    /// Request ID within the queried owner.
    pub request_id: String,
    /// Stored session or conversation identifier, when available.
    pub session_id: Option<String>,
    /// Request start in Unix nanoseconds.
    pub started_at: u64,
    /// Completion observation in Unix nanoseconds.
    pub observed_at: u64,
    /// Elapsed monotonic time in nanoseconds.
    pub duration_ns: u64,
    /// Client protocol name.
    pub protocol: Option<String>,
    /// Operation name.
    pub operation: Option<String>,
    /// Requested model.
    pub model: Option<String>,
    /// Model submitted to the most recent upstream attempt.
    pub upstream_model: Option<String>,
    /// Protocol used by the most recent upstream attempt.
    pub upstream_protocol: Option<String>,
    /// Service tier reported by the upstream response.
    pub service_tier: Option<String>,
    /// Client HTTP status, when available.
    pub status: Option<u16>,
    /// Terminal outcome.
    pub outcome: Outcome,
    /// Reported token accounting.
    pub usage: mpx_protocol::Usage,
    /// Estimated token cost and generation attempt coverage.
    pub cost: Option<CostSummary>,
    /// Number of recorded translation diagnostics.
    pub diagnostic_count: usize,
    /// Whether this request has at least one translation warning.
    pub has_translation_warnings: bool,
    /// Whether this request captured a transcript.
    pub has_call: bool,
}

/// Request counts and token totals for an owner and a set of filters.
/// Token totals are absent when no matching request reported that count.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UsageSummary {
    /// Sum and coverage of the matching attempts.
    pub cost: CostSummary,
    /// Total matching gateway requests.
    pub requests: u64,
    /// Requests that completed successfully.
    pub complete: u64,
    /// Requests that reported an error.
    pub errors: u64,
    /// Requests that ended before completion.
    pub interrupted: u64,
    /// Uncached input tokens.
    pub input_tokens: Option<u128>,
    /// Generated output tokens, including reasoning.
    pub output_tokens: Option<u128>,
    /// Tokens read from cache.
    pub cache_read_tokens: Option<u128>,
    /// Tokens written to cache.
    pub cache_write_tokens: Option<u128>,
    /// Reasoning output tokens.
    pub reasoning_tokens: Option<u128>,
}

impl UsageSummary {
    /// Total reported input tokens, including cache reads and writes.
    #[must_use]
    pub fn prompt_tokens(&self) -> Option<u128> {
        [
            self.input_tokens,
            self.cache_read_tokens,
            self.cache_write_tokens,
        ]
        .into_iter()
        .flatten()
        .reduce(u128::saturating_add)
    }
}

/// Authenticated conversation identity.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ConversationKey {
    /// Authenticated owner, assigned by the application.
    pub owner: String,
    /// Authorized conversation identifier.
    pub conversation: String,
}

impl ConversationKey {
    /// Build a conversation key from an authenticated owner and a client session ID.
    ///
    /// Blank IDs return `None`. Oversized IDs and IDs starting with `sha256:` are hashed.
    ///
    /// # Panics
    /// Panics if serialization of the session ID fails.
    #[must_use]
    pub fn from_session(owner: &str, session_id: &str) -> Option<Self> {
        let session_id = session_id.trim();
        if session_id.is_empty() {
            return None;
        }
        let conversation = if key_part(session_id).is_ok() && !session_id.starts_with("sha256:") {
            session_id.to_owned()
        } else {
            let digest = graph::digest(&session_id).expect("serializing a session ID cannot fail");
            format!("sha256:{digest}")
        };
        Some(Self {
            owner: owner.to_owned(),
            conversation,
        })
    }

    /// Checks identifiers before use as storage keys.
    ///
    /// # Errors
    /// Returns an error for empty or oversized identifiers.
    pub fn validate(&self) -> Result<()> {
        key_part(&self.owner)?;
        key_part(&self.conversation)
    }
}

/// Checks an owner, conversation, or request identifier for use as a storage key.
///
/// # Errors
/// Returns an error for an empty or oversized identifier.
pub const fn key_part(value: &str) -> Result<()> {
    if value.is_empty() || value.len() > 1024 {
        return Err(Error::Invalid("identifiers must be 1–1024 bytes"));
    }
    Ok(())
}

/// Completion outcome of a gateway request or upstream attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    /// The response completed successfully.
    Complete,
    /// The request or response reported an error.
    Error,
    /// The body or request ended before completion.
    Interrupted,
}

impl Outcome {
    /// Stable machine-readable outcome.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Complete => "complete",
            Self::Error => "error",
            Self::Interrupted => "interrupted",
        }
    }
}

impl std::str::FromStr for Outcome {
    type Err = Error;

    /// Parse the value written by [`Outcome::as_str`].
    fn from_str(value: &str) -> Result<Self> {
        [Self::Complete, Self::Error, Self::Interrupted]
            .into_iter()
            .find(|outcome| outcome.as_str() == value)
            .ok_or(Error::Invalid("unknown outcome"))
    }
}

/// Trace context attached by the host or extracted at ingress.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceContext {
    /// Trace identifier.
    pub trace_id: [u8; 16],
    /// Span identifier for this event, when available.
    pub span_id: Option<[u8; 8]>,
    /// W3C trace flags.
    pub flags: u8,
}

/// Resource and instrumentation scope for a set of logs.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogSource {
    /// Resource attributes.
    pub resource: BTreeMap<String, Value>,
    /// Resource schema address.
    pub resource_schema: String,
    /// Instrumentation scope name.
    pub scope_name: String,
    /// Instrumentation scope version.
    pub scope_version: String,
    /// Instrumentation scope attributes.
    pub scope_attributes: BTreeMap<String, Value>,
    /// Instrumentation scope schema address.
    pub scope_schema: String,
}

/// One HTTP header field, including repeated occurrences of the same name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HttpHeader {
    /// Header name normalized by the HTTP transport.
    pub name: String,
    /// Header bytes as ISO-8859-1 text, or a redaction marker for credentials.
    pub value: String,
}

/// HTTP request and response fields recorded at one exchange boundary.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HttpMetadata {
    /// Request method.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub method: Option<String>,
    /// Full request URL or origin-form path, with query strings and user information omitted.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// Host header for an origin-form request.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub host: Option<String>,
    /// Transport scheme for an origin-form request, when supplied by the gateway.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scheme: Option<String>,
    /// HTTP version observed at this boundary.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// HTTP status when a response head was received.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<u16>,
    /// Request Content-Type values, including MIME parameters.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub request_content_types: Vec<String>,
    /// Response Content-Type values, including MIME parameters.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub response_content_types: Vec<String>,
    /// Original User-Agent header.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user_agent: Option<String>,
    /// Request headers, if observed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_headers: Option<Vec<HttpHeader>>,
    /// Observed response headers, if a response head was recorded.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_headers: Option<Vec<HttpHeader>>,
}

impl HttpMetadata {
    fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

/// Structured fields common to request and upstream completion events.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Event {
    /// Unix time in nanoseconds when the operation began.
    pub started_at: u64,
    /// Unix time in nanoseconds when completion was observed.
    pub observed_at: u64,
    /// Elapsed monotonic time in nanoseconds.
    pub duration_ns: u64,
    /// Elapsed time to the first generated token, in nanoseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_to_first_token_ns: Option<u64>,
    /// Average time per output token after the first, in nanoseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_per_output_token_ns: Option<u64>,
    /// Protocol name when known.
    pub protocol: Option<String>,
    /// Operation name.
    pub operation: Option<String>,
    /// Host-supplied provider name when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    /// Requested model.
    pub model: Option<String>,
    /// Resolved model.
    pub response_model: Option<String>,
    /// Service tier reported by the upstream response.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
    /// Captured HTTP request and response metadata.
    #[serde(default, skip_serializing_if = "HttpMetadata::is_empty")]
    pub http: HttpMetadata,
    /// Terminal outcome.
    pub outcome: Outcome,
    /// Normalized error category, when available.
    pub error: Option<String>,
    /// Whether this event involved a stream.
    pub streaming: bool,
    /// Reported token accounting.
    pub usage: mpx_protocol::Usage,
    /// Estimated token cost and generation attempt coverage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost: Option<CostSummary>,
    /// Trace correlation.
    pub trace: Option<TraceContext>,
    /// Additional trusted metadata supplied during programmatic ingestion.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub attributes: BTreeMap<String, Value>,
    /// Optional resource and instrumentation scope.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<LogSource>,
}

/// A request completion log.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestLog {
    /// Authenticated owner.
    pub owner: String,
    /// Application-assigned request ID, unique within the owner.
    pub request_id: String,
    /// Authorized conversation, when available.
    pub conversation: Option<ConversationKey>,
    /// Completion metadata.
    pub event: Event,
    /// Diagnostics recorded during translation. Messages may include request-derived details.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub diagnostics: Vec<mpx_protocol::Diagnostic>,
    /// Reason the normalized conversation call could not be captured.
    pub transcript_omission: Option<String>,
    /// HTTP bodies observed at the client boundary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw: Option<RawExchange>,
    /// Reason the raw exchange could not be captured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_omission: Option<String>,
}

/// HTTP data bodies observed for one client or upstream exchange.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RawExchange {
    /// Request body, if observed.
    pub request: Option<RawBody>,
    /// Response body, if a response was received.
    pub response: Option<RawBody>,
}

impl RawExchange {
    // The extra bytes contributed by the optional "raw" field in compact JSON.
    pub(crate) fn json_field_bytes(&self) -> usize {
        let body_bytes = |body: &RawBody| {
            let wrapper = if body.complete {
                br#"{"bytes":"","complete":true}"#.len()
            } else {
                br#"{"bytes":"","complete":false}"#.len()
            };
            wrapper + base64::encoded_len(body.bytes.len(), true).expect("allocated body")
        };
        br#","raw":{"request":,"response":}"#.len()
            + self.request.as_ref().map_or(4, body_bytes)
            + self.response.as_ref().map_or(4, body_bytes)
    }
}

/// Bytes observed from one HTTP body, including any prefix read before interruption.
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RawBody {
    /// Body bytes, encoded as base64 in JSON.
    #[serde(with = "body_base64")]
    pub bytes: Vec<u8>,
    /// Whether end of body was observed.
    pub complete: bool,
}

impl std::fmt::Debug for RawBody {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RawBody")
            .field("len", &self.bytes.len())
            .field("complete", &self.complete)
            .finish()
    }
}

mod body_base64 {
    use base64::{Engine as _, display::Base64Display, engine::general_purpose::STANDARD};
    use serde::{Deserialize, Deserializer, Serializer};

    pub(super) fn serialize<S: Serializer>(bytes: &[u8], serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(&Base64Display::new(bytes, &STANDARD))
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<u8>, D::Error> {
        let encoded = String::deserialize(deserializer)?;
        STANDARD.decode(encoded).map_err(serde::de::Error::custom)
    }
}

/// Estimated token cost and coverage across generation attempts.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CostSummary {
    /// Sum of available estimates in the caller's cost unit.
    pub units: Option<u128>,
    /// Generation attempts whose reported usage could be priced in full.
    pub complete: u64,
    /// Generation attempts with an estimate for observed, incomplete usage.
    pub partial: u64,
    /// Generation attempts without a usable estimate.
    pub unavailable: u64,
}

impl CostSummary {
    /// Add another set of non-overlapping generation attempts.
    pub fn add(&mut self, other: &Self) {
        if let Some(amount) = other.units {
            let total = self.units.get_or_insert(0);
            *total = total.saturating_add(amount);
        }
        self.complete = self.complete.saturating_add(other.complete);
        self.partial = self.partial.saturating_add(other.partial);
        self.unavailable = self.unavailable.saturating_add(other.unavailable);
    }
}

/// Frozen pricing for an upstream attempt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttemptCost {
    /// Estimated cost in the caller's cost unit.
    pub units: u64,
    /// Whether some reported usage could not be priced.
    #[serde(default)]
    pub partial: bool,
    /// Catalog model ID matched by pricing lookup.
    pub model: String,
    /// Catalog revision or local override fingerprint.
    pub source: String,
    /// Rates by token bucket, in the estimator's chosen scale.
    pub rates: BTreeMap<String, u64>,
    /// Token quantities charged at the selected rates.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub applied: Vec<AppliedRate>,
}

/// One token quantity used to compute an attempt's estimate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppliedRate {
    /// Key in [`AttemptCost::rates`].
    pub bucket: String,
    /// Number of tokens priced at this rate.
    pub tokens: u64,
    /// The cache lifetime used for this rate came from the outbound request.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub inferred_lifetime: bool,
}

/// One upstream dispatch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttemptLog {
    /// Dispatch order, starting at zero.
    pub ordinal: u32,
    /// Frozen estimate and rate provenance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimate: Option<AttemptCost>,
    /// Completion metadata.
    pub event: Event,
    /// Service tier or speed on the outbound request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sent_tier: Option<String>,
    /// Cache-write options on the outbound request.
    #[serde(
        default,
        skip_serializing_if = "mpx_protocol::CacheWriteHint::is_unknown"
    )]
    pub cache_write_hint: mpx_protocol::CacheWriteHint,
    /// Whether capture detected that the upstream usage report was incomplete.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub usage_incomplete: bool,
    /// HTTP bodies observed at the upstream boundary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw: Option<RawExchange>,
    /// Reason the raw exchange could not be captured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_omission: Option<String>,
}

/// The atomic unit of request log ingestion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bundle {
    /// Gateway request log.
    pub request: RequestLog,
    /// Actual upstream attempts in dispatch order.
    pub attempts: Vec<AttemptLog>,
    /// Authorized normalized call, when available.
    pub call: Option<CallRecord>,
}

impl Bundle {
    /// Measures compact JSON without base64-encoding the captured bodies.
    pub(crate) fn json_size(&mut self) -> Result<usize> {
        // Measure the log fields with raw bodies detached so Serde still handles
        // escaping, omitted metadata fields, and the normalized conversation call.
        let raw = self.request.raw.take();
        let request_bytes = encoded_size(&self.request);
        self.request.raw = raw;
        let mut bytes = br#"{"request":,"attempts":[],"call":}"#.len()
            + request_bytes?
            + self
                .request
                .raw
                .as_ref()
                .map_or(0, RawExchange::json_field_bytes);

        for attempt in &mut self.attempts {
            let raw = attempt.raw.take();
            let attempt_bytes = encoded_size(attempt);
            attempt.raw = raw;
            bytes += attempt_bytes?
                + attempt
                    .raw
                    .as_ref()
                    .map_or(0, RawExchange::json_field_bytes);
        }
        // Commas between attempts.
        bytes += self.attempts.len().saturating_sub(1);
        Ok(bytes + encoded_size(&self.call)?)
    }

    /// Validate ownership, identity, and attempt ordering.
    ///
    /// # Errors
    /// Returns an error for an inconsistent bundle.
    pub fn validate(&self) -> Result<()> {
        key_part(&self.request.owner)?;
        key_part(&self.request.request_id)?;
        if let Some(scope) = &self.request.conversation {
            scope.validate()?;
            if scope.owner != self.request.owner {
                return Err(Error::Invalid("conversation owner mismatch"));
            }
        }
        if let Some(call) = &self.call {
            if self.request.conversation.is_none() || call.id != self.request.request_id {
                return Err(Error::Invalid(
                    "call requires matching request ID and conversation",
                ));
            }
            if self.request.transcript_omission.is_some() {
                return Err(Error::Invalid("captured call has an omission reason"));
            }
        }
        if self.request.raw.is_some() && self.request.raw_omission.is_some() {
            return Err(Error::Invalid(
                "captured raw request has an omission reason",
            ));
        }
        if self.attempts.len() > 1024 {
            return Err(Error::Limit("attempts per request"));
        }
        for (ordinal, attempt) in self.attempts.iter().enumerate() {
            if usize::try_from(attempt.ordinal).ok() != Some(ordinal) {
                return Err(Error::Invalid("attempt ordinals must be contiguous"));
            }
            if attempt.raw.is_some() && attempt.raw_omission.is_some() {
                return Err(Error::Invalid(
                    "captured raw attempt has an omission reason",
                ));
            }
            validate_event(&attempt.event)?;
        }
        validate_event(&self.request.event)
    }
}

fn validate_event(event: &Event) -> Result<()> {
    if event
        .http
        .status
        .is_some_and(|status| !(100..=999).contains(&status))
        || event
            .trace
            .is_some_and(|trace| trace.trace_id == [0; 16] || trace.span_id == Some([0; 8]))
    {
        return Err(Error::Invalid("invalid event status or trace"));
    }
    Ok(())
}

/// Keyset cursor in descending request start time and ID order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Cursor {
    /// Request start time in Unix nanoseconds.
    pub started_at: u64,
    /// Request ID.
    pub request_id: String,
}

/// Filters on metadata. All queries are scoped to the supplied owner.
#[derive(Debug, Clone, Default)]
pub struct RequestQuery {
    /// Inclusive start time.
    pub since: Option<u64>,
    /// Exclusive end time.
    pub before: Option<u64>,
    /// Authorized conversation.
    pub conversation: Option<ConversationKey>,
    /// Session identifier within the supplied owner.
    pub session_id: Option<String>,
    /// Client protocol name.
    pub protocol: Option<String>,
    /// Operation name.
    pub operation: Option<String>,
    /// Requested model.
    pub model: Option<String>,
    /// Completion outcome.
    pub outcome: Option<Outcome>,
    /// HTTP status.
    pub status: Option<u16>,
    /// Trace correlation.
    pub trace_id: Option<[u8; 16]>,
    /// Exclusive continuation cursor.
    pub cursor: Option<Cursor>,
    /// Number of rows to return. Zero selects 100, with a maximum of 1,000.
    pub limit: usize,
}

/// Limits for retrieving and exporting compact conversation data.
#[derive(Debug, Clone, Copy)]
pub struct ReadLimits {
    /// Maximum combined number of calls and nodes.
    pub rows: usize,
    /// Maximum encoded bytes read.
    pub bytes: usize,
}

impl Default for ReadLimits {
    fn default() -> Self {
        Self {
            rows: 50_000,
            bytes: 64 * 1024 * 1024,
        }
    }
}

/// A conversation and the latest start time of its stored requests.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversationEntry {
    /// Conversation identity.
    pub key: ConversationKey,
    /// Most recent captured request start.
    pub started_at: u64,
    /// Model from the latest request with model metadata, preferring the upstream model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
}

/// A session within one owner's trace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionSummary {
    /// Session identifier.
    pub id: String,
    /// Latest captured request start in Unix nanoseconds.
    pub started_at: u64,
    /// Number of saved requests in the session.
    pub requests: u64,
    /// Model from the latest request with model metadata, preferring the upstream model.
    pub model: Option<String>,
}

/// Backends implement scoped snapshot queries and atomic ingestion.
#[async_trait]
pub trait StoreBackend: Send + Sync {
    /// Commit one batch. Equivalent replays are idempotent.
    async fn ingest(&self, bundles: Vec<Bundle>) -> Result<()>;
    /// List request metadata in descending cursor order.
    async fn requests(&self, owner: &str, query: RequestQuery) -> Result<Vec<RequestLog>>;
    /// List conversations in descending latest activity and key order.
    async fn conversations(
        &self,
        owner: &str,
        after: Option<ConversationEntry>,
        limit: usize,
    ) -> Result<Vec<ConversationEntry>>;
    /// Get the request and attempts, including captured HTTP bodies.
    async fn request(&self, owner: &str, id: &str)
    -> Result<Option<(RequestLog, Vec<AttemptLog>)>>;
    /// Restore validated compact calls and nodes without fabricating request logs.
    async fn restore(&self, conversation: Conversation, limits: ReadLimits) -> Result<()>;
    /// Read a compact conversation from one committed snapshot.
    async fn conversation(&self, key: &ConversationKey, limits: ReadLimits)
    -> Result<Conversation>;
    /// Read the selected branch and its required nodes from one snapshot.
    async fn branch(
        &self,
        key: &ConversationKey,
        id: &str,
        limits: ReadLimits,
    ) -> Result<Conversation> {
        self.conversation(key, limits).await?.select_branch(id)
    }
    /// Read a consistent page of complete request bundles for interchange.
    async fn bundles(
        &self,
        owner: &str,
        query: RequestQuery,
        limits: ReadLimits,
    ) -> Result<Vec<Bundle>>;
    /// Recover exactly the submitted normalized call.
    async fn call(
        &self,
        key: &ConversationKey,
        id: &str,
        limits: ReadLimits,
    ) -> Result<Option<CallRecord>>;
    /// Delete a conversation and its request logs.
    async fn delete_conversation(&self, key: &ConversationKey) -> Result<usize>;
    /// Prune up to `limit` request bundles from the owner before the cutoff.
    async fn prune(&self, owner: &str, before: u64, limit: usize) -> Result<usize>;
}

/// JSON-encoded size of `value`, or `None` once it would exceed `limit` bytes.
///
/// Encoding stops as soon as the limit is crossed.
pub fn encoded_size_within(value: &impl Serialize, limit: usize) -> Option<usize> {
    let mut budget = Budget(limit);
    serde_json::to_writer(&mut budget, value).ok()?;
    Some(limit - budget.0)
}

pub(crate) fn encoded_size(value: &impl Serialize) -> Result<usize> {
    let mut budget = Budget(usize::MAX);
    serde_json::to_writer(&mut budget, value)?;
    Ok(usize::MAX - budget.0)
}

struct Budget(usize);

impl Write for Budget {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0 = self
            .0
            .checked_sub(bytes.len())
            .ok_or(std::io::ErrorKind::WriteZero)?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
