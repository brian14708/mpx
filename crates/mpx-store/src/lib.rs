#![doc = include_str!("../README.md")]

#[cfg(any(feature = "conformance", all(test, feature = "sqlite")))]
pub mod conformance;
mod cooperative;
#[cfg(feature = "recorder")]
mod recorder;

#[cfg(feature = "sqlite")]
mod sqlite;

pub use cooperative::{AnnotationRecord, AnnotationTarget, OtlpArchive};
pub use mpx_graph::{Event, TraceContext};
#[cfg(feature = "recorder")]
pub use recorder::{Recorder, RecorderConfig, RecorderStats};
#[cfg(feature = "sqlite")]
pub use sqlite::{
    BodyAvailability, BodyPart, CapturedAttemptRequest, HttpExchange, Sqlite, SqliteChangeReader,
    UnpricedRequest, WarcExportStats,
};

use std::collections::BTreeMap;

use mpx_graph::{CallKind, CallOutcome, CallRecord, MessageGraph};
use mpx_model::json::digest_counted;
#[cfg(feature = "recorder")]
use mpx_model::json::encoded_size;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// SQLite schema revision in UTC (`YYYYMMDDHH`). Update only when the schema changes.
#[expect(clippy::inconsistent_digit_grouping, reason = "group by date and hour")]
pub const SCHEMA_VERSION: i32 = 2026_12_22_01;

#[cfg(any(feature = "sqlite", feature = "recorder"))]
const MAX_INGEST_BUNDLES: usize = 1024;
// A full-size gateway request can appear at both HTTP boundaries and in the
// normalized call. The two raw copies expand further when exported as base64.
#[cfg(any(feature = "sqlite", feature = "recorder"))]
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
    /// JSON encoding or decoding failed.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    /// Reading or writing interchange data failed.
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

impl From<mpx_graph::Error> for Error {
    fn from(error: mpx_graph::Error) -> Self {
        use mpx_graph::Error as GraphError;

        match error {
            GraphError::Invalid(reason) => Self::Invalid(reason),
            GraphError::Json(error) => Self::Json(error),
            other => Self::Backend(Box::new(other)),
        }
    }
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
    pub pending_messages: u64,
    /// Unpinned blobs with no remaining domain references.
    pub pending_blobs: u64,
    /// Distinct stored payloads.
    pub blob_count: u64,
    /// Total decoded bytes, counted once per blob.
    pub blob_original_bytes: u64,
    /// Total encoded bytes.
    pub blob_stored_bytes: u64,
    /// Domain references to blobs.
    pub blob_reference_count: u64,
    /// Original bytes counted for each domain reference.
    pub blob_referenced_bytes: u64,
    /// Standalone uploads retained explicitly.
    pub pinned_blobs: u64,
}

/// Space occupied by one SQLite B-tree, including overflow pages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObjectSize {
    /// Table or index name.
    pub name: String,
    /// Total bytes on disk.
    pub bytes: u64,
    /// Unused bytes within allocated pages.
    pub unused_bytes: u64,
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
    pub usage: mpx_model::Usage,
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
    /// Scope an existing conversation ID to its authenticated owner.
    /// For a raw client session ID see [`Self::from_session`].
    ///
    /// # Errors
    /// Returns an error for an empty or oversized key part.
    pub fn new(owner: impl Into<String>, conversation: impl Into<String>) -> Result<Self> {
        let key = Self {
            owner: owner.into(),
            conversation: conversation.into(),
        };
        key.validate()?;
        Ok(key)
    }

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
            use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};

            let (digest, _) =
                digest_counted(&session_id).expect("serializing a session ID cannot fail");
            format!("sha256:{}", URL_SAFE_NO_PAD.encode(digest))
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

/// The transcript saved under an authorized conversation key.
#[derive(Debug, Clone, PartialEq)]
pub struct Conversation {
    /// Authorized scope from which the transcript was read.
    pub key: ConversationKey,
    /// Captured calls and submitted message paths in this scope.
    pub transcript: MessageGraph,
}

impl Conversation {
    /// Validate the storage scope and the transcript before a restore.
    ///
    /// # Errors
    /// Returns an error for invalid identifiers or transcript data.
    pub fn validate(&self) -> Result<()> {
        self.key.validate()?;
        for row in self.transcript.call_paths() {
            key_part(&row.envelope.id)?;
        }
        if self.transcript.session() != self.key.conversation {
            return Err(Error::Invalid("snapshot session mismatch"));
        }
        Ok(())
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

/// End of a stream, when the gateway could observe its cause.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamEnd {
    /// The provider sent the protocol's terminal event.
    Complete,
    /// The downstream consumer stopped reading before a terminal event.
    ClientCancelled,
    /// Upstream transport failed or the provider stream ended prematurely.
    UpstreamTruncated,
    /// The provider reported an error.
    ProviderError,
    /// The observer could not determine a terminal model outcome.
    ObservationIncomplete,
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
pub struct RequestCompletion {
    /// Unix time in nanoseconds when the operation began.
    pub started_at: u64,
    /// Unix time in nanoseconds when completion was observed.
    pub observed_at: u64,
    /// Elapsed nanoseconds, preferably measured with a monotonic clock.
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
    /// Observed stream end reason for streaming responses.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_end: Option<StreamEnd>,
    /// Reported token accounting.
    pub usage: mpx_model::Usage,
    /// Estimated token cost and generation attempt coverage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost: Option<CostSummary>,
    /// Trace correlation.
    pub trace: Option<TraceContext>,
    /// Additional trusted metadata supplied during programmatic ingestion.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub attributes: BTreeMap<String, Value>,
    /// Reverse-DNS/URI-namespaced extensions attached to this event.
    #[serde(default, skip_serializing_if = "mpx_model::Extensions::is_empty")]
    pub extensions: mpx_model::Extensions,
    /// Optional resource and instrumentation scope.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<LogSource>,
}

impl RequestCompletion {
    /// Describe an operation between two Unix timestamps in nanoseconds.
    /// The initial duration is their difference, or zero if the clock moved
    /// backwards. Set [`Self::duration_ns`] when a monotonic duration is available.
    #[must_use]
    pub fn new(started_at: u64, observed_at: u64, outcome: Outcome) -> Self {
        Self {
            started_at,
            observed_at,
            duration_ns: observed_at.saturating_sub(started_at),
            time_to_first_token_ns: None,
            time_per_output_token_ns: None,
            protocol: None,
            operation: None,
            provider: None,
            model: None,
            response_model: None,
            service_tier: None,
            http: HttpMetadata::default(),
            outcome,
            error: None,
            streaming: false,
            stream_end: None,
            usage: mpx_model::Usage::default(),
            cost: None,
            trace: None,
            attributes: BTreeMap::new(),
            extensions: mpx_model::Extensions::new(),
            source: None,
        }
    }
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
    /// Purpose of the normalized call or the kind observed when capture was unavailable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub call_kind: Option<CallKind>,
    /// Completion metadata.
    pub event: RequestCompletion,
    /// Diagnostics recorded during translation. Messages may include request-derived details.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub diagnostics: Vec<mpx_model::Diagnostic>,
    /// Reason the normalized conversation call could not be captured.
    pub transcript_omission: Option<String>,
    /// HTTP bodies observed at the client boundary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw: Option<RawExchange>,
    /// Reason the raw exchange could not be captured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_omission: Option<String>,
}

impl RequestLog {
    /// Log a request without a transcript or raw bodies.
    pub fn new(
        owner: impl Into<String>,
        request_id: impl Into<String>,
        event: RequestCompletion,
    ) -> Self {
        Self {
            owner: owner.into(),
            request_id: request_id.into(),
            conversation: None,
            call_kind: None,
            event,
            diagnostics: Vec::new(),
            transcript_omission: None,
            raw: None,
            raw_omission: None,
        }
    }
}

/// HTTP data bodies observed for one client or upstream exchange.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RawExchange {
    /// Request body, if observed.
    pub request: Option<RawBody>,
    /// Response body, if a response was received.
    pub response: Option<RawBody>,
}

#[cfg(any(feature = "sqlite", feature = "recorder"))]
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

/// Provenance of a reported or estimated cost value.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CostSource {
    /// Cost reported directly by the upstream provider or gateway.
    Reported,
    /// Cost estimated locally from token counts and a pricing catalog.
    Estimated,
    /// Estimate based on another provider's list prices for the same model.
    Reference,
}

/// Estimated token cost and coverage across generation attempts.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CostSummary {
    /// Sum of available estimates in the caller's cost unit.
    pub units: Option<u128>,
    /// Uniform cost source across included attempts (`None` when mixed or unknown).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<CostSource>,
    /// Generation attempts whose reported usage could be priced in full.
    pub complete: u64,
    /// Generation attempts with an estimate for observed, incomplete usage.
    pub partial: u64,
    /// Generation attempts without a usable estimate.
    pub unavailable: u64,
}

impl CostSummary {
    /// Total in USD for a fully priced request recorded in nanodollars.
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "call metrics intentionally convert integer nanodollars to floating-point USD"
    )]
    pub fn complete_usd(&self) -> Option<f64> {
        if self.partial != 0 || self.unavailable != 0 {
            return None;
        }
        Some(self.units? as f64 / 1e9)
    }

    /// Add another set of non-overlapping generation attempts.
    pub fn add(&mut self, other: &Self) {
        let had_units = self.units.is_some();
        if let Some(amount) = other.units {
            let total = self.units.get_or_insert(0);
            *total = total.saturating_add(amount);
            self.source = if !had_units {
                other.source
            } else if self.source == other.source {
                self.source
            } else {
                None
            };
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
    /// Provider that supplied this tariff.
    pub provider: String,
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
    pub event: RequestCompletion,
    /// Service tier or speed on the outbound request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sent_tier: Option<String>,
    /// Cache-write options on the outbound request.
    #[serde(default, skip_serializing_if = "mpx_model::CacheWriteHint::is_unknown")]
    pub cache_write_hint: mpx_model::CacheWriteHint,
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
    /// A log-only bundle without upstream attempts.
    #[must_use]
    pub const fn new(request: RequestLog) -> Self {
        Self {
            request,
            attempts: Vec::new(),
            call: None,
        }
    }

    /// Record a normalized generation call under an authorized scope.
    ///
    /// Use a call ID unique within the owner. Times are Unix nanoseconds, as
    /// in [`RequestCompletion::new`]. The log uses the supplied scope even if
    /// the client sent a different session ID. Add transport metadata and
    /// upstream attempts separately when you observed them.
    ///
    /// # Errors
    /// Returns an error for an invalid scope, call, trace, or unsupported outcome.
    pub fn from_call(
        key: ConversationKey,
        call: CallRecord,
        started_at: u64,
        observed_at: u64,
    ) -> Result<Self> {
        let (outcome, error) = match &call.outcome {
            CallOutcome::Complete { .. } => (Outcome::Complete, None),
            CallOutcome::Error { error } => (Outcome::Error, Some(error)),
            CallOutcome::Interrupted { error, .. } => (Outcome::Interrupted, error.as_ref()),
            _ => return Err(Error::Invalid("unsupported call outcome")),
        };
        let mut event = RequestCompletion::new(started_at, observed_at, outcome);
        event.protocol = call.request.protocol.map(|protocol| protocol.to_string());
        event.operation = Some("generate".into());
        event.model = (!call.request.model.is_empty()).then(|| call.request.model.clone());
        event.streaming = call.request.stream;
        event.error = error.map(|error| error.kind.as_str().to_owned());
        event.trace = call.links.trace;
        event.http.user_agent.clone_from(&call.user_agent);
        if let Some(response) = call.outcome.observed_response() {
            event.response_model = (!response.model.is_empty()).then(|| response.model.clone());
            event.service_tier = response.service_tier.as_ref().map(ToString::to_string);
            event.usage.clone_from(&response.usage);
        }
        let mut request = RequestLog::new(&key.owner, &call.id, event);
        request.conversation = Some(key);
        request.call_kind = Some(call.kind);
        let bundle = Self {
            request,
            attempts: Vec::new(),
            call: Some(call),
        };
        bundle.validate()?;
        Ok(bundle)
    }

    #[cfg(feature = "recorder")]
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
            call.validate()?;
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

fn validate_event(event: &RequestCompletion) -> Result<()> {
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

/// A conversation and the latest start time of its stored requests.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversationEntry {
    /// Conversation identity.
    pub key: ConversationKey,
    /// Latest request or restored call start, or zero when unmeasured.
    pub started_at: u64,
    /// Latest upstream generation model, falling back to the latest requested
    /// model and then the latest restored model. Excludes auxiliary calls.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
}

/// A session within one owner's trace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionSummary {
    /// Session identifier.
    pub id: String,
    /// Latest request or restored call start in Unix nanoseconds, or zero when unmeasured.
    pub started_at: u64,
    /// Number of saved gateway requests, excluding standalone restored calls.
    pub requests: u64,
    /// Latest upstream generation model, falling back to the latest requested
    /// model and then the latest restored model. Excludes auxiliary calls.
    pub model: Option<String>,
    /// Latest recorded User-Agent, falling back to a restored call.
    pub user_agent: Option<String>,
}

/// Backends implement scoped snapshot queries and atomic ingestion.
///
/// Implement these methods with `async fn` or return a `Send` future directly.
/// The returned futures may borrow their inputs. Use a concrete backend or a
/// generic bound rather than a trait object: this trait is not dyn-compatible.
pub trait StoreBackend: Send + Sync {
    /// Commit one batch. Equivalent replays are idempotent.
    fn ingest(&self, bundles: Vec<Bundle>) -> impl Future<Output = Result<()>> + Send;
    /// List request metadata in descending cursor order.
    fn requests(
        &self,
        owner: &str,
        query: RequestQuery,
    ) -> impl Future<Output = Result<Vec<RequestLog>>> + Send;
    /// List conversations in descending latest activity and key order.
    fn conversations(
        &self,
        owner: &str,
        after: Option<ConversationEntry>,
        limit: usize,
    ) -> impl Future<Output = Result<Vec<ConversationEntry>>> + Send;
    /// Get the request and attempts, including captured HTTP bodies.
    fn request(
        &self,
        owner: &str,
        id: &str,
    ) -> impl Future<Output = Result<Option<(RequestLog, Vec<AttemptLog>)>>> + Send;
    /// Restore calls, nodes, measurements and events without fabricating request logs.
    /// Replaying the same snapshot is idempotent. Conflicting snapshot
    /// measurements for a call with no request log are rejected.
    fn restore(&self, conversation: Conversation) -> impl Future<Output = Result<()>> + Send;
    /// Read a compact conversation from one committed snapshot.
    fn conversation(
        &self,
        key: &ConversationKey,
    ) -> impl Future<Output = Result<Conversation>> + Send;
    /// Read a consistent page of complete request bundles for interchange.
    fn bundles(
        &self,
        owner: &str,
        query: RequestQuery,
    ) -> impl Future<Output = Result<Vec<Bundle>>> + Send;
    /// Recover exactly the submitted normalized call.
    fn call(
        &self,
        key: &ConversationKey,
        id: &str,
    ) -> impl Future<Output = Result<Option<CallRecord>>> + Send;
    /// Delete a conversation and its request logs.
    fn delete_conversation(
        &self,
        key: &ConversationKey,
    ) -> impl Future<Output = Result<usize>> + Send;
    /// Prune up to `limit` request bundles from the owner before the cutoff.
    fn prune(
        &self,
        owner: &str,
        before: u64,
        limit: usize,
    ) -> impl Future<Output = Result<usize>> + Send;
    /// Store a content-addressed blob and return its canonical reference.
    fn put_blob(
        &self,
        owner: &str,
        bytes: &[u8],
        media_type: &str,
        filename: Option<&str>,
    ) -> impl Future<Output = Result<mpx_model::BlobReference>> + Send;
    /// Read a content-addressed blob by its `"urn:sha256:<hex>"` digest or raw hex.
    fn get_blob(
        &self,
        owner: &str,
        digest: &str,
    ) -> impl Future<Output = Result<Option<Vec<u8>>>> + Send;
    /// Check whether a content-addressed blob exists without loading its payload.
    fn has_blob(&self, owner: &str, digest: &str) -> impl Future<Output = Result<bool>> + Send;
    /// Release an explicit upload pin. Typed media blocks in stored messages
    /// and call outcomes keep that owner's upload readable until the last
    /// reference is removed. Matching internal payloads confer no read access.
    fn release_blob(&self, owner: &str, digest: &str) -> impl Future<Output = Result<bool>> + Send;
    /// Append cooperative runtime events to a conversation scope.
    fn append_events(
        &self,
        key: &ConversationKey,
        events: &[Event],
    ) -> impl Future<Output = Result<()>> + Send;
    /// Read cooperative runtime events for a conversation in `(timestamp_ns, event_id)` order.
    fn events(&self, key: &ConversationKey) -> impl Future<Output = Result<Vec<Event>>> + Send;
    /// Insert or replace an out-of-band namespaced annotation.
    fn put_annotation(
        &self,
        key: &ConversationKey,
        record: &AnnotationRecord,
    ) -> impl Future<Output = Result<()>> + Send;
    /// List out-of-band annotations in a conversation scope.
    fn annotations(
        &self,
        key: &ConversationKey,
        target: Option<AnnotationTarget>,
        target_id: Option<&str>,
    ) -> impl Future<Output = Result<Vec<AnnotationRecord>>> + Send;
    /// Delete a specific out-of-band annotation, returning whether it existed.
    fn delete_annotation(
        &self,
        key: &ConversationKey,
        target: AnnotationTarget,
        target_id: &str,
        namespace: &str,
    ) -> impl Future<Output = Result<bool>> + Send;
}
