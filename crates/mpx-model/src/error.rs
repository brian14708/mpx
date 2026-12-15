use std::time::Duration;

use bon::Builder;
use serde::{Deserialize, Serialize};

/// Broad API error categories shared by all supported providers.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApiErrorKind {
    /// The request is malformed or cannot be represented by the target API.
    InvalidRequest,
    /// Authentication failed.
    Authentication,
    /// The authenticated caller cannot perform this operation.
    Permission,
    /// No endpoint, model, or resource matched.
    NotFound,
    /// The request exceeded an admission or provider rate limit.
    RateLimit,
    /// The upstream is temporarily overloaded.
    Overloaded,
    /// An operation exceeded its deadline.
    Timeout,
    /// A requested protocol capability is unavailable.
    Unsupported,
    /// A request body exceeded its configured byte limit.
    BodyTooLarge,
    /// The prompt exceeded the model's context window.
    ///
    /// Clients such as Claude Code and Codex auto-compact only when they see
    /// their protocol's exact overflow error, so codecs map this kind to it.
    ContextLengthExceeded,
    /// The upstream returned an invalid response.
    BadResponse,
    /// The upstream connection or event stream ended before the response was complete.
    ///
    /// Unlike [`Self::BadResponse`], retrying can succeed when nothing has
    /// reached the client yet.
    Interrupted,
    /// An upstream transport or provider failure occurred.
    Upstream,
    /// An internal gateway operation failed.
    #[default]
    Internal,
}

impl ApiErrorKind {
    /// Returns the stable machine-readable category name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidRequest => "invalid_request",
            Self::Authentication => "authentication",
            Self::Permission => "permission",
            Self::NotFound => "not_found",
            Self::RateLimit => "rate_limit",
            Self::Overloaded => "overloaded",
            Self::Timeout => "timeout",
            Self::Unsupported => "unsupported",
            Self::BodyTooLarge => "body_too_large",
            Self::ContextLengthExceeded => "context_length_exceeded",
            Self::BadResponse => "bad_response",
            Self::Interrupted => "interrupted",
            Self::Upstream => "upstream",
            Self::Internal => "internal",
        }
    }
}

/// Protocol-independent API error data.
///
/// Upstream errors remain response values so middleware can inspect, retry,
/// or translate them.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct ApiError {
    /// Broad error category.
    pub kind: ApiErrorKind,
    /// Human-readable detail safe to return to a client.
    #[builder(into)]
    pub message: String,
    /// Provider-specific or gateway-specific stable code, when available.
    #[builder(into)]
    pub code: Option<String>,
    /// Upstream HTTP status, or the numeric status an in-stream error reported.
    pub status: Option<u16>,
    /// Provider request identifier, when reported.
    #[builder(into)]
    pub request_id: Option<String>,
    /// Request parameter the provider blamed, when reported.
    #[builder(into)]
    pub param: Option<String>,
    /// How long the provider asked callers to wait before retrying.
    pub retry_after: Option<Duration>,
}

impl ApiError {
    /// Creates an error with no provider-specific code.
    pub fn new(kind: ApiErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            code: None,
            status: None,
            request_id: None,
            param: None,
            retry_after: None,
        }
    }

    /// Sets the provider-specific code.
    #[must_use]
    pub fn with_code(mut self, code: Option<impl Into<String>>) -> Self {
        self.code = code.map(Into::into);
        self
    }
}

/// A failure while combining normalized events into a model response.
#[derive(Debug, thiserror::Error)]
pub enum StreamError {
    /// The stream ended before the response was complete.
    #[error("upstream stream interrupted: {message}")]
    Interrupted {
        /// Transport detail.
        message: String,
    },
    /// A provider reported an error while collecting a stream into a single
    /// [`crate::ModelResponse`].
    #[error("provider stream error: {}", .error.message)]
    Provider {
        /// The original provider error, including status and retry information.
        error: Box<ApiError>,
    },
    /// A stream update could not apply to the block at this index.
    #[error("incompatible delta for {kind} block at index {index}")]
    IncompatibleDelta {
        /// Segment-local block index.
        index: u32,
        /// Kind of the block receiving the update.
        kind: crate::BlockKind,
    },
    /// A streamed citation addresses text outside its completed block.
    #[error("response.content[{block}].{source}")]
    InvalidAnnotation {
        /// Position of the text block in the response.
        block: usize,
        /// Invalid annotation range and the length of the completed text.
        source: crate::InvalidSpan,
    },
}

impl StreamError {
    /// Returns the original provider error or describes the stream failure.
    #[must_use]
    pub fn to_api_error(&self) -> ApiError {
        let (kind, code) = match self {
            Self::Interrupted { .. } => (ApiErrorKind::Interrupted, "interrupted"),
            Self::Provider { error } => return error.as_ref().clone(),
            Self::IncompatibleDelta { .. } | Self::InvalidAnnotation { .. } => {
                (ApiErrorKind::BadResponse, "invalid_stream")
            }
        };
        ApiError::new(kind, self.to_string()).with_code(Some(code))
    }
}
