//! HTTP status mapping and extraction of provider error details.

use http::StatusCode;
use mpx_model::{ApiError, ApiErrorKind, Protocol, StreamError};
use serde_json::{Map, Value};
use std::time::Duration;

/// Fills an upstream error's status, request ID, and retry delay from its response head.
pub(crate) fn error_header_details(error: &mut ApiError, parts: &http::response::Parts) {
    let header = |name: &str| {
        parts
            .headers
            .get(name)
            .and_then(|value| value.to_str().ok())
            .map(str::trim)
    };
    error.status.get_or_insert(parts.status.as_u16());
    if error.request_id.is_none() {
        error.request_id = ["request-id", "x-request-id"]
            .into_iter()
            .find_map(header)
            .filter(|id| !id.is_empty())
            .map(str::to_owned);
    }
    if error.retry_after.is_none() {
        let seconds = |text: &str| {
            text.parse::<f64>()
                .ok()
                .filter(|seconds| seconds.is_finite() && *seconds >= 0.0)
                .and_then(|seconds| Duration::try_from_secs_f64(seconds).ok())
        };
        error.retry_after = header("retry-after-ms")
            .and_then(seconds)
            .map(|delay| delay / 1000)
            .or_else(|| header(http::header::RETRY_AFTER.as_str()).and_then(seconds));
    }
}

/// Reclassifies an upstream context-window overflow so every client protocol
/// can emit its native overflow error, which clients use to auto-compact.
///
/// Matches the provider's message or code, and HTTP 413 from a model API.
pub(crate) fn classify_context_overflow(error: &mut ApiError, status: Option<StatusCode>) {
    if matches!(
        error.kind,
        ApiErrorKind::ContextLengthExceeded
            | ApiErrorKind::Authentication
            | ApiErrorKind::Permission
            | ApiErrorKind::RateLimit
    ) {
        return;
    }
    if status == Some(StatusCode::PAYLOAD_TOO_LARGE)
        || is_context_overflow(&error.message)
        || error.code.as_deref().is_some_and(is_context_overflow)
    {
        error.kind = ApiErrorKind::ContextLengthExceeded;
    }
}

/// The result of translating a provider request or response.
pub type Result<T> = core::result::Result<T, Error>;

/// A failure to decode, translate, encode, or transport protocol data.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Wire data does not conform to the selected protocol.
    #[error("invalid {protocol} payload: {message}")]
    Protocol {
        /// Protocol being decoded or encoded.
        protocol: Protocol,
        /// Validation or serde detail.
        message: String,
    },
    /// A model value cannot be represented by the requested protocol, or the
    /// request is invalid before selecting a protocol.
    #[error("{}", format_invalid_request(*protocol, message))]
    InvalidRequest {
        /// Target protocol, when known.
        protocol: Option<Protocol>,
        /// Validation detail.
        message: String,
    },
    /// No endpoint could be selected without guessing semantics.
    #[error("no model API endpoint matches {path}")]
    NotFound {
        /// HTTP request path that failed detection.
        path: String,
    },
    /// A request or response body exceeded its limit.
    #[error("body exceeds the {limit}-byte limit")]
    BodyTooLarge {
        /// Configured maximum size.
        limit: usize,
    },
    /// Lossy translation was rejected by policy.
    #[error("translation rejected by loss policy: {message}")]
    LossPolicy {
        /// Diagnostic that triggered rejection.
        message: String,
    },
    /// An HTTP body failed while being collected or streamed.
    #[error("HTTP body error: {message}")]
    Body {
        /// Transport detail.
        message: String,
    },
    /// The provider stream failed or could not be assembled.
    #[error(transparent)]
    Stream(#[from] StreamError),
    /// An HTTP value could not be constructed.
    #[error("HTTP construction error: {message}")]
    Http {
        /// Construction detail.
        message: String,
    },
    /// An internal operation failed without a more specific category.
    #[error("internal protocol error: {message}")]
    Internal {
        /// Failure detail.
        message: String,
    },
}

impl Error {
    /// Creates an error for a prematurely terminated response body or stream.
    #[must_use]
    pub fn interrupted(message: impl Into<String>) -> Self {
        StreamError::Interrupted {
            message: message.into(),
        }
        .into()
    }

    /// Whether the body or stream ended before completion.
    #[must_use]
    pub const fn is_interrupted(&self) -> bool {
        matches!(self, Self::Stream(StreamError::Interrupted { .. }))
    }

    /// Converts this Rust error into data suitable for a protocol response.
    #[must_use]
    pub fn to_api_error(&self) -> ApiError {
        let (kind, code) = match self {
            Self::Protocol { .. } | Self::InvalidRequest { .. } => {
                (ApiErrorKind::InvalidRequest, "invalid_request")
            }
            Self::NotFound { .. } => (ApiErrorKind::NotFound, "not_found"),
            Self::BodyTooLarge { .. } => (ApiErrorKind::BodyTooLarge, "body_too_large"),
            Self::LossPolicy { .. } => (ApiErrorKind::Unsupported, "loss_policy"),
            Self::Body { .. } => (ApiErrorKind::BadResponse, "body_error"),
            Self::Stream(error) => return error.to_api_error(),
            Self::Http { .. } | Self::Internal { .. } => (ApiErrorKind::Internal, "internal"),
        };
        ApiError::new(kind, self.to_string()).with_code(Some(code))
    }

    /// Constructs an [`Error::InvalidRequest`] error.
    #[must_use]
    pub fn invalid_request(
        protocol: impl Into<Option<Protocol>>,
        message: impl Into<String>,
    ) -> Self {
        Self::InvalidRequest {
            protocol: protocol.into(),
            message: message.into(),
        }
    }
}

fn format_invalid_request(protocol: Option<Protocol>, message: &str) -> String {
    protocol.map_or_else(
        || format!("invalid request: {message}"),
        |protocol| format!("invalid request for {protocol}: {message}"),
    )
}

/// Returns the conventional HTTP status for this category.
#[must_use]
pub const fn status_for_kind(kind: ApiErrorKind) -> StatusCode {
    match kind {
        ApiErrorKind::InvalidRequest
        | ApiErrorKind::Unsupported
        | ApiErrorKind::ContextLengthExceeded => StatusCode::BAD_REQUEST,
        ApiErrorKind::Authentication => StatusCode::UNAUTHORIZED,
        ApiErrorKind::Permission => StatusCode::FORBIDDEN,
        ApiErrorKind::NotFound => StatusCode::NOT_FOUND,
        ApiErrorKind::RateLimit => StatusCode::TOO_MANY_REQUESTS,
        ApiErrorKind::BodyTooLarge => StatusCode::PAYLOAD_TOO_LARGE,
        ApiErrorKind::Timeout => StatusCode::GATEWAY_TIMEOUT,
        ApiErrorKind::Overloaded => StatusCode::SERVICE_UNAVAILABLE,
        ApiErrorKind::BadResponse | ApiErrorKind::Interrupted | ApiErrorKind::Upstream => {
            StatusCode::BAD_GATEWAY
        }
        ApiErrorKind::Internal => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

/// Classifies an upstream HTTP status when no more specific error is available.
#[must_use]
pub fn error_kind(status: StatusCode) -> ApiErrorKind {
    match status {
        StatusCode::UNAUTHORIZED => ApiErrorKind::Authentication,
        StatusCode::FORBIDDEN => ApiErrorKind::Permission,
        StatusCode::NOT_FOUND => ApiErrorKind::NotFound,
        StatusCode::REQUEST_TIMEOUT | StatusCode::GATEWAY_TIMEOUT => ApiErrorKind::Timeout,
        StatusCode::PAYLOAD_TOO_LARGE => ApiErrorKind::BodyTooLarge,
        StatusCode::TOO_MANY_REQUESTS => ApiErrorKind::RateLimit,
        StatusCode::SERVICE_UNAVAILABLE => ApiErrorKind::Overloaded,
        status if status.is_server_error() => ApiErrorKind::Upstream,
        status if status.is_client_error() => ApiErrorKind::InvalidRequest,
        _ => ApiErrorKind::Internal,
    }
}

/// Returns whether an upstream error message reports a context-window overflow.
pub(crate) fn is_context_overflow(message: &str) -> bool {
    let message = message.to_ascii_lowercase();
    [
        "context_length_exceeded",
        "context length",
        "context window",
        "maximum context",
        "prompt is too long",
        "input is too long",
        "too many tokens",
        "token count exceeds",
        "exceeds the maximum number of tokens",
        "input token count",
        "model_context_window_exceeded",
        "reduce the length",
    ]
    .iter()
    .any(|needle| message.contains(needle))
}

/// Classifies a provider error body or in-stream error frame.
///
/// `body` is an envelope with an `error` member or the error object itself.
/// A recognized `code`, `type`, or `status` name wins (`OpenAI` and
/// Anthropic error types and codes, google.rpc status names such as
/// `RESOURCE_EXHAUSTED`, and `overloaded`), then a numeric `status` or
/// `code` in the 400-599 range, then `fallback` — usually the kind of the
/// response's HTTP status, or [`ApiErrorKind::Upstream`] for an in-stream error.
/// A generic request error whose status names something more specific
/// (an `OpenAI` 404 typed `invalid_request_error`) takes the status, and a
/// context-window overflow is reported as [`ApiErrorKind::ContextLengthExceeded`].
#[must_use]
pub(crate) fn classify(body: &Value, fallback: ApiErrorKind) -> ApiErrorKind {
    let error = error_object(body);
    let names = ["code", "type", "status"].map(|field| error.get(field).and_then(Value::as_str));
    let status = error
        .as_object()
        .and_then(numeric_status)
        .and_then(|status| StatusCode::from_u16(status).ok());
    let numbered = status.map_or(fallback, error_kind);
    let by_name = names.into_iter().flatten().find_map(from_name);
    let kind = match by_name {
        Some(ApiErrorKind::InvalidRequest)
            if !matches!(
                numbered,
                ApiErrorKind::InvalidRequest
                    | ApiErrorKind::Upstream
                    | ApiErrorKind::Internal
                    | ApiErrorKind::BadResponse
            ) =>
        {
            numbered
        }
        Some(kind) => kind,
        None => numbered,
    };
    let message = error.get("message").and_then(Value::as_str).unwrap_or("");
    let overflow =
        is_context_overflow(message) || names.into_iter().flatten().any(is_context_overflow);
    if overflow
        && !matches!(
            kind,
            ApiErrorKind::Authentication
                | ApiErrorKind::Permission
                | ApiErrorKind::NotFound
                | ApiErrorKind::RateLimit
        )
    {
        ApiErrorKind::ContextLengthExceeded
    } else {
        kind
    }
}

/// Maps a provider error type, code, or google.rpc status name to a kind.
fn from_name(name: &str) -> Option<ApiErrorKind> {
    Some(match name {
        "context_length_exceeded" | "model_context_window_exceeded" => {
            ApiErrorKind::ContextLengthExceeded
        }
        "invalid_request_error"
        | "invalid_request"
        | "invalid_argument"
        | "INVALID_ARGUMENT"
        | "FAILED_PRECONDITION"
        | "OUT_OF_RANGE" => ApiErrorKind::InvalidRequest,
        "authentication_error" | "invalid_api_key" | "unauthenticated" | "UNAUTHENTICATED" => {
            ApiErrorKind::Authentication
        }
        "permission_error" | "permission_denied" | "PERMISSION_DENIED" => ApiErrorKind::Permission,
        "not_found_error" | "not_found" | "model_not_found" | "NOT_FOUND" => ApiErrorKind::NotFound,
        "request_too_large" => ApiErrorKind::BodyTooLarge,
        "rate_limit_error"
        | "rate_limit_exceeded"
        | "resource_exhausted"
        | "RESOURCE_EXHAUSTED"
        | "insufficient_quota" => ApiErrorKind::RateLimit,
        "overloaded_error"
        | "overloaded"
        | "server_is_overloaded"
        | "unavailable"
        | "UNAVAILABLE"
        | "service_unavailable" => ApiErrorKind::Overloaded,
        "deadline_exceeded" | "DEADLINE_EXCEEDED" | "timeout" => ApiErrorKind::Timeout,
        "UNIMPLEMENTED" => ApiErrorKind::Unsupported,
        _ => return None,
    })
}

/// Returns the error object of an envelope, or the value itself.
fn error_object(body: &Value) -> &Value {
    body.get("error")
        .filter(|error| error.is_object())
        .unwrap_or(body)
}

/// Reads an error status written as a JSON number in `status` or `code`.
///
/// A string code (`"429"`, a vendor's `"1113"`) is the vendor's own code, not
/// an HTTP status.
pub(crate) fn numeric_status(error: &Map<String, Value>) -> Option<u16> {
    ["status", "code"]
        .into_iter()
        .filter_map(|field| error.get(field).and_then(Value::as_u64))
        .find(|status| (400..600).contains(status))
        .and_then(|status| u16::try_from(status).ok())
}

/// Reads the retry delay an error object reports.
fn retry_delay(error: &Value) -> Option<Duration> {
    let seconds = |value: &Value| {
        value
            .as_f64()
            .or_else(|| value.as_str().and_then(|text| text.trim().parse().ok()))
            .filter(|seconds: &f64| seconds.is_finite() && *seconds >= 0.0)
            .and_then(|seconds| Duration::try_from_secs_f64(seconds).ok())
    };
    if let Some(delay) = error.get("retry_after").and_then(seconds) {
        return Some(delay);
    }
    if let Some(delay) = error.get("retry_after_ms").and_then(seconds) {
        return Some(delay / 1000);
    }
    if let Some(delay) = error.get("resets_in_seconds").and_then(seconds) {
        return Some(delay);
    }
    if let Some(at) = error.get("resets_at").and_then(Value::as_u64) {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .ok()?;
        return Some(Duration::from_secs(at).saturating_sub(now));
    }
    error
        .get("details")?
        .as_array()?
        .iter()
        .filter(|detail| {
            detail
                .get("@type")
                .and_then(Value::as_str)
                .is_some_and(|kind| kind.ends_with("google.rpc.RetryInfo"))
        })
        .find_map(|detail| {
            let delay = detail.get("retryDelay")?.as_str()?.strip_suffix('s')?;
            seconds(&Value::String(delay.to_owned()))
        })
}

/// Formats a retry delay as a google.protobuf.Duration string.
pub(crate) fn protobuf_duration(delay: Duration) -> String {
    let millis = delay.subsec_millis();
    if millis == 0 {
        format!("{}s", delay.as_secs())
    } else {
        format!("{}.{millis:03}s", delay.as_secs())
    }
}

/// Formats a retry delay as whole milliseconds for token-neutral error roundtrips.
pub(crate) fn retry_after_millis(error: &ApiError) -> Option<u64> {
    error
        .retry_after
        .and_then(|delay| u64::try_from(delay.as_millis()).ok())
}

pub(crate) trait ApiErrorDetails {
    fn with_details(self, body: &Value) -> Self;
}

impl ApiErrorDetails for ApiError {
    /// Fills unset metadata from a provider error body or in-stream error frame.
    ///
    /// `body` is either an envelope with an `error` member or the error object
    /// itself. Reads a numeric `status` or `code` in the 400-599 range, `param`,
    /// `request_id`, and a retry delay from `retry_after`, `retry_after_ms`,
    /// `resets_in_seconds`, `resets_at` (Unix seconds), or a Google `RetryInfo`
    /// detail's `retryDelay`.
    fn with_details(mut self, body: &Value) -> Self {
        let error = error_object(body);
        if self.status.is_none() {
            self.status = error.as_object().and_then(numeric_status);
        }
        if self.request_id.is_none() {
            self.request_id = [body, error]
                .into_iter()
                .find_map(|value| value.get("request_id").and_then(Value::as_str))
                .map(str::to_owned);
        }
        if self.param.is_none() {
            self.param = error
                .get("param")
                .and_then(Value::as_str)
                .filter(|param| !param.is_empty())
                .map(str::to_owned);
        }
        if self.retry_after.is_none() {
            self.retry_after = [error, body].into_iter().find_map(retry_delay);
        }
        self
    }
}

/// Returns the HTTP status for this error, preferring any reported upstream
/// status over the default status for [`ApiError::kind`].
#[must_use]
pub fn http_status(error: &ApiError) -> StatusCode {
    error
        .status
        .and_then(|code| StatusCode::from_u16(code).ok())
        .unwrap_or_else(|| status_for_kind(error.kind))
}

pub(crate) fn json(protocol: Protocol, error: &serde_json::Error) -> Error {
    Error::Protocol {
        protocol,
        message: error.to_string(),
    }
}

pub(crate) fn http(error: &http::Error) -> Error {
    Error::Http {
        message: error.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use serde_json::json;

    use super::{ApiErrorDetails as _, classify};
    use mpx_model::{ApiError, ApiErrorKind};

    #[test]
    fn classify_reads_names_numeric_statuses_and_overflow() {
        use ApiErrorKind as K;
        for (body, fallback, want) in [
            (json!({"message":"x","status":504}), K::Upstream, K::Timeout),
            (json!({"message":"x","code":429}), K::Upstream, K::RateLimit),
            (
                json!({"message":"x","code":"429"}),
                K::Upstream,
                K::Upstream,
            ),
            (
                json!({"message":"x","status":200}),
                K::Upstream,
                K::Upstream,
            ),
            (
                json!({"error":{"code":429,"status":"RESOURCE_EXHAUSTED"}}),
                K::Upstream,
                K::RateLimit,
            ),
            (
                json!({"error":{"status":"UNAVAILABLE"}}),
                K::Upstream,
                K::Overloaded,
            ),
            (
                json!({"error":{"status":"INVALID_ARGUMENT"}}),
                K::Upstream,
                K::InvalidRequest,
            ),
            (
                json!({"error":{"status":"PERMISSION_DENIED"}}),
                K::Upstream,
                K::Permission,
            ),
            (
                json!({"type":"error","error":{"type":"overloaded_error"}}),
                K::Upstream,
                K::Overloaded,
            ),
            (
                json!({"error":{"type":"rate_limit_error"}}),
                K::InvalidRequest,
                K::RateLimit,
            ),
            (
                json!({"error":{"type":"server_error","code":"rate_limit_exceeded"}}),
                K::Upstream,
                K::RateLimit,
            ),
            (
                json!({"error":{"type":"invalid_request_error"}}),
                K::NotFound,
                K::NotFound,
            ),
            (
                json!({"error":{"type":"invalid_request_error"}}),
                K::Upstream,
                K::InvalidRequest,
            ),
            (
                json!({"error":{"type":"api_error"}}),
                K::Overloaded,
                K::Overloaded,
            ),
            (
                json!({"message":"input exceeds the context window","status":500}),
                K::Upstream,
                K::ContextLengthExceeded,
            ),
            (
                json!({"error":{"code":"context_length_exceeded"}}),
                K::Upstream,
                K::ContextLengthExceeded,
            ),
            (
                json!({"error":{"message":"prompt is too long","type":"rate_limit_error"}}),
                K::Upstream,
                K::RateLimit,
            ),
        ] {
            assert_eq!(classify(&body, fallback), want, "{body}");
        }
    }

    #[test]
    fn details_read_status_request_id_param_and_retry_delay() {
        let error = ApiError::new(ApiErrorKind::RateLimit, "x").with_details(&json!({
            "error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "param": "model", "details": [
                {"@type": "type.googleapis.com/google.rpc.ErrorInfo"},
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "1.5s"},
            ]},
            "request_id": "req_1",
        }));
        assert_eq!(error.status, Some(429));
        assert_eq!(error.param.as_deref(), Some("model"));
        assert_eq!(error.request_id.as_deref(), Some("req_1"));
        assert_eq!(error.retry_after, Some(Duration::from_millis(1500)));
        for (body, delay) in [
            (json!({"error":{"retry_after":"7"}}), 7_000),
            (json!({"error":{"retry_after_ms":250}}), 250),
            (
                json!({"error":{"type":"usage_limit_reached","resets_in_seconds":60}}),
                60_000,
            ),
        ] {
            let error = ApiError::new(ApiErrorKind::RateLimit, "x").with_details(&body);
            assert_eq!(
                error.retry_after,
                Some(Duration::from_millis(delay)),
                "{body}"
            );
        }
        let preset = ApiError::builder()
            .kind(ApiErrorKind::RateLimit)
            .message("x")
            .status(503)
            .build()
            .with_details(&json!({"status": 429}));
        assert_eq!(preset.status, Some(503));
        assert_eq!(
            super::protobuf_duration(Duration::from_millis(1500)),
            "1.500s"
        );
    }
}
