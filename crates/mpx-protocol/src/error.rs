use std::time::Duration;

use bon::Builder;
use http::StatusCode;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::{Extensions, Protocol};

/// The result type used by protocol operations.
pub type Result<T> = core::result::Result<T, Error>;

/// Structured error payload for steps, actions, or trajectories.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct ErrorInfo {
    /// Machine-readable error code.
    #[builder(into)]
    pub code: Option<String>,
    /// Human-readable error message.
    #[builder(into)]
    pub message: Option<String>,
    /// Namespaced provider or runtime error details.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Broad API error categories shared by all supported providers.
#[non_exhaustive]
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
    /// their protocol's exact overflow error, so adapters map this kind to it.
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
    /// Returns the conventional HTTP status for this category.
    #[must_use]
    pub const fn status(self) -> StatusCode {
        match self {
            Self::InvalidRequest | Self::Unsupported | Self::ContextLengthExceeded => {
                StatusCode::BAD_REQUEST
            }
            Self::Authentication => StatusCode::UNAUTHORIZED,
            Self::Permission => StatusCode::FORBIDDEN,
            Self::NotFound => StatusCode::NOT_FOUND,
            Self::RateLimit => StatusCode::TOO_MANY_REQUESTS,
            Self::BodyTooLarge => StatusCode::PAYLOAD_TOO_LARGE,
            Self::Timeout => StatusCode::GATEWAY_TIMEOUT,
            Self::Overloaded => StatusCode::SERVICE_UNAVAILABLE,
            Self::BadResponse | Self::Interrupted | Self::Upstream => StatusCode::BAD_GATEWAY,
            Self::Internal => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    /// Classifies an upstream HTTP status; the inverse of [`Self::status`].
    #[must_use]
    pub fn from_status(status: StatusCode) -> Self {
        match status {
            StatusCode::UNAUTHORIZED => Self::Authentication,
            StatusCode::FORBIDDEN => Self::Permission,
            StatusCode::NOT_FOUND => Self::NotFound,
            StatusCode::REQUEST_TIMEOUT | StatusCode::GATEWAY_TIMEOUT => Self::Timeout,
            StatusCode::PAYLOAD_TOO_LARGE => Self::BodyTooLarge,
            StatusCode::TOO_MANY_REQUESTS => Self::RateLimit,
            StatusCode::SERVICE_UNAVAILABLE => Self::Overloaded,
            status if status.is_server_error() => Self::Upstream,
            status if status.is_client_error() => Self::InvalidRequest,
            _ => Self::Internal,
        }
    }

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

impl ApiErrorKind {
    /// Classifies a provider error body or in-stream error frame.
    ///
    /// `body` is an envelope with an `error` member or the error object itself.
    /// A recognized `code`, `type`, or `status` name wins (`OpenAI` and
    /// Anthropic error types and codes, google.rpc status names such as
    /// `RESOURCE_EXHAUSTED`, and `overloaded`), then a numeric `status` or
    /// `code` in the 400-599 range, then `fallback` — usually the kind of the
    /// response's HTTP status, or [`Self::Upstream`] for an in-stream error.
    /// A generic request error whose status names something more specific
    /// (an `OpenAI` 404 typed `invalid_request_error`) takes the status, and a
    /// context-window overflow is reported as [`Self::ContextLengthExceeded`].
    #[must_use]
    pub(crate) fn classify(body: &Value, fallback: Self) -> Self {
        let error = error_object(body);
        let names =
            ["code", "type", "status"].map(|field| error.get(field).and_then(Value::as_str));
        let status = error
            .as_object()
            .and_then(numeric_status)
            .and_then(|status| StatusCode::from_u16(status).ok());
        let numbered = status.map_or(fallback, Self::from_status);
        let by_name = names.into_iter().flatten().find_map(Self::from_name);
        let kind = match by_name {
            Some(Self::InvalidRequest)
                if !matches!(
                    numbered,
                    Self::InvalidRequest | Self::Upstream | Self::Internal | Self::BadResponse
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
                Self::Authentication | Self::Permission | Self::NotFound | Self::RateLimit
            )
        {
            Self::ContextLengthExceeded
        } else {
            kind
        }
    }

    /// Maps a provider error type, code, or google.rpc status name to a kind.
    fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "context_length_exceeded" | "model_context_window_exceeded" => {
                Self::ContextLengthExceeded
            }
            "invalid_request_error"
            | "invalid_request"
            | "invalid_argument"
            | "INVALID_ARGUMENT"
            | "FAILED_PRECONDITION"
            | "OUT_OF_RANGE" => Self::InvalidRequest,
            "authentication_error" | "invalid_api_key" | "unauthenticated" | "UNAUTHENTICATED" => {
                Self::Authentication
            }
            "permission_error" | "permission_denied" | "PERMISSION_DENIED" => Self::Permission,
            "not_found_error" | "not_found" | "model_not_found" | "NOT_FOUND" => Self::NotFound,
            "request_too_large" => Self::BodyTooLarge,
            "rate_limit_error"
            | "rate_limit_exceeded"
            | "resource_exhausted"
            | "RESOURCE_EXHAUSTED"
            | "insufficient_quota" => Self::RateLimit,
            "overloaded_error"
            | "overloaded"
            | "server_is_overloaded"
            | "unavailable"
            | "UNAVAILABLE"
            | "service_unavailable" => Self::Overloaded,
            "deadline_exceeded" | "DEADLINE_EXCEEDED" | "timeout" => Self::Timeout,
            "UNIMPLEMENTED" => Self::Unsupported,
            _ => return None,
        })
    }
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

/// Protocol-independent API error data.
///
/// Unlike [`Error`], this is response content: upstream non-success responses
/// remain values so middleware can inspect, retry, or translate them.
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

    /// Fills unset metadata from a provider error body or in-stream error frame.
    ///
    /// `body` is either an envelope with an `error` member or the error object
    /// itself. Reads a numeric `status` or `code` in the 400-599 range, `param`,
    /// `request_id`, and a retry delay from `retry_after`, `retry_after_ms`,
    /// `resets_in_seconds`, `resets_at` (Unix seconds), or a Google `RetryInfo`
    /// detail's `retryDelay`.
    #[must_use]
    pub(crate) fn with_details(mut self, body: &Value) -> Self {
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

    /// Returns the HTTP status for this error, preferring any reported upstream
    /// status over the default status for [`Self::kind`].
    #[must_use]
    pub fn http_status(&self) -> StatusCode {
        self.status
            .and_then(|code| StatusCode::from_u16(code).ok())
            .unwrap_or_else(|| self.kind.status())
    }
}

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
    /// The upstream body failed or ended before the response was complete.
    #[error("upstream stream interrupted: {message}")]
    Interrupted {
        /// Transport detail.
        message: String,
    },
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
            Self::Interrupted { .. } => (ApiErrorKind::Interrupted, "interrupted"),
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

    pub(crate) fn json(protocol: Protocol, error: serde_json::Error) -> Self {
        Self::Protocol {
            protocol,
            message: error.to_string(),
        }
    }

    pub(crate) fn http(error: http::Error) -> Self {
        Self::Http {
            message: error.to_string(),
        }
    }
}

fn format_invalid_request(protocol: Option<Protocol>, message: &str) -> String {
    match protocol {
        Some(protocol) => format!("invalid request for {protocol}: {message}"),
        None => format!("invalid request: {message}"),
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use serde_json::json;

    use super::{ApiError, ApiErrorKind};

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
            assert_eq!(ApiErrorKind::classify(&body, fallback), want, "{body}");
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
