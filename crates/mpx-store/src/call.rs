use std::borrow::Cow;

use bon::Builder;
use mpx_protocol::{
    ApiError, ApiErrorKind, Message, ModelRequest, ModelResponse, ResponseAccumulator, ResponseId,
    StopReason,
};
use serde::{Deserialize, Serialize};

/// A terminal reply, API error, or interrupted call.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CallOutcome {
    /// A complete response, including a terminal response that reached its token limit.
    Complete {
        /// The response with its client-visible ID.
        response: ModelResponse,
        /// The message the client can replay if it differs from [`ModelResponse::to_message`].
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reply: Option<Message>,
    },
    /// An API error.
    Error {
        /// Error returned for the call.
        error: ApiError,
    },
    /// A call whose complete outcome could not be captured.
    Interrupted {
        /// Partial response captured before the interruption.
        partial: Option<ModelResponse>,
        /// Error reported when the stream was interrupted.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<ApiError>,
    },
}

impl CallOutcome {
    /// Records a complete response whose replayable message is [`ModelResponse::to_message`].
    #[must_use]
    pub const fn complete(response: ModelResponse) -> Self {
        Self::Complete {
            response,
            reply: None,
        }
    }

    /// Classifies an accumulated stream. `error` is a transport failure observed outside the
    /// stream's own error events.
    #[must_use]
    pub fn from_accumulator(accumulator: ResponseAccumulator, error: Option<ApiErrorKind>) -> Self {
        if accumulator.is_complete() && error.is_none() {
            return Self::complete(accumulator.finish());
        }
        let error = accumulator
            .error()
            .cloned()
            .or_else(|| error.map(|kind| ApiError::new(kind, kind.as_str())));
        let mut response = accumulator.finish();
        if response != ModelResponse::default() {
            response.stop_reason = StopReason::Incomplete;
            return Self::Interrupted {
                partial: Some(response),
                error,
            };
        }
        match error {
            Some(error)
                if !matches!(
                    error.kind,
                    ApiErrorKind::BadResponse | ApiErrorKind::Interrupted
                ) =>
            {
                Self::Error { error }
            }
            error => Self::Interrupted {
                partial: None,
                error,
            },
        }
    }

    /// The assistant message a client replays after a complete response.
    pub(crate) fn reply(&self) -> Option<Cow<'_, Message>> {
        match self {
            Self::Complete { response, reply } => Some(
                reply
                    .as_ref()
                    .map_or_else(|| Cow::Owned(response.to_message()), Cow::Borrowed),
            ),
            _ => None,
        }
    }

    pub(crate) fn response_id(&self) -> Option<&str> {
        match self {
            Self::Complete { response, .. } if !response.id.is_empty() => Some(&response.id),
            _ => None,
        }
    }
}

/// One observed call, with its submitted request and outcome.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Builder, Serialize, Deserialize)]
pub struct CallRecord {
    /// Stable call ID assigned by the application within this conversation.
    #[builder(into)]
    pub id: String,
    /// Capture order, assigned when the request arrived. Ties use the call ID.
    pub sequence: u64,
    /// Original model request, including just the messages the caller submitted.
    #[builder(into)]
    pub request: ModelRequest,
    /// User-Agent supplied with the submitted request, when captured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(into)]
    pub user_agent: Option<String>,
    /// Terminal or partial outcome as observed by the application.
    pub outcome: CallOutcome,
    /// Optional token data supplied by an inference backend.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<CallTokens>,
}

/// Infers the agent name and version from a recognized User-Agent product.
/// A recognized product with an absent version reports `unknown`.
#[must_use]
pub fn agent_from_user_agent(user_agent: &str) -> Option<(&'static str, &str)> {
    let product = user_agent.split_ascii_whitespace().next()?;
    let (name, version) = product.split_once('/').unwrap_or((product, "unknown"));
    let agent = match name.to_ascii_lowercase().as_str() {
        "claude-cli" | "claude-code" => "claude-code",
        "codex_cli_rs" | "codex_vscode" | "codex" => "codex",
        _ => return None,
    };
    Some((
        agent,
        if version.is_empty() {
            "unknown"
        } else {
            version
        },
    ))
}

/// Rendered and sampled token IDs and their attribution within a recorded call.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct CallTokens {
    /// Exact rendered prompt token IDs, in order.
    pub prompt_ids: Vec<u32>,
    /// Exact sampled token IDs, in generation order.
    pub sampled_ids: Vec<u32>,
    /// Optional submitted message index for each prompt token.
    /// An unassigned token may belong to template scaffolding or prior history.
    pub prompt_message_indices: Option<Vec<Option<usize>>>,
    /// Optional reply content-block index for each sampled token.
    pub sampled_block_indices: Option<Vec<Option<usize>>>,
}

impl CallRecord {
    pub(crate) fn order(&self) -> (u64, &str) {
        (self.sequence, &self.id)
    }

    pub(crate) fn previous_response(&self) -> Option<&ResponseId> {
        self.request
            .continuation
            .as_ref()
            .map(|state| &state.previous_response_id)
    }
}
