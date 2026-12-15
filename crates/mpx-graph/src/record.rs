use std::{borrow::Cow, collections::BTreeMap};

use bon::Builder;
use mpx_model::{ApiError, Extensions, Message, ModelRequest, ModelResponse, Protocol, ResponseId};
use serde::{Deserialize, Serialize};

use crate::{Error, Result};

/// Purpose of a captured model call.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CallKind {
    /// An ordinary conversational turn, including turns made by workers.
    #[default]
    Turn,
    /// Housekeeping such as generating a session title.
    Auxiliary,
    /// A call that produces replacement context.
    Compaction,
}

impl CallKind {
    /// Stable name for logs and archives.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Turn => "turn",
            Self::Auxiliary => "auxiliary",
            Self::Compaction => "compaction",
        }
    }
}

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

impl From<ModelResponse> for CallOutcome {
    fn from(response: ModelResponse) -> Self {
        Self::complete(response)
    }
}

impl From<ApiError> for CallOutcome {
    fn from(error: ApiError) -> Self {
        Self::Error { error }
    }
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

    /// Records a call that ended without a usable partial response.
    #[must_use]
    pub const fn interrupted(error: Option<ApiError>) -> Self {
        Self::Interrupted {
            partial: None,
            error,
        }
    }

    /// The assistant message a client replays after a complete response.
    #[must_use]
    pub fn reply(&self) -> Option<Cow<'_, Message>> {
        match self {
            Self::Complete { response, reply } => Some(
                reply
                    .as_ref()
                    .map_or_else(|| Cow::Owned(response.to_message()), Cow::Borrowed),
            ),
            _ => None,
        }
    }

    /// Borrow the captured output blocks, including a partial response when
    /// interrupted. An explicit replay message takes precedence over the
    /// original response.
    #[must_use]
    pub fn observed_blocks(&self) -> Option<&[mpx_model::Block]> {
        match self {
            Self::Complete {
                reply: Some(reply), ..
            } => Some(&reply.content),
            _ => Some(&self.observed_response()?.content),
        }
    }

    /// Captured response, including a partial response when the call was interrupted.
    #[must_use]
    pub const fn observed_response(&self) -> Option<&ModelResponse> {
        match self {
            Self::Complete { response, .. } => Some(response),
            Self::Interrupted { partial, .. } => partial.as_ref(),
            Self::Error { .. } => None,
        }
    }

    /// ID of the completed provider response, when available.
    #[must_use]
    pub const fn response_id(&self) -> Option<&ResponseId> {
        match self {
            Self::Complete { response, .. } if !response.id.is_empty() => Some(&response.id),
            _ => None,
        }
    }
}

/// An address in an exact capture. Message and block indices are zero-based.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Locator {
    /// The captured call as a whole.
    Call {
        /// ID of the captured call.
        call: String,
    },
    /// A submitted message or one of its content blocks.
    Input {
        /// ID of the captured call.
        call: String,
        /// Index in the call's original `request.messages`.
        message: usize,
        /// Index in the message's `content`, or the whole message if absent.
        block: Option<usize>,
    },
    /// The captured call's replayable reply or one of its content blocks.
    Reply {
        /// ID of the captured call.
        call: String,
        /// Index in the message returned by [`CallOutcome::reply`], or the whole reply if absent.
        block: Option<usize>,
    },
}

impl Locator {
    /// ID of the call containing the addressed content.
    #[must_use]
    pub fn call_id(&self) -> &str {
        match self {
            Self::Call { call } | Self::Input { call, .. } | Self::Reply { call, .. } => call,
        }
    }
}

/// Client-supplied labels for a captured thread.
pub(crate) type ThreadLabels = BTreeMap<String, String>;

/// Reserved label key used for display.
pub(crate) const THREAD_NAME_LABEL: &str = "name";

/// Client-reported role of a thread within the session.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ThreadRole {
    /// Client reported a thread ID without a user or parent relationship.
    #[default]
    Unspecified,
    /// Client-reported user thread, indicating whether its ID matches the session.
    User {
        /// Whether the reported user thread ID matches the captured session ID.
        matches_session: bool,
    },
    /// Client-reported worker delegated from a parent thread.
    Delegated {
        /// ID of the delegating parent thread.
        parent: String,
    },
}

/// Captured thread metadata for a single call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThreadMetadata {
    /// Thread ID within the captured session.
    pub id: String,
    /// Client-reported role of this thread within the session.
    #[serde(default)]
    pub role: ThreadRole,
    /// Key-value labels supplied by the client. The `name` key is the display label.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub labels: ThreadLabels,
    /// Reverse-DNS/URI-namespaced thread extensions.
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

impl ThreadMetadata {
    /// Create metadata with [`ThreadRole::Unspecified`] and no labels.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            role: ThreadRole::Unspecified,
            labels: BTreeMap::new(),
            extensions: Extensions::new(),
        }
    }

    /// Display label supplied by the client.
    #[must_use]
    pub fn label(&self) -> Option<&str> {
        self.labels.get(THREAD_NAME_LABEL).map(String::as_str)
    }

    pub(crate) fn validate(&self) -> Result<()> {
        if self.id.trim().is_empty()
            || self.labels.keys().any(|key| key.trim().is_empty())
            || matches!(&self.role, ThreadRole::Delegated { parent } if parent.trim().is_empty())
        {
            return Err(Error::Invalid("invalid thread metadata"));
        }
        Ok(())
    }
}

/// Correlation links captured alongside a model call.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct CallLinks {
    /// Native turn/interaction ID reported by the client (e.g. Codex turn header).
    #[builder(into)]
    pub turn_id: Option<String>,
    /// Client-assigned request ID (e.g. Claude `x-client-request-id`).
    #[builder(into)]
    pub client_request_id: Option<String>,
    /// Non-secret provider or account namespace for continuation IDs. Calls
    /// with different scopes cannot be linked by a previous response ID.
    #[builder(into)]
    pub response_scope: Option<String>,
    /// Provider HTTP request ID (e.g. `request-id` / `x-request-id`).
    #[builder(into)]
    pub request_id: Option<String>,
    /// Caller trace context parsed from `traceparent`.
    pub trace: Option<crate::TraceContext>,
}

impl CallLinks {
    /// Returns `true` when no correlation links are populated.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.turn_id.is_none()
            && self.client_request_id.is_none()
            && self.response_scope.is_none()
            && self.request_id.is_none()
            && self.trace.is_none()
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
    /// Purpose observed at capture or supplied by the caller.
    #[serde(default)]
    #[builder(default)]
    pub kind: CallKind,
    /// Namespace of the client classifier selected at capture.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<String>,
    /// Thread membership reported by the agent client.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thread: Option<ThreadMetadata>,
    /// Original model request, including just the messages the caller submitted.
    #[builder(into)]
    pub request: ModelRequest,
    /// User-Agent supplied with the submitted request, when captured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(into)]
    pub user_agent: Option<String>,
    /// Terminal or partial outcome as observed by the application.
    pub outcome: CallOutcome,
    /// Correlation identifiers captured alongside the call.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "CallLinks::is_empty")]
    pub links: CallLinks,
    /// Reverse-DNS/URI-namespaced call extensions.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// A response identifier in the client protocol and issuing scope where it was observed.
/// Within a thread, identical IDs from different protocols or accounts are distinct.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ResponseKey<'a> {
    /// Provider-assigned response ID.
    pub response_id: &'a str,
    /// Client protocol, falling back to the observed reply when unknown.
    pub protocol: Option<Protocol>,
    /// Non-secret provider or account namespace recorded in [`CallLinks`].
    pub scope: Option<&'a str>,
}

impl CallRecord {
    /// Capture an ordinary turn with a response, an API error, or an explicit
    /// [`CallOutcome`]. Use [`Self::builder`] to supply additional metadata.
    pub fn new(
        id: impl Into<String>,
        sequence: u64,
        request: ModelRequest,
        outcome: impl Into<CallOutcome>,
    ) -> Self {
        Self::builder()
            .id(id)
            .sequence(sequence)
            .request(request)
            .outcome(outcome.into())
            .build()
    }

    /// Validate this call's identity and reported thread metadata.
    ///
    /// # Errors
    /// Returns an error for an empty call ID or invalid thread identifiers.
    pub fn validate(&self) -> Result<()> {
        if self.id.is_empty() {
            return Err(Error::Invalid("empty call ID"));
        }
        self.thread
            .as_ref()
            .map_or(Ok(()), ThreadMetadata::validate)
    }

    // The upstream can use a different protocol. The caller continues the ID
    // on the client protocol, when available.
    pub(crate) fn response_protocol(&self) -> Option<Protocol> {
        self.request
            .protocol
            .or_else(|| self.outcome.observed_response()?.protocol)
    }

    /// Identity of the response this request explicitly continues.
    #[must_use]
    pub fn continuation_key(&self) -> Option<ResponseKey<'_>> {
        Some(ResponseKey {
            response_id: self.previous_response()?.as_str(),
            protocol: self.response_protocol(),
            scope: self.links.response_scope.as_deref(),
        })
    }

    /// ID of the provider response this request explicitly continues.
    #[must_use]
    pub const fn previous_response(&self) -> Option<&ResponseId> {
        self.request.previous_response_id.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thread_metadata_round_trips_roles_and_labels() {
        for role in [
            ThreadRole::Unspecified,
            ThreadRole::User {
                matches_session: true,
            },
            ThreadRole::User {
                matches_session: false,
            },
            ThreadRole::Delegated {
                parent: "codex:root".to_owned(),
            },
        ] {
            let thread = ThreadMetadata {
                id: "codex:child".to_owned(),
                role,
                labels: BTreeMap::from([
                    ("kind".to_owned(), "thread_spawn".to_owned()),
                    ("name".to_owned(), "Reviewer".to_owned()),
                ]),
                extensions: Extensions::new(),
            };
            let json = serde_json::to_string(&thread).unwrap();
            let decoded: ThreadMetadata = serde_json::from_str(&json).unwrap();
            assert_eq!(decoded, thread);
            assert_eq!(decoded.label(), Some("Reviewer"));
            assert_eq!(decoded.labels["kind"], "thread_spawn");
        }
    }
}
