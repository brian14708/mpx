use std::{borrow::Cow, collections::BTreeMap};

use bon::Builder;
use mpx_protocol::{ApiError, Message, ModelRequest, ModelResponse, ResponseId};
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

    /// ID of the completed provider response, when available.
    #[must_use]
    pub fn response_id(&self) -> Option<&str> {
        match self {
            Self::Complete { response, .. } if !response.id.is_empty() => Some(&response.id),
            _ => None,
        }
    }
}

/// An address in an exact capture. Message and block indices are zero-based.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Locator {
    /// The captured call as a whole.
    Call(String),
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
            Self::Call(call) | Self::Input { call, .. } | Self::Reply { call, .. } => call,
        }
    }
}

/// Client-supplied labels for a captured thread.
pub type ThreadLabels = BTreeMap<String, String>;

/// Reserved label key used for display.
pub const THREAD_NAME_LABEL: &str = "name";

/// Captured thread metadata for a single call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThreadMetadata {
    /// Thread ID within the captured session.
    pub id: String,
    /// Key-value labels supplied by the client. The `name` key is the display label.
    pub labels: ThreadLabels,
    /// ID of the delegating thread, when reported by the client.
    #[serde(rename = "parent")]
    pub parent_thread_id: Option<String>,
    /// Whether a client-reported user thread's ID matches the captured session ID.
    /// Unset when the client did not report a user thread.
    #[serde(rename = "main_candidate")]
    pub user_thread_matches_session: Option<bool>,
}

impl ThreadMetadata {
    /// Create metadata without labels, a parent, or a main-thread marker.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            labels: BTreeMap::new(),
            parent_thread_id: None,
            user_thread_matches_session: None,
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
            || self
                .parent_thread_id
                .as_deref()
                .is_some_and(|parent| parent.trim().is_empty())
        {
            return Err(Error::Invalid("invalid thread metadata"));
        }
        Ok(())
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
}

impl CallRecord {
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

    /// ID of the provider response this request explicitly continues.
    #[must_use]
    pub fn previous_response(&self) -> Option<&ResponseId> {
        self.request
            .continuation
            .as_ref()
            .map(|state| &state.previous_response_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deserialization_defaults_fields_added_after_the_original_record_format() {
        let record = CallRecord::builder()
            .id("call")
            .sequence(1)
            .request(ModelRequest::builder().model("model").build())
            .outcome(CallOutcome::interrupted(None))
            .build();
        let mut legacy = serde_json::to_value(&record).unwrap();
        let fields = legacy.as_object_mut().unwrap();
        for field in ["kind", "agent", "thread", "user_agent"] {
            fields.remove(field);
        }

        assert_eq!(
            serde_json::from_value::<CallRecord>(legacy).unwrap(),
            record
        );
    }

    #[test]
    fn thread_metadata_round_trips_key_value_labels() {
        for (encoded, matches) in [("true", Some(true)), ("false", Some(false)), ("null", None)] {
            let json = format!(
                r#"{{"id":"codex:child","labels":{{"kind":"thread_spawn","name":"Reviewer"}},"parent":"codex:root","main_candidate":{encoded}}}"#,
            );
            let thread: ThreadMetadata = serde_json::from_str(&json).unwrap();
            assert_eq!(thread.parent_thread_id.as_deref(), Some("codex:root"));
            assert_eq!(thread.label(), Some("Reviewer"));
            assert_eq!(thread.labels["kind"], "thread_spawn");
            assert_eq!(thread.user_thread_matches_session, matches);
            assert_eq!(serde_json::to_string(&thread).unwrap(), json);
        }
    }
}
