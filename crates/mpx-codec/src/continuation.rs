//! Provider-specific rules for two forms of continuation.

use mpx_model::{ModelRequest, ModelResponse, Protocol};

use crate::extensions::WireFields;

/// Request field that refers to a previous response stored by the provider.
/// Hosts must authorize the ID on the selected upstream before dispatch.
#[must_use]
pub const fn continuation_id_field(protocol: Protocol) -> Option<&'static str> {
    match protocol {
        Protocol::Responses => Some("previous_response_id"),
        Protocol::Interactions => Some("previous_interaction_id"),
        Protocol::ChatCompletions | Protocol::Messages | Protocol::GenerateContent => None,
    }
}

/// Selects `protocol` for a continuation request unless the request already
/// belongs to another protocol or carries protocol-specific payload fields.
pub(crate) fn prepare_continuation_protocol(
    request: &mut ModelRequest,
    protocol: Protocol,
) -> bool {
    if let Some(current) = request.protocol {
        current == protocol
    } else if request.extensions.has_wire_payload_fields() {
        false
    } else {
        request.protocol = Some(protocol);
        true
    }
}

/// How to resume a generation paused by the upstream.
///
/// The caller chooses whether to send a follow-up and how many to allow.
/// A client-supplied [previous response ID](continuation_id_field) is independent
/// of this in-flight exchange.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PauseContinuation {
    /// Replay the assistant's partial turn as Messages history.
    AssistantHistory,
    /// Resume Gemini generation with the token from the paused response.
    GenerateContentToken,
    /// Resume a Gemini interaction and use the final interaction's ID.
    InteractionToken,
}

impl PauseContinuation {
    /// Returns the resume mechanism for a generation, if supported.
    #[must_use]
    pub const fn for_protocol(protocol: Protocol) -> Option<Self> {
        match protocol {
            Protocol::Messages => Some(Self::AssistantHistory),
            Protocol::GenerateContent => Some(Self::GenerateContentToken),
            Protocol::Interactions => Some(Self::InteractionToken),
            Protocol::ChatCompletions | Protocol::Responses => None,
        }
    }

    /// Edits the request for a follow-up. Returns false and leaves it unchanged
    /// if the reply cannot be resumed.
    #[must_use]
    pub fn prepare(self, request: &mut ModelRequest, response: &ModelResponse) -> bool {
        match self {
            Self::AssistantHistory => {
                crate::anthropic_messages::prepare_continuation(request, response)
            }
            Self::GenerateContentToken => crate::gemini::prepare_continuation(request, response),
            Self::InteractionToken => crate::interactions::prepare_continuation(request, response),
        }
    }

    /// Response extension to withhold until the caller decides whether to resume.
    #[must_use]
    pub const fn token_field(self) -> Option<&'static str> {
        match self {
            Self::AssistantHistory => None,
            Self::GenerateContentToken => Some(crate::gemini::CONTINUATION_TOKEN_FIELD),
            Self::InteractionToken => Some(crate::interactions::CONTINUATION_TOKEN_FIELD),
        }
    }

    /// Whether the combined response takes its ID from the final segment.
    #[must_use]
    pub const fn uses_final_id(self) -> bool {
        matches!(self, Self::InteractionToken)
    }
}
