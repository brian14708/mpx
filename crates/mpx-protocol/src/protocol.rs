use core::fmt;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// A supported model API family.
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Protocol {
    /// `OpenAI` Chat Completions.
    #[default]
    ChatCompletions,
    /// `OpenAI` Responses.
    Responses,
    /// Anthropic Messages.
    Messages,
    /// Gemini `generateContent` and `streamGenerateContent`.
    GenerateContent,
    /// Gemini Interactions.
    Interactions,
    /// Raw HTTP forwarding for endpoints outside the recognized model APIs.
    Passthrough,
}

/// A protocol name did not identify a supported protocol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("unknown model protocol")]
pub struct InvalidProtocolName;

impl Protocol {
    /// Returns family defaults. [`crate::Translator::capabilities`] reports
    /// the registered adapter, which may override them.
    #[must_use]
    pub(crate) const fn capabilities(self) -> crate::adapter::Capabilities {
        let model_api = !matches!(self, Self::Passthrough);
        let logprobs = matches!(self, Self::ChatCompletions | Self::Responses);
        crate::adapter::Capabilities {
            assistant_prefill: matches!(self, Self::ChatCompletions | Self::Messages),
            reasoning_prefill: matches!(self, Self::ChatCompletions),
            server_continuation: matches!(self, Self::Responses | Self::Interactions),
            pause_turn: matches!(
                self,
                Self::Messages | Self::GenerateContent | Self::Interactions
            ),
            count_tokens: matches!(self, Self::Messages | Self::GenerateContent),
            streaming: true,
            tool_calls: model_api,
            reasoning: model_api,
            logprob_requests: logprobs,
            buffered_logprobs: logprobs,
        }
    }

    /// Returns the protocol's name. Built-in names use lowercase ASCII.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ChatCompletions => "chat_completions",
            Self::Responses => "responses",
            Self::Messages => "messages",
            Self::GenerateContent => "generate_content",
            Self::Interactions => "interactions",
            Self::Passthrough => "passthrough",
        }
    }

    /// Reads usage-related options from the encoded upstream request.
    /// Unsupported formats and invalid bodies yield empty hints.
    #[must_use]
    pub fn request_usage_hints(self, body: &[u8]) -> crate::RequestUsageHints {
        use crate::{CacheWriteHint, RequestUsageHints, json};

        if !matches!(
            self,
            Self::Messages | Self::Responses | Self::ChatCompletions
        ) {
            return RequestUsageHints::default();
        }
        let Ok(mut body) =
            json::from_slice::<serde_json::Map<String, serde_json::Value>>(self, body)
        else {
            return RequestUsageHints::default();
        };
        let cache_write = match self {
            Self::Messages => crate::anthropic_messages::cache_write_hint(&body),
            Self::Responses => crate::openai_responses::cache_write_hint(&body),
            _ => CacheWriteHint::Unknown,
        };
        let speed = (self == Self::Messages)
            .then(|| json::take_str(&mut body, "speed"))
            .flatten();
        RequestUsageHints {
            model: json::take_str(&mut body, "model"),
            service_tier: speed.or_else(|| json::take_str(&mut body, "service_tier")),
            cache_write,
        }
    }

    /// Whether the built-in wire format supports explicit prompt-cache breakpoints for this model.
    #[must_use]
    pub fn supports_cache_breakpoints(self, model: &str) -> bool {
        match self {
            Self::Messages => true,
            Self::Responses => crate::openai_responses::supports_cache_breakpoints(model),
            _ => false,
        }
    }
}

/// Built-in behavior of each protocol family.
///
impl Protocol {
    /// Recognizes the family's generation endpoint.
    pub(crate) fn detect_endpoint(self, parts: &http::request::Parts) -> Option<crate::Endpoint> {
        if parts.method != http::Method::POST {
            return None;
        }
        let suffix = match self {
            Self::ChatCompletions => return crate::openai_chat::detect(parts),
            Self::GenerateContent => return crate::gemini::detect(parts),
            Self::Messages => "/messages",
            Self::Responses => "/responses",
            Self::Interactions => "/interactions",
            _ => return None,
        };
        parts.uri.path().ends_with(suffix).then(|| (self).into())
    }

    /// Lists the family's primary session headers.
    pub(crate) const fn session_headers(self) -> &'static [&'static str] {
        match self {
            Self::Responses | Self::ChatCompletions => &["session_id", "session-id"],
            Self::Messages => &["x-claude-code-session-id", "claude-code-session-id"],
            _ => &[],
        }
    }

    /// Lists the family's session headers used when no primary session ID is present.
    pub(crate) const fn fallback_session_headers(self) -> &'static [&'static str] {
        match self {
            Self::Responses => &["thread-id"],
            _ => &[],
        }
    }

    /// Lists session identifiers a decoded body carries beyond [`crate::ModelRequest::session_id`].
    pub(crate) fn body_session_ids(self, request: &crate::ModelRequest) -> Vec<String> {
        match self {
            Self::Responses => crate::openai_responses::body_session_ids(request),
            Self::Messages => crate::anthropic_messages::body_session_ids(request),
            _ => Vec::new(),
        }
    }

    /// Applies the family's rules for continuing a paused response.
    pub(crate) fn prepare_continuation(
        self,
        request: &mut crate::ModelRequest,
        response: &crate::ModelResponse,
    ) -> bool {
        match self {
            Self::GenerateContent => crate::gemini::prepare_continuation(request, response),
            Self::Interactions => crate::interactions::prepare_continuation(request, response),
            _ => crate::anthropic_messages::prepare_continuation(request, response),
        }
    }

    /// Names the response extension field carrying the family's continuation token.
    pub(crate) const fn continuation_token_field(self) -> Option<&'static str> {
        match self {
            Self::GenerateContent => Some(crate::gemini::CONTINUATION_TOKEN_FIELD),
            Self::Interactions => Some(crate::interactions::CONTINUATION_TOKEN_FIELD),
            _ => None,
        }
    }

    /// Whether a combined continuation response uses the final segment's ID.
    pub(crate) const fn continuation_uses_final_id(self) -> bool {
        matches!(self, Self::Interactions)
    }

    /// Returns the generation request a token-count body wraps, when it wraps one.
    pub(crate) fn count_tokens_generation_body(self, body: &[u8]) -> Option<bytes::Bytes> {
        match self {
            Self::GenerateContent => crate::gemini::count_tokens_generation_body(body),
            _ => None,
        }
    }

    /// Whether a client's token-count body can be replayed as a generation body.
    pub(crate) const fn replays_count_tokens_request(self) -> bool {
        !matches!(self, Self::GenerateContent)
    }

    /// Rewrites an encoded generation request as the family's token-count request.
    pub(crate) fn encode_count_tokens_request(
        self,
        generation: http::Request<bytes::Bytes>,
        request: &crate::ModelRequest,
    ) -> crate::Result<http::Request<bytes::Bytes>> {
        match self {
            Self::Messages => crate::anthropic_messages::count_tokens_request(generation),
            Self::GenerateContent => {
                crate::gemini::count_tokens_request(generation, &request.model)
            }
            _ => Err(crate::Error::InvalidRequest {
                protocol: self,
                message: "this protocol has no native token-count endpoint".to_owned(),
            }),
        }
    }

    /// Names the count field of the family's token-count reply.
    ///
    /// Families without a count endpoint answer a count request with Anthropic's field.
    pub(crate) const fn count_tokens_field(self) -> &'static str {
        match self {
            Self::GenerateContent => crate::gemini::COUNT_TOKENS_FIELD,
            _ => "input_tokens",
        }
    }
}

impl FromStr for Protocol {
    type Err = InvalidProtocolName;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        match name {
            "chat_completions" => Ok(Self::ChatCompletions),
            "responses" => Ok(Self::Responses),
            "messages" => Ok(Self::Messages),
            "generate_content" => Ok(Self::GenerateContent),
            "interactions" => Ok(Self::Interactions),
            "passthrough" => Ok(Self::Passthrough),
            _ => Err(InvalidProtocolName),
        }
    }
}

impl Serialize for Protocol {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for Protocol {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        String::deserialize(deserializer)?
            .parse()
            .map_err(serde::de::Error::custom)
    }
}

impl fmt::Display for Protocol {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl AsRef<str> for Protocol {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

#[cfg(test)]
mod tests {
    use super::Protocol;
    use crate::CacheWriteHint;

    #[test]
    fn explicit_responses_cache_ignores_the_unused_default_lifetime() {
        let hints = Protocol::Responses.request_usage_hints(
            br#"{
            "prompt_cache_options":{"mode":"explicit","ttl":"12h"},
            "input":[{"content":[{"prompt_cache_breakpoint":{"ttl":"30m"}}]}]
        }"#,
        );
        assert_eq!(hints.cache_write, CacheWriteHint::Uniform { seconds: 1800 });
    }
}
