use core::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

/// A supported model API family.
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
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
}

/// A protocol name did not identify a supported protocol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("unknown model protocol")]
pub struct InvalidProtocolName;

impl Protocol {
    /// Returns family defaults. [`crate::Transcoder::capabilities`] reports
    /// the registered codec, which may override them.
    #[must_use]
    pub(crate) const fn capabilities(self) -> crate::codec::CodecCapabilities {
        crate::codec::CodecCapabilities {
            server_continuation: matches!(self, Self::Responses | Self::Interactions),
            pause_turn: matches!(
                self,
                Self::Messages | Self::GenerateContent | Self::Interactions
            ),
            count_tokens: matches!(
                self,
                Self::Responses | Self::Messages | Self::GenerateContent
            ),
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
        }
    }

    /// Reads usage-related options from the encoded upstream request.
    /// Unsupported formats and invalid bodies yield empty hints.
    #[must_use]
    pub fn request_usage_hints(
        self,
        body: &serde_json::value::RawValue,
    ) -> crate::RequestUsageHints {
        if !matches!(
            self,
            Self::Messages | Self::Responses | Self::ChatCompletions
        ) {
            return crate::RequestUsageHints::default();
        }
        let raw = body.get();
        let bytes = raw.as_bytes();
        let has_cache_fields = memchr::memmem::find(bytes, b"cache_control").is_some()
            || memchr::memmem::find(bytes, b"prompt_cache_").is_some();
        if !has_cache_fields {
            #[derive(serde::Deserialize)]
            struct FastHints {
                model: Option<String>,
                service_tier: Option<String>,
                speed: Option<String>,
            }
            let Ok(hints) = serde_json::from_str::<FastHints>(raw) else {
                return crate::RequestUsageHints::default();
            };
            let speed = (self == Self::Messages).then_some(hints.speed).flatten();
            let cache_write = match self {
                Self::ChatCompletions | Self::Responses => {
                    crate::CacheWriteHint::Uniform { seconds: 1_800 }
                }
                _ => crate::CacheWriteHint::Unknown,
            };
            return crate::RequestUsageHints {
                model: hints.model,
                service_tier: speed
                    .or(hints.service_tier)
                    .map(crate::EnumToken::parse_text),
                cache_write,
            };
        }
        let Some(fields) = serde_json::from_str::<serde_json::Value>(raw)
            .ok()
            .filter(serde_json::Value::is_object)
        else {
            return crate::RequestUsageHints::default();
        };
        self.usage_hints(
            &fields,
            crate::prompt_cache::request_cache_write_hint(self, &fields),
        )
    }

    pub(crate) fn usage_hints(
        self,
        fields: &serde_json::Value,
        cache_write: crate::CacheWriteHint,
    ) -> crate::RequestUsageHints {
        let string = |key| {
            fields
                .get(key)
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned)
        };
        let speed = (self == Self::Messages).then(|| string("speed")).flatten();
        crate::RequestUsageHints {
            model: string("model"),
            service_tier: speed
                .or_else(|| string("service_tier"))
                .map(crate::EnumToken::parse_text),
            cache_write,
        }
    }

    /// Whether the built-in wire format supports explicit prompt-cache breakpoints.
    #[must_use]
    pub const fn supports_cache_breakpoints(self) -> bool {
        crate::prompt_cache::supports_breakpoints(self)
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
        self.detect_generation_path(parts.uri.path())
    }

    fn detect_generation_path(self, path: &str) -> Option<crate::Endpoint> {
        let suffix = match self {
            Self::ChatCompletions => return crate::openai_chat::detect(path),
            Self::GenerateContent => return crate::gemini::detect(path),
            Self::Messages => "/messages",
            Self::Responses if path.ends_with("/responses/compact") => {
                return Some(crate::Endpoint::responses_compaction());
            }
            Self::Responses => "/responses",
            Self::Interactions => "/interactions",
        };
        path.ends_with(suffix).then(|| self.into())
    }

    pub(crate) fn hint(parts: &http::request::Parts) -> Option<Self> {
        let path = parts.uri.path();
        if path.contains("/interactions/") {
            return Some(Self::Interactions);
        }
        if path.starts_with("/v1/responses/") {
            return Some(Self::Responses);
        }
        if path.starts_with("/v1beta/models/") || path == "/v1beta/models" {
            return Some(Self::GenerateContent);
        }
        if path.ends_with("/messages/count_tokens") {
            return Some(Self::Messages);
        }
        [
            Self::ChatCompletions,
            Self::Responses,
            Self::Messages,
            Self::GenerateContent,
            Self::Interactions,
        ]
        .into_iter()
        .find(|protocol| protocol.detect_generation_path(path).is_some())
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
    pub(crate) fn count_tokens_generation_body(
        self,
        body: &serde_json::value::RawValue,
    ) -> Option<&serde_json::value::RawValue> {
        match self {
            Self::GenerateContent => crate::gemini::count_tokens_generation_body(body),
            _ => None,
        }
    }

    /// Rewrites an encoded generation request as the family's token-count request.
    pub(crate) fn encode_count_tokens_request(
        self,
        generation: http::Request<Box<serde_json::value::RawValue>>,
        request: &crate::ModelRequest,
    ) -> crate::Result<http::Request<Box<serde_json::value::RawValue>>> {
        match self {
            Self::Responses => crate::openai_responses::count_tokens_request(generation),
            Self::Messages => crate::anthropic_messages::count_tokens_request(generation),
            Self::GenerateContent => {
                crate::gemini::count_tokens_request(generation, &request.model)
            }
            _ => Err(crate::Error::InvalidRequest {
                protocol: Some(self),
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
            _ => Err(InvalidProtocolName),
        }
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
        let raw = serde_json::value::RawValue::from_string(
            r#"{
            "model":"gpt-6.2-sol", "prompt_cache_options":{"mode":"explicit","ttl":"12h"},
            "input":[{"role":"user","content":[{"type":"input_text","text":"hello","prompt_cache_breakpoint":{"mode":"explicit","ttl":"30m"}}]}]
        }"#.to_owned(),
        ).unwrap();
        let hints = Protocol::Responses.request_usage_hints(&raw);
        assert_eq!(hints.cache_write, CacheWriteHint::Uniform { seconds: 1800 });
    }
}
