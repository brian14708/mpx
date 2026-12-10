//! Model requests, model responses, and sans-IO adapters for LLM gateways.
//!
//! MPX is the canonical request and response format defined by this crate.
//! It represents model messages, tools, sampling controls, streamed events, and
//! usage data independently of an upstream provider's wire format.
//!
//! The crate translates `OpenAI` Chat Completions, `OpenAI` Responses,
//! Anthropic Messages, Gemini `generateContent`, and Gemini Interactions without choosing an async
//! runtime.
//! [`Translator`] accepts parsed request and response heads and provider payloads.
//! The caller collects HTTP bodies, parses JSON envelopes, and frames SSE events.
//! The workspace's Tower gateway does this in `mpx_tower::transport`.
//!
//! # Supported models
//!
//! | Upstream API | Compatibility baseline |
//! | --- | --- |
//! | Anthropic Messages | General-purpose Claude 4.8 or later with mid-conversation system messages |
//! | `OpenAI` Responses and Chat Completions | General-purpose GPT-5.6 or later |
//! | Gemini `generateContent` and Interactions | General-purpose Gemini 3 or later |
//!
//! Callers select upstreams that meet these baselines. Use [`ModelCapabilities`]
//! to override model-specific wire defaults and [`RouteCapabilities`] to describe
//! end-to-end feature support.
//!
//! # Request classification
//!
//! Call [`Translator::classify_request`] with the parsed request head before
//! decoding a body. `None` means the protocol is unidentified.
//! `Some((protocol, None))` identifies the API family and leaves the operation
//! to the caller. `Some((protocol, Some(operation)))` identifies a supported
//! [`Operation`]. The caller decides whether to forward or reject requests
//! without a supported operation.
//! Explicit [`Endpoint`] extensions and configured [`Route`]s take precedence
//! over built-in detection.
//!
//! Generation and token counting take JSON as `Box<serde_json::value::RawValue>`.
//! Model discovery and retained Responses operations use [`Endpoint::local_response`].
//!
//! ```
//! use mpx_protocol::{Operation, Protocol, Translator};
//! use serde_json::value::RawValue;
//!
//! # fn example() -> Result<(), Box<dyn std::error::Error>> {
//! let translator = Translator::default();
//! let (parts, ()) = http::Request::post("/v1/chat/completions").body(())?.into_parts();
//! let Some((_, Some(Operation::Generate))) = translator.classify_request(&parts) else {
//!     return Ok(()); // Leave other operations to the caller's routing policy.
//! };
//! let body: Box<RawValue> = serde_json::from_str(
//!     r#"{"model":"m","messages":[{"role":"user","content":"Hello"}]}"#,
//! )?;
//! let request = http::Request::from_parts(parts, body);
//! let prepared = translator.translate_request(request, Protocol::Messages)?;
//! assert_eq!(prepared.wire.uri().path(), "/v1/messages");
//! # Ok(())
//! # }
//! ```
//!
//! # Replies and middleware
//!
//! [`ReplyTranslator::decode_generation`] and [`ReplyTranslator::encode_generation`]
//! accept and return [`GenerationBody`] with raw JSON or a stream of parsed
//! [`SseEvent`] values. [`ResponseStreamDecoder`] handles one event at a time.
//! Import [`prelude`] to read request context and diagnostics in middleware.
//!
//! MPX model JSON omits unset fields and default collections.
//! Reported zero token counts and explicit boolean preferences survive serialization.

// Provider wire adapters intentionally use broad dispatch tables and
// open-ended extra fields. Keep those translations readable while the
// workspace's Rust and API lints remain enabled.
#![allow(
    clippy::large_enum_variant,
    clippy::match_same_arms,
    clippy::missing_errors_doc,
    clippy::needless_pass_by_value,
    clippy::option_if_let_else,
    clippy::struct_excessive_bools,
    clippy::too_many_lines,
    clippy::unnecessary_wraps
)]

mod accumulator;
mod anthropic_messages;
mod capability;
mod diagnostic;
mod enum_token;
mod error;
mod extensions;
mod extra;
mod gemini;
mod http_headers;
mod interactions;
pub mod json;
mod logprobs;
mod media;
mod message;
mod native_content;
mod openai_chat;
mod openai_responses;
mod operation;
mod prompt_cache;
mod protocol;
pub use prompt_cache::{
    AutomaticCache, Breakpoint, Lifetime, PromptBoundary, PromptCache, PromptGap, WirePrompt,
    WirePromptSection,
};
mod generation;
mod protocol_adapter;
mod reasoning;
mod request;
mod request_context;
mod response;
mod response_headers;
mod retention;
mod route;
mod sse;
mod stream;
mod tool;
mod translator;
mod upstream_cache;
mod usage;
mod validate;

#[cfg(test)]
mod adapter_test_support;
#[cfg(test)]
mod content_shape_tests;
#[cfg(test)]
mod test_support;

/// Traits and context for registering protocol adapters through [`crate::TranslatorBuilder::adapters`].
pub mod adapter {
    pub use crate::protocol_adapter::{
        AdapterContext, AdapterOptions, Capabilities, ProtocolAdapter,
    };
    pub use crate::sse::{SseEvent, StreamDecoder, StreamEncoder};
}

/// Extension traits for model requests and responses carried in `http` types.
///
/// ```
/// use mpx_protocol::prelude::*;
/// ```
pub mod prelude {
    pub use crate::request_context::RequestExt as _;
}

pub use accumulator::ResponseAccumulator;
pub use capability::{ModelCapabilities, ReasoningLevels, RouteCapabilities, Support};
pub use diagnostic::{
    Diagnostic, DiagnosticKind, DiagnosticSeverity, DiagnosticStage, Diagnostics, LossPolicy,
};
pub use enum_token::EnumToken;
pub use error::{ApiError, ApiErrorKind, BoxError, Error, Result};
pub use extensions::{ChatExtension, Extensions};
pub use extra::{Extra, ExtraProtocolMismatch, ReasoningSeal};
pub use generation::GenerationBody;
pub use http_headers::{filtered_request_headers, strip_connection_headers};
pub use logprobs::{Logprobs, TokenAlternative, TokenLogprob};
pub use message::{
    AudioFormat, ContentBlock, ImageDetail, MediaSource, Message, NativeCompaction, Role,
    SearchResult, ToolArguments, ToolCallId, ToolExecutor,
};
pub use openai_responses::SocketTurn;
pub use operation::{ModelCatalog, Operation};
pub use protocol::{InvalidProtocolName, Protocol};
pub use protocol_adapter::ClientContext;
pub use reasoning::{invalid_signature_position, strip_reasoning_from};
pub use request::{AssistantPrefill, Continuation, ModelRequest, PromptCacheRetention, ResponseId};
pub use request_context::{RequestContext, RequestExt};
pub use response::ModelResponseBody;
pub use response::{
    ModelResponse, RefusalCause, SafetyCategory, SafetyProbability, SafetyRating, StopReason,
    TokenCount,
};
pub use response_headers::passthrough_response_headers;
pub use sse::{ResponseStreamDecoder, SseEvent, SseEvents};

pub use retention::{ResponseRetention, ResponseScope, ResponsesStore};
pub use route::{Endpoint, NativeRoute, Route};
pub use stream::EventStream;
pub use stream::{BlockDelta, StreamEvent, TextAnnotation};
pub use tool::{
    OutputFormat, OutputFormatKind, ReasoningEffort, ReasoningParams, ReasoningSummary,
    SamplingParams, Tool, ToolChoice,
};
pub use translator::{
    PreparedRequest, ReplyTranslator, TokenCountPolicy, Translator, TranslatorBuilder,
};
pub use upstream_cache::UpstreamScope;
pub use usage::{CacheWrite, CacheWriteHint, RequestUsageHints, ServiceTier, Usage};

pub(crate) use adapter::{AdapterContext, ProtocolAdapter, StreamDecoder, StreamEncoder};

#[cfg(test)]
extern crate self as mpx_protocol;
// Adapter unit tests use the gateway codec with this crate's local model types.
#[cfg(test)]
#[doc(hidden)]
#[path = "../../mpx-tower/src/transport/mod.rs"]
pub mod test_transport;
#[cfg(test)]
pub(crate) use test_transport::Body;
