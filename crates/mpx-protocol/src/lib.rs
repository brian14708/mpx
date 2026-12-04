//! Model requests, model responses, and sans-IO adapters for LLM gateways.
//!
//! The crate translates `OpenAI` Chat Completions, `OpenAI` Responses,
//! Anthropic Messages, Gemini `generateContent`, and Gemini Interactions without choosing an async
//! runtime.
//! [`Translator`] adds endpoint detection and `http` body glue; middleware can edit
//! the [`ModelRequest`] and [`ModelResponse`] values between those operations.
//! Unmatched routes use [`Protocol::Passthrough`] to forward HTTP to the selected upstream.
//!
//! Use [`Translator::decode_request`], [`Translator::encode_request`], and the paired
//! [`ReplyTranslator`] for gateway integrations. Decoding returns an
//! `http::Request<ModelRequest>` with a [`RequestContext`] extension. Import
//! [`prelude`] to access that context in middleware.
//! To customize wire behavior for a [`Protocol`], register a replacement
//! [`adapter::ProtocolAdapter`].
//! After routing, attach a [`ModelCapabilities`] request extension for destinations
//! that use different wire capabilities from the model-name defaults. Built-in
//! Chat Completions uses `max_completion_tokens` for the output token limit.
//!
//! Unchanged native generation requests may replay their original bytes.
//! Edited and token-count requests use the adapter encoder and preserve the
//! provider fields represented in [`Extra`]. Edited replies are encoded from
//! their model values and retained provider fields.
//!
//! ```
//! use bytes::Bytes;
//! use http_body_util::Full;
//! use mpx_protocol::{ContentBlock, PreparedRequest, Protocol, ModelResponseBody, Translator};
//!
//! # async fn example() -> Result<(), Box<dyn std::error::Error>> {
//! let translator = Translator::default();
//! let raw = http::Request::post("/v1/chat/completions")
//!     .header("content-type", "application/json")
//!     .body(Bytes::from(r#"{"model":"gpt-5","messages":[{"role":"user","content":"Hello"}]}"#))?;
//! let mut request = translator.decode_request(raw)?;
//! request.body_mut().model = "claude".to_owned();
//! let PreparedRequest { wire, reply } = translator.encode_request(&request, Protocol::Messages)?;
//! assert_eq!(wire.uri().path(), "/v1/messages");
//!
//! // Send wire with your HTTP client. This example supplies a provider response.
//! let upstream = http::Response::new(Full::new(Bytes::from_static(
//!     br#"{"id":"msg_1","type":"message","role":"assistant","model":"claude","content":[{"type":"text","text":"Hello"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}"#,
//! )));
//! let mut response = reply.decode(upstream).await?;
//! if let ModelResponseBody::Complete(body) = response.body_mut() {
//!     body.content = vec![ContentBlock::text("Edited reply")];
//! }
//! let outgoing = reply.encode(response).await?;
//! assert!(outgoing.status().is_success());
//! # Ok(())
//! # }
//! ```

// Provider wire adapters intentionally use broad dispatch tables and
// open-ended extension fields. Keep those translations readable while the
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
mod error;
mod extra;
mod gemini;
mod http_headers;
mod interactions;
mod json;
mod native_usage;
pub use native_usage::NativeUsageObserver;
mod logprobs;
mod media;
mod message;
mod openai_chat;
mod openai_responses;
mod operation;
mod passthrough;
mod prompt_cache;
mod protocol;
pub use prompt_cache::{
    AutomaticCache, Breakpoint, Lifetime, PromptBoundary, PromptCache, PromptCacheProfile,
    PromptGap,
};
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
        AdapterContext, AdapterOptions, Capabilities, ProtocolAdapter, ReplayPolicy,
    };
    pub use crate::sse::{SseEvent, StreamDecoder, StreamEncoder};
}

/// Extension traits for model requests and responses carried in `http` types.
///
/// ```
/// use mpx_protocol::prelude::*;
/// ```
pub mod prelude {
    pub use crate::request_context::{RequestExt as _, ResponseExt as _};
}

pub use accumulator::ResponseAccumulator;
pub use capability::{ModelCapabilities, ReasoningLevels, RouteCapabilities, Support};
pub use diagnostic::{Diagnostic, DiagnosticKind, DiagnosticSeverity, Diagnostics, LossPolicy};
pub use error::{ApiError, ApiErrorKind, BoxError, Error, Result};
pub use extra::{Extra, ReasoningSeal};
pub use logprobs::{Logprobs, TokenAlternative, TokenLogprob};
pub use message::{
    ContentBlock, ImageDetail, MediaSource, Message, Role, SearchResult, ToolArguments, ToolCallId,
    ToolExecutor,
};
pub use openai_responses::ResponsesSocket;
pub use operation::{ModelCatalog, Operation};
pub use passthrough::forward_body;
pub use protocol::{InvalidProtocolName, Protocol};
pub use protocol_adapter::ClientContext;
pub use reasoning::{invalid_signature_position, strip_reasoning_from};
pub use request::{AssistantPrefill, Continuation, ModelRequest, PromptCacheRetention, ResponseId};
pub use request_context::{RequestContext, RequestExt, ResponseExt};
pub use response::{
    ModelResponse, ModelResponseBody, RefusalCause, SafetyRating, StopReason, TokenCount,
};
pub use retention::{ResponseRetention, ResponseScope, ResponsesStore};
pub use route::{Endpoint, NativeRoute, Route};
pub use stream::{BlockDelta, EventStream, StreamEvent, TextAnnotation};
pub use tool::{OutputFormat, OutputFormatKind, ReasoningParams, SamplingParams, Tool, ToolChoice};
pub use translator::{
    Body, PreparedRequest, ReplyTranslator, TokenCountPolicy, Translator, TranslatorBuilder,
    UpstreamBody,
};
pub use upstream_cache::UpstreamScope;
pub use usage::{CacheWrite, CacheWriteHint, RequestUsageHints, Usage};

pub(crate) use adapter::{AdapterContext, ProtocolAdapter, SseEvent, StreamDecoder, StreamEncoder};
