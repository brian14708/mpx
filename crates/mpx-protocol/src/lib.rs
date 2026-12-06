//! Model requests, model responses, and sans-IO adapters for LLM gateways.
//!
//! The crate translates `OpenAI` Chat Completions, `OpenAI` Responses,
//! Anthropic Messages, Gemini `generateContent`, and Gemini Interactions without choosing an async
//! runtime.
//! [`Translator`] adds endpoint detection and `http` body glue; middleware can edit
//! the [`ModelRequest`] and [`ModelResponse`] values between those operations.
//! Unmatched routes use [`Protocol::Passthrough`] to forward HTTP to the selected upstream.
//!
//! # Supported models
//!
//! | Upstream API | Compatibility baseline |
//! | --- | --- |
//! | Anthropic Messages | Claude Opus 4.8 or later with mid-conversation system messages |
//! | `OpenAI` Responses and Chat Completions | General-purpose GPT-5.6 or later |
//! | Gemini `generateContent` and Interactions | General-purpose Gemini 3 or later |
//!
//! Gateways can enforce these minimums during routing. Use [`RouteCapabilities`]
//! to describe which features each model and endpoint supports.
//!
//! # Byte-oriented integration
//!
//! The model and byte-oriented codecs build without async HTTP body dependencies.
//! Use [`Translator::decode_request`] for collected request bytes and
//! [`ReplyTranslator::response_decoder`] for a prepared generation response. Feed
//! response chunks to [`ResponseDecoder::push`] and call [`ResponseDecoder::finish`] at
//! EOF. For direct adapter use, [`adapter::SseEvent::encode`] formats one SSE frame.
//!
//! # Gateway integration
//!
//! Enable the `http-body` feature for async HTTP body integration.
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
//! # #[cfg(feature = "http-body")]
//! use http_body_util::Full;
//! use mpx_protocol::{ContentBlock, PreparedRequest, Protocol, Translator};
//!
//! # #[cfg(feature = "http-body")]
//! # async fn example() -> Result<(), Box<dyn std::error::Error>> {
//! let translator = Translator::default();
//! let raw = http::Request::post("/v1/chat/completions")
//!     .header("content-type", "application/json")
//!     .body(Bytes::from(r#"{"model":"gpt-5.6-sol","messages":[{"role":"user","content":"Hello"}]}"#))?;
//! let mut request = translator.decode_request(raw)?;
//! request.body_mut().model = "claude-opus-4-8".to_owned();
//! let PreparedRequest { wire, reply } = translator.encode_request(&request, Protocol::Messages)?;
//! assert_eq!(wire.uri().path(), "/v1/messages");
//!
//! // Send wire with your HTTP client. This example supplies a provider response.
//! let upstream = http::Response::new(Full::new(Bytes::from_static(
//!     br#"{"id":"msg_1","type":"message","role":"assistant","model":"claude-opus-4-8","content":[{"type":"text","text":"Hello"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}"#,
//! )));
//! let mut response = reply.decode(upstream).await?;
//! if let mpx_protocol::ModelResponseBody::Complete(body) = response.body_mut() {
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
pub mod json;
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
    PromptGap, WirePrompt, WirePromptSection,
};
mod protocol_adapter;
mod reasoning;
mod request;
mod request_context;
mod response;
mod response_decoder;
#[cfg(feature = "http-body")]
mod response_headers;
#[cfg(feature = "http-body")]
mod retention;
mod route;
mod sse;
mod stream;
mod tool;
mod translator;
mod upstream_cache;
mod usage;
mod validate;

#[cfg(all(test, feature = "http-body"))]
mod adapter_test_support;
#[cfg(all(test, feature = "http-body"))]
mod content_shape_tests;
#[cfg(all(test, feature = "http-body"))]
mod test_support;
#[cfg(all(test, not(feature = "http-body")))]
#[path = "test_request.rs"]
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
    pub use crate::request_context::RequestExt as _;
    #[cfg(feature = "http-body")]
    pub use crate::request_context::ResponseExt as _;
}

pub use accumulator::ResponseAccumulator;
pub use capability::{ModelCapabilities, ReasoningLevels, RouteCapabilities, Support};
pub use diagnostic::{Diagnostic, DiagnosticKind, DiagnosticSeverity, Diagnostics, LossPolicy};
pub use error::{ApiError, ApiErrorKind, BoxError, Error, Result};
pub use extra::{Extra, ReasoningSeal};
pub use logprobs::{Logprobs, TokenAlternative, TokenLogprob};
pub use message::{
    ContentBlock, ImageDetail, MediaSource, Message, NativeCompaction, Role, SearchResult,
    ToolArguments, ToolCallId, ToolExecutor,
};
#[cfg(feature = "http-body")]
pub use openai_responses::ResponsesSocket;
pub use operation::{ModelCatalog, Operation};
#[cfg(feature = "http-body")]
pub use passthrough::forward_body;
pub use protocol::{InvalidProtocolName, Protocol};
pub use protocol_adapter::ClientContext;
pub use reasoning::{invalid_signature_position, strip_reasoning_from};
pub use request::{AssistantPrefill, Continuation, ModelRequest, PromptCacheRetention, ResponseId};
#[cfg(feature = "http-body")]
pub use request_context::ResponseExt;
pub use request_context::{RequestContext, RequestExt};
#[cfg(feature = "http-body")]
pub use response::ModelResponseBody;
pub use response::{ModelResponse, RefusalCause, SafetyRating, StopReason, TokenCount};
pub use response_decoder::{DecodedResponse, ResponseDecoder};
#[cfg(feature = "http-body")]
pub use retention::{ResponseRetention, ResponseScope, ResponsesStore};
pub use route::{Endpoint, NativeRoute, Route};
#[cfg(feature = "http-body")]
pub use stream::EventStream;
pub use stream::{BlockDelta, StreamEvent, TextAnnotation};
pub use tool::{OutputFormat, OutputFormatKind, ReasoningParams, SamplingParams, Tool, ToolChoice};
#[cfg(feature = "http-body")]
pub use translator::{Body, UpstreamBody};
pub use translator::{
    PreparedRequest, ReplyTranslator, TokenCountPolicy, Translator, TranslatorBuilder,
};
pub use upstream_cache::UpstreamScope;
pub use usage::{CacheWrite, CacheWriteHint, RequestUsageHints, Usage};

pub(crate) use adapter::{AdapterContext, ProtocolAdapter, SseEvent, StreamDecoder, StreamEncoder};
