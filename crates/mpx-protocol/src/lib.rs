//! Model requests, model responses, and sans-IO codecs for LLM gateways.
//!
//! MPX is the canonical request and response format defined by this crate.
//! It represents model messages, tools, sampling controls, streamed events, and
//! usage data independently of an upstream provider's wire format.
//!
//! The crate translates `OpenAI` Chat Completions, `OpenAI` Responses,
//! Anthropic Messages, Gemini `generateContent`, and Gemini Interactions without choosing an async
//! runtime.
//! [`Transcoder`] accepts parsed request and response heads and provider payloads.
//! The caller collects HTTP bodies, parses JSON envelopes, and frames SSE events.
//! The workspace's Tower gateway does this in `mpx_tower::transport`.
//!
//! # Supported models
//!
//! | Upstream API | Compatibility baseline |
//! | --- | --- |
//! | Anthropic Messages | Modern Claude (4.8+ / 5.x) with adaptive thinking and mid-conversation system messages |
//! | `OpenAI` Responses and Chat Completions | Modern GPT (5.6+ / 6.x) with `max_completion_tokens` and `tools` |
//! | Gemini `generateContent` and Interactions | Modern Gemini (3.5+ / 4.x) with `thinkingLevel` |
//!
//! Callers select upstreams that meet these baselines.
//!
//! # Request classification
//!
//! [`Transcoder::classify`] returns an [`Endpoint`] or `None` for an unknown
//! protocol. The caller decides whether to forward or reject endpoints where
//! [`Endpoint::is_passthrough`] is true. Use [`Transcoder::detect`] to match
//! routes without falling back to protocol hints.
//! Explicit [`Endpoint`] extensions and configured route matchers
//! ([`RouteMatcher`]) take precedence over built-in detection.
//!
//! Generation and token counting take JSON as `Box<serde_json::value::RawValue>`.
//! Model discovery uses [`Transcoder::local_response`].
//!
//! # Translate a request and reply
//!
//! The host selects the destination model, resolves the prepared URI against
//! the upstream origin, and supplies credentials. This example uses a local
//! fixture for the upstream reply.
//!
//! ```
//! use mpx_protocol::{Protocol, Transcoder, WireResponseBody};
//! use serde_json::{Value, value::RawValue};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let transcoder = Transcoder::default();
//! let body: Box<RawValue> = serde_json::from_str(
//!     r#"{"model":"client-alias","max_completion_tokens":64,"messages":[{"role":"user","content":"Hello"}]}"#,
//! )?;
//! let request = http::Request::post("/v1/chat/completions").body(body)?;
//! let mut decoded = transcoder.decode_request(request)?;
//! decoded.body_mut().model = "target-model".into();
//! let prepared = transcoder.encode_request(&decoded, Protocol::Messages)?;
//! assert_eq!(prepared.wire.uri().path(), "/v1/messages");
//! let outbound: Value = serde_json::from_str(prepared.wire.body().get())?;
//! assert_eq!(outbound["model"], "target-model");
//!
//! let upstream = serde_json::from_str(r#"{
//!     "id":"msg_1","type":"message","role":"assistant","model":"target-model",
//!     "content":[{"type":"text","text":"Hello"}],"stop_reason":"end_turn",
//!     "usage":{"input_tokens":1,"output_tokens":1}
//! }"#)?;
//! let decoded = prepared.reply.decode_reply(http::Response::new(WireResponseBody::Json(upstream)))?;
//! let reply = prepared.reply.encode_reply(decoded)?;
//! let WireResponseBody::Json(body) = reply.into_body() else {
//!     panic!("expected a buffered reply");
//! };
//! let reply: Value = serde_json::from_str(body.get())?;
//! assert_eq!(reply["choices"][0]["message"]["content"], "Hello");
//! # Ok(())
//! # }
//! ```
//!
//! # Replies and middleware
//!
//! [`ReplyTranscoder::decode_reply`] converts a [`WireResponseBody`] with raw
//! JSON or parsed [`SseEvent`] values into a [`ModelResponseBody`]. If the
//! upstream sends a stream and the original client expects JSON, call
//! [`ReplyTranscoder::buffer_stream`] before [`ReplyTranscoder::encode_reply`].
//! [`ResponseStreamDecoder`] handles one event at a time.
//! Import [`RequestExt`] to read request context and diagnostics in middleware.
//!
//! MPX model JSON omits unset fields and default collections.
//! Reported zero token counts and explicit boolean preferences survive serialization.
//!
//! # Responses reasoning and replay
//!
//! When translating to `OpenAI` Responses, the codec uses the request's
//! reasoning display setting to choose a summary. Reasoning effort controls
//! how much reasoning the model does.
//!
//! Translated requests with local conversation history default to `store: false`.
//! For an upstream that requires an explicit `reasoning.encrypted_content`
//! include for replay, set the Responses `include` field on the
//! [`ModelRequest`]'s [`Extensions`] with [`Extensions::insert_wire_field`].
//!
//! System and developer messages retain their positions in [`ModelRequest`].
//! Responses encodes translated instructions as `developer` input messages.
//! Native request-only `instructions` appear after the input in the model
//! request for GPT-6.2 and later. The Responses encoder restores the wire field.
//!
//! # Destination model metadata
//!
//! After selecting the upstream, resolve [`capability::ModelCapabilities`] for
//! its provider, final model ID, and protocol. Attach the profile with
//! [`RequestContext::set_model_capabilities`] through [`RequestExt::context_mut`]
//! before encoding. Resolve it again when the destination changes. Pass `None`
//! to clear the previous profile and use codec defaults.
//! Use [`capability::RouteCapabilities`] for end-to-end features such as tools
//! and streaming.
//! Configure backend defaults through [`Transcoder::builder`]. Use
//! [`ModelRequest::prompt_cache`] to set cache policy for an individual request.

// Provider wire codecs intentionally use broad dispatch tables and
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
mod blob;
pub mod capability;
mod diagnostic;
mod enum_token;
mod error;
mod extensions;
mod gemini;
#[doc(hidden)]
pub mod headers;
mod interactions;
#[doc(hidden)]
pub mod json;
mod media;
mod message;
mod native_content;
mod openai_chat;
mod openai_responses;
mod openai_shared;
mod operation;
pub mod prompt_cache;
mod protocol;
pub use prompt_cache::PromptCachePolicy;
mod protocol_codec;
mod reasoning;
mod request;
mod request_context;
mod response;
mod route;
mod sse;
mod stream;
mod tool;
mod transcoder;
mod upstream_cache;
mod usage;
mod validate;
mod wire;

#[cfg(test)]
mod codec_test_support;
#[cfg(test)]
mod test_support;

/// Traits and context for registering protocol codecs through [`crate::TranscoderBuilder::codecs`].
pub mod codec {
    pub use crate::protocol_codec::{Codec, CodecCapabilities, CodecContext, CodecOptions};
    pub use crate::sse::{StreamDecoder, StreamEncoder};
}

pub use accumulator::ResponseAccumulator;
pub use blob::BlobReference;
pub use codec::Codec;
pub use diagnostic::{
    Diagnostic, DiagnosticKind, DiagnosticSeverity, DiagnosticStage, Diagnostics, LossPolicy,
};
pub use enum_token::EnumToken;
pub use error::{ApiError, ApiErrorKind, Error, Result};
pub use extensions::{Extensions, WIRE_NAMESPACE_PREFIX};
pub use message::{
    AudioFormat, ContentBlock, ImageDetail, MediaSource, Message, NativeCompaction, Role,
    SearchResult, ToolArguments, ToolCallId, ToolExecutor,
};
pub use operation::{ModelCatalog, Operation};
pub use protocol::{InvalidProtocolName, Protocol};
pub use protocol_codec::ClientContext;
pub use reasoning::ReasoningSeal;
pub use request::{Continuation, ModelRequest, ResponseId};
pub use request_context::{RequestContext, RequestExt};
pub use response::{
    Citation, ModelResponse, ModelResponseBody, RefusalCause, StopReason, TokenCount,
};
pub use route::{Endpoint, RouteMatcher};
pub use sse::{ResponseStreamDecoder, SseEvent, SseEvents, StreamStatus};
pub use stream::EventStream;
pub use stream::{BlockDelta, StreamEvent, TextAnnotation};
pub use tool::{
    OutputFormat, OutputFormatKind, ReasoningDisplay, ReasoningEffort, ReasoningParams,
    SamplingParams, Tool, ToolChoice, ToolMetadata,
};
pub use transcoder::{
    PreparedRequest, ReplyTranscoder, TokenCountPolicy, Transcoder, TranscoderBuilder,
};
pub use upstream_cache::UpstreamScope;
pub use usage::{
    CacheWrite, CacheWriteHint, GranularTokenUsage, Modality, RequestUsageHints, ServiceTier, Usage,
};
pub use wire::WireResponseBody;

pub(crate) use codec::{CodecContext, StreamDecoder, StreamEncoder};

#[cfg(test)]
extern crate self as mpx_protocol;
// Codec unit tests use the gateway codec with this crate's local model types.
#[cfg(test)]
#[doc(hidden)]
#[path = "../../mpx-tower/src/transport/mod.rs"]
pub mod test_transport;
