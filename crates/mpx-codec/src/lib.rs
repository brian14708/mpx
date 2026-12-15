#![doc = include_str!("../README.md")]
mod annotation_wire;
mod anthropic_messages;
mod codec;
#[cfg(test)]
mod codec_test_support;
mod continuation;
mod diagnostic;
mod error;
mod event_stream;
mod extensions;
mod gemini;
#[doc(hidden)]
pub mod headers;
mod interactions;
mod json;
mod media;
mod message;
mod native_content;
mod openai_chat;
mod openai_responses;
mod openai_shared;
mod operation;
mod prompt_cache;
mod provider;
mod request_context;
mod response;
mod route;
mod session;
mod sse;
#[cfg(test)]
mod test_support;
mod tool;
mod transcoder;
mod upstream_cache;
mod usage;
mod validate;
mod wire;

use self::{
    codec::{Codec, CodecContext},
    sse::{StreamDecoder, StreamEncoder},
};

pub use self::{
    continuation::{PauseContinuation, continuation_id_field},
    diagnostic::{Diagnostics, LossPolicy},
    error::{Error, Result, error_kind, http_status, status_for_kind},
    event_stream::EventStream,
    operation::{ModelCatalog, Operation},
    prompt_cache::supports_cache_breakpoints,
    request_context::{ClientContext, RequestContext, RequestExt},
    response::ModelResponseBody,
    route::{Endpoint, RouteMatcher},
    session::{session_id_from_headers, session_id_from_wire},
    sse::{ResponseStreamDecoder, SseEvent, SseEvents, StreamStatus},
    transcoder::{
        PreparedRequest, ReplyTranscoder, ResponseLimits, TokenCountPolicy, Transcoder,
        TranscoderBuilder,
    },
    upstream_cache::UpstreamScope,
    usage::request_usage_hints,
    wire::{WireResponseBody, encode_api_error},
};
