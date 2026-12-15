//! `OpenAI` Chat Completions wire protocol support.

mod codec;
mod stream;
mod wire;

pub(crate) use codec::{detect, recognizes_choice, translate_allowed_tools};
pub(crate) use wire::include_usage;

/// A synchronous, sans-IO codec for `OpenAI` Chat Completions.
///
/// The codec supports complete JSON requests and responses as well as
/// incremental SSE translation. Classic Azure deployment paths are not
/// recognized as Chat Completions routes by default.
#[derive(Debug, Clone)]
pub(crate) struct ChatCompletionsCodec;

#[cfg(test)]
mod tests;
