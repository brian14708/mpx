//! `OpenAI` Chat Completions wire protocol support.

mod adapter;
mod stream;
mod wire;

pub(crate) use adapter::{INCLUDE_USAGE, detect, insert_response_sub_objects};

/// A synchronous, sans-IO adapter for `OpenAI` Chat Completions.
///
/// The adapter accepts both the conventional `/v1/chat/completions` endpoint and
/// Azure deployment URLs ending in `/chat/completions`. It supports complete
/// JSON requests and responses as well as incremental SSE translation.
#[derive(Debug, Clone)]
pub(crate) struct ChatCompletionsAdapter;

#[cfg(test)]
mod conformance_tests;
#[cfg(test)]
mod tests;
