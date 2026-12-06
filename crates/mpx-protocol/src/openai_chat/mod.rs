//! `OpenAI` Chat Completions wire protocol support.

mod adapter;
mod stream;
mod wire;

pub(crate) use adapter::{INCLUDE_USAGE, detect};

/// A synchronous, sans-IO adapter for `OpenAI` Chat Completions.
///
/// The adapter supports complete JSON requests and responses as well as
/// incremental SSE translation. Classic Azure deployment paths are not
/// recognized as Chat Completions routes by default.
#[derive(Debug, Clone)]
pub(crate) struct ChatCompletionsAdapter;

#[cfg(all(test, feature = "http-body"))]
mod conformance_tests;
#[cfg(all(test, feature = "http-body"))]
mod tests;
