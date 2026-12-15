#![doc = include_str!("../README.md")]

mod accumulator;
mod blob;
mod block;
pub mod capability;
mod diagnostic;
mod enum_token;
mod error;
mod extensions;
#[doc(hidden)]
pub mod json;
pub mod media;
mod message;
pub mod prompt_cache;
mod protocol;
mod reasoning;
mod request;
mod response;
mod stream;
mod tool;
mod usage;

pub use accumulator::ResponseAccumulator;
pub use blob::{BlobReference, InvalidBlobReference};
pub use block::{
    AnnotationSource, AudioBlock, Block, BlockKind, BlockMut, FileBlock, FileStore, ImageBlock,
    InvalidSpan, InvalidToolResult, JsonBlock, NativeBlock, NativeCompaction, RefusalBlock, Replay,
    ResultEditError, TextAnnotation, TextBlock, TextSpan, ToolArguments, ToolCallBlock, ToolCallId,
    ToolExecutor, ToolName, ToolOutput, ToolResultBlock, ToolResultContent, ToolResultStatus,
    Traversal, WebSearchResultBlock,
};
pub use diagnostic::{Diagnostic, DiagnosticKind, DiagnosticSeverity, DiagnosticStage};
pub use enum_token::EnumToken;
pub use error::{ApiError, ApiErrorKind, StreamError};
pub use extensions::{Extensions, WIRE_NAMESPACE_PREFIX};
pub use message::{AudioFormat, ImageDetail, MediaSource, Message, Role, SearchResult};

pub use prompt_cache::PromptCachePolicy;
pub use protocol::{InvalidProtocolName, Protocol};
pub use reasoning::{
    InvalidReasoning, ReasoningBlock, ReasoningContent, ReasoningDisplay, ReasoningEffort,
    ReasoningParams, ReasoningSeal, ReasoningSummary, SealKind,
};
pub use request::{ModelRequest, OutputFormat, OutputFormatKind, SamplingParams};
pub use response::{Citation, ModelResponse, RefusalCause, ResponseId, StopReason, TokenCount};
pub use stream::{BlockDelta, StreamEvent};
pub use tool::{Tool, ToolCatalog, ToolChoice, ToolMetadata};
pub use usage::{
    CacheWrite, CacheWriteHint, GranularTokenUsage, Modality, RequestUsageHints, ServiceTier, Usage,
};
