//! Tool invocations, exact argument payloads and validated results.

use crate::{Block, BlockKind, Extensions, ReasoningSeal, Tool};
use core::fmt;
use serde::{Deserialize, Serialize};

/// A stable identifier joining a tool call to its result.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ToolCallId(String);

impl ToolCallId {
    /// Creates an identifier from provider or synthesized text.
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    /// Returns the identifier text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Consumes the newtype and returns its text.
    #[must_use]
    pub fn into_string(self) -> String {
        self.0
    }
}

impl fmt::Display for ToolCallId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<String> for ToolCallId {
    fn from(value: String) -> Self {
        Self(value)
    }
}

impl From<&str> for ToolCallId {
    fn from(value: &str) -> Self {
        Self(value.to_owned())
    }
}

impl AsRef<str> for ToolCallId {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl std::borrow::Borrow<str> for ToolCallId {
    fn borrow(&self) -> &str {
        self.as_str()
    }
}

/// Exact payload of a function or free-form tool call.
///
/// Keeping the original text avoids re-escaping arguments during replay and
/// continuation. The IR uses a single key, `{"json":"..."}` or `{"text":"..."}`,
/// even for empty or incomplete inputs. Use [`ToolArguments::value`] when structured access is needed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolArguments {
    /// The exact input of a free-form tool.
    Text(String),
    /// Function arguments as a JSON string, including incomplete input.
    Json(String),
}

impl ToolArguments {
    /// Creates arguments from their JSON representation.
    pub fn json(text: impl Into<String>) -> Self {
        Self::Json(text.into())
    }

    /// Creates a free-form payload.
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text(text.into())
    }

    /// Whether the call carries a free-form payload.
    #[must_use]
    pub const fn is_text(&self) -> bool {
        matches!(self, Self::Text(_))
    }

    /// Returns the original payload text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        match self {
            Self::Json(text) | Self::Text(text) => text,
        }
    }

    /// Parses the arguments as JSON.
    ///
    /// # Errors
    /// Returns a parse error when the payload is incomplete or invalid JSON.
    pub fn value(&self) -> serde_json::Result<serde_json::Value> {
        serde_json::from_str(self.as_str())
    }

    /// Parses the arguments, treating empty text as an empty object.
    ///
    /// # Errors
    /// Returns a parse error for nonempty invalid JSON.
    pub fn value_or_empty_object(&self) -> serde_json::Result<serde_json::Value> {
        if self.as_str().is_empty() {
            Ok(serde_json::Value::Object(serde_json::Map::new()))
        } else {
            self.value()
        }
    }

    /// Whether the arguments are empty or contain only the JSON placeholder `{}`.
    #[must_use]
    pub fn is_trivial(&self) -> bool {
        self.as_str().is_empty() || (!self.is_text() && self.as_str() == "{}")
    }

    /// Replaces the arguments with a JSON value's compact representation.
    pub fn set(&mut self, value: &serde_json::Value) {
        *self = Self::Json(value.to_string());
    }

    /// Edit the exact argument text without changing its format.
    pub const fn as_mut_string(&mut self) -> &mut String {
        match self {
            Self::Json(text) | Self::Text(text) => text,
        }
    }

    /// Consumes the newtype and returns the exact argument text.
    #[must_use]
    pub fn into_string(self) -> String {
        match self {
            Self::Json(text) | Self::Text(text) => text,
        }
    }
}

impl Default for ToolArguments {
    fn default() -> Self {
        Self::Json("{}".to_owned())
    }
}

impl From<serde_json::Value> for ToolArguments {
    fn from(value: serde_json::Value) -> Self {
        Self::json(value.to_string())
    }
}

impl From<String> for ToolArguments {
    fn from(value: String) -> Self {
        Self::Json(value)
    }
}

impl From<&str> for ToolArguments {
    fn from(value: &str) -> Self {
        Self::Json(value.to_owned())
    }
}

impl AsRef<str> for ToolArguments {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Display for ToolArguments {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Execution plane responsible for running a tool call and supplying its result.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolExecutor {
    /// The agent client or orchestrator executes the tool and returns its result.
    #[default]
    Client,
    /// The runtime workspace or sandbox environment executes the tool.
    Environment,
    /// The model provider or inference router executes the tool server-side.
    Provider,
    /// An external service such as an MCP server or remote API executes the tool.
    External,
}

impl ToolExecutor {
    #[expect(
        clippy::trivially_copy_pass_by_ref,
        reason = "serde invokes this as a function pointer taking `&Self`"
    )]
    const fn is_client(&self) -> bool {
        matches!(self, Self::Client)
    }
}

/// A request to invoke a named tool.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolCallBlock {
    /// Identifier used by the subsequent result.
    pub id: ToolCallId,
    /// Tool name within its namespace, when present.
    pub name: ToolName,
    /// Exact function arguments or free-form input.
    pub arguments: ToolArguments,
    /// Who is responsible for executing the call.
    #[serde(default, skip_serializing_if = "ToolExecutor::is_client")]
    pub executor: ToolExecutor,
    /// Reasoning seal attached to this call by Gemini.
    pub seal: Option<Box<ReasoningSeal>>,
    /// Namespaced extensions (including `mpx.wire.<protocol>` origin fields).
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

impl ToolCallBlock {
    /// A client call with no replay metadata.
    pub fn new(
        id: impl Into<ToolCallId>,
        name: impl Into<ToolName>,
        arguments: impl Into<ToolArguments>,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            arguments: arguments.into(),
            executor: ToolExecutor::Client,
            seal: None,
            extensions: Extensions::new(),
        }
    }

    /// Build a result for this call without copying its identifier by hand.
    #[must_use]
    pub fn result(&self, output: ToolOutput) -> ToolResultBlock {
        ToolResultBlock::new(self.id.clone(), output)
    }
}

/// The local tool name and optional declaration scope.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolName {
    /// Optional declaration namespace.
    pub namespace: Option<Box<str>>,
    /// Unqualified name.
    pub local: String,
}

impl ToolName {
    /// An unqualified name.
    pub fn new(local: impl Into<String>) -> Self {
        Self {
            namespace: None,
            local: local.into(),
        }
    }

    /// A scoped name. Namespace and local spelling are preserved separately.
    pub fn namespaced(namespace: impl Into<Box<str>>, local: impl Into<String>) -> Self {
        Self {
            namespace: Some(namespace.into()),
            local: local.into(),
        }
    }

    /// Borrow both components of a scoped name.
    #[must_use]
    pub fn qualified(&self) -> Option<(&str, &str)> {
        Some((self.namespace.as_deref()?, &self.local))
    }
}

impl From<String> for ToolName {
    fn from(local: String) -> Self {
        Self::new(local)
    }
}

impl From<&str> for ToolName {
    fn from(local: &str) -> Self {
        Self::new(local)
    }
}

/// Outcome reported by the tool executor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolResultStatus {
    /// Provider omitted status.
    #[default]
    Unknown,
    /// Explicit success.
    Success,
    /// Explicit failure.
    Error,
}

impl From<Option<bool>> for ToolResultStatus {
    fn from(value: Option<bool>) -> Self {
        match value {
            None => Self::Unknown,
            Some(true) => Self::Error,
            Some(false) => Self::Success,
        }
    }
}

impl ToolResultStatus {
    /// Provider boolean flag if known.
    #[must_use]
    pub const fn error_flag(self) -> Option<bool> {
        match self {
            Self::Unknown => None,
            Self::Success => Some(false),
            Self::Error => Some(true),
        }
    }

    /// Whether failure was explicitly reported.
    #[must_use]
    pub const fn is_error(self) -> bool {
        matches!(self, Self::Error)
    }
}

/// A tool call or result cannot itself be returned as output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("nested {kind} block at content[{index}]")]
pub struct InvalidToolResult {
    /// Zero-based offset of the first invalid part.
    pub index: usize,
    /// The rejected block kind.
    pub kind: BlockKind,
}

/// Failure to edit a result part.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ResultEditError {
    /// The operation would nest another tool exchange.
    #[error(transparent)]
    Nested(#[from] InvalidToolResult),
    /// No such position exists.
    #[error("content index {index} out of bounds for {len} parts")]
    OutOfBounds {
        /// Requested position.
        index: usize,
        /// Current number of parts.
        len: usize,
    },
}

/// Ordered tool output. Use checked edits to replace parts.
///
/// ```compile_fail
/// use mpx_model::{Block, ToolResultContent};
/// fn overwrite(parts: &mut ToolResultContent) {
///     parts[0] = Block::tool_call("id", "nested", "{}");
/// }
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "Vec<Block>")]
pub struct ToolResultContent(Vec<Block>);

impl TryFrom<Vec<Block>> for ToolResultContent {
    type Error = InvalidToolResult;
    fn try_from(content: Vec<Block>) -> Result<Self, Self::Error> {
        Self::validate(&content)?;
        Ok(Self(content))
    }
}

impl ToolResultContent {
    fn validate(content: &[Block]) -> Result<(), InvalidToolResult> {
        if let Some((index, block)) = content
            .iter()
            .enumerate()
            .find(|(_, b)| matches!(b, Block::ToolResult(_) | Block::ToolCall(_)))
        {
            return Err(InvalidToolResult {
                index,
                kind: block.kind(),
            });
        }
        Ok(())
    }

    /// Borrow individual payloads without permitting structural replacement.
    pub fn payloads_mut(&mut self) -> impl Iterator<Item = crate::BlockMut<'_>> {
        self.0.iter_mut().map(Into::into)
    }

    /// Insert a permitted block. An invalid index or block leaves the result unchanged.
    ///
    /// # Errors
    /// Rejects an index past the end or a nested tool call or result.
    pub fn insert(&mut self, index: usize, block: impl Into<Block>) -> Result<(), ResultEditError> {
        let block = block.into();
        self.check_edit(index, &block)?;
        self.0.insert(index, block);
        Ok(())
    }

    /// Replace a part atomically, returning the old value.
    ///
    /// # Errors
    /// Rejects a missing index or a nested tool call or result.
    pub fn replace(
        &mut self,
        index: usize,
        block: impl Into<Block>,
    ) -> Result<Block, ResultEditError> {
        let block = block.into();
        if index >= self.len() {
            return Err(ResultEditError::OutOfBounds {
                index,
                len: self.len(),
            });
        }
        self.check_edit(index, &block)?;
        Ok(std::mem::replace(&mut self.0[index], block))
    }

    fn check_edit(&self, index: usize, block: &Block) -> Result<(), ResultEditError> {
        if index > self.len() {
            return Err(ResultEditError::OutOfBounds {
                index,
                len: self.len(),
            });
        }
        Self::validate(std::slice::from_ref(block))
            .map_err(|err| InvalidToolResult { index, ..err })?;
        Ok(())
    }

    /// Commit a complete replacement only after validating every part.
    ///
    /// # Errors
    /// Rejects a nested tool call or result without modifying the current parts.
    pub fn replace_all(&mut self, parts: Vec<Block>) -> Result<(), InvalidToolResult> {
        *self = Self::try_from(parts)?;
        Ok(())
    }

    /// Consume the result and return its parts.
    #[must_use]
    pub fn into_blocks(self) -> Vec<Block> {
        self.0
    }
}

impl std::ops::Deref for ToolResultContent {
    type Target = [Block];
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// Authoritative output of a tool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolOutput {
    /// Ordinary result.
    Content(ToolResultContent),
    /// Declarations introduced by a search.
    Discovery(Vec<Tool>),
}

impl ToolOutput {
    /// Validate an ordered sequence of output parts.
    ///
    /// # Errors
    /// Rejects a nested tool call or result.
    pub fn content(parts: Vec<Block>) -> Result<Self, InvalidToolResult> {
        ToolResultContent::try_from(parts).map(Self::Content)
    }

    /// One plain text result.
    #[must_use]
    pub fn text(text: impl Into<String>) -> Self {
        Self::Content(ToolResultContent(vec![Block::text(text)]))
    }

    /// Ordinary output parts. Discovery carries no display text.
    #[must_use]
    pub fn blocks(&self) -> &[Block] {
        match self {
            Self::Content(c) => c,
            Self::Discovery(_) => &[],
        }
    }

    /// Mutable ordinary output parts.
    pub(super) fn blocks_mut(&mut self) -> &mut [Block] {
        match self {
            Self::Content(c) => &mut c.0,
            Self::Discovery(_) => &mut [],
        }
    }

    /// Tool declarations, including the empty list from a search with no matches.
    #[must_use]
    pub fn tools(&self) -> Option<&[Tool]> {
        match self {
            Self::Content(_) => None,
            Self::Discovery(tools) => Some(tools),
        }
    }
}

/// A result tied to one tool invocation.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolResultBlock {
    /// Associated call.
    pub call_id: ToolCallId,
    /// Function name when supplied.
    pub name: Option<String>,
    /// Explicit or omitted outcome.
    pub status: ToolResultStatus,
    /// Semantic result.
    pub output: ToolOutput,
    /// Replay metadata.
    pub extensions: Extensions,
}

impl ToolResultBlock {
    /// A result with unspecified status and no replay metadata.
    pub fn new(call_id: impl Into<ToolCallId>, output: ToolOutput) -> Self {
        Self {
            call_id: call_id.into(),
            name: None,
            status: ToolResultStatus::Unknown,
            output,
            extensions: Extensions::new(),
        }
    }

    /// Explicit success with ordinary text output.
    pub fn success(id: impl Into<ToolCallId>, text: impl Into<String>) -> Self {
        Self::new(id, ToolOutput::text(text)).with_status(ToolResultStatus::Success)
    }

    /// Explicit failure with an error message.
    pub fn error(id: impl Into<ToolCallId>, text: impl Into<String>) -> Self {
        Self::new(id, ToolOutput::text(text)).with_status(ToolResultStatus::Error)
    }

    /// A completed tool search, including searches with no matches.
    pub fn discovery(id: impl Into<ToolCallId>, tools: Vec<Tool>) -> Self {
        Self::new(id, ToolOutput::Discovery(tools))
    }

    /// Record the executor's explicit outcome.
    #[must_use]
    pub const fn with_status(mut self, status: ToolResultStatus) -> Self {
        self.status = status;
        self
    }
}
