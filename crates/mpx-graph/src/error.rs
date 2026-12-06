/// An error recording or resolving a message graph.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The call or graph data is invalid.
    #[error("invalid message graph data: {0}")]
    Invalid(&'static str),
    /// JSON encoding or decoding failed.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

/// Result of a message graph operation.
pub type Result<T> = std::result::Result<T, Error>;
