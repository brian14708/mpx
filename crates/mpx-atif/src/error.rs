//! Error types for ATIF projection, consolidation, and serialization.

use std::io;

use thiserror::Error;

/// Result alias for `mpx-atif` operations.
pub type Result<T> = std::result::Result<T, Error>;

/// Errors returned by ATIF serialization, parsing, consolidation, and archive I/O.
#[derive(Debug, Error)]
pub enum Error {
    /// Underlying graph projection error.
    #[error(transparent)]
    Graph(#[from] mpx_graph::Error),
    /// JSON encoding or decoding error.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    /// I/O error while reading or writing an ATIF stream or archive.
    #[error(transparent)]
    Io(#[from] io::Error),
    /// Invalid or unsupported ATIF document structure or archive entry.
    #[error("invalid ATIF document: {0}")]
    Invalid(String),
}
