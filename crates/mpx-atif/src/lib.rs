//! Harbor Agent Trajectory Interchange Format (ATIF) projections and codecs.
//!
//! Provides both:
//! - [`v1`]: **ATIF-v1.8** single-document trajectory projection
//! - [`v2`]: **RFC 0004 (`ATIF-v2.0`)** NDJSON wire types, graph projection, 3-phase stream
//!   consolidation, inline preview truncation, and `.atif.tar.zst` archive packaging

mod error;
mod events;
pub mod v1;
pub mod v2;

pub use error::{Error, Result};

/// Parses a `(name, version)` pair from the first `product/version` token of a `User-Agent` header.
#[must_use]
pub fn agent_from_user_agent(user_agent: &str) -> Option<(&str, &str)> {
    let (name, version) = user_agent
        .split_ascii_whitespace()
        .next()?
        .split_once('/')?;
    (!name.is_empty() && !version.is_empty()).then_some((name, version))
}
