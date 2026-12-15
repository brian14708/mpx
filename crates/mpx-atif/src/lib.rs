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
