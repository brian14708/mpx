use std::{fmt, sync::Arc};

use http::{Method, request::Parts};
use serde::{Deserialize, Serialize};

use crate::Operation;
use mpx_model::Protocol;

/// A provider endpoint with the data its operation accepts.
///
/// Generation and passthrough may stream. Model discovery, compaction, and
/// token counts are always buffered. A Responses compaction is a generation
/// for reporting purposes and always uses the Responses API.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    tag = "operation",
    content = "parameters",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum Endpoint {
    /// Generate a model response.
    Generate {
        /// API family.
        protocol: Protocol,
        /// Model selected in the URL, if any.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        model_from_path: Option<String>,
        /// Whether to return a stream.
        #[serde(default)]
        stream: bool,
    },
    /// Compact the current Responses context window.
    ResponsesCompaction,
    /// Count input tokens for the effective prompt.
    CountTokens {
        /// API family.
        protocol: Protocol,
        /// Model selected in the URL, if any.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        model_from_path: Option<String>,
    },
    /// List the models visible to this client.
    ListModels {
        /// API family.
        protocol: Protocol,
    },
    /// Fetch a single visible model.
    GetModel {
        /// API family.
        protocol: Protocol,
        /// Requested model identifier.
        id: String,
    },
    /// Forward opaque HTTP for a recognized API family.
    Passthrough {
        /// API family.
        protocol: Protocol,
        /// Whether to expect streaming transport.
        #[serde(default)]
        stream: bool,
    },
}

impl From<Protocol> for Endpoint {
    fn from(protocol: Protocol) -> Self {
        Self::Generate {
            protocol,
            model_from_path: None,
            stream: false,
        }
    }
}

impl Endpoint {
    /// Creates a token-count endpoint with the model specified in the body.
    #[must_use]
    pub const fn count_tokens(protocol: Protocol) -> Self {
        Self::CountTokens {
            protocol,
            model_from_path: None,
        }
    }

    /// Identifies opaque HTTP that the caller handles for this API family.
    #[must_use]
    pub const fn passthrough(protocol: Protocol) -> Self {
        Self::Passthrough {
            protocol,
            stream: false,
        }
    }

    /// Returns the selected protocol family.
    #[must_use]
    pub const fn protocol(&self) -> Protocol {
        match self {
            Self::Generate { protocol, .. }
            | Self::CountTokens { protocol, .. }
            | Self::ListModels { protocol }
            | Self::GetModel { protocol, .. }
            | Self::Passthrough { protocol, .. } => *protocol,
            Self::ResponsesCompaction => Protocol::Responses,
        }
    }

    /// Returns the operation recorded for this endpoint.
    #[must_use]
    pub const fn operation(&self) -> Operation {
        match self {
            Self::Generate { .. } | Self::ResponsesCompaction => Operation::Generate,
            Self::CountTokens { .. } => Operation::CountTokens,
            Self::ListModels { .. } => Operation::ListModels,
            Self::GetModel { .. } => Operation::GetModel,
            Self::Passthrough { .. } => Operation::Passthrough,
        }
    }

    /// Returns the model selected by the request path, when present.
    #[must_use]
    pub fn model_from_path(&self) -> Option<&str> {
        match self {
            Self::Generate {
                model_from_path, ..
            }
            | Self::CountTokens {
                model_from_path, ..
            } => model_from_path.as_deref(),
            _ => None,
        }
    }

    /// Returns whether the endpoint selects streaming.
    #[must_use]
    pub const fn stream(&self) -> bool {
        matches!(
            self,
            Self::Generate { stream: true, .. } | Self::Passthrough { stream: true, .. }
        )
    }

    /// Sets the stream preference on generation and passthrough endpoints.
    #[must_use]
    pub const fn with_stream(mut self, enabled: bool) -> Self {
        if let Self::Generate { stream, .. } | Self::Passthrough { stream, .. } = &mut self {
            *stream = enabled;
        }
        self
    }

    /// Returns whether the gateway serves the endpoint locally.
    #[must_use]
    pub const fn is_local(&self) -> bool {
        self.operation().is_local()
    }

    /// Returns whether the endpoint generates a model response.
    #[must_use]
    pub const fn is_generation(&self) -> bool {
        matches!(self.operation(), Operation::Generate)
    }

    /// Returns whether the endpoint compacts the Responses context window.
    #[must_use]
    pub const fn is_compaction(&self) -> bool {
        matches!(self, Self::ResponsesCompaction)
    }

    /// Returns whether the endpoint counts input tokens.
    #[must_use]
    pub const fn is_count_tokens(&self) -> bool {
        matches!(self, Self::CountTokens { .. })
    }

    /// Returns whether the endpoint forwards opaque HTTP.
    #[must_use]
    pub const fn is_passthrough(&self) -> bool {
        matches!(self, Self::Passthrough { .. })
    }
}

type Matcher = dyn Fn(&Parts) -> Option<Endpoint> + Send + Sync;

/// A matcher that selects an endpoint from an incoming HTTP request.
///
/// Routes are tried in registration order before built-in routes. An explicit
/// [`Endpoint`] request extension takes precedence over both.
#[derive(Clone)]
pub struct RouteMatcher(Arc<Matcher>);

impl RouteMatcher {
    /// Creates a matcher that can inspect the method, URI, headers, and extensions.
    pub fn new(matcher: impl Fn(&Parts) -> Option<Endpoint> + Send + Sync + 'static) -> Self {
        Self(Arc::new(matcher))
    }

    /// Creates a path-only alias for a model API across all HTTP methods.
    ///
    /// A segment in braces matches one segment and a segment prefixed with
    /// an asterisk inside braces matches zero or more segments. The query is ignored.
    #[must_use]
    pub fn alias(pattern: &str, protocol: Protocol) -> Self {
        Self::path_alias(None, pattern, protocol)
    }

    /// Creates an alias restricted to one HTTP method, using [`Self::alias`]'s path syntax.
    #[must_use]
    pub fn method_alias(method: Method, pattern: &str, protocol: Protocol) -> Self {
        Self::path_alias(Some(method), pattern, protocol)
    }

    fn path_alias(method: Option<Method>, pattern: &str, protocol: Protocol) -> Self {
        let pattern: Vec<_> = split_segments(pattern).map(Segment::parse).collect();
        let has_wildcard = pattern
            .iter()
            .any(|segment| matches!(segment, Segment::Wildcard));
        Self::new(move |parts| {
            (method.as_ref().is_none_or(|method| *method == parts.method)
                && route_matches(&pattern, has_wildcard, parts.uri.path()))
            .then(|| Endpoint::from(protocol))
        })
    }

    pub(crate) fn detect(&self, parts: &Parts) -> Option<Endpoint> {
        (self.0)(parts)
    }
}

impl fmt::Debug for RouteMatcher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RouteMatcher").finish_non_exhaustive()
    }
}

enum Segment {
    Literal(String),
    Param,
    Wildcard,
}

impl Segment {
    fn parse(segment: &str) -> Self {
        if segment.starts_with("{*") && segment.ends_with('}') {
            Self::Wildcard
        } else if segment.starts_with('{') && segment.ends_with('}') {
            Self::Param
        } else {
            Self::Literal(segment.to_owned())
        }
    }
}

fn route_matches(pattern: &[Segment], has_wildcard: bool, path: &str) -> bool {
    if !has_wildcard {
        let mut segments = split_segments(path);
        for expected in pattern {
            let Some(actual) = segments.next() else {
                return false;
            };
            if let Segment::Literal(literal) = expected
                && literal.as_str() != actual
            {
                return false;
            }
        }
        return segments.next().is_none();
    }
    let path: Vec<_> = split_segments(path).collect();
    route_segments_match(pattern, &path)
}

fn route_segments_match(pattern: &[Segment], path: &[&str]) -> bool {
    let mut dp = vec![false; path.len() + 1];
    let mut next = vec![false; path.len() + 1];
    dp[0] = true;
    for segment in pattern {
        next.fill(false);
        match segment {
            Segment::Wildcard => {
                let mut matched = false;
                for j in 0..=path.len() {
                    matched |= dp[j];
                    next[j] = matched;
                }
            }
            Segment::Param => {
                for j in 0..path.len() {
                    if dp[j] {
                        next[j + 1] = true;
                    }
                }
            }
            Segment::Literal(literal) => {
                for (j, value) in path.iter().enumerate() {
                    if dp[j] && literal.as_str() == *value {
                        next[j + 1] = true;
                    }
                }
            }
        }
        std::mem::swap(&mut dp, &mut next);
    }
    dp[path.len()]
}

fn split_segments(path: &str) -> impl Iterator<Item = &str> {
    path.split('/').filter(|segment| !segment.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unclosed_star_segment_is_literal_not_wildcard() {
        let pattern = [Segment::parse("v1"), Segment::parse("{*rest")];
        assert!(route_matches(&pattern, false, "/v1/{*rest"));
        assert!(!route_matches(&pattern, false, "/v1/a/b"));
    }

    #[test]
    fn multiple_wildcards_match_without_exponential_blowup() {
        let pattern = [
            Segment::parse("{*a}"),
            Segment::parse("{*b}"),
            Segment::parse("{*c}"),
            Segment::parse("{*d}"),
            Segment::parse("end"),
        ];
        let long_path = format!("/{}", vec!["seg"; 40].join("/"));
        assert!(!route_matches(&pattern, true, &long_path));
        assert!(route_matches(&pattern, true, &format!("{long_path}/end")));
    }
}
