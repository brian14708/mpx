use std::{fmt, sync::Arc};

use http::{Method, request::Parts};
use serde::{Deserialize, Serialize};

use crate::{Operation, Protocol};

/// The detected endpoint and any model identity carried by its path.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Endpoint {
    protocol: Protocol,
    model_from_path: Option<String>,
    stream: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    operation: Option<Operation>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    compaction: bool,
}

impl From<Protocol> for Endpoint {
    fn from(protocol: Protocol) -> Self {
        Self {
            protocol,
            model_from_path: None,
            stream: false,
            operation: Some(Operation::Generate),
            compaction: false,
        }
    }
}

impl Endpoint {
    /// Creates a buffered Responses generation endpoint for context compaction.
    #[must_use]
    pub fn responses_compaction() -> Self {
        Self {
            compaction: true,
            ..Self::from(Protocol::Responses)
        }
    }

    /// Returns the selected protocol family.
    #[must_use]
    pub const fn protocol(&self) -> Protocol {
        self.protocol
    }

    /// Returns the selected operation, or `None` for native passthrough.
    #[must_use]
    pub const fn operation(&self) -> Option<&Operation> {
        self.operation.as_ref()
    }

    /// Returns the model selected by the request path, when present.
    #[must_use]
    pub fn model_from_path(&self) -> Option<&str> {
        self.model_from_path.as_deref()
    }

    /// Returns whether the endpoint selects streaming.
    #[must_use]
    pub const fn stream(&self) -> bool {
        self.stream && !self.is_compaction()
    }

    /// Sets the model selected by the request path.
    #[must_use]
    pub fn with_model_from_path(mut self, model: impl Into<String>) -> Self {
        self.model_from_path = Some(model.into());
        self
    }

    /// Sets whether the endpoint selects streaming.
    #[must_use]
    pub const fn with_stream(mut self, stream: bool) -> Self {
        self.stream = stream && !self.is_compaction();
        self
    }

    /// Selects the operation for this endpoint.
    #[must_use]
    pub fn with_operation(mut self, operation: Operation) -> Self {
        self.operation = Some(operation);
        self.compaction = self.is_compaction();
        self
    }

    /// Identifies the protocol of a request that the caller handles as opaque HTTP.
    ///
    /// The transcoder reports the protocol without an operation to translate.
    #[must_use]
    pub fn passthrough(protocol: Protocol) -> Self {
        Self {
            operation: None,
            ..Self::from(protocol)
        }
    }

    /// Returns whether the route is a local gateway operation.
    #[must_use]
    pub const fn is_local(&self) -> bool {
        matches!(
            self.operation,
            Some(Operation::ListModels | Operation::GetModel { .. })
        )
    }

    /// Returns whether the route generates a model response.
    #[must_use]
    pub const fn is_generation(&self) -> bool {
        matches!(self.operation, Some(Operation::Generate))
    }

    /// Returns whether the route generates a compacted Responses context window.
    #[must_use]
    pub const fn is_compaction(&self) -> bool {
        self.compaction && self.is_generation() && matches!(self.protocol, Protocol::Responses)
    }

    /// Returns whether the route is a token-count operation.
    #[must_use]
    pub const fn is_count_tokens(&self) -> bool {
        matches!(self.operation, Some(Operation::CountTokens))
    }

    /// Returns whether the route forwards opaque passthrough HTTP.
    #[must_use]
    pub const fn is_passthrough(&self) -> bool {
        self.operation.is_none()
    }
}

type Matcher = dyn Fn(&Parts) -> Option<Endpoint> + Send + Sync;

/// A matcher that selects an endpoint from an incoming HTTP request.
///
/// Routes are tried in registration order before codec detection. An explicit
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
