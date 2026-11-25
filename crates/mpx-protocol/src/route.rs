use std::{fmt, str::FromStr, sync::Arc};

use http::{Method, request::Parts, uri::PathAndQuery};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::{Error, Operation, Protocol, Result};

/// The detected endpoint and any model identity carried by its path.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "EndpointFields")]
pub struct Endpoint {
    protocol: Protocol,
    model_from_path: Option<String>,
    stream: bool,
    operation: Operation,
}

#[derive(Deserialize)]
struct EndpointFields {
    protocol: Protocol,
    model_from_path: Option<String>,
    stream: bool,
    operation: Option<Operation>,
}

impl TryFrom<EndpointFields> for Endpoint {
    type Error = Error;

    fn try_from(fields: EndpointFields) -> Result<Self> {
        let mut endpoint = Self::from(fields.protocol);
        if let Some(operation) = fields.operation {
            endpoint = endpoint.with_operation(operation)?;
        }
        endpoint.model_from_path = fields.model_from_path;
        Ok(endpoint.with_stream(fields.stream))
    }
}

impl From<Protocol> for Endpoint {
    fn from(protocol: Protocol) -> Self {
        Self {
            protocol,
            model_from_path: None,
            stream: false,
            operation: Operation::for_protocol(protocol),
        }
    }
}

impl Endpoint {
    /// Returns the selected protocol family.
    #[must_use]
    pub const fn protocol(&self) -> Protocol {
        self.protocol
    }

    /// Returns the selected operation.
    #[must_use]
    pub const fn operation(&self) -> &Operation {
        &self.operation
    }

    /// Returns the model selected by the request path, when present.
    #[must_use]
    pub fn model_from_path(&self) -> Option<&str> {
        self.model_from_path.as_deref()
    }

    /// Returns whether the endpoint selects streaming.
    #[must_use]
    pub const fn stream(&self) -> bool {
        self.stream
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
        self.stream = stream;
        self
    }

    /// Selects an operation supported by this endpoint's protocol.
    pub fn with_operation(mut self, operation: Operation) -> Result<Self> {
        let invalid = match &operation {
            Operation::Passthrough {
                target: Some(target),
            } if !target.path.path().starts_with('/') => {
                Some("passthrough requires an origin-relative path")
            }
            Operation::Passthrough { .. } => None,
            _ if self.protocol == Protocol::Passthrough => {
                Some("the passthrough protocol requires a passthrough operation")
            }
            Operation::Compact
            | Operation::GetResponse { .. }
            | Operation::DeleteResponse { .. }
                if self.protocol != Protocol::Responses =>
            {
                Some("this operation requires the Responses protocol")
            }
            _ => None,
        };
        if let Some(message) = invalid {
            return Err(Error::InvalidRequest {
                protocol: self.protocol,
                message: message.to_owned(),
            });
        }
        self.operation = operation;
        Ok(self)
    }

    /// Creates a native route to an origin-relative upstream path and query.
    ///
    /// The gateway forwards the body and the allowed headers to the selected
    /// upstream. Model-specific routes require an upstream of their own protocol.
    pub fn passthrough(protocol: Protocol, method: Method, path: PathAndQuery) -> Result<Self> {
        Self::from(protocol).with_operation(Operation::Passthrough {
            target: Some(NativeRoute { method, path }),
        })
    }

    /// Returns whether the route is a token-count operation.
    #[must_use]
    pub const fn is_count_tokens(&self) -> bool {
        self.operation.is_count_tokens()
    }

    /// Returns whether the route forwards native HTTP, including Responses compaction.
    #[must_use]
    pub const fn is_native(&self) -> bool {
        self.operation.is_native()
    }

    pub(crate) fn native_target(&self) -> Option<NativeRoute> {
        match &self.operation {
            Operation::Passthrough { target } => target.clone(),
            Operation::Compact => Some(NativeRoute {
                method: Method::POST,
                path: PathAndQuery::from_static("/v1/responses/compact"),
            }),
            _ => None,
        }
    }
}

/// HTTP method and origin-relative path used for a native request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeRoute {
    /// Outbound method.
    #[serde(
        serialize_with = "serialize_http_value",
        deserialize_with = "parse_http_value"
    )]
    pub method: Method,
    /// Outbound path and optional query.
    #[serde(
        serialize_with = "serialize_http_value",
        deserialize_with = "parse_http_value"
    )]
    pub path: PathAndQuery,
}

fn serialize_http_value<T: fmt::Display, S: Serializer>(
    value: &T,
    s: S,
) -> std::result::Result<S::Ok, S::Error> {
    s.collect_str(value)
}

fn parse_http_value<'de, T: FromStr, D: Deserializer<'de>>(d: D) -> std::result::Result<T, D::Error>
where
    T::Err: fmt::Display,
{
    String::deserialize(d)?
        .parse()
        .map_err(serde::de::Error::custom)
}

type Matcher = dyn Fn(&Parts) -> Option<Endpoint> + Send + Sync;

/// A matcher that selects an endpoint from an incoming HTTP request.
///
/// Routes are tried in registration order before adapter detection. An explicit
/// [`Endpoint`] request extension takes precedence over both.
#[derive(Clone)]
pub struct Route(Arc<Matcher>);

impl Route {
    /// Creates a matcher that can inspect the method, URI, headers, and extensions.
    pub fn new(matcher: impl Fn(&Parts) -> Option<Endpoint> + Send + Sync + 'static) -> Self {
        Self(Arc::new(matcher))
    }

    /// Creates a path-only alias for a model API across all HTTP methods.
    ///
    /// A segment in braces matches one segment and a segment prefixed with
    /// an asterisk inside braces matches zero or more segments. The query is ignored.
    pub fn alias(pattern: impl Into<String>, protocol: Protocol) -> Self {
        Self::path_alias(None, pattern.into(), protocol)
    }

    /// Creates an alias restricted to one HTTP method, using [`Self::alias`]'s path syntax.
    pub fn method_alias(method: Method, pattern: impl Into<String>, protocol: Protocol) -> Self {
        Self::path_alias(Some(method), pattern.into(), protocol)
    }

    fn path_alias(method: Option<Method>, pattern: String, protocol: Protocol) -> Self {
        let pattern: Vec<_> = split_segments(&pattern).map(str::to_owned).collect();
        Self::new(move |parts| {
            (method.as_ref().is_none_or(|method| *method == parts.method)
                && route_matches(&pattern, parts.uri.path()))
            .then(|| Endpoint::from(protocol))
        })
    }

    pub(crate) fn detect(&self, parts: &Parts) -> Option<Endpoint> {
        (self.0)(parts)
    }
}

impl fmt::Debug for Route {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Route").finish_non_exhaustive()
    }
}

fn route_matches(pattern: &[String], path: &str) -> bool {
    let path = split_segments(path).collect::<Vec<_>>();
    route_segments_match(pattern, &path)
}

fn route_segments_match(pattern: &[String], path: &[&str]) -> bool {
    let Some((head, tail)) = pattern.split_first() else {
        return path.is_empty();
    };
    if head.starts_with("{*") {
        return (0..=path.len()).any(|count| route_segments_match(tail, &path[count..]));
    }
    let Some((value, rest)) = path.split_first() else {
        return false;
    };
    let captures_segment = head.starts_with('{') && head.ends_with('}');
    (captures_segment || head.as_str() == *value) && route_segments_match(tail, rest)
}

fn split_segments(path: &str) -> impl Iterator<Item = &str> {
    path.split('/').filter(|segment| !segment.is_empty())
}
