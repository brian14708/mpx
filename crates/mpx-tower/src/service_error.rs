use std::error::Error as StdError;

use crate::BoxError;
use mpx_codec::Error;
use mpx_model::{ApiError, ApiErrorKind};

/// An error raised by a Tower model service.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum ServiceError {
    /// Protocol decoding, translation, or encoding failed.
    #[error(transparent)]
    Protocol(#[from] Error),
    /// No `Upstream` extension or configured default was available.
    #[error("request has no upstream target")]
    MissingUpstream,
    /// The configured upstream URI could not be constructed.
    #[error("invalid upstream URI: {0}")]
    InvalidUpstreamUri(String),
    /// The injected transport failed.
    #[error("upstream transport failed: {0}")]
    Transport(#[source] BoxError),
    /// The upstream response could not be decoded or collected.
    #[error("invalid upstream response: {0}")]
    UpstreamResponse(#[source] Error),
    /// Middleware failed and provided the API error to send to the client.
    #[error("{source}")]
    Api {
        /// Error data to encode in the client's protocol.
        error: Box<ApiError>,
        /// The original middleware error.
        #[source]
        source: BoxError,
    },
}

impl ServiceError {
    /// Converts this service error to the protocol-independent API error sent
    /// at an HTTP boundary.
    #[must_use]
    pub fn to_api_error(&self) -> ApiError {
        match self {
            Self::Protocol(error) => error.to_api_error(),
            Self::UpstreamResponse(error) if error.is_interrupted() => error.to_api_error(),
            Self::UpstreamResponse(error) => ApiError::builder()
                .kind(ApiErrorKind::BadResponse)
                .message(error.to_string())
                .code("bad_response")
                .build(),
            Self::Transport(error) => {
                let kind = if is_timeout(error.as_ref()) {
                    ApiErrorKind::Timeout
                } else {
                    ApiErrorKind::Upstream
                };
                ApiError::builder()
                    .kind(kind)
                    .message(error.to_string())
                    .code("transport")
                    .build()
            }
            Self::Api { error, .. } => error.as_ref().clone(),
            Self::MissingUpstream | Self::InvalidUpstreamUri(_) => {
                ApiError::new(ApiErrorKind::Internal, self.to_string())
            }
        }
    }
}

fn is_timeout(error: &(dyn StdError + 'static)) -> bool {
    let mut current = Some(error);
    while let Some(error) = current {
        if error
            .downcast_ref::<std::io::Error>()
            .is_some_and(|error| error.kind() == std::io::ErrorKind::TimedOut)
        {
            return true;
        }
        current = error.source();
    }
    false
}
