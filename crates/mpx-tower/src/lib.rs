//! Tower services and middleware for model gateways.
//!
//! Use [`IngressLayer`] with [`ClientLayer`] to translate client HTTP and dispatch
//! requests with upstream retries and turn continuation. Share the
//! [`mpx_codec::Transcoder`] so both layers share route policies and learned cache constraints.
//! Ingress uses the caller's configured upstream to forward unmatched HTTP
//! requests. Hosts can reject them before ingress using
//! [`mpx_codec::Transcoder::classify`], or attach [`Passthrough`] to
//! force HTTP forwarding. Use [`Upstream::passthrough`] for an upstream dedicated
//! to opaque HTTP traffic.
//!
//! ```
//! use std::convert::Infallible;
//!
//! use bytes::Bytes;
//! use http_body_util::Full;
//! use mpx_codec::Transcoder;
//! use mpx_model::Protocol;
//! use mpx_tower::{Body, ClientLayer, IngressLayer, Upstream};
//! use tower::{Layer, ServiceExt, service_fn};
//!
//! # async fn example() -> Result<(), mpx_tower::BoxError> {
//! let transcoder = Transcoder::default();
//! let transport = service_fn(|request: http::Request<Body>| async move {
//!     assert_eq!(request.uri(), "https://upstream.example/v1/messages");
//!     Ok::<_, Infallible>(http::Response::new(Full::new(Bytes::from_static(
//!         br#"{"id":"msg_1","type":"message","role":"assistant","model":"claude-sonnet-4-8","content":[{"type":"text","text":"Hello"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}"#,
//!     ))))
//! });
//! let client = ClientLayer::new()
//!     .with_transcoder(transcoder.clone())
//!     .default_upstream(Upstream::new(Protocol::Messages, "https://upstream.example".parse()?))
//!     .layer(transport);
//! let gateway = IngressLayer::new(transcoder).layer(client);
//! let request = http::Request::post("/v1/chat/completions").body(Full::new(Bytes::from_static(
//!     br#"{"model":"claude-sonnet-4-8","messages":[{"role":"user","content":"Hello"}]}"#,
//! )))?;
//! assert!(gateway.oneshot(request).await?.status().is_success());
//! # Ok(())
//! # }
//! ```
//!
//! Use [`UpstreamService`] for direct dispatch. Insert [`RedactionLayer`] between
//! ingress and dispatch to mask normalized traffic. Redaction controls
//! upstream disclosure. Trace capture can retain the original client
//! request and restored response, so configure storage access separately.
//!
//! For a client-supplied previous response ID, a host must verify the caller's
//! right to continue that resource and attach [`ContinuationOrigin`] and
//! [`UpstreamIdentity`] before dispatch. A matching ID in a trace alone does
//! not authorize access.

#[cfg(feature = "store")]
mod capture;
mod client;
mod ingress;
mod redaction;
mod service;
mod service_error;
pub mod transport;
mod upstream;

#[cfg(feature = "store")]
pub use capture::{CapturePath, CaptureProtocol, CaptureProvider, CaptureScope, StoreCapture};
pub use client::{Client, ClientConfig, ClientLayer};
pub use ingress::{Ingress, IngressLayer};
pub use redaction::{Redaction, RedactionLayer};
pub use service::ModelService;
pub use service_error::ServiceError;
pub use transport::{Body, BoxError, NativeRoute, Passthrough, ResponseBody, UpstreamBody};
pub use upstream::{ContinuationOrigin, Upstream, UpstreamIdentity, UpstreamService};
