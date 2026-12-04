//! Tower services and middleware for model gateways.
//!
//! Use [`IngressLayer`] with [`ClientLayer`] to translate client HTTP and dispatch
//! requests with upstream retries and turn continuation. Share the
//! [`mpx_protocol::Translator`] so both layers use the same adapters and policies.
//!
//! ```
//! use std::convert::Infallible;
//!
//! use bytes::Bytes;
//! use http_body_util::Full;
//! use mpx_protocol::{Body, Protocol, Translator};
//! use mpx_tower::{ClientLayer, IngressLayer, Upstream};
//! use tower::{Layer, ServiceExt, service_fn};
//!
//! # async fn example() -> Result<(), mpx_protocol::BoxError> {
//! let translator = Translator::default();
//! let transport = service_fn(|request: http::Request<Body>| async move {
//!     assert_eq!(request.uri(), "https://upstream.example/v1/messages");
//!     Ok::<_, Infallible>(http::Response::new(Full::new(Bytes::from_static(
//!         br#"{"id":"msg_1","type":"message","role":"assistant","model":"claude","content":[{"type":"text","text":"Hello"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}"#,
//!     ))))
//! });
//! let client = ClientLayer::new()
//!     .with_translator(translator.clone())
//!     .default_upstream(Upstream::new(Protocol::Messages, "https://upstream.example".parse()?))
//!     .layer(transport);
//! let gateway = IngressLayer::new(translator).layer(client);
//! let request = http::Request::post("/v1/chat/completions").body(Full::new(Bytes::from_static(
//!     br#"{"model":"claude","messages":[{"role":"user","content":"Hello"}]}"#,
//! )))?;
//! assert!(gateway.oneshot(request).await?.status().is_success());
//! # Ok(())
//! # }
//! ```
//!
//! Use [`UpstreamService`] for direct dispatch. Insert [`RedactionLayer`] between
//! ingress and dispatch to mask normalized traffic.

#![allow(
    clippy::large_enum_variant,
    clippy::missing_errors_doc,
    clippy::option_if_let_else,
    clippy::too_many_lines
)]

#[cfg(feature = "store")]
mod capture;
mod client;
mod ingress;
mod redaction;
mod service;
mod service_error;
mod upstream;

#[cfg(feature = "store")]
pub use capture::{CapturePath, CaptureProvider, CaptureScope, StoreCapture};
pub use client::{Client, ClientConfig, ClientLayer};
pub use ingress::{Ingress, IngressLayer};
pub use redaction::{Redaction, RedactionLayer};
pub use service::ModelService;
pub use service_error::ServiceError;
pub use upstream::{ContinuationOrigin, Upstream, UpstreamIdentity, UpstreamService};
