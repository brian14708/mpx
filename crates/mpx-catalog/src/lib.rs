//! Provider-scoped model metadata and token pricing from the models.dev feed.
//!
//! # Resolve a codec profile after routing
//!
//! The host supplies the models.dev document and selects the destination.
//! Look up the models.dev provider ID for that destination and the model ID
//! that will be sent upstream. For example, the Gemini API uses provider ID
//! `google` and may use either the `GenerateContent` or `Interactions` protocol.
//!
//! ```
//! use mpx_catalog::Catalog;
//! use mpx_protocol::{Protocol, RequestExt as _, Transcoder};
//! use serde_json::{Value, value::RawValue};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let catalog = Catalog::from_models_dev_json(
//!     br#"{"anthropic":{"models":{"target-model":{"limit":{"output":1024}}}}}"#,
//! )?;
//! let transcoder = Transcoder::default();
//! let body: Box<RawValue> = serde_json::from_str(
//!     r#"{"model":"client-alias","messages":[{"role":"user","content":"Hello"}]}"#,
//! )?;
//! let mut request = transcoder.decode_request(http::Request::post("/v1/chat/completions").body(body)?)?;
//!
//! let (provider, model, protocol) = ("anthropic", "target-model", Protocol::Messages);
//! request.body_mut().model = model.into();
//! let profile = catalog.model_capabilities(provider, model, protocol);
//! request.context_mut().set_model_capabilities(profile);
//!
//! let prepared = transcoder.encode_request(&request, protocol)?;
//! let payload: Value = serde_json::from_str(prepared.wire.body().get())?;
//! assert_eq!(payload["model"], model);
//! assert_eq!(payload["max_tokens"], 1024);
//! # Ok(())
//! # }
//! ```
//!
//! Resolve the profile again if the destination changes, even when the protocol
//! stays the same. Pass `None` on a lookup miss to clear the old profile and use
//! the codec defaults. Set end-to-end feature policy separately with
//! [`mpx_protocol::capability::RouteCapabilities`].

mod models;
mod name;
mod pricing;

pub use models::{Catalog, ModelInfo};
pub use pricing::{AppliedRate, CostEstimate, PriceRequest, Pricing, PricingError};

/// Model metadata and pricing decoded from the same models.dev document.
#[derive(Debug)]
pub struct ModelsDev {
    /// Provider-scoped model metadata.
    pub catalog: Catalog,
    /// Validated token rates or the reason they could not be loaded.
    pub pricing: Result<Pricing, PricingError>,
}

impl ModelsDev {
    /// Decodes the feed and validates its pricing separately from model metadata.
    ///
    /// # Errors
    ///
    /// Returns the JSON decoding error if the document cannot be decoded as a provider map.
    pub fn parse(data: &[u8]) -> serde_json::Result<Self> {
        let document = serde_json::from_slice(data)?;
        Ok(Self {
            catalog: Catalog::from_models_dev(&document),
            pricing: Pricing::from_models_dev(&document, data),
        })
    }
}
