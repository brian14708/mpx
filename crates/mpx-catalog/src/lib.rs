//! Provider-scoped model metadata and token pricing from the models.dev feed.
//!
//! Metadata and rates resolve against the same provider and listing. The full
//! listed ID takes precedence over aliases, normalized IDs and unambiguous
//! delimited variants.
//! Providers can charge different rates for the same logical model. A missing
//! tariff produces no estimate. Each estimate records the chosen provider
//! and listing. Parsing accepts a subset of providers.
//!
//! The library uses only the shared types in `mpx-model`. Applications
//! that encode or decode provider requests also depend on `mpx-codec`.
//!
//! # Resolve a codec profile after routing
//!
//! Resolve the requested and selected provider/model pairs against the same
//! catalog snapshot. Each provider is a models.dev ID such as `google` for
//! Gemini. Listings with the same [canonical name](Catalog::canonical_name)
//! share a logical identity. The destination's advertised reasoning efforts
//! apply even when the protocol and logical model stay the same.
//!
//! ```
//! use mpx_catalog::Catalog;
//! use mpx_codec::{RequestExt as _, Transcoder};
//! use mpx_model::Protocol;
//! use serde_json::Value;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let catalog = Catalog::from_models_dev_json(
//!     br#"{
//!         "openai":{"models":{"model-1":{}}},
//!         "openrouter":{"models":{"alias":{
//!             "canonical_model_id":"openai/model-1",
//!             "reasoning_options":[{"type":"effort","values":["low"]}]
//!         }}}
//!     }"#,
//! )?;
//! let transcoder = Transcoder::default();
//! let body = r#"{"model":"model-1","input":"Hello","reasoning":{"effort":"high"}}"#;
//! let mut request = transcoder.decode_json_request(http::Request::post("/v1/responses").body(body)?)?;
//!
//! let (provider, model, protocol) = ("openrouter", "alias", Protocol::Responses);
//! let original = request.context().unwrap().client_context().unwrap().request_model();
//! let profile = catalog.model_capabilities_for_route(
//!     ("openai", original), (provider, model), protocol,
//! );
//! request.body_mut().model = model.into();
//! request.context_mut().set_model_capabilities(profile);
//!
//! let prepared = transcoder.encode_request(&request, protocol)?;
//! let payload: Value = serde_json::from_str(prepared.wire.body().get())?;
//! assert_eq!(payload["model"], model);
//! assert_eq!(payload["reasoning"]["effort"], "low");
//! assert_eq!(prepared.reply.diagnostics().entries()[0].path, "reasoning.effort");
//! # Ok(())
//! # }
//! ```
//!
//! Use [`Catalog::model_capabilities`] when only the destination is known.
//! Resolve the profile again if the destination changes, even when the protocol
//! stays the same. The route lookup returns protocol defaults for unlisted models
//! and keeps the provider boundary intact. Set end-to-end feature policy separately with
//! [`mpx_model::capability::RouteCapabilities`].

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
    /// Malformed rates in the `OpenAI`, Anthropic, Google and `OpenRouter`
    /// schemas invalidate pricing. Unsupported listings in other providers'
    /// schemas are skipped individually.
    ///
    /// # Errors
    ///
    /// Returns the JSON decoding error if the document cannot be decoded as a provider map.
    pub fn parse(data: &[u8]) -> serde_json::Result<Self> {
        let document = serde_json::from_slice(data)?;
        let catalog = Catalog::from_models_dev(&document);
        let pricing = Pricing::from_models_dev(&document, data, catalog.clone());
        Ok(Self { catalog, pricing })
    }
}
