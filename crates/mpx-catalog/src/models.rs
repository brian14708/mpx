use std::collections::{BTreeMap, btree_map::Entry};

use mpx_protocol::{
    Protocol,
    capability::{ModelCapabilities, ReasoningEfforts},
};
use serde_json::Value;

use crate::name;

/// Model metadata reported by one provider in the catalog.
#[derive(Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ModelInfo {
    /// Whether the model accepts `temperature`, when reported by models.dev.
    pub sampling: Option<bool>,
    /// Maximum output tokens the model can produce, when reported.
    pub max_output_tokens: Option<u32>,
    /// Supported reasoning effort levels recognized by MPX.
    pub reasoning_efforts: ReasoningEfforts,
}

impl ModelInfo {
    fn from_entry(model: &Value) -> Self {
        let max_output_tokens = model
            .pointer("/limit/output")
            .and_then(Value::as_u64)
            .and_then(|limit| u32::try_from(limit).ok())
            .filter(|&limit| limit > 0);
        let effort_labels = model
            .get("reasoning_options")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter(|option| {
                option
                    .get("type")
                    .and_then(Value::as_str)
                    .is_some_and(|kind| kind.eq_ignore_ascii_case("effort"))
            })
            .filter_map(|option| option.get("values").and_then(Value::as_array))
            .flatten()
            .filter_map(Value::as_str);
        Self {
            sampling: model.get("temperature").and_then(Value::as_bool),
            max_output_tokens,
            reasoning_efforts: ReasoningEfforts::from_provider_labels(effort_labels),
        }
    }
}

type Index = BTreeMap<String, Option<usize>>;

#[derive(Debug, Default)]
struct ProviderIndex {
    models: Vec<ModelInfo>,
    exact: BTreeMap<String, usize>,
    aliases: Index,
    normalized: Index,
}

impl ProviderIndex {
    fn insert(&mut self, provider: &str, id: &str, entry: &Value) {
        let model = self.models.len();
        self.models.push(ModelInfo::from_entry(entry));
        self.exact.insert(id.to_owned(), model);
        insert_candidate(&mut self.normalized, name::normalize(provider, id), model);
        if let Some(alias) = entry
            .get("canonical_model_id")
            .and_then(Value::as_str)
            .filter(|alias| !alias.trim().is_empty())
        {
            insert_candidate(&mut self.aliases, alias.to_owned(), model);
            insert_candidate(
                &mut self.normalized,
                name::normalize(provider, alias),
                model,
            );
        }
    }

    fn lookup(&self, provider: &str, id: &str) -> Option<&ModelInfo> {
        let model = if let Some(model) = self.exact.get(id) {
            *model
        } else if let Some(alias) = self.aliases.get(id) {
            (*alias)?
        } else {
            self.normalized
                .get(&name::normalize(provider, id))
                .copied()
                .flatten()?
        };
        self.models.get(model)
    }
}

fn insert_candidate(index: &mut Index, key: String, model: usize) {
    if key.is_empty() {
        return;
    }
    match index.entry(key) {
        Entry::Vacant(entry) => {
            entry.insert(Some(model));
        }
        Entry::Occupied(mut entry) if *entry.get() != Some(model) => {
            entry.insert(None);
        }
        Entry::Occupied(_) => {}
    }
}

/// Provider model records indexed by listed IDs and aliases.
#[derive(Debug, Default)]
pub struct Catalog {
    providers: BTreeMap<String, ProviderIndex>,
}

impl Catalog {
    /// Parses a models.dev JSON document.
    ///
    /// # Errors
    ///
    /// Returns the JSON decoding error if the document cannot be decoded as a provider map.
    pub fn from_models_dev_json(data: &[u8]) -> serde_json::Result<Self> {
        serde_json::from_slice(data).map(|document| Self::from_models_dev(&document))
    }

    /// Builds the index from a decoded models.dev provider map.
    ///
    /// Invalid provider and model entries are skipped. Unknown or invalid model fields
    /// are treated as missing.
    pub(crate) fn from_models_dev(document: &BTreeMap<String, Value>) -> Self {
        let mut providers = BTreeMap::new();
        for (provider, entry) in document {
            let Some(models) = entry.get("models").and_then(Value::as_object) else {
                continue;
            };
            let mut index = ProviderIndex::default();
            for (id, entry) in models {
                if !id.trim().is_empty() && entry.is_object() {
                    index.insert(provider, id, entry);
                }
            }
            if !index.models.is_empty() {
                providers.insert(provider.clone(), index);
            }
        }
        Self { providers }
    }

    /// Returns whether there are no model records.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.providers.is_empty()
    }

    /// Finds the listed model ID, an explicit alias, or an unambiguous normalized match.
    ///
    /// The provider must be a models.dev provider ID. A normalized match preserves vendor
    /// namespaces and can match alternate version spellings and dated snapshots.
    #[must_use]
    pub fn lookup(&self, provider: &str, model: &str) -> Option<&ModelInfo> {
        self.providers.get(provider)?.lookup(provider, model)
    }

    /// Resolves the wire profile for a selected upstream and model.
    ///
    /// `provider` is the models.dev provider ID for the destination, such as
    /// `google` for Gemini or `openrouter` for `OpenRouter`. `model` is the ID sent
    /// upstream. Returns `None` when [`Self::lookup`] finds no match.
    ///
    /// The profile starts with [`ModelCapabilities::for_protocol`]. A reported
    /// `temperature` flag configures the codec's sampling controls, including
    /// `top_p` and `top_k` where applicable. A reported output limit can lower
    /// the fallback for an omitted output limit, such as Messages' `max_tokens`.
    /// Recognized reasoning effort labels configure the supported effort levels.
    #[must_use]
    pub fn model_capabilities(
        &self,
        provider: &str,
        model: &str,
        protocol: Protocol,
    ) -> Option<ModelCapabilities> {
        let info = self.lookup(provider, model)?;
        let mut profile = ModelCapabilities::for_protocol(protocol);
        if let Some(sampling) = info.sampling {
            profile.sampling = sampling;
        }
        if let Some(limit) = info.max_output_tokens {
            profile.default_max_output_tokens = profile.default_max_output_tokens.min(limit);
        }
        profile.reasoning_efforts = info.reasoning_efforts;
        Some(profile)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_namespaces_and_prefers_listed_ids_to_aliases() {
        let catalog = Catalog::from_models_dev_json(br#"{
            "relay": {"models": {
                "maker-a/model-x": {"limit": {"output": 8192}},
                "maker-b/model-x": {"canonical_model_id": "maker-a/model-x", "limit": {"output": 32768}}
            }},
            "openai": {"models": {
                "gpt-6.2-sol": {"canonical_model_id": "openai/gpt-6.2-sol", "temperature": false,
                    "reasoning_options": [{"type": "effort", "values": ["max"]}]}
            }}
        }"#).unwrap();
        let model = catalog.lookup("relay", "maker-a/model-x").unwrap();
        assert_eq!(model.max_output_tokens, Some(8192));
        assert!(catalog.lookup("relay", "model-x").is_none());

        let model = catalog.lookup("openai", "openai/gpt-6.2-sol").unwrap();
        assert_eq!(model.sampling, Some(false));
        assert!(
            model
                .reasoning_efforts
                .contains(mpx_protocol::ReasoningEffort::Max)
        );
        assert_eq!(
            catalog.lookup("openai", "gpt-6-2-sol-2026-12-04"),
            Some(model)
        );
        assert!(catalog.lookup("relay", "gpt-6.2-sol").is_none());
        assert!(catalog.lookup("openai", "gpt-6.9-sol").is_none());
        assert!(catalog.lookup("openai", "nyro-gpt-6.2-sol").is_none());
    }

    #[test]
    fn ambiguous_aliases_and_normalized_ids_have_no_match() {
        let catalog = Catalog::from_models_dev_json(
            br#"{
            "relay": {"models": {
                "maker/model-1.2": {"canonical_model_id": "maker/model", "temperature": false},
                "maker/model-1-2": {"canonical_model_id": "maker/model", "temperature": true}
            }}
        }"#,
        )
        .unwrap();
        assert_eq!(
            catalog.lookup("relay", "maker/model-1.2").unwrap().sampling,
            Some(false)
        );
        assert!(catalog.lookup("relay", "maker/model").is_none());
        assert!(
            catalog
                .lookup("relay", "maker/model-1.2-2026-12-04")
                .is_none()
        );
    }

    #[test]
    fn malformed_records_leave_other_metadata_available() {
        let catalog = Catalog::from_models_dev_json(
            r#"{
            "google": {"models": {
                "gemini-4-neon": {"temperature": true, "limit": {"output": "unknown"}},
                "broken": false
            }},
            "broken": []
        }"#
            .as_bytes(),
        )
        .unwrap();
        let model = catalog
            .lookup(
                "google",
                "projects/p/locations/l/publishers/google/models/gemini-4-neon",
            )
            .unwrap();
        assert_eq!(model.sampling, Some(true));
        assert_eq!(model.max_output_tokens, None);
        assert!(catalog.lookup("google", "broken").is_none());
        assert!(catalog.lookup("google", "custom-123é456").is_none());
    }

    #[test]
    fn catalog_limits_bound_the_destination_protocol_default() {
        let catalog = Catalog::from_models_dev_json(
            br#"{"anthropic":{"models":{
                "small":{"temperature":false,"limit":{"output":1024},
                    "reasoning_options":[{"type":"effort","values":["extra_high","light"]}]},
                "large":{"limit":{"output":128000}}
            }}}"#,
        )
        .unwrap();
        let small = catalog
            .model_capabilities("anthropic", "small", Protocol::Messages)
            .unwrap();
        assert_eq!(small.default_max_output_tokens, 1024);
        assert!(!small.sampling);
        assert!(
            small
                .reasoning_efforts
                .contains(mpx_protocol::ReasoningEffort::XHigh)
        );
        assert!(
            small
                .reasoning_efforts
                .contains(mpx_protocol::ReasoningEffort::Low)
        );

        let large = catalog
            .model_capabilities("anthropic", "large", Protocol::Messages)
            .unwrap();
        assert_eq!(large, ModelCapabilities::for_protocol(Protocol::Messages));
        assert!(
            catalog
                .model_capabilities("openai", "small", Protocol::Messages)
                .is_none()
        );
    }
}
