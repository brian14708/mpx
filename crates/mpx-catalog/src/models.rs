use std::{
    collections::{BTreeMap, btree_map::Entry},
    sync::Arc,
};

use mpx_model::{
    EnumToken, Protocol, ReasoningEffort,
    capability::{EffortDialect, ModelCapabilities, ModelMatch, ReasoningEfforts},
};
use serde_json::Value;

use crate::name;

/// Model metadata reported by one provider in the catalog.
#[derive(Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ModelInfo {
    /// Exact ID of the listing on this provider. Its rates and limits belong to this ID.
    pub listed_id: String,
    /// Logical model identity across provider aliases and alternate wire IDs.
    ///
    /// Uses the feed's `canonical_model_id` or the provider-qualified listed ID.
    pub canonical_name: String,
    /// Whether the model accepts `temperature`, when reported by models.dev.
    pub sampling: Option<bool>,
    /// Maximum output tokens the model can produce, when reported.
    pub max_output_tokens: Option<u32>,
    /// Advertised reasoning efforts and model-specific wire labels.
    ///
    /// Feed values use `custom:<wire-label>` to declare an exact provider
    /// spelling. A suffix with a known portable meaning, such as `light`, maps to
    /// that shared level. Other suffixes, including `disabled`, are model-only
    /// modes. [`ReasoningEfforts::UNSPECIFIED`] means no effort list was
    /// supplied.
    pub reasoning_efforts: ReasoningEfforts,
}

impl ModelInfo {
    fn from_entry(id: &str, canonical_name: String, model: &Value) -> Self {
        let max_output_tokens = model
            .pointer("/limit/output")
            .and_then(Value::as_u64)
            .and_then(|limit| u32::try_from(limit).ok())
            .filter(|&limit| limit > 0);
        let mut info = Self {
            listed_id: id.to_owned(),
            canonical_name,
            sampling: model.get("temperature").and_then(Value::as_bool),
            max_output_tokens,
            reasoning_efforts: advertised_efforts(model),
        };
        // Corrections for metadata omitted or reported incorrectly by models.dev.
        if info.canonical_name == "openai/gpt-6.3-astra" {
            insert_efforts(&mut info.reasoning_efforts, ["custom:disabled"]);
        }
        info
    }

    fn capabilities(&self, protocol: Protocol) -> ModelCapabilities {
        let mut profile = ModelCapabilities::for_protocol(protocol);
        if let Some(sampling) = self.sampling {
            profile.sampling = sampling;
        }
        profile.max_output_tokens = self.max_output_tokens;
        profile.reasoning_efforts = self.reasoning_efforts.clone();
        profile
    }
}

fn advertised_efforts(model: &Value) -> ReasoningEfforts {
    let Some(options) = model.get("reasoning_options").and_then(Value::as_array) else {
        return ReasoningEfforts::UNSPECIFIED;
    };
    let mut lists = options
        .iter()
        .filter(|option| {
            option
                .get("type")
                .and_then(Value::as_str)
                .is_some_and(|kind| kind.eq_ignore_ascii_case("effort"))
        })
        .filter_map(|option| option.get("values")?.as_array())
        .filter(|values| values.is_empty() || values.iter().any(Value::is_string))
        .peekable();
    // A declared list can be empty or contain only labels unknown to MPX.
    if lists.peek().is_none() {
        return ReasoningEfforts::UNSPECIFIED;
    }
    let mut efforts = ReasoningEfforts::EMPTY;
    insert_efforts(&mut efforts, lists.flatten().filter_map(Value::as_str));
    efforts
}

fn insert_efforts<'a>(efforts: &mut ReasoningEfforts, labels: impl IntoIterator<Item = &'a str>) {
    for label in labels {
        if let Some(token) = parse_effort_token(label) {
            efforts.insert(token);
        }
    }
}

fn parse_effort_token(text: &str) -> Option<EnumToken<ReasoningEffort>> {
    let text = text.trim();
    if text.is_empty() {
        return None;
    }
    if let Some((kind, label)) = text.split_once(':') {
        let label = label.trim();
        if kind.trim().eq_ignore_ascii_case("custom") && !label.is_empty() {
            return Some(EnumToken::from_parsed(
                EffortDialect::Catalog.parse(label),
                label.to_owned(),
            ));
        }
    }
    EffortDialect::Catalog.parse(text).map(EnumToken::from)
}

type Index = BTreeMap<String, Option<usize>>;

#[derive(Debug, Default)]
struct ProviderIndex {
    models: Vec<ModelInfo>,
    exact: BTreeMap<String, usize>,
    aliases: Index,
    normalized: Index,
    max_id_len: usize,
}

impl ProviderIndex {
    fn insert(&mut self, provider: &str, id: &str, entry: &Value) {
        let model = self.models.len();
        self.exact.insert(id.to_owned(), model);
        let normalized_id = name::normalize(provider, id);
        // Custom endpoints often use the model part of OpenRouter's vendor/model ID.
        // Conflicting short names remain ambiguous, just like other normalized IDs.
        if provider == "openrouter"
            && let Some((_, name)) = normalized_id.split_once('/')
            && !name.contains('/')
        {
            insert_candidate(&mut self.normalized, name.to_owned(), model);
        }
        insert_candidate(&mut self.normalized, normalized_id, model);
        let canonical_name = if let Some(alias) = entry
            .get("canonical_model_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|alias| !alias.is_empty())
        {
            insert_candidate(&mut self.aliases, alias.to_owned(), model);
            insert_candidate(
                &mut self.normalized,
                name::normalize(provider, alias),
                model,
            );
            alias.to_owned()
        } else if id.contains('/') {
            id.to_owned()
        } else {
            format!("{provider}/{id}")
        };
        self.models
            .push(ModelInfo::from_entry(id, canonical_name, entry));
    }

    fn lookup(&self, provider: &str, id: &str) -> Option<&ModelInfo> {
        let normalized = name::normalize(provider, id);
        let model = if let Some(model) = self.exact.get(id) {
            *model
        } else if let Some(alias) = self.aliases.get(id) {
            (*alias)?
        } else if let Some(model) = self.normalized.get(&normalized) {
            (*model)?
        } else {
            self.variant(&normalized)?
        };
        self.models.get(model)
    }

    fn variant(&self, id: &str) -> Option<usize> {
        let mut best_length = 0;
        let mut best = None;
        for (base, valid) in name::variant_bases(id, self.max_id_len) {
            if base.len() < best_length {
                continue;
            }
            let Some(&candidate) = self.normalized.get(base) else {
                continue;
            };
            // A malformed snapshot of a more specific model must not be
            // priced as a shorter name that happens to be nested in it.
            let candidate = candidate.filter(|_| valid);
            if base.len() > best_length {
                best_length = base.len();
                best = candidate;
            } else if best != candidate {
                best = None;
            }
        }
        best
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
#[derive(Debug, Default, Clone)]
pub struct Catalog {
    providers: Arc<BTreeMap<String, ProviderIndex>>,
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
            if provider.trim().is_empty() {
                continue;
            }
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
                index.max_id_len = index.normalized.keys().map(String::len).max().unwrap_or(0);
                providers.insert(provider.clone(), index);
            }
        }
        Self {
            providers: Arc::new(providers),
        }
    }

    /// Returns whether there are no model records.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.providers.is_empty()
    }

    /// Finds the listed model ID, an explicit alias, or an unambiguous variant.
    ///
    /// The provider must be a models.dev provider ID. A normalized match preserves vendor
    /// namespaces and can match alternate version spellings and dated snapshots.
    /// For `OpenRouter`, an unqualified ID can also match a unique vendor's listing.
    /// Delimited prefixes and serving suffixes are accepted when they
    /// identify one longest catalog model unambiguously.
    #[must_use]
    pub fn lookup(&self, provider: &str, model: &str) -> Option<&ModelInfo> {
        self.resolve(provider, model).map(|(_, info)| info)
    }

    pub(crate) fn resolve(&self, provider: &str, model: &str) -> Option<(&str, &ModelInfo)> {
        // The gateway labels Google API traffic as Gemini. A distinct
        // provider in a custom feed still owns its own namespace.
        let (provider, index) = match self.providers.get_key_value(provider) {
            None if provider == "gemini" => self.providers.get_key_value("google")?,
            exact => exact?,
        };
        Some((provider, index.lookup(provider, model)?))
    }

    /// Returns the logical name for a listed ID, alias, or unambiguous normalized ID.
    #[must_use]
    pub fn canonical_name(&self, provider: &str, model: &str) -> Option<&str> {
        Some(&self.lookup(provider, model)?.canonical_name)
    }

    /// Resolves the wire profile for a selected upstream and model.
    ///
    /// `provider` is the models.dev provider ID for the destination, such as
    /// `google` for Gemini or `openrouter` for `OpenRouter`. `model` is the ID sent
    /// upstream. Returns `None` when [`Self::lookup`] finds no match.
    ///
    /// The profile starts with [`ModelCapabilities::for_protocol`]. A reported
    /// `temperature` flag configures the codec's sampling controls, including
    /// `top_p` and `top_k` where applicable. A reported output ceiling applies
    /// to explicit and synthesized budgets unless the model is equivalent.
    /// Recognized reasoning effort labels configure the supported effort levels.
    /// A `custom:<wire-label>` entry preserves that model's exact spelling. A
    /// suffix with a known portable meaning supplies that shared level. Other
    /// suffixes, including `disabled`, are model-only modes forwarded when
    /// explicitly requested.
    #[must_use]
    pub fn model_capabilities(
        &self,
        provider: &str,
        model: &str,
        protocol: Protocol,
    ) -> Option<ModelCapabilities> {
        Some(self.lookup(provider, model)?.capabilities(protocol))
    }

    /// Resolves a destination profile with the client's original model identity.
    ///
    /// Each pair is a models.dev provider ID and a wire model ID. Resolve both
    /// against this snapshot so aliases of one model keep their sampling and
    /// output settings. The destination's advertised reasoning efforts always apply.
    /// Missing metadata leaves the protocol defaults in place. Without a catalog
    /// match, only an unchanged provider and nonempty model ID establish identity.
    #[must_use]
    pub fn model_capabilities_for_route(
        &self,
        source: (&str, &str),
        destination: (&str, &str),
        protocol: Protocol,
    ) -> ModelCapabilities {
        let target = self.lookup(destination.0, destination.1);
        let mut profile = target.map_or_else(
            || ModelCapabilities::for_protocol(protocol),
            |target| target.capabilities(protocol),
        );
        profile.model_match = match (self.canonical_name(source.0, source.1), target) {
            (Some(name), Some(target)) if name == target.canonical_name => ModelMatch::Equivalent,
            (Some(_), Some(_)) => ModelMatch::Different,
            _ if source == destination && !source.0.is_empty() && !source.1.trim().is_empty() => {
                ModelMatch::Equivalent
            }
            _ => ModelMatch::Unknown,
        };
        profile
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mpx_model::ReasoningEffort;

    #[test]
    fn canonical_names_identify_the_model_without_merging_provider_profiles() {
        let catalog = Catalog::from_models_dev_json(
            br#"{
            "anthropic":{"models":{
                "claude-opus-4-8":{"canonical_model_id":" ", "family":"claude-opus"},
                "claude-opus-4-7":{"family":"claude-opus"}
            }},
            "relay":{"models":{
                "opus":{"canonical_model_id":" anthropic/claude-opus-4-8 ", "temperature":false},
                "claude-opus-4-8":{},
                "anthropic/claude-opus-4-7":{}
            }}
        }"#,
        )
        .unwrap();
        for (provider, model) in [
            ("anthropic", "claude-opus-4-8"),
            ("anthropic", "anthropic/claude-opus-4.8-20261204"),
            ("relay", "opus"),
            ("relay", "anthropic/claude-opus-4-8"),
        ] {
            assert_eq!(
                catalog.canonical_name(provider, model),
                Some("anthropic/claude-opus-4-8")
            );
        }
        assert_eq!(
            catalog.canonical_name("relay", "claude-opus-4-8"),
            Some("relay/claude-opus-4-8")
        );
        assert_eq!(
            catalog.canonical_name("relay", "anthropic/claude-opus-4-7"),
            Some("anthropic/claude-opus-4-7")
        );
        let route = |from| {
            catalog.model_capabilities_for_route(from, ("relay", "opus"), Protocol::Messages)
        };
        let equivalent = route(("anthropic", "claude-opus-4.8"));
        assert_eq!(equivalent.model_match, ModelMatch::Equivalent);
        assert!(!equivalent.sampling);
        assert_eq!(
            route(("anthropic", "claude-opus-4-7")).model_match,
            ModelMatch::Different
        );
        assert_eq!(route(("relay", "missing")).model_match, ModelMatch::Unknown);
        assert_eq!(
            route(("anthropic", "opus")).model_match,
            ModelMatch::Unknown
        );
        assert_eq!(catalog.canonical_name("relay", "missing"), None);
        for (provider, expected) in [
            ("relay", ModelMatch::Equivalent),
            ("anthropic", ModelMatch::Unknown),
        ] {
            let profile = catalog.model_capabilities_for_route(
                (provider, "missing"),
                ("relay", "missing"),
                Protocol::Messages,
            );
            assert_eq!(profile.model_match, expected);
        }
    }

    #[test]
    fn preserves_namespaces_and_prefers_listed_ids_to_aliases() {
        let catalog = Catalog::from_models_dev_json(br#"{
            "relay": {"models": {
                "maker-a/model-x": {"limit": {"output": 8192}},
                "maker-b/model-x": {"canonical_model_id": "maker-a/model-x", "limit": {"output": 32768}}
            }},
            "openai": {"models": {
                "model-1.2-base": {"canonical_model_id": "openai/model-1.2-base", "temperature": false,
                    "reasoning_options": [{"type": "effort", "values": ["max"]}]}
            }}
        }"#).unwrap();
        let model = catalog.lookup("relay", "maker-a/model-x").unwrap();
        assert_eq!(model.max_output_tokens, Some(8192));
        assert!(catalog.lookup("relay", "model-x").is_none());

        let model = catalog.lookup("openai", "openai/model-1.2-base").unwrap();
        assert_eq!(model.sampling, Some(false));
        assert!(model.reasoning_efforts.contains(ReasoningEffort::Max));
        assert_eq!(
            catalog.lookup("openai", "model-1-2-base-2026-12-04"),
            Some(model)
        );
        assert!(catalog.lookup("relay", "model-1.2-base").is_none());
        assert!(catalog.lookup("openai", "model-1.9-base").is_none());
        assert_eq!(
            catalog.lookup("openai", "tenant-model-1.2-base"),
            Some(model)
        );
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
        assert_eq!(catalog.canonical_name("relay", "maker/model"), None);
        assert!(
            catalog
                .lookup("relay", "maker/model-1.2-2026-12-04")
                .is_none()
        );
    }

    #[test]
    fn resolves_delimited_variants_to_the_longest_unambiguous_listing() {
        let catalog = Catalog::from_models_dev_json(
            br#"{
            "relay": {"models": {
                "model-1": {},
                "model-1-mini": {},
                "model-1.2": {},
                "model-1-2": {}
            }}
        }"#,
        )
        .unwrap();
        assert_eq!(
            catalog
                .lookup("relay", "route-tenant-model-1-mini-serving-node")
                .map(|m| m.listed_id.as_str()),
            Some("model-1-mini")
        );
        assert_eq!(
            catalog
                .lookup("relay", "ft:tenant:model-1:customer")
                .map(|m| m.listed_id.as_str()),
            Some("model-1")
        );
        assert!(catalog.lookup("relay", "route/model-1-2-serving").is_none());
        assert!(catalog.lookup("relay", "model-1-somethingelse").is_some());
        assert!(catalog.lookup("relay", "model-1-something-else").is_some());
        assert!(catalog.lookup("relay", "model-1-mini-2026-99-99").is_none());
        assert!(catalog.lookup("relay", "model-10-serving").is_none());
    }

    #[test]
    fn openrouter_short_names_require_one_longest_listing_and_respect_explicit_vendors() {
        let catalog = Catalog::from_models_dev_json(
            br#"{"openrouter":{"models":{
                "a/model-1": {},
                "a/model-1-mini": {},
                "b/model-1-mini": {},
                "a/model-1-mini-pro": {},
                "a/other-1": {}
            }}}"#,
        )
        .unwrap();
        let lookup = |id| {
            catalog
                .lookup("openrouter", id)
                .map(|m| m.listed_id.as_str())
        };
        assert_eq!(lookup("MODEL-1-suffix"), Some("a/model-1"));
        assert_eq!(lookup("team-model-1-mini-pro"), Some("a/model-1-mini-pro"));
        assert_eq!(lookup("a/model-1-mini-suffix"), Some("a/model-1-mini"));
        assert_eq!(lookup("b/model-1-mini-suffix"), Some("b/model-1-mini"));
        for name in [
            "model-1-mini",
            "team-model-1-mini-suffix",
            "model-1-other-1",
            "unknown/model-1-suffix",
            "model-10-suffix",
            "model-1suffix",
            "prefixmodel-1",
        ] {
            assert_eq!(lookup(name), None, "{name}");
        }
    }

    #[test]
    fn malformed_records_leave_other_metadata_available() {
        let catalog = Catalog::from_models_dev_json(
            r#"{
            "google": {"models": {
                "gemini-4-neon": {"temperature": true, "limit": {"output": "unknown"}},
                "broken": false
            }},
            "": {"models": {"ghost": {"temperature": false}}},
            "  ": {"models": {"spaced": {"temperature": false}}},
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
        assert!(catalog.lookup("", "ghost").is_none());
        assert!(catalog.lookup("  ", "spaced").is_none());
    }

    #[test]
    fn effort_metadata_preserves_absence_recognized_and_custom_levels() {
        use ReasoningEffort::{High, Low, Off};

        let catalog = Catalog::from_models_dev_json(
            br#"{"vendor":{"models":{
            "missing": {},
            "other": {"reasoning_options":[{"type":"budget","values":[10]}]},
            "invalid": {"reasoning_options":[{"type":"effort","values":[null,1]}]},
            "empty": {"reasoning_options":[{"type":"effort","values":[]}]},
            "unknown": {"reasoning_options":[{"type":"effort","values":["future"]}]},
            "mixed": {"reasoning_options":[
                {"type":"effort","values":["light","future"]},
                {"type":"EFFORT","values":[null,"high"]}
            ]},
            "custom": {"reasoning_options":[
                {"type":"effort","values":["custom:disabled","CUSTOM:light"]}
            ]},
            "spelling": {"reasoning_options":[{"type":"effort","values":["low","custom:LOW"]}]},
            "gpt-6.3-astra": {
                "canonical_model_id":"openai/gpt-6.3-astra",
                "reasoning_options":[{"type":"effort","values":["low","high"]}]
            },
            "gpt-6.3-astra-disabled": {
                "canonical_model_id":"openai/gpt-6.3-astra",
                "reasoning_options":[{"type":"effort","values":["low","custom:DISABLED"]}]
            },
            "sibling": {
                "canonical_model_id":"openai/gpt-6.2-sol",
                "reasoning_options":[{"type":"effort","values":["low"]}]
            }
        }}}"#,
        )
        .unwrap();
        let profile = |model| {
            catalog
                .model_capabilities("vendor", model, Protocol::Responses)
                .unwrap()
        };
        for model in ["missing", "other", "invalid"] {
            assert!(!profile(model).reasoning_efforts.is_advertised(), "{model}");
        }
        for model in ["empty", "unknown"] {
            let efforts = profile(model).reasoning_efforts;
            assert!(efforts.is_advertised(), "{model}");
            assert!(!efforts.contains(Low), "{model}");
        }
        let mixed = profile("mixed").reasoning_efforts;
        assert!(mixed.contains(Low) && mixed.contains(High));
        assert!(!mixed.contains(ReasoningEffort::Medium));

        let custom = profile("custom").reasoning_efforts;
        assert_eq!(custom.label_for(Low), Some("light"));
        assert_eq!(custom.meaning("light"), Some(Low));
        assert_eq!(custom.meaning(" DISABLED "), None);
        assert_eq!(custom.wire_label("DISABLED"), Some("disabled"));
        assert_eq!(
            profile("spelling").reasoning_efforts.label_for(Low),
            Some("LOW")
        );

        let patched = profile("gpt-6.3-astra").reasoning_efforts;
        assert!(patched.contains(Low) && patched.contains(High));
        assert!(!patched.contains(Off));
        assert_eq!(patched.wire_label("disabled"), Some("disabled"));

        let listed_disabled = profile("gpt-6.3-astra-disabled").reasoning_efforts;
        assert_eq!(listed_disabled.wire_label("disabled"), Some("DISABLED"));

        assert_eq!(
            profile("sibling").reasoning_efforts.wire_label("disabled"),
            None
        );
    }

    #[test]
    fn catalog_limits_are_distinct_from_protocol_defaults() {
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
        assert_eq!(small.default_max_output_tokens, 64_000);
        assert_eq!(small.max_output_tokens, Some(1024));
        assert!(!small.sampling);
        assert!(small.reasoning_efforts.contains(ReasoningEffort::XHigh));
        assert!(small.reasoning_efforts.contains(ReasoningEffort::Low));

        let large = catalog
            .model_capabilities("anthropic", "large", Protocol::Messages)
            .unwrap();
        assert_eq!(large.default_max_output_tokens, 64_000);
        assert_eq!(large.max_output_tokens, Some(128_000));
        assert!(
            catalog
                .model_capabilities("openai", "small", Protocol::Messages)
                .is_none()
        );
    }
}
