use std::{collections::BTreeMap, fmt::Write as _};

use mpx_protocol::Protocol;
use serde::Deserialize;
use serde_json::{Number, Value};
use sha2::{Digest as _, Sha256};

use super::{
    ModeTariff, ModelRates, OPENAI_DEFAULT_WRITE_SECONDS, OPENAI_EXTENDED_WRITE_SECONDS, Pricing,
    PricingError, RateBucket, Rates, Tariff, amount, invalid, mode_alias, validate_id,
};

// 2027-03-01 00:00 Pacific, when OpenAI's announced Ultrafast rate changes.
pub(super) const ULTRAFAST_RATE_CHANGE: u64 = 1_803_888_000_000_000_000;

struct ModeRule {
    tier: &'static str,
    multiplier: u64,
    scheduled: &'static [(u64, u64)],
}

// OpenAI documents these as multiples of Standard at the same context length.
// See developers.openai.com/api/docs/models/gpt-6.2-sol and gpt-6.2-astra.
const GPT_6_2_MODES: &[ModeRule] = &[
    ModeRule {
        tier: "priority",
        multiplier: 2,
        scheduled: &[],
    },
    ModeRule {
        tier: "ultrafast",
        multiplier: 3,
        scheduled: &[(ULTRAFAST_RATE_CHANGE, 6)],
    },
];

fn documented_modes(maker: &str, model: &str) -> &'static [ModeRule] {
    match (maker, model) {
        ("openai", "gpt-6.2-sol" | "gpt-6.2-astra") => GPT_6_2_MODES,
        _ => &[],
    }
}

#[derive(Deserialize)]
struct Provider {
    models: BTreeMap<String, Model>,
}

#[derive(Deserialize)]
struct Model {
    cost: Option<Cost>,
    canonical_model_id: Option<String>,
    #[serde(default)]
    experimental: Experimental,
}

#[derive(Deserialize)]
struct Cost {
    #[serde(flatten)]
    rates: TokenRates,
    #[serde(default)]
    tiers: Vec<ContextCost>,
}

#[derive(Deserialize)]
struct TokenRates {
    input: Option<Number>,
    output: Option<Number>,
    cache_read: Option<Number>,
    cache_write: Option<Number>,
    cache_write_1h: Option<Number>,
    cache_write_12h: Option<Number>,
}

#[derive(Deserialize)]
struct ContextCost {
    tier: ContextThreshold,
    #[serde(flatten)]
    rates: TokenRates,
}

#[derive(Deserialize)]
struct ContextThreshold {
    #[serde(rename = "type")]
    kind: String,
    size: Option<u64>,
}

#[derive(Default, Deserialize)]
struct Experimental {
    #[serde(default)]
    modes: BTreeMap<String, Mode>,
}

#[derive(Deserialize)]
struct Mode {
    cost: Option<Cost>,
    provider: Option<ModeProvider>,
}

#[derive(Deserialize)]
struct ModeProvider {
    body: Option<ModeBody>,
}

#[derive(Deserialize)]
struct ModeBody {
    service_tier: Option<String>,
    speed: Option<String>,
}

#[derive(Clone, Copy)]
enum WritePricing {
    Anthropic,
    OpenAi { extended: bool },
    Generic,
}

impl Pricing {
    pub(crate) fn from_models_dev(
        document: &BTreeMap<String, Value>,
        bytes: &[u8],
    ) -> Result<Self, PricingError> {
        let mut source = String::from("models.dev@sha256:");
        for byte in Sha256::digest(bytes) {
            write!(source, "{byte:02x}").expect("writing to a string cannot fail");
        }
        let mut pricing = Self {
            source,
            ..Self::default()
        };
        for key in ["anthropic", "openai", "google"] {
            let entry = document
                .get(key)
                .filter(|value| !value.is_null())
                .ok_or_else(|| invalid(format!("models.dev catalog has no {key} provider")))?;
            let models = Provider::deserialize(entry)?.rates(key)?;
            if models.is_empty() {
                return Err(invalid(format!(
                    "models.dev catalog has no {key} token prices"
                )));
            }
            pricing.providers.insert(key.to_owned(), models);
        }
        if let Some(openrouter) = document.get("openrouter").filter(|value| !value.is_null()) {
            pricing.openrouter = Provider::deserialize(openrouter)?.rates("openrouter")?;
        }
        Ok(pricing)
    }
}

impl Provider {
    fn rates(self, maker: &str) -> Result<BTreeMap<String, ModelRates>, PricingError> {
        let mut catalog = BTreeMap::new();
        for (id, entry) in self.models {
            let canonical = entry
                .canonical_model_id
                .as_deref()
                .and_then(|name| name.strip_prefix("openai/"))
                .unwrap_or(&id);
            let write_pricing = match maker {
                "anthropic" => WritePricing::Anthropic,
                "openai" => WritePricing::OpenAi {
                    extended: Protocol::Responses.supports_cache_breakpoints(),
                },
                _ => WritePricing::Generic,
            };
            let Some(standard) = entry
                .cost
                .map(|cost| cost.tariff(write_pricing))
                .transpose()?
                .flatten()
            else {
                continue;
            };
            validate_id(&id)?;
            let mut modes = BTreeMap::new();
            for mode in entry.experimental.modes.into_values() {
                let Some(body) = mode.provider.and_then(|provider| provider.body) else {
                    continue;
                };
                let Some(tier) = body.service_tier.or(body.speed) else {
                    continue;
                };
                if let Some(tariff) = mode
                    .cost
                    .map(|cost| cost.tariff(write_pricing))
                    .transpose()?
                    .flatten()
                {
                    modes.insert(
                        mode_alias(maker, &tier).map_or(tier, str::to_owned),
                        ModeTariff {
                            current: tariff,
                            scheduled: BTreeMap::new(),
                        },
                    );
                }
            }
            for rule in documented_modes(maker, canonical) {
                let mut current = standard.scaled(rule.multiplier)?;
                if let Some(mode) = modes.get_mut(rule.tier) {
                    current.base.append(&mut mode.current.base);
                    current.context.append(&mut mode.current.context);
                }
                let scheduled = rule
                    .scheduled
                    .iter()
                    .map(|&(date, multiplier)| Ok((date, standard.scaled(multiplier)?)))
                    .collect::<Result<_, PricingError>>()?;
                modes.insert(rule.tier.into(), ModeTariff { current, scheduled });
            }
            if let Some((&threshold, _)) = standard.context.first_key_value() {
                for mode in modes
                    .values_mut()
                    .filter(|mode| mode.current.context.is_empty())
                {
                    mode.current.max_prompt = Some(threshold);
                }
            }
            catalog.insert(id, ModelRates { standard, modes });
        }
        Ok(catalog)
    }
}

impl Tariff {
    fn scaled(&self, multiplier: u64) -> Result<Self, PricingError> {
        let scale = |rates: &Rates| -> Result<Rates, PricingError> {
            rates
                .iter()
                .map(|(&bucket, &rate)| Ok((bucket, scale_rate(rate, multiplier, 1)?)))
                .collect()
        };
        Ok(Self {
            base: scale(&self.base)?,
            context: self
                .context
                .iter()
                .map(|(&threshold, rates)| Ok((threshold, scale(rates)?)))
                .collect::<Result<_, PricingError>>()?,
            max_prompt: self.max_prompt,
        })
    }
}

impl Cost {
    fn tariff(self, writes: WritePricing) -> Result<Option<Tariff>, PricingError> {
        if self.rates.input.is_none() || self.rates.output.is_none() {
            return Ok(None);
        }
        let base = self.rates.overlay(Rates::new(), writes)?;
        let mut context = BTreeMap::new();
        for tier in self.tiers {
            if tier.tier.kind == "context"
                && let Some(size) = tier.tier.size.filter(|size| *size > 0)
            {
                context.insert(size, tier.rates.overlay(base.clone(), writes)?);
            }
        }
        Ok(Some(Tariff {
            base,
            context,
            max_prompt: None,
        }))
    }
}

impl TokenRates {
    fn overlay(self, mut rates: Rates, writes: WritePricing) -> Result<Rates, PricingError> {
        let write_bucket = match writes {
            WritePricing::Anthropic => RateBucket::CacheWriteLifetime(300),
            WritePricing::OpenAi { .. } => {
                RateBucket::CacheWriteLifetime(OPENAI_DEFAULT_WRITE_SECONDS)
            }
            WritePricing::Generic => RateBucket::CacheWrite,
        };
        for (bucket, value) in [
            (RateBucket::Input, self.input),
            (RateBucket::Output, self.output),
            (RateBucket::CacheRead, self.cache_read),
            (write_bucket, self.cache_write),
        ] {
            if let Some(value) = value {
                rates.insert(bucket, amount(&value.to_string())?);
            }
        }
        let (lifetime, explicit, multiplier, divisor) = match writes {
            WritePricing::Anthropic => (3600, self.cache_write_1h, 2, 1),
            WritePricing::OpenAi { extended } if extended || self.cache_write_12h.is_some() => {
                (OPENAI_EXTENDED_WRITE_SECONDS, self.cache_write_12h, 5, 2)
            }
            _ => return Ok(rates),
        };
        let rate = if let Some(rate) = explicit {
            Some(amount(&rate.to_string())?)
        } else if matches!(writes, WritePricing::Anthropic) || rates.contains_key(&write_bucket) {
            Some(scale_rate(rates[&RateBucket::Input], multiplier, divisor)?)
        } else {
            None
        };
        if let Some(rate) = rate {
            rates.insert(RateBucket::CacheWriteLifetime(lifetime), rate);
        }
        Ok(rates)
    }
}

fn scale_rate(rate: u64, multiplier: u64, divisor: u64) -> Result<u64, PricingError> {
    let product = u128::from(rate) * u128::from(multiplier);
    u64::try_from((product + u128::from(divisor / 2)) / u128::from(divisor))
        .map_err(|_| invalid("derived rate overflow"))
}
