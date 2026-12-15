use std::collections::BTreeMap;

use mpx_model::{CacheWriteHint, Protocol, Usage};

use crate::Catalog;

mod models_dev;

const RATE_SCALE: u64 = 1_000_000;
const OPENAI_DEFAULT_WRITE_SECONDS: u64 = 1800;
const OPENAI_EXTENDED_WRITE_SECONDS: u64 = 43200;

type Rates = BTreeMap<RateBucket, u64>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum RateBucket {
    Input,
    Output,
    CacheRead,
    CacheWrite,
    CacheWriteLifetime(u64),
}

impl RateBucket {
    fn key(self) -> String {
        match self {
            Self::Input => "input".to_owned(),
            Self::Output => "output".to_owned(),
            Self::CacheRead => "cache_read".to_owned(),
            Self::CacheWrite => "cache_write".to_owned(),
            Self::CacheWriteLifetime(seconds) => format!("cache_write_{seconds}s"),
        }
    }
}

/// Validated list rates from the models.dev feed.
#[derive(Debug, Default)]
pub struct Pricing {
    source: String,
    providers: BTreeMap<String, BTreeMap<String, ModelRates>>,
    catalog: Catalog,
}

#[derive(Debug)]
struct ModelRates {
    standard: Tariff,
    modes: BTreeMap<String, ModeTariff>,
}

#[derive(Debug)]
struct ModeTariff {
    current: Tariff,
    scheduled: BTreeMap<u64, Tariff>,
}

#[derive(Debug)]
struct Tariff {
    base: Rates,
    context: BTreeMap<u64, Rates>,
    max_prompt: Option<u64>,
}

impl Tariff {
    fn rates(&self, prompt: u128, prompt_complete: bool) -> Option<&Rates> {
        let outside_base_limit = self
            .max_prompt
            .is_some_and(|max| !prompt_complete || prompt > u128::from(max));
        let context_uncertain = !prompt_complete
            && self
                .context
                .last_key_value()
                .is_some_and(|(&threshold, _)| prompt <= u128::from(threshold));
        if outside_base_limit || context_uncertain {
            return None;
        }
        let tier = self
            .context
            .iter()
            .rev()
            .find(|&(&threshold, _)| prompt > u128::from(threshold));
        Some(tier.map_or(&self.base, |(_, rates)| rates))
    }
}

/// Error decoding or validating token rates in the models.dev feed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum PricingError {
    /// A pricing field could not be decoded.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    /// A required provider, rate, or rate tier was missing or invalid.
    #[error("{0}")]
    Invalid(String),
}

/// Usage and provider details used to estimate the cost of one generation.
#[derive(Debug, Clone, Copy)]
pub struct PriceRequest<'a> {
    /// Provider ID serving the request, such as `openai` or `google`.
    pub provider: &'a str,
    /// Wire protocol used by the selected provider.
    pub protocol: Protocol,
    /// Model ID reported by the provider, or the requested ID if unreported.
    pub model: &'a str,
    /// Start time in nanoseconds since the Unix epoch.
    pub started_at: u64,
    /// Token usage reported by the provider.
    pub usage: &'a Usage,
    /// Processing tier or speed reported by the provider.
    pub reported_tier: Option<&'a str>,
    /// Processing tier or speed sent to the provider.
    pub sent_tier: Option<&'a str>,
    /// Cache lifetime evidence from the outbound request.
    pub cache_write_hint: CacheWriteHint,
}

/// Estimated generation cost and the rates applied to its reported usage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CostEstimate {
    /// Estimated cost in USD nanodollars.
    pub units: u64,
    /// Whether some usage could not be priced.
    pub partial: bool,
    /// Serving provider whose listing supplied the tariff.
    pub provider: String,
    /// Model ID matched in the pricing catalog.
    pub model: String,
    /// Fingerprint of the catalog used for estimation.
    pub source: String,
    /// Rates in microdollars per million tokens by bucket.
    pub rates: BTreeMap<String, u64>,
    /// Token quantities charged at the selected rates.
    pub applied: Vec<AppliedRate>,
}

/// Token quantity charged at one catalog rate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppliedRate {
    /// Key in [`CostEstimate::rates`].
    pub bucket: String,
    /// Number of tokens charged at that rate.
    pub tokens: u64,
    /// Whether the cache lifetime came from the outbound request.
    pub inferred_lifetime: bool,
}

impl Pricing {
    /// Returns the fingerprint of the catalog used for pricing.
    #[must_use]
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Whether this provider has at least one priced model.
    #[must_use]
    pub fn has_provider(&self, provider: &str) -> bool {
        self.providers.contains_key(provider)
    }

    /// Estimates cost from reported usage and the serving provider's tariff.
    ///
    /// Uses the same listing as [`Catalog::lookup`]. An unpriced, unknown or
    /// ambiguous listing yields `None`, even if another provider sells the model.
    #[must_use]
    pub fn estimate(&self, input: PriceRequest<'_>) -> Option<CostEstimate> {
        let (provider, model) = self.catalog.resolve(input.provider, input.model)?;
        let tariffs = self.providers.get(provider)?.get(&model.listed_id)?;
        let usage = input.usage;
        let prompt = u128::from(usage.reported_prompt_tokens().unwrap_or(0));
        // Messages reports uncached input, reads and writes independently.
        // The other token protocols normalize a reported whole-prompt count.
        let prompt_complete = usage.input_tokens.is_some()
            && (input.protocol != Protocol::Messages
                || (usage.cached_input_tokens.is_some() && !usage.cache_writes.is_empty()));
        let tier = effective_tier(input, provider)?;
        let tariff = tariffs.tariff(tier, input.started_at)?;
        let rates = tariff.rates(prompt, prompt_complete)?;
        let token_buckets = [
            (RateBucket::Input, usage.input_tokens),
            (RateBucket::Output, usage.output_tokens),
            (RateBucket::CacheRead, Some(usage.cached_input())),
        ]
        .into_iter()
        .map(|(bucket, tokens)| (tokens, rates.get_key_value(&bucket), false));
        let writes = &usage.cache_writes;
        let lifetime_hint = input.cache_write_hint.inferred_lifetime(writes);
        let write_buckets = writes.iter().map(|write| {
            let lifetime = write.lifetime_seconds.or(lifetime_hint);
            let inferred = write.lifetime_seconds.is_none() && lifetime_hint.is_some();
            (
                Some(write.tokens),
                cache_write_rate(rates, lifetime),
                inferred,
            )
        });
        let mut total = 0_u128;
        let mut partial = false;
        let mut applied = Vec::new();
        for (tokens, priced, inferred) in token_buckets.chain(write_buckets) {
            if tokens == Some(0) {
                continue;
            }
            let Some((tokens, (&bucket, &rate))) = tokens.zip(priced) else {
                partial = true;
                continue;
            };
            total = total.checked_add(u128::from(tokens) * u128::from(rate))?;
            applied.push(AppliedRate {
                bucket: bucket.key(),
                tokens,
                inferred_lifetime: inferred && matches!(bucket, RateBucket::CacheWriteLifetime(_)),
            });
        }
        if partial && applied.is_empty() {
            return None;
        }
        // A micro-dollar per million tokens is one thousandth of a nano-dollar per token.
        let units = u64::try_from(total.checked_add(500)? / 1_000).ok()?;
        Some(CostEstimate {
            units,
            partial,
            provider: provider.to_owned(),
            model: model.listed_id.clone(),
            source: self.source.clone(),
            rates: rates
                .iter()
                .map(|(&bucket, &rate)| (bucket.key(), rate))
                .collect(),
            applied,
        })
    }
}

fn cache_write_rate(rates: &Rates, lifetime: Option<u64>) -> Option<(&RateBucket, &u64)> {
    let Some(lifetime) = lifetime else {
        return rates
            .iter()
            .filter(|&(&bucket, _)| {
                matches!(
                    bucket,
                    RateBucket::CacheWrite | RateBucket::CacheWriteLifetime(_)
                )
            })
            .min_by_key(|&(&bucket, &rate)| (rate, bucket));
    };
    let closest = rates
        .iter()
        .filter_map(|entry| match *entry.0 {
            RateBucket::CacheWriteLifetime(seconds) => {
                Some(((lifetime.abs_diff(seconds), seconds), entry))
            }
            _ => None,
        })
        .min_by_key(|&(distance, _)| distance)
        .map(|(_, entry)| entry);
    closest.or_else(|| rates.get_key_value(&RateBucket::CacheWrite))
}

impl ModelRates {
    fn tariff(&self, tier: &str, started_at: u64) -> Option<&Tariff> {
        if matches!(tier, "default" | "standard") {
            return Some(&self.standard);
        }
        let mode = self.modes.get(tier)?;
        Some(
            mode.scheduled
                .range(..=started_at)
                .next_back()
                .map_or(&mode.current, |(_, tariff)| tariff),
        )
    }
}

fn effective_tier<'a>(input: PriceRequest<'a>, maker: &str) -> Option<&'a str> {
    let tier = match (input.reported_tier, input.sent_tier) {
        (Some(tier), _) if tier != "auto" => tier,
        (None, None) => "standard",
        (_, Some(tier))
            if tier != "auto"
                && matches!(
                    (maker, input.protocol),
                    ("openai", Protocol::Responses | Protocol::ChatCompletions)
                        | ("anthropic", Protocol::Messages)
                ) =>
        {
            tier
        }
        _ => return None,
    };
    Some(match (maker, tier) {
        ("anthropic", "standard_only") => "standard",
        _ => mode_alias(maker, tier).unwrap_or(tier),
    })
}

fn mode_alias(maker: &str, tier: &str) -> Option<&'static str> {
    match (maker, tier) {
        ("openai", "fast") => Some("priority"),
        _ => None,
    }
}

fn invalid(message: impl Into<String>) -> PricingError {
    PricingError::Invalid(message.into())
}

fn validate_id(id: &str) -> Result<(), PricingError> {
    if id.is_empty() || id.chars().any(char::is_whitespace) {
        return Err(invalid(
            "pricing identifiers must be nonempty and contain no whitespace",
        ));
    }
    Ok(())
}

fn amount(value: &str) -> Result<u64, PricingError> {
    let (whole, fraction) = value.split_once('.').unwrap_or((value, ""));
    let invalid_amount = || {
        invalid(format!(
            "invalid USD rate {value:?}, expected up to six decimal places"
        ))
    };
    if whole.is_empty()
        || fraction.len() > 6
        || !whole
            .bytes()
            .chain(fraction.bytes())
            .all(|byte| byte.is_ascii_digit())
    {
        return Err(invalid_amount());
    }
    let whole: u64 = whole.parse().map_err(|_| invalid_amount())?;
    let decimal = fraction
        .bytes()
        .fold(0_u64, |n, digit| n * 10 + u64::from(digit - b'0'));
    let fraction = decimal * [1_000_000, 100_000, 10_000, 1_000, 100, 10, 1][fraction.len()];
    whole
        .checked_mul(RATE_SCALE)
        .and_then(|whole| whole.checked_add(fraction))
        .ok_or_else(invalid_amount)
}

#[cfg(test)]
mod tests;
