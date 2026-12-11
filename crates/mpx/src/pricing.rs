use std::{cmp::Ordering, collections::BTreeMap};

use http::{StatusCode, Uri};
use mpx_protocol::{Operation, Protocol};
use mpx_tower::BoxError;
use mpx_store::{AppliedRate, AttemptCost, AttemptLog, Bundle, CostSummary, Outcome};
use sha2::{Digest as _, Sha256};

use crate::{hex_bytes, invalid};

mod cache;
pub(crate) use cache::{load, refresh};

const RATE_SCALE: u64 = 1_000_000;
const OPENAI_DEFAULT_WRITE_SECONDS: u64 = 1800;
const OPENAI_EXTENDED_WRITE_SECONDS: u64 = 43200;

type Rates = BTreeMap<RateBucket, u64>;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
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

#[derive(Default)]
pub(crate) struct Pricing {
    source: String,
    providers: BTreeMap<String, BTreeMap<String, ModelRates>>,
    openrouter: BTreeMap<String, ModelRates>,
}

struct ModelRates {
    standard: Tariff,
    modes: BTreeMap<String, ModeTariff>,
}

struct ModeTariff {
    current: Tariff,
    scheduled: BTreeMap<u64, Tariff>,
}

struct Tariff {
    base: Rates,
    context: BTreeMap<u64, Rates>,
    max_prompt: Option<u64>,
}

struct ResolvedRate<'a> {
    model: &'a str,
    maker: &'a str,
    tariffs: &'a ModelRates,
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

impl Pricing {
    fn new(source: String) -> Self {
        Self {
            source,
            ..Self::default()
        }
    }

    pub(crate) fn price_bundle(&self, bundle: &mut Bundle) {
        let mut total = CostSummary::default();
        for attempt in &mut bundle.attempts {
            if attempt.event.operation.as_deref() == Some(Operation::Generate.as_str()) {
                let summary = self.price_attempt(attempt);
                total.add(&summary);
                attempt.event.cost = Some(summary);
            }
        }
        bundle.request.event.cost = (total != CostSummary::default()).then_some(total);
    }

    fn price_attempt(&self, attempt: &mut AttemptLog) -> CostSummary {
        if attempt
            .event
            .http
            .status
            .and_then(|status| StatusCode::from_u16(status).ok())
            .is_some_and(|status| status.is_client_error())
        {
            attempt.estimate = None;
            return CostSummary {
                units: Some(0),
                source: Some(mpx_store::CostSource::Estimated),
                complete: 1,
                ..CostSummary::default()
            };
        }
        attempt.estimate = self.estimate(attempt);
        let Some(estimate) = &attempt.estimate else {
            return CostSummary {
                unavailable: 1,
                ..CostSummary::default()
            };
        };
        let complete = attempt.event.outcome == Outcome::Complete
            && !attempt.usage_incomplete
            && !estimate.partial;
        CostSummary {
            units: Some(u128::from(estimate.units)),
            source: Some(mpx_store::CostSource::Estimated),
            complete: u64::from(complete),
            partial: u64::from(!complete),
            unavailable: 0,
        }
    }

    fn estimate(&self, attempt: &AttemptLog) -> Option<AttemptCost> {
        let event = &attempt.event;
        let provider = event.provider.as_deref()?;
        let provider = if event
            .http
            .url
            .as_deref()
            .and_then(|url| url.parse::<Uri>().ok())
            .is_some_and(|uri| {
                uri.host()
                    .is_some_and(|host| host.eq_ignore_ascii_case("openrouter.ai"))
            }) {
            "openrouter"
        } else {
            provider
        };
        let protocol = event.protocol.as_deref()?.parse().ok()?;
        let model = event.response_model.as_deref().or(event.model.as_deref())?;
        let resolved = self.resolve(provider, model)?;
        let usage = &event.usage;
        let prompt = u128::from(usage.reported_prompt_tokens().unwrap_or(0));
        // Messages reports uncached input, reads and writes independently.
        // The other token protocols normalize a reported whole-prompt count.
        let prompt_complete = usage.input_tokens.is_some()
            && (protocol != Protocol::Messages
                || (usage.cached_input_tokens.is_some() && !usage.cache_writes.is_empty()));
        let tier = effective_tier(attempt, protocol, resolved.maker)?;
        let tariff = resolved.tariffs.tariff(tier, event.started_at)?;
        let rates = tariff.rates(prompt, prompt_complete)?;
        let token_buckets = [
            (RateBucket::Input, usage.input_tokens),
            (RateBucket::Output, usage.output_tokens),
            (RateBucket::CacheRead, Some(usage.cached_input())),
        ]
        .into_iter()
        .map(|(bucket, tokens)| (tokens, rates.get_key_value(&bucket), false));
        let writes = &usage.cache_writes;
        let lifetime_hint = attempt.cache_write_hint.inferred_lifetime(writes);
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
        Some(AttemptCost {
            units,
            partial,
            model: resolved.model.to_owned(),
            source: self.source.clone(),
            rates: rates
                .iter()
                .map(|(&bucket, &rate)| (bucket.key(), rate))
                .collect(),
            applied,
        })
    }

    fn resolve(&self, provider: &str, model: &str) -> Option<ResolvedRate<'_>> {
        if provider == "openrouter" || model.starts_with("openrouter/") {
            return self.resolve_openrouter(model);
        }
        self.resolve_provider(provider, model)
            .or_else(|| self.resolve_openrouter(model))
    }

    fn resolve_provider(&self, provider: &str, model: &str) -> Option<ResolvedRate<'_>> {
        let name = model.rsplit('/').next().unwrap_or(model);
        let prefix = model.split_once('/').map_or("", |(prefix, _)| prefix);
        let maker = match prefix {
            "google" | "models" => "gemini",
            prefix => prefix,
        };
        let scoped = self.providers.contains_key(maker).then_some(maker);
        // Prefer catalog IDs and dated snapshots before considering substrings.
        for id in
            std::iter::once(name).chain(std::iter::once_with(|| snapshot_base(name)).flatten())
        {
            let lookup = |(maker, models)| lookup_rate(maker, models, id);
            if let Some(rate) = self
                .providers
                .get_key_value(scoped.unwrap_or(provider))
                .and_then(lookup)
            {
                return Some(rate);
            }
            if scoped.is_none() {
                let mut hits = self.providers.iter().filter_map(lookup);
                if let Some(first) = hits.next() {
                    return hits.next().is_none().then_some(first);
                }
            }
        }
        unique_max(
            self.providers
                .iter()
                .filter(|(maker, _)| scoped.is_none_or(|scope| scope == *maker))
                .flat_map(|(maker, models)| {
                    models.iter().filter_map(move |(id, tariffs)| {
                        name.contains(id).then_some((
                            (maker == provider, id.len()),
                            ResolvedRate {
                                model: id,
                                maker,
                                tariffs,
                            },
                        ))
                    })
                }),
        )
    }

    fn resolve_openrouter(&self, model: &str) -> Option<ResolvedRate<'_>> {
        let exact = self.openrouter.get_key_value(model);
        let model = model.strip_prefix("openrouter/").unwrap_or(model);
        let (qualifier, name) = model
            .rsplit_once('/')
            .map_or((None, model), |(qualifier, name)| (Some(qualifier), name));
        let exact = exact
            .or_else(|| self.openrouter.get_key_value(model))
            .or_else(|| self.openrouter.get_key_value(snapshot_base(model)?));
        let (id, tariffs) = exact.or_else(|| {
            unique_max(self.openrouter.iter().filter_map(|entry| {
                let (maker, catalog_name) = entry.0.rsplit_once('/')?;
                (qualifier.is_none_or(|qualifier| qualifier == maker)
                    && name.contains(catalog_name))
                .then_some((catalog_name.len(), entry))
            }))
        })?;
        Some(ResolvedRate {
            model: id,
            maker: "openrouter",
            tariffs,
        })
    }
}

/// Returns the highest-ranked candidate only if no other candidate shares its rank.
fn unique_max<K: Ord, T>(mut candidates: impl Iterator<Item = (K, T)>) -> Option<T> {
    let (mut best_rank, first) = candidates.next()?;
    let mut winner = Some(first);
    for (rank, candidate) in candidates {
        match rank.cmp(&best_rank) {
            Ordering::Greater => {
                best_rank = rank;
                winner = Some(candidate);
            }
            Ordering::Equal => winner = None,
            Ordering::Less => {}
        }
    }
    winner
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

fn lookup_rate<'a>(
    maker: &'a String,
    models: &'a BTreeMap<String, ModelRates>,
    id: &str,
) -> Option<ResolvedRate<'a>> {
    let (model, tariffs) = models.get_key_value(id)?;
    Some(ResolvedRate {
        model,
        maker,
        tariffs,
    })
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

fn effective_tier<'a>(attempt: &'a AttemptLog, protocol: Protocol, maker: &str) -> Option<&'a str> {
    let tier = match (
        attempt.event.service_tier.as_deref(),
        attempt.sent_tier.as_deref(),
    ) {
        (Some(tier), _) if tier != "auto" => tier,
        (None, None) => "standard",
        (_, Some(tier))
            if tier != "auto"
                && matches!(
                    (maker, protocol),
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

fn snapshot_base(model: &str) -> Option<&str> {
    [11, 9].into_iter().find_map(|length| {
        let (base, suffix) = model.split_at_checked(model.len().checked_sub(length)?)?;
        let date = suffix.strip_prefix(['-', '@', ':'])?;
        let (year, month, day) = if length == 11 {
            (date.get(..4)?, date.get(5..7)?, date.get(8..)?)
        } else {
            (date.get(..4)?, date.get(4..6)?, date.get(6..)?)
        };
        if length == 11 && (date.as_bytes()[4] != b'-' || date.as_bytes()[7] != b'-') {
            return None;
        }
        let year = year.parse().ok()?;
        let month = time::Month::try_from(month.parse::<u8>().ok()?).ok()?;
        time::Date::from_calendar_date(year, month, day.parse().ok()?).ok()?;
        Some(base)
    })
}

fn fingerprint(bytes: &[u8]) -> String {
    format!("sha256:{}", hex_bytes(&Sha256::digest(bytes)))
}

fn validate_id(id: &str) -> Result<(), BoxError> {
    if id.is_empty() || id.chars().any(char::is_whitespace) {
        return Err(invalid(
            "pricing identifiers must be nonempty and contain no whitespace",
        ));
    }
    Ok(())
}

fn amount(value: &str) -> Result<u64, BoxError> {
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
mod tests {
    use mpx_protocol::{CacheWrite, CacheWriteHint, Usage};

    use super::{cache::ULTRAFAST_RATE_CHANGE, *};

    const CATALOG: &[u8] = br#"{
        "openai": {"models": {
            "gpt-6.2-sol": {"cost": {
                "input": 2, "output": 10, "cache_read": 0.1, "cache_write": 2.5,
                "tiers": [{"tier": {"type": "context", "size": 272000},
                           "input": 4, "output": 15, "cache_read": 0.2, "cache_write": 5}]
            }, "experimental": {"modes": {"flex": {
                "provider": {"body": {"service_tier": "flex"}},
                "cost": {"input": 1, "output": 5}
            }}}},
            "gpt-6.2-sol-healthcare": {"cost": {"input": 4, "output": 10}},
            "gpt-5.6-sol": {"cost": {"input": 2, "output": 10, "cache_read": 0.1},
                "experimental": {"modes": {"flex": {
                    "provider": {"body": {"service_tier": "flex"}},
                    "cost": {"input": 1, "output": 5, "cache_read": 0.05}
                }, "fast": {
                    "provider": {"body": {"service_tier": "fast"}},
                    "cost": {"input": 3, "output": 15}
                }}}},
            "shared": {"cost": {"input": 1, "output": 2}}
        }},
        "anthropic": {"models": {
            "claude-opus-5-5": {"cost": {"input": 4, "output": 20, "cache_read": 0.2, "cache_write": 5},
                "experimental": {"modes": {"fast": {
                    "provider": {"body": {"speed": "fast"}},
                    "cost": {"input": 8, "output": 40, "cache_read": 0.4, "cache_write": 10}
                }}}},
            "shared": {"cost": {"input": 3, "output": 4}}
        }},
        "google": {"models": {
            "gemini": {"cost": {"input": 1, "output": 2}},
            "free": {"cost": {"input": 0, "output": 0}}
        }},
        "openrouter": {"models": {
            "deepseek/deepseek-v4.1-flash": {"cost": {"input": 0.0503, "output": 0.48, "cache_read": 0.018}},
            "deepseek/deepseek-v4.1-flash:free": {"cost": {"input": 0, "output": 0}},
            "openrouter/free": {"cost": {"input": 0, "output": 0}},
            "other/free": {"cost": {"input": 0.1, "output": 0.2}},
            "openai/gpt-6.2-sol": {"cost": {"input": 1, "output": 9, "cache_read": 0.05}}
        }}
    }"#;

    fn input(usage: &Usage, model: &str) -> AttemptLog {
        let start = ULTRAFAST_RATE_CHANGE - 1;
        AttemptLog {
            ordinal: 0,
            estimate: None,
            event: mpx_store::Event {
                started_at: start,
                observed_at: start + 1,
                duration_ns: 1,
                time_to_first_token_ns: None,
                time_per_output_token_ns: None,
                protocol: Some(Protocol::Responses.as_str().into()),
                operation: Some(Operation::Generate.as_str().into()),
                provider: Some("openai".into()),
                model: Some(model.into()),
                response_model: None,
                service_tier: None,
                http: mpx_store::HttpMetadata {
                    status: Some(200),
                    ..Default::default()
                },
                outcome: Outcome::Complete,
                error: None,
                streaming: false,
                stream_end: None,
                usage: usage.clone(),
                cost: None,
                trace: None,
                attributes: BTreeMap::new(),
                extensions: mpx_protocol::Extensions::new(),
                source: None,
            },
            sent_tier: None,
            cache_write_hint: CacheWriteHint::Unknown,
            usage_incomplete: false,
            raw: None,
            raw_omission: None,
        }
    }

    #[test]
    fn ranking_rejects_only_ties_at_the_highest_rank() {
        assert_eq!(
            unique_max([(1, "a"), (1, "b"), (2, "c")].into_iter()),
            Some("c")
        );
        assert_eq!(unique_max([(2, "a"), (2, "b"), (1, "c")].into_iter()), None);
    }

    #[test]
    fn responds_to_cache_write_lifetime_evidence() -> Result<(), BoxError> {
        let pricing = cache::parse(CATALOG)?;
        let usage = Usage::builder()
            .input_tokens(1_000)
            .output_tokens(200)
            .cached_input_tokens(500)
            .cache_writes(vec![
                CacheWrite::new(3_000, Some(1800)),
                CacheWrite::new(4_000, Some(43200)),
            ])
            .build();
        let mut attempt = input(&usage, "gpt-6.2-sol");
        let cost = pricing.estimate(&attempt).unwrap();
        assert_eq!(cost.units, 31_550_000);
        assert!(!cost.partial);
        assert!(
            cost.applied
                .iter()
                .any(|row| row.bucket == "cache_write_43200s"
                    && row.tokens == 4_000
                    && !row.inferred_lifetime)
        );

        attempt.event.usage.cache_writes = vec![CacheWrite::new(7_000, None)];
        attempt.cache_write_hint = CacheWriteHint::Uniform { seconds: 43_201 };
        let cost = pricing.estimate(&attempt).unwrap();
        assert_eq!(cost.units, 39_050_000);
        assert!(!cost.partial);
        assert!(
            cost.applied
                .iter()
                .any(|row| row.bucket == "cache_write_43200s"
                    && row.tokens == 7_000
                    && row.inferred_lifetime)
        );

        for hint in [CacheWriteHint::Mixed, CacheWriteHint::Unknown] {
            attempt.cache_write_hint = hint;
            let cost = pricing.estimate(&attempt).unwrap();
            assert_eq!((cost.units, cost.partial), (21_550_000, false), "{hint:?}");
            assert_eq!(
                cost.applied.last(),
                Some(&AppliedRate {
                    bucket: "cache_write_1800s".into(),
                    tokens: 7_000,
                    inferred_lifetime: false,
                }),
                "{hint:?}"
            );
        }
        attempt.event.model = Some("gpt-5.6-sol".into());
        let cost = pricing.estimate(&attempt).unwrap();
        assert_eq!((cost.units, cost.partial), (4_050_000, true));
        Ok(())
    }

    #[test]
    fn falls_back_to_the_lowest_write_price_even_if_its_lifetime_is_longer() {
        let rates = Rates::from([
            (RateBucket::Input, 1),
            (RateBucket::CacheWrite, 3),
            (RateBucket::CacheWriteLifetime(300), 4),
            (RateBucket::CacheWriteLifetime(3600), 2),
        ]);
        assert_eq!(
            cache_write_rate(&rates, None).map(|(&bucket, &rate)| (bucket.key(), rate)),
            Some(("cache_write_3600s".into(), 2))
        );
    }

    #[test]
    fn prices_cache_writes_at_closest_catalog_lifetime() -> Result<(), BoxError> {
        let pricing = cache::parse(CATALOG)?;
        let usage = Usage::builder().input_tokens(0).output_tokens(0).build();
        let mut attempt = input(&usage, "gpt-6.2-sol");
        for (seconds, bucket, units) in [
            (300, "cache_write_1800s", 2_500),
            (22_500, "cache_write_1800s", 2_500),
            (22_501, "cache_write_43200s", 5_000),
            (u64::MAX, "cache_write_43200s", 5_000),
        ] {
            attempt.event.usage.cache_writes = vec![CacheWrite::new(1, Some(seconds))];
            let estimate = pricing.estimate(&attempt).unwrap();
            assert_eq!(
                (estimate.units, estimate.partial),
                (units, false),
                "{seconds}s"
            );
            assert_eq!(
                estimate.applied,
                [AppliedRate {
                    bucket: bucket.into(),
                    tokens: 1,
                    inferred_lifetime: false,
                }],
                "{seconds}s"
            );
        }
        Ok(())
    }

    #[test]
    fn combines_context_and_documented_processing_tiers() -> Result<(), BoxError> {
        let pricing = cache::parse(CATALOG)?;
        let usage = Usage::builder()
            .input_tokens(270_000)
            .output_tokens(1_000)
            .cached_input_tokens(1_000)
            .cache_writes(vec![CacheWrite::new(1_001, Some(1800))])
            .build();
        let mut attempt = input(&usage, "gpt-6.2-sol");
        let before_change = attempt.event.started_at;
        let standard_units = 1_100_205_000;
        for (sent, reported, started_at, multiplier) in [
            (None, None, before_change, 1),
            (Some("priority"), None, before_change, 2),
            (Some("priority"), Some("default"), before_change, 1),
            (None, Some("ultrafast"), before_change, 3),
            (None, Some("ultrafast"), ULTRAFAST_RATE_CHANGE, 6),
        ] {
            attempt.sent_tier = sent.map(str::to_owned);
            attempt.event.service_tier = reported.map(str::to_owned);
            attempt.event.started_at = started_at;
            assert_eq!(
                pricing.estimate(&attempt).unwrap().units,
                standard_units * multiplier,
                "sent {sent:?}, reported {reported:?}, started at {started_at}"
            );
        }
        Ok(())
    }

    #[test]
    fn limits_base_only_tiers_to_the_standard_context_threshold() -> Result<(), BoxError> {
        let pricing = cache::parse(CATALOG)?;
        let usage = Usage::builder().output_tokens(1_000).build();
        let mut attempt = input(&usage, "gpt-6.2-sol");
        for (prompt, standard, flex) in [
            (Some(272_000), Some(554_000_000), Some(277_000_000)),
            (Some(272_001), Some(1_103_004_000), None),
            (None, None, None),
        ] {
            attempt.event.usage.input_tokens = prompt;
            for (tier, expected) in [("standard", standard), ("flex", flex)] {
                attempt.event.service_tier = Some(tier.into());
                assert_eq!(
                    pricing.estimate(&attempt).map(|cost| cost.units),
                    expected,
                    "{tier} with {prompt:?} input tokens"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn resolves_catalog_service_tiers() -> Result<(), BoxError> {
        let pricing = cache::parse(CATALOG)?;
        let usage = Usage::builder()
            .input_tokens(300_000)
            .output_tokens(1_000)
            .build();
        let mut attempt = input(&usage, "gpt-5.6-sol");
        for (sent, reported, units) in [
            (None, Some("flex"), Some(305_000_000)),
            (None, Some("fast"), Some(915_000_000)),
            (None, Some("priority"), Some(915_000_000)),
            (None, Some("unknown"), None),
            (Some("auto"), None, None),
        ] {
            attempt.sent_tier = sent.map(str::to_owned);
            attempt.event.service_tier = reported.map(str::to_owned);
            assert_eq!(
                pricing.estimate(&attempt).map(|cost| cost.units),
                units,
                "sent {sent:?}, reported {reported:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn prices_anthropic_cache_lifetimes_and_fast_mode() -> Result<(), BoxError> {
        let pricing = cache::parse(CATALOG)?;
        let usage = Usage::builder()
            .input_tokens(100)
            .output_tokens(100)
            .cache_writes(vec![
                CacheWrite::new(4_000, Some(300)),
                CacheWrite::new(6_000, Some(3600)),
            ])
            .build();
        let mut attempt = input(&usage, "claude-opus-5-5");
        attempt.event.provider = Some("anthropic".into());
        attempt.event.protocol = Some(Protocol::Messages.as_str().into());
        let standard = pricing.estimate(&attempt).unwrap();
        assert_eq!(standard.units, 70_400_000);
        attempt.event.service_tier = Some("fast".into());
        assert_eq!(pricing.estimate(&attempt).unwrap().units, 140_800_000);

        attempt.event.usage.cache_writes = vec![CacheWrite::new(10_000, None)];
        attempt.event.service_tier = None;
        let fallback = pricing.estimate(&attempt).unwrap();
        assert_eq!((fallback.units, fallback.partial), (52_400_000, false));
        attempt.cache_write_hint = CacheWriteHint::Uniform { seconds: 3600 };
        let inferred = pricing.estimate(&attempt).unwrap();
        assert_eq!(inferred.units, 82_400_000);
        assert!(!inferred.partial);
        Ok(())
    }

    #[test]
    fn resolves_catalog_names_and_preserves_zero_cost() -> Result<(), BoxError> {
        let pricing = cache::parse(CATALOG)?;
        let usage = Usage::builder().input_tokens(1).output_tokens(1).build();
        let mut attempt = input(&usage, "gpt-6.2-sol");
        for (name, model, units) in [
            ("gpt-6.2-sol", "gpt-6.2-sol", 12_000),
            ("gpt-6.2-sol-2026-12-04", "gpt-6.2-sol", 12_000),
            ("gpt-6.2-sol-healthcare", "gpt-6.2-sol-healthcare", 14_000),
            ("google/gemini", "gemini", 3_000),
            ("relay/gpt-6.2-sol", "gpt-6.2-sol", 12_000),
            ("relay/team/claude-opus-5-5", "claude-opus-5-5", 24_000),
            ("custom_claude-opus-5-5", "claude-opus-5-5", 24_000),
            ("gpt-6.2-sol-fast", "gpt-6.2-sol", 12_000),
            ("gpt-6.2-sol-2026-99-99", "gpt-6.2-sol", 12_000),
            (
                "relay/custom_gpt-6.2-sol-healthcare-v2",
                "gpt-6.2-sol-healthcare",
                14_000,
            ),
            ("relay/custom_shared_v2", "shared", 3_000),
            ("anthropic/shared@20261204", "shared", 7_000),
            ("anthropic/custom_shared_v2", "shared", 7_000),
            ("google/free", "free", 0),
        ] {
            attempt.event.response_model = Some(name.into());
            let cost = pricing.estimate(&attempt).unwrap();
            assert_eq!(
                (cost.model.as_str(), cost.units, cost.partial),
                (model, units, false),
                "{name}"
            );
        }
        for name in [
            "opaque-id",
            "openai/claude-opus-5-5",
            "openai/custom_claude-opus-5-5",
        ] {
            attempt.event.response_model = Some(name.into());
            assert!(pricing.estimate(&attempt).is_none(), "{name}");
        }
        attempt.event.provider = Some("relay".into());
        attempt.event.response_model = Some("relay/custom_shared_v2".into());
        assert!(pricing.estimate(&attempt).is_none());
        Ok(())
    }

    #[test]
    fn prices_openrouter_models_and_preserves_direct_provider_rates() -> Result<(), BoxError> {
        let pricing = cache::parse(CATALOG)?;
        let usage = Usage::builder()
            .input_tokens(1)
            .output_tokens(1)
            .cached_input_tokens(1)
            .build();
        let mut attempt = input(&usage, "deepseek-v4.1-flash");
        attempt.event.protocol = Some(Protocol::ChatCompletions.as_str().into());
        for model in [
            "deepseek/deepseek-v4.1-flash",
            "openrouter/deepseek/deepseek-v4.1-flash",
        ] {
            attempt.event.response_model = Some(model.into());
            let cost = pricing.estimate(&attempt).unwrap();
            assert_eq!(cost.model, "deepseek/deepseek-v4.1-flash");
            assert_eq!((cost.units, cost.partial), (548, false));
        }

        attempt.event.response_model = Some("other/deepseek-v4.1-flash".into());
        assert!(pricing.estimate(&attempt).is_none());
        assert_eq!(
            pricing.resolve("openai", "openrouter/free").unwrap().model,
            "openrouter/free"
        );
        attempt.event.response_model = Some("openai/gpt-6.2-sol".into());
        let direct = pricing.estimate(&attempt).unwrap();
        assert_eq!(
            (direct.model.as_str(), direct.units),
            ("gpt-6.2-sol", 12_100)
        );

        attempt.event.http.url = Some("https://openrouter.ai/api/v1/chat/completions".into());
        let routed = pricing.estimate(&attempt).unwrap();
        assert_eq!(
            (routed.model.as_str(), routed.units),
            ("openai/gpt-6.2-sol", 10_050)
        );
        Ok(())
    }

    #[test]
    fn prices_each_attempt_and_rolls_up_coverage() -> Result<(), BoxError> {
        let pricing = cache::parse(CATALOG)?;
        let usage = Usage::builder().input_tokens(1).output_tokens(1).build();
        let mut rejected = input(&usage, "shared");
        rejected.event.http.status = Some(429);
        rejected.event.outcome = Outcome::Error;
        let complete = input(&usage, "shared");
        let mut partial = complete.clone();
        partial.event.provider = Some("anthropic".into());
        partial.usage_incomplete = true;
        let unavailable = input(&usage, "unlisted");
        let mut non_generation = complete.clone();
        non_generation.event.operation = Some(Operation::CountTokens.as_str().into());
        let mut bundle = Bundle {
            request: mpx_store::RequestLog {
                call_kind: None,
                owner: "owner".into(),
                request_id: "request".into(),
                conversation: None,
                event: complete.event.clone(),
                diagnostics: Vec::new(),
                transcript_omission: None,
                raw: None,
                raw_omission: None,
            },
            attempts: vec![rejected, complete, partial, unavailable, non_generation],
            call: None,
        };
        for (ordinal, attempt) in bundle.attempts.iter_mut().enumerate() {
            attempt.ordinal = u32::try_from(ordinal)?;
        }

        pricing.price_bundle(&mut bundle);

        let [rejected, complete, partial, unavailable, non_generation] = bundle.attempts.as_slice()
        else {
            panic!("expected five attempts")
        };
        assert_eq!(rejected.estimate, None);
        assert_eq!(rejected.event.cost.as_ref().unwrap().units, Some(0));
        assert_eq!(complete.estimate.as_ref().unwrap().units, 3_000);
        assert_eq!(partial.estimate.as_ref().unwrap().units, 7_000);
        assert_eq!(partial.event.cost.as_ref().unwrap().partial, 1);
        assert_eq!(unavailable.estimate, None);
        assert_eq!(unavailable.event.cost.as_ref().unwrap().unavailable, 1);
        assert_eq!(non_generation.event.cost, None);
        assert_eq!(
            bundle.request.event.cost,
            Some(CostSummary {
                units: Some(10_000),
                source: Some(mpx_store::CostSource::Estimated),
                complete: 2,
                partial: 1,
                unavailable: 1,
            })
        );
        Ok(())
    }
}
