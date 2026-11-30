use std::{cmp::Ordering, collections::BTreeMap};

use http::StatusCode;
use mpx_protocol::{BoxError, Operation, Protocol};
use mpx_store::{AppliedRate, AttemptCost, AttemptLog, Bundle, CostSummary, Outcome};
use sha2::{Digest as _, Sha256};

use crate::{hex_bytes, invalid};

mod cache;
pub(crate) use cache::refresh;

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
}

struct ResolvedRate<'a> {
    model: &'a str,
    maker: &'a str,
    tariffs: &'a ModelRates,
}

impl Tariff {
    fn rates(&self, prompt: u128, prompt_complete: bool) -> Option<&Rates> {
        if !prompt_complete
            && self
                .context
                .last_key_value()
                .is_some_and(|(&threshold, _)| prompt <= u128::from(threshold))
        {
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

    pub(crate) async fn load() -> Result<Self, BoxError> {
        cache::load().await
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
            complete: u64::from(complete),
            partial: u64::from(!complete),
            unavailable: 0,
        }
    }

    fn estimate(&self, attempt: &AttemptLog) -> Option<AttemptCost> {
        let event = &attempt.event;
        let provider = event.provider.as_deref()?;
        let protocol = event.protocol.as_deref()?.parse().ok()?;
        let model = event.response_model.as_deref().or(event.model.as_deref())?;
        let resolved = self.resolve(provider, model)?;
        let usage = &event.usage;
        let prompt = usage.reported_prompt_tokens().unwrap_or(0);
        // Messages reports uncached input, reads and writes independently.
        // The other token protocols normalize a reported whole-prompt count.
        let prompt_complete = usage.input_tokens.is_some()
            && (protocol != Protocol::Messages
                || (usage.cached_input_tokens.is_some() && !usage.cache_writes.is_empty()));
        let standard = &resolved.tariffs.standard;
        let tier = effective_tier(attempt, protocol, resolved.maker)?;
        let rates = if matches!(tier, "default" | "standard") {
            standard.rates(prompt, prompt_complete)?
        } else {
            let mode = resolved.tariffs.mode(tier, event.started_at)?;
            // An independently listed mode's base rates apply below the standard
            // threshold. Above that, require a tariff for the combination.
            if mode.context.is_empty()
                && standard
                    .context
                    .first_key_value()
                    .is_some_and(|(&threshold, _)| {
                        !prompt_complete || prompt > u128::from(threshold)
                    })
            {
                return None;
            }
            mode.rates(prompt, prompt_complete)?
        };
        let writes = &usage.cache_writes;
        let inferred_lifetime = attempt.cache_write_hint.inferred_lifetime(writes);
        let write_buckets = writes.iter().map(|write| {
            let lifetime = write.lifetime_seconds.or(inferred_lifetime);
            let bucket = lifetime.map_or(RateBucket::CacheWrite, RateBucket::CacheWriteLifetime);
            let bucket = if rates.contains_key(&bucket) {
                bucket
            } else {
                RateBucket::CacheWrite
            };
            let inferred = write.lifetime_seconds.is_none()
                && inferred_lifetime.is_some()
                && matches!(bucket, RateBucket::CacheWriteLifetime(_));
            (bucket, Some(write.tokens), inferred)
        });
        let token_buckets = [
            (RateBucket::Input, usage.input_tokens, false),
            (RateBucket::Output, usage.output_tokens, false),
            (RateBucket::CacheRead, Some(usage.cached_input()), false),
        ];
        let mut total = 0_u128;
        let mut partial = false;
        let mut applied = Vec::new();
        for (bucket, tokens, inferred_lifetime) in token_buckets.into_iter().chain(write_buckets) {
            if tokens == Some(0) {
                continue;
            }
            let Some((tokens, &rate)) = tokens.zip(rates.get(&bucket)) else {
                partial = true;
                continue;
            };
            total = total.checked_add(u128::from(tokens) * u128::from(rate))?;
            applied.push(AppliedRate {
                bucket: bucket.key(),
                tokens,
                inferred_lifetime,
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
        let mut best = None;
        let mut tied = false;
        for (maker, models) in &self.providers {
            if scoped.is_some_and(|scope| scope != maker) {
                continue;
            }
            for (id, tariffs) in models {
                if !name.contains(id) {
                    continue;
                }
                let rank = (maker == provider, id.len());
                match best.as_ref().map(|(best_rank, _)| rank.cmp(best_rank)) {
                    None | Some(Ordering::Greater) => {
                        best = Some((
                            rank,
                            ResolvedRate {
                                model: id,
                                maker,
                                tariffs,
                            },
                        ));
                        tied = false;
                    }
                    Some(Ordering::Equal) => tied = true,
                    Some(Ordering::Less) => {}
                }
            }
        }
        best.filter(|_| !tied).map(|(_, rate)| rate)
    }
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
    fn mode(&self, tier: &str, started_at: u64) -> Option<&Tariff> {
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
            }},
            "gpt-6.2-sol-healthcare": {"cost": {"input": 4, "output": 10}},
            "gpt-5": {"cost": {"input": 2, "output": 10, "cache_read": 0.1},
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
                usage: usage.clone(),
                cost: None,
                trace: None,
                attributes: BTreeMap::new(),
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
    fn responds_to_cache_write_lifetime_evidence() -> Result<(), BoxError> {
        let pricing = cache::parse(CATALOG)?;
        let known = Usage::builder()
            .input_tokens(1_000)
            .output_tokens(200)
            .cached_input_tokens(500)
            .cache_writes(vec![
                CacheWrite::new(3_000, Some(1800)),
                CacheWrite::new(4_000, Some(43200)),
            ])
            .build();
        let cost = pricing.estimate(&input(&known, "gpt-6.2-sol")).unwrap();
        assert_eq!(cost.units, 31_550_000);
        assert!(!cost.partial);
        assert!(
            cost.applied
                .iter()
                .any(|row| row.bucket == "cache_write_43200s"
                    && row.tokens == 4_000
                    && !row.inferred_lifetime)
        );

        let mut unknown = known;
        unknown.cache_writes = vec![CacheWrite::new(7_000, None)];
        let mut attempt = input(&unknown, "gpt-6.2-sol");
        attempt.cache_write_hint = CacheWriteHint::Uniform { seconds: 43200 };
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

        attempt.cache_write_hint = CacheWriteHint::Mixed;
        let cost = pricing.estimate(&attempt).unwrap();
        assert_eq!(cost.units, 4_050_000);
        assert!(cost.partial);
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
        let standard = pricing.estimate(&attempt).unwrap();
        assert_eq!(standard.units, 1_100_205_000);
        attempt.sent_tier = Some("priority".into());
        assert_eq!(
            pricing.estimate(&attempt).unwrap().units,
            2 * standard.units
        );
        attempt.event.service_tier = Some("default".into());
        assert_eq!(pricing.estimate(&attempt).unwrap().units, standard.units);
        attempt.event.service_tier = Some("ultrafast".into());
        assert_eq!(
            pricing.estimate(&attempt).unwrap().units,
            3 * standard.units
        );
        attempt.event.started_at = ULTRAFAST_RATE_CHANGE;
        assert_eq!(
            pricing.estimate(&attempt).unwrap().units,
            6 * standard.units
        );

        let mut boundary = usage;
        boundary.input_tokens = Some(269_999);
        assert_eq!(
            pricing
                .estimate(&input(&boundary, "gpt-6.2-sol"))
                .unwrap()
                .rates["input"],
            2_000_000
        );
        let usage = Usage::builder()
            .input_tokens(300_000)
            .output_tokens(1_000)
            .build();
        assert_eq!(
            pricing
                .estimate(&input(&usage, "gpt-6.2-sol"))
                .unwrap()
                .units,
            1_215_000_000
        );
        let mut attempt = input(&usage, "gpt-5");
        attempt.event.service_tier = Some("flex".into());
        assert_eq!(pricing.estimate(&attempt).unwrap().units, 305_000_000);
        for tier in ["fast", "priority"] {
            attempt.event.service_tier = Some(tier.into());
            assert_eq!(pricing.estimate(&attempt).unwrap().units, 915_000_000);
        }
        attempt.event.service_tier = Some("unknown".into());
        assert!(pricing.estimate(&attempt).is_none());
        attempt.sent_tier = Some("auto".into());
        attempt.event.service_tier = None;
        assert!(pricing.estimate(&attempt).is_none());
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
        assert!(pricing.estimate(&attempt).unwrap().partial);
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
                owner: "owner".into(),
                request_id: "request".into(),
                conversation: None,
                event: complete.event.clone(),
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
                complete: 2,
                partial: 1,
                unavailable: 1,
            })
        );
        Ok(())
    }
}
