use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read as _, Write as _},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use bytes::Bytes;
use flate2::read::GzDecoder;
use http::{Request, header};
use http_body_util::{BodyExt as _, Empty, Limited};
use hyper_rustls::HttpsConnectorBuilder;
use hyper_util::{client::legacy::Client, rt::TokioExecutor};
use mpx_protocol::Protocol;
use mpx_tower::BoxError;
use serde::Deserialize;
use serde_json::Number;
use tokio::sync::watch;

use super::{
    ModeTariff, ModelRates, OPENAI_DEFAULT_WRITE_SECONDS, OPENAI_EXTENDED_WRITE_SECONDS, Pricing,
    RateBucket, Rates, Tariff, amount, fingerprint, mode_alias, validate_id,
};
use crate::{create_private_dir, invalid};

const MODELS_URL: &str = "https://models.dev/api.json";
const REFRESH_INTERVAL: Duration = Duration::from_hours(7 * 24);
const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_BYTES: usize = 32 * 1024 * 1024;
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
struct Catalog {
    anthropic: Option<Provider>,
    openai: Option<Provider>,
    google: Option<Provider>,
    openrouter: Option<Provider>,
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

pub(crate) async fn load(updates: watch::Sender<Pricing>) -> Result<(), BoxError> {
    let path = cache_path()?;
    let cached = {
        let path = path.clone();
        tokio::task::spawn_blocking(move || read(&path)).await?
    };
    if let Ok((pricing, fresh)) = cached {
        updates.send_replace(pricing);
        if !fresh && let Ok(pricing) = download(&path, Duration::from_secs(5)).await {
            updates.send_replace(pricing);
        }
    } else {
        let pricing = download(&path, DOWNLOAD_TIMEOUT).await.map_err(|error| {
            invalid(format!(
                "could not populate pricing cache at {}: {error}",
                path.display()
            ))
        })?;
        updates.send_replace(pricing);
    }
    refresh_on_interval(path, updates).await;
    Ok(())
}

pub(crate) async fn refresh() -> Result<(), BoxError> {
    let path = cache_path()?;
    download_and_log(&path).await?;
    println!("{}", path.display());
    Ok(())
}

async fn refresh_on_interval(path: PathBuf, updates: watch::Sender<Pricing>) {
    loop {
        tokio::time::sleep(REFRESH_INTERVAL).await;
        match download_and_log(&path).await {
            Ok(pricing) => {
                updates.send_replace(pricing);
            }
            Err(error) => {
                tracing::warn!(
                    path = %path.display(),
                    %error,
                    "pricing catalog refresh failed; retaining previous rates"
                );
            }
        }
    }
}

async fn download_and_log(path: &Path) -> Result<Pricing, BoxError> {
    tracing::info!(url = MODELS_URL, "downloading pricing catalog");
    let started = Instant::now();
    let pricing = download(path, DOWNLOAD_TIMEOUT).await?;
    tracing::info!(
        path = %path.display(),
        source = %pricing.source,
        elapsed_ms = started.elapsed().as_millis(),
        "pricing catalog updated"
    );
    Ok(pricing)
}

fn cache_path() -> Result<PathBuf, BoxError> {
    Ok(crate::state_dir()?.join("models.json"))
}

fn read(path: &Path) -> Result<(Pricing, bool), BoxError> {
    let file = File::open(path)?;
    let age = file.metadata()?.modified()?.elapsed().unwrap_or_default();
    let data = read_limited(file)?;
    Ok((parse(&data)?, age < REFRESH_INTERVAL))
}

async fn download(path: &Path, timeout: Duration) -> Result<Pricing, BoxError> {
    let connector = HttpsConnectorBuilder::new()
        .with_webpki_roots()
        .https_only()
        .enable_http1()
        .enable_http2()
        .build();
    let client = Client::builder(TokioExecutor::new()).build::<_, Empty<Bytes>>(connector);
    let request = Request::get(MODELS_URL)
        .header(header::ACCEPT_ENCODING, "gzip")
        .header(
            header::USER_AGENT,
            concat!("mpx/", env!("CARGO_PKG_VERSION")),
        )
        .body(Empty::new())?;
    let (compressed, data) = tokio::time::timeout(timeout, async {
        let response = client.request(request).await?;
        if !response.status().is_success() {
            return Err(invalid(format!(
                "models.dev returned HTTP {}",
                response.status()
            )));
        }
        let compressed = response.headers().get(header::CONTENT_ENCODING)
            == Some(&header::HeaderValue::from_static("gzip"));
        let data = Limited::new(response.into_body(), MAX_BYTES)
            .collect()
            .await?
            .to_bytes();
        Ok::<_, BoxError>((compressed, data))
    })
    .await
    .map_err(|_| invalid("timed out downloading the models.dev catalog"))??;
    let path = path.to_owned();
    tokio::task::spawn_blocking(move || {
        if compressed {
            write(&path, &read_limited(GzDecoder::new(data.as_ref()))?)
        } else {
            write(&path, &data)
        }
    })
    .await?
}

fn read_limited(reader: impl std::io::Read) -> Result<Vec<u8>, BoxError> {
    let mut data = Vec::new();
    reader.take((MAX_BYTES + 1) as u64).read_to_end(&mut data)?;
    if data.len() > MAX_BYTES {
        return Err(invalid("models.dev catalog exceeds the size limit"));
    }
    Ok(data)
}

fn write(path: &Path, data: &[u8]) -> Result<Pricing, BoxError> {
    let pricing = parse(data)?;
    let directory = path
        .parent()
        .filter(|directory| !directory.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    create_private_dir(directory)?;
    let mut file = tempfile::NamedTempFile::new_in(directory)?;
    file.write_all(data)?;
    file.as_file().sync_all()?;
    file.persist(path)?;
    Ok(pricing)
}

pub(super) fn parse(data: &[u8]) -> Result<Pricing, BoxError> {
    let catalog: Catalog = serde_json::from_slice(data)?;
    let mut pricing = Pricing::new(format!("models.dev@{}", fingerprint(data)));
    for (maker, key, entry) in [
        ("anthropic", "anthropic", catalog.anthropic),
        ("openai", "openai", catalog.openai),
        ("gemini", "google", catalog.google),
    ] {
        let catalog =
            entry.ok_or_else(|| invalid(format!("models.dev catalog has no {key} provider")))?;
        let models = catalog.rates(maker)?;
        if models.is_empty() {
            return Err(invalid(format!(
                "models.dev catalog has no {key} token prices"
            )));
        }
        pricing.providers.insert(maker.to_owned(), models);
    }
    if let Some(openrouter) = catalog.openrouter {
        pricing.openrouter = openrouter.rates("openrouter")?;
    }
    Ok(pricing)
}

impl Provider {
    fn rates(self, maker: &str) -> Result<BTreeMap<String, ModelRates>, BoxError> {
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
                    .collect::<Result<_, BoxError>>()?;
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
    fn scaled(&self, multiplier: u64) -> Result<Self, BoxError> {
        let scale = |rates: &Rates| -> Result<Rates, BoxError> {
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
                .collect::<Result<_, BoxError>>()?,
            max_prompt: self.max_prompt,
        })
    }
}

impl Cost {
    fn tariff(self, writes: WritePricing) -> Result<Option<Tariff>, BoxError> {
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
    fn overlay(self, mut rates: Rates, writes: WritePricing) -> Result<Rates, BoxError> {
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

fn scale_rate(rate: u64, multiplier: u64, divisor: u64) -> Result<u64, BoxError> {
    let product = u128::from(rate) * u128::from(multiplier);
    u64::try_from((product + u128::from(divisor / 2)) / u128::from(divisor))
        .map_err(|_| invalid("derived rate overflow"))
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use crate::pricing::ResolvedRate;

    #[test]
    fn valid_download_replaces_the_cache_and_invalid_download_preserves_it() -> Result<(), BoxError>
    {
        const CATALOG: &[u8] = br#"{
            "anthropic": {"models": {"claude-sonnet-4-8": {"cost": {"input": 3, "output": 15, "cache_write": 3.75}}}},
            "openai": {"models": {"gpt-6.2-sol": {"cost": {"input": 2, "output": 11, "cache_write": 2.5}}}},
            "google": {"models": {"gemini": {"cost": {"input": 1, "output": 2}}}}
        }"#;
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("mpx/models.json");
        write(&path, CATALOG)?;
        assert!(write(&path, br#"{"anthropic":{"models":{}}}"#).is_err());
        assert_eq!(fs::read(&path)?, CATALOG);
        let (pricing, fresh) = read(&path)?;
        assert!(fresh);
        let ResolvedRate { model, tariffs, .. } =
            pricing.resolve("openai", "gpt-6.2-sol-2026-12-04").unwrap();
        let rates = &tariffs.standard.base;
        assert_eq!(model, "gpt-6.2-sol");
        assert_eq!(rates[&RateBucket::Output], 11_000_000);
        assert_eq!(rates[&RateBucket::CacheWriteLifetime(1800)], 2_500_000);
        assert_eq!(rates[&RateBucket::CacheWriteLifetime(43200)], 5_000_000);
        assert!(pricing.source.starts_with("models.dev@sha256:"));
        Ok(())
    }

    #[test]
    fn read_marks_expired_cache_as_stale_and_rejects_corrupt_json() -> Result<(), BoxError> {
        use std::time::SystemTime;

        const CATALOG: &[u8] = br#"{
            "anthropic": {"models": {"claude": {"cost": {"input": 3, "output": 15}}}},
            "openai": {"models": {"gpt": {"cost": {"input": 2, "output": 10}}}},
            "google": {"models": {"gemini": {"cost": {"input": 1, "output": 2}}}}
        }"#;
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("models.json");
        write(&path, CATALOG)?;

        let file = File::options().write(true).open(&path)?;
        file.set_modified(SystemTime::now() - REFRESH_INTERVAL - Duration::from_secs(60))?;
        let (_pricing, fresh) = read(&path)?;
        assert!(!fresh);

        fs::write(&path, b"{corrupt json")?;
        assert!(read(&path).is_err());
        Ok(())
    }

    #[test]
    fn parse_rejects_missing_providers_and_invalid_rates() {
        // Missing required provider (google).
        assert!(
            parse(
                br#"{
                    "anthropic": {"models": {"claude": {"cost": {"input": 3, "output": 15}}}},
                    "openai": {"models": {"gpt": {"cost": {"input": 2, "output": 10}}}}
                }"#
            )
            .is_err()
        );

        // Negative rate.
        assert!(
            parse(
                br#"{
                    "anthropic": {"models": {"claude": {"cost": {"input": -1, "output": 15}}}},
                    "openai": {"models": {"gpt": {"cost": {"input": 2, "output": 10}}}},
                    "google": {"models": {"gemini": {"cost": {"input": 1, "output": 2}}}}
                }"#
            )
            .is_err()
        );

        // Rate exceeding precision / overflow.
        assert!(
            parse(
                br#"{
                    "anthropic": {"models": {"claude": {"cost": {"input": 99999999999999999999, "output": 15}}}},
                    "openai": {"models": {"gpt": {"cost": {"input": 2, "output": 10}}}},
                    "google": {"models": {"gemini": {"cost": {"input": 1, "output": 2}}}}
                }"#
            )
            .is_err()
        );
    }
}
