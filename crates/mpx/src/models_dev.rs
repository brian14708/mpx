use std::{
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
use mpx_catalog::{Catalog, ModelsDev, Pricing};
use mpx_tower::BoxError;
use tokio::sync::watch;

use crate::{create_private_dir, invalid};

const MODELS_URL: &str = "https://models.opencode.ai/api.json";
const REFRESH_INTERVAL: Duration = Duration::from_hours(7 * 24);
const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_BYTES: usize = 32 * 1024 * 1024;

fn publish(
    snapshot: ModelsDev,
    catalog: &watch::Sender<Catalog>,
    pricing: &watch::Sender<Pricing>,
) {
    if !snapshot.catalog.is_empty() {
        catalog.send_replace(snapshot.catalog);
    }
    match snapshot.pricing {
        Ok(rates) => {
            pricing.send_replace(rates);
        }
        Err(error) => {
            tracing::warn!(%error, "models.dev pricing is invalid; retaining previous rates");
        }
    }
}

/// Publishes the disk snapshot and returns the background refresh task.
pub(crate) async fn load(
    catalog: watch::Sender<Catalog>,
    pricing: watch::Sender<Pricing>,
) -> Result<impl Future<Output = ()>, BoxError> {
    let path = cache_path()?;
    let timeout = load_cached(&path, &catalog, &pricing).await?;
    Ok(async move {
        if let Some(timeout) = timeout {
            update(&path, timeout, &catalog, &pricing).await;
        }
        loop {
            tokio::time::sleep(REFRESH_INTERVAL).await;
            update(&path, DOWNLOAD_TIMEOUT, &catalog, &pricing).await;
        }
    })
}

async fn load_cached(
    path: &Path,
    catalog: &watch::Sender<Catalog>,
    pricing: &watch::Sender<Pricing>,
) -> Result<Option<Duration>, tokio::task::JoinError> {
    let path = path.to_owned();
    let Ok((snapshot, fresh)) = tokio::task::spawn_blocking(move || read(&path)).await? else {
        return Ok(Some(DOWNLOAD_TIMEOUT));
    };
    let has_rates = snapshot.pricing.is_ok();
    publish(snapshot, catalog, pricing);
    Ok(match (has_rates, fresh) {
        (true, true) => None,
        (true, false) => Some(Duration::from_secs(5)),
        (false, _) => Some(DOWNLOAD_TIMEOUT),
    })
}

pub(crate) async fn refresh() -> Result<(), BoxError> {
    let path = cache_path()?;
    download_and_log(&path, DOWNLOAD_TIMEOUT).await?.pricing?;
    println!("{}", path.display());
    Ok(())
}

async fn update(
    path: &Path,
    timeout: Duration,
    catalog: &watch::Sender<Catalog>,
    pricing: &watch::Sender<Pricing>,
) {
    match download_and_log(path, timeout).await {
        Ok(snapshot) => publish(snapshot, catalog, pricing),
        Err(error) => tracing::warn!(path = %path.display(), %error, "models.dev refresh failed"),
    }
}

async fn download_and_log(path: &Path, timeout: Duration) -> Result<ModelsDev, BoxError> {
    tracing::info!(url = MODELS_URL, "downloading models.dev catalog");
    let started = Instant::now();
    let snapshot = download(path, timeout).await?;
    if let Ok(pricing) = &snapshot.pricing {
        tracing::info!(
            path = %path.display(),
            source = %pricing.source(),
            elapsed_ms = started.elapsed().as_millis(),
            "models.dev cache updated"
        );
    }
    Ok(snapshot)
}

fn cache_path() -> Result<PathBuf, BoxError> {
    Ok(crate::state_dir()?.join("models.json"))
}

/// The read-only trace viewer can estimate missing costs without downloading a new feed.
pub(crate) fn cached_pricing() -> Option<Pricing> {
    let (snapshot, _) = read(&cache_path().ok()?).ok()?;
    snapshot.pricing.ok()
}

fn read(path: &Path) -> Result<(ModelsDev, bool), BoxError> {
    let file = File::open(path)?;
    let age = file.metadata()?.modified()?.elapsed().unwrap_or_default();
    let data = read_limited(file)?;
    Ok((parse_feed(&data)?, age < REFRESH_INTERVAL))
}

async fn download(path: &Path, timeout: Duration) -> Result<ModelsDev, BoxError> {
    let connector = HttpsConnectorBuilder::new()
        .with_provider_and_webpki_roots(rustls::crypto::aws_lc_rs::default_provider())?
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

// A partial download must not displace the last usable gateway price list.
// Library consumers can supply a catalog for just the providers they use.
fn parse_feed(data: &[u8]) -> Result<ModelsDev, BoxError> {
    let mut snapshot = ModelsDev::parse(data)?;
    snapshot.pricing = snapshot.pricing.and_then(|rates| {
        for provider in ["anthropic", "openai", "google"] {
            if !rates.has_provider(provider) {
                return Err(mpx_catalog::PricingError::Invalid(format!(
                    "models.dev catalog has no {provider} token prices"
                )));
            }
        }
        Ok(rates)
    });
    Ok(snapshot)
}

fn write(path: &Path, data: &[u8]) -> Result<ModelsDev, BoxError> {
    let snapshot = parse_feed(data)?;
    if snapshot.pricing.is_err() {
        return Ok(snapshot);
    }
    let directory = path
        .parent()
        .filter(|directory| !directory.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    create_private_dir(directory)?;
    let mut file = tempfile::NamedTempFile::new_in(directory)?;
    file.write_all(data)?;
    file.as_file().sync_all()?;
    file.persist(path)?;
    Ok(snapshot)
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    const CATALOG: &[u8] = br#"{
        "anthropic": {"models": {"claude": {"temperature": false, "cost": {"input": 3, "output": 15}}}},
        "openai": {"models": {"gpt": {"cost": {"input": 2, "output": 10}}}},
        "google": {"models": {"gemini": {"cost": {"input": 1, "output": 2}}}}
    }"#;

    #[test]
    fn incomplete_provider_feed_does_not_replace_cached_prices() -> Result<(), BoxError> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("models.json");
        write(&path, CATALOG)?.pricing?;
        let partial = br#"{"openai":{"models":{"gpt":{"cost":{"input":1,"output":2}}}}}"#;
        assert!(write(&path, partial)?.pricing.is_err());
        assert_eq!(fs::read(&path)?, CATALOG);
        Ok(())
    }

    #[test]
    fn capability_only_update_preserves_cached_prices() -> Result<(), BoxError> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("mpx/models.json");
        let (models, capabilities) = watch::channel(Catalog::default());
        let (rates, pricing) = watch::channel(Pricing::default());
        publish(write(&path, CATALOG)?, &models, &rates);
        let source = pricing.borrow().source().to_owned();
        assert!(source.starts_with("models.dev@sha256:"));

        let update = write(
            &path,
            br#"{"openai":{"models":{"gpt":{"temperature":false}}}}"#,
        )?;
        assert!(update.pricing.is_err());
        publish(update, &models, &rates);
        assert_eq!(pricing.borrow().source(), source);
        assert_eq!(
            capabilities
                .borrow()
                .lookup("openai", "gpt")
                .unwrap()
                .sampling,
            Some(false)
        );
        assert_eq!(fs::read(&path)?, CATALOG);
        Ok(())
    }

    #[tokio::test]
    async fn loads_stale_catalog_before_refresh_and_rejects_corrupt_json() -> Result<(), BoxError> {
        use std::time::SystemTime;

        let directory = tempfile::tempdir()?;
        let path = directory.path().join("models.json");
        fs::write(&path, CATALOG)?;

        let file = File::options().write(true).open(&path)?;
        file.set_modified(SystemTime::now() - REFRESH_INTERVAL - Duration::from_secs(60))?;
        let (catalog_updates, catalog) = watch::channel(Catalog::default());
        let (pricing_updates, pricing) = watch::channel(Pricing::default());
        let timeout = load_cached(&path, &catalog_updates, &pricing_updates).await?;
        assert_eq!(timeout, Some(Duration::from_secs(5)));
        assert_eq!(
            catalog
                .borrow()
                .lookup("anthropic", "claude")
                .unwrap()
                .sampling,
            Some(false)
        );
        assert!(pricing.borrow().source().starts_with("models.dev@sha256:"));
        fs::write(&path, b"{corrupt json")?;
        assert!(read(&path).is_err());
        Ok(())
    }
}
