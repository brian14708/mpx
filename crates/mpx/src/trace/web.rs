use std::{
    borrow::Cow,
    io,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    path::Path,
    sync::{Mutex, PoisonError},
};

use hashlink::LinkedHashMap;
use http::{HeaderValue, header};
use mpx_catalog::Pricing;
use mpx_store::{
    AttemptLog, CostSummary, RequestLog, RequestQuery, Sqlite, SqliteChangeReader, UsageSummary,
};
use mpx_tower::BoxError;
use serde::de::DeserializeOwned;
use tokio::{net::TcpListener, signal};
use topcoat::{
    Result,
    context::Cx,
    router::{
        Body, LayerFn, LayerFuture, Next, Router, error::bad_request, parse_query_params,
        response::response_headers,
    },
    view::{BoxView, View, ViewExt, view},
};

mod assets;
mod browse;
mod explorer;
mod export;
mod payload;
mod requests;
#[cfg(test)]
mod test_support;

use crate::{OWNER, trace::cost::fill_missing};
use assets::{ASSET_CACHE, asset_route};

const STYLESHEET: &str = env!("MPX_STYLESHEET_URL");
const FAVICON: &str = env!("MPX_FAVICON_URL");
const TIME_SCRIPT: &str = env!("MPX_TIME_SCRIPT_URL");
const EXPLORER_SCRIPT: &str = env!("MPX_EXPLORER_SCRIPT_URL");
const TRACE_CACHE: HeaderValue = HeaderValue::from_static("no-store");

#[derive(Debug)]
struct Viewer {
    store: Sqlite,
    pricing: Option<Pricing>,
    // A viewer keeps one immutable catalog. A changed or reimported request
    // gets a different bundle digest even if the request ID is reused.
    prices: Mutex<LinkedHashMap<[u8; 32], CostSummary>>,
    changes: Option<SqliteChangeReader>,
    explorers: Mutex<explorer::Cache>,
}

impl Viewer {
    async fn new(store: Sqlite, pricing: Option<Pricing>) -> Self {
        Self {
            changes: store.change_reader().await.ok(),
            store,
            pricing,
            prices: Mutex::default(),
            explorers: Mutex::default(),
        }
    }

    async fn usage(&self, query: RequestQuery) -> mpx_store::Result<UsageSummary> {
        self.usage_with_estimates(query, |_, _| {}).await
    }

    async fn usage_with_estimates(
        &self,
        query: RequestQuery,
        mut record: impl FnMut(&str, &CostSummary),
    ) -> mpx_store::Result<UsageSummary> {
        let Some(pricing) = &self.pricing else {
            return self.store.usage_summary(OWNER, query).await;
        };
        self.store
            .usage_summary_with_fallback(OWNER, query, |request, cost| {
                let key = request.bundle_sha256;
                let cached = self
                    .prices
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .to_back(&key)
                    .cloned();
                let unavailable = cost.unavailable;
                if let Some(summary) = cached {
                    *cost = summary;
                } else {
                    fill_missing(pricing, cost, &mut request.attempts()?);
                    let mut prices = self.prices.lock().unwrap_or_else(PoisonError::into_inner);
                    prices.insert(key, cost.clone());
                    if prices.len() > PRICE_CAPACITY {
                        prices.pop_front();
                    }
                }
                if unavailable != cost.unavailable {
                    record(request.request_id, cost);
                }
                Ok(())
            })
            .await
    }

    async fn request_metadata(
        &self,
        id: &str,
    ) -> mpx_store::Result<Option<(RequestLog, Vec<AttemptLog>)>> {
        let mut logs = self.store.request_metadata(OWNER, id).await?;
        if let Some(pricing) = &self.pricing
            && let Some((request, attempts)) = &mut logs
            && let Some(total) = &mut request.event.cost
        {
            fill_missing(pricing, total, attempts);
        }
        Ok(logs)
    }
}

const SNAPSHOT_CAPACITY: usize = 4;
const PRICE_CAPACITY: usize = 16_384;
const TURNS_PER_PAGE: usize = 50;

pub(super) async fn serve(path: &Path, address: SocketAddr) -> std::result::Result<(), BoxError> {
    let store = Sqlite::open_read_only(path)
        .await
        .map_err(|error| io::Error::other(format!("could not open {}: {error}", path.display())))?;
    let listener = TcpListener::bind(address).await?;
    let address = listener.local_addr()?;
    let mut terminate = signal::unix::signal(signal::unix::SignalKind::terminate())?;
    let pricing = tokio::task::spawn_blocking(crate::models_dev::cached_pricing).await?;
    let router = viewer_router(store, pricing).await;

    let browser_ip = match address.ip() {
        IpAddr::V4(ip) if ip.is_unspecified() => Ipv4Addr::LOCALHOST.into(),
        IpAddr::V6(ip) if ip.is_unspecified() => Ipv6Addr::LOCALHOST.into(),
        ip => ip,
    };
    let browser_address = SocketAddr::new(browser_ip, address.port());
    tracing::info!(url = %format_args!("http://{browser_address}/"), "trace viewer listening");
    topcoat::serve_until(listener, router, async move {
        tokio::select! {
            _ = signal::ctrl_c() => {}
            _ = terminate.recv() => {}
        }
    })
    .await?;
    Ok(())
}

async fn viewer_router(store: Sqlite, pricing: Option<Pricing>) -> Router {
    let mut router = Router::builder()
        .with(Viewer::new(store, pricing).await)
        .layer(LayerFn::new(None::<&str>, viewer_headers))
        .page(browse::home)
        .page(browse::sessions_page)
        .page(browse::session_page)
        .page(requests::requests_page)
        .page(requests::request_detail_page)
        .page(explorer::inspect_fragment)
        .page(explorer::feed::fragment)
        .route(payload::body_endpoint)
        .route(export::download_atif)
        .route(export::download_warc)
        .route(export::download_markdown)
        .route(asset_route(
            FAVICON,
            "image/svg+xml",
            include_bytes!("web/favicon.svg"),
        ))
        .route(asset_route(
            STYLESHEET,
            "text/css; charset=utf-8",
            include_bytes!(concat!(env!("OUT_DIR"), "/tailwind.css")),
        ));
    for (path, bytes) in [
        (TIME_SCRIPT, include_bytes!("web/time.js").as_slice()),
        (
            EXPLORER_SCRIPT,
            include_bytes!("web/explorer.js").as_slice(),
        ),
    ] {
        router = router.route(asset_route(path, "text/javascript; charset=utf-8", bytes));
    }
    router.build()
}

fn viewer_headers<'a>(cx: &'a Cx, body: Body, next: Next<'a>) -> LayerFuture<'a> {
    Box::pin(async move {
        let response = response_headers(cx);
        for (name, value) in [
            (
                header::CONTENT_SECURITY_POLICY,
                "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'",
            ),
            (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
            (header::REFERRER_POLICY, "no-referrer"),
        ] {
            response.append(name, HeaderValue::from_static(value));
        }

        next.run(cx, body)
            .await
            .map(|mut response| {
                if response.headers().get(header::CACHE_CONTROL) != Some(&ASSET_CACHE) {
                    response
                        .headers_mut()
                        .insert(header::CACHE_CONTROL, TRACE_CACHE);
                }
                response
            })
            .inspect_err(|_| response.append(header::CACHE_CONTROL, TRACE_CACHE))
    })
}

fn query<T: DeserializeOwned>(cx: &Cx) -> Result<T> {
    parse_query_params(cx).map_err(|_| bad_request("Invalid query parameters.").into())
}

fn identifier(value: &str) -> Result<()> {
    mpx_store::key_part(value).map_err(|_| bad_request("Invalid trace identifier.").into())
}

fn url<'a>(path: &str, pairs: impl IntoIterator<Item = (&'a str, &'a str)>) -> String {
    let query = form_urlencoded::Serializer::new(String::new())
        .extend_pairs(pairs)
        .finish();
    if query.is_empty() {
        return path.to_owned();
    }
    format!("{path}?{query}")
}

fn primary_nav(cx: &Cx, active: &'static str) -> impl View + use<> {
    let cx = cx.clone();
    view! {
            <a class="brand-mark" href="/">"MPX"</a>
            <nav class="topbar-nav" aria-label="Primary">
                <a href="/sessions" if active == "sessions" { aria-current="page" }>"Sessions"</a>
                <a href="/requests" if active == "requests" { aria-current="page" }>"Requests"</a>
            </nav>
    }
}

fn topbar<'a>(cx: &'a Cx, active: &'static str, right: Option<BoxView<'a>>) -> impl View + 'a {
    view! {
        <header class="topbar">
            (primary_nav(cx, active).boxed())
            if let Some(slot) = right {
                (slot)
            }
        </header>
    }
}

fn recorded_time(cx: &Cx, nanos: u64, compact: bool) -> impl View + use<> {
    let value = if nanos == 0 {
        "—".to_owned()
    } else {
        super::format_timestamp(nanos).unwrap_or_else(|_| nanos.to_string())
    };
    let cx = cx.clone();
    view! {
        if let Some((date, time)) = value.split_once('T') {
            <time class="recorded-time" datetime=(&value) title=(&value)
                if compact { data-compact="true" }>
                <span>(if compact { time.split('.').next().unwrap_or(time).trim_end_matches('Z') } else { time.trim_end_matches('Z') })</span>
                <span class="cell-secondary">(date) (if compact { "" } else { " UTC" })</span>
            </time>
        } else {
            <span class="font-mono text-xs text-muted">(value)</span>
        }
    }
}

fn duration(nanos: u64) -> String {
    let micros = nanos / 1_000;
    format!("{}.{:03} ms", micros / 1_000, micros % 1_000)
}

fn compact_duration(nanos: u64) -> String {
    let millis = nanos / 1_000_000;
    if millis >= 60_000 {
        let secs = millis / 1_000;
        format!("{}m {}s", secs / 60, secs % 60)
    } else if millis >= 1_000 {
        format!("{}.{:02} s", millis / 1_000, (millis % 1_000) / 10)
    } else if millis > 0 {
        format!("{millis} ms")
    } else {
        duration(nanos)
    }
}

fn compact_duration_ms(ms: f64) -> String {
    if ms >= 60_000.0 {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "the compact duration display intentionally discards subsecond precision"
        )]
        let secs = (ms / 1_000.0) as u64;
        format!("{}m {}s", secs / 60, secs % 60)
    } else if ms >= 1_000.0 {
        format!("{:.2} s", ms / 1_000.0)
    } else {
        format!("{ms:.1} ms")
    }
}

const fn call_purpose(kind: mpx_graph::CallKind) -> &'static str {
    match kind {
        mpx_graph::CallKind::Turn => "Turn",
        mpx_graph::CallKind::Auxiliary => "Auxiliary",
        mpx_graph::CallKind::Compaction => "Compaction",
    }
}

fn document(
    cx: &Cx,
    title: impl Into<Cow<'static, str>>,
    script: Option<&'static str>,
    body: impl View,
) -> impl View {
    let title = title.into();
    view! {
        <!DOCTYPE html>
        <html lang="en">
            <head>
                <meta charset="utf-8">
                <meta name="viewport" content="width=device-width, initial-scale=1">
                <title>(title) " · MPX"</title>
                <link rel="icon" type="image/svg+xml" href=(FAVICON)>
                <link rel="stylesheet" href=(STYLESHEET)>
                <script src=(TIME_SCRIPT) defer="defer"></script>
                if let Some(script) = script {
                    <script src=(script) defer="defer"></script>
                }
            </head>
            <body>
                <a class="skip-link" href="#main-content">"Skip to content"</a>
                <main id="main-content" class="shell page-content" tabindex="-1">
                    (body.boxed())
                </main>
            </body>
        </html>
    }
}

fn usd(nano: u128) -> String {
    #[expect(
        clippy::cast_precision_loss,
        reason = "USD display intentionally converts nanodollar totals to floating-point dollars"
    )]
    let dollars = (nano as f64) / 1_000_000_000.0;
    format_usd(dollars)
}

fn format_usd(dollars: f64) -> String {
    if dollars == 0.0 {
        "$0".to_owned()
    } else if dollars < 0.0001 {
        format!("${dollars:.6}")
    } else if dollars < 0.01 {
        format!("${dollars:.4}")
    } else if dollars < 1.0 {
        format!("${dollars:.3}")
    } else {
        format!("${dollars:.2}")
    }
}

const fn has_incomplete_attempts(cost: &CostSummary) -> bool {
    cost.partial > 0 || cost.unavailable > 0
}

fn cost_label(cost: Option<&CostSummary>) -> String {
    let Some(amount) = cost.and_then(|cost| cost.units) else {
        return if cost.is_some_and(|cost| cost.unavailable > 0) {
            "Unavailable".into()
        } else {
            "—".into()
        };
    };
    let mut label = usd(amount);
    if cost.is_some_and(has_incomplete_attempts) {
        label.push_str(" · Partial");
    }
    label
}

fn cache_hit_label(prompt: Option<u128>, cached: Option<u128>) -> Option<String> {
    let prompt = prompt.filter(|&p| p > 0)?;
    let cached = cached.filter(|&c| c > 0)?;
    let pct = (cached.min(prompt) * 100 + prompt / 2) / prompt;
    Some(format!("{pct}%"))
}

fn usage_prompt_tokens(usage: &mpx_model::Usage) -> Option<u128> {
    usage.reported_prompt_tokens().map(u128::from)
}

fn compact_number(count: Option<u128>) -> String {
    let Some(count) = count.filter(|&count| count >= 1_000) else {
        return count.map_or_else(|| "—".to_owned(), |count| count.to_string());
    };
    // Promote values that would round to 1000 of the preceding unit.
    let (unit, suffix) = match count {
        999_995_000.. => (1_000_000_000, "B"),
        999_995.. => (1_000_000, "M"),
        _ => (1_000, "k"),
    };
    let hundredths = (count / unit) * 100 + ((count % unit) * 100 + unit / 2) / unit;
    let whole = hundredths / 100;
    let fraction = hundredths % 100;
    if fraction == 0 {
        format!("{whole}{suffix}")
    } else {
        let decimal = format!("{fraction:02}");
        format!("{whole}.{}{suffix}", decimal.trim_end_matches('0'))
    }
}

#[cfg(test)]
mod tests {
    use super::compact_number;

    #[test]
    fn compact_numbers_use_suffixes_and_promote_rounded_values() {
        for (count, expected) in [
            (42, "42"),
            (1_500, "1.5k"),
            (1_250_000, "1.25M"),
            (999_995_000, "1B"),
            (2_500_000_000, "2.5B"),
        ] {
            assert_eq!(compact_number(Some(count)), expected);
        }
    }
}
