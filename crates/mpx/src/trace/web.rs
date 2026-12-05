use std::{
    io,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    path::Path,
};

use http::{HeaderValue, header};
use mpx_protocol::BoxError;
use mpx_store::{CostSummary, Outcome, Sqlite};
use serde::de::DeserializeOwned;
use tokio::{net::TcpListener, signal};
use topcoat::{
    Result,
    context::Cx,
    router::{
        Body, LayerFn, LayerFuture, Next, Router, error::bad_request, parse_query_params,
        request::uri, response::response_headers,
    },
    view::{View, ViewExt, view},
};

mod assets;
mod browse;
mod detail;
mod payload;
mod reuse;
mod transcript;

use assets::{ASSET_CACHE, asset_route};

const STYLESHEET: &str = env!("MPX_STYLESHEET_URL");
const TIME_SCRIPT: &str = env!("MPX_TIME_SCRIPT_URL");
const REQUEST_SCRIPT: &str = env!("MPX_REQUEST_SCRIPT_URL");
const TRANSCRIPT_SCRIPT: &str = env!("MPX_TRANSCRIPT_SCRIPT_URL");
const TRACE_CACHE: HeaderValue = HeaderValue::from_static("no-store");

#[derive(Debug)]
struct Viewer {
    store: Sqlite,
    prompt_cache: reuse::PromptCache,
}

pub(super) async fn serve(path: &Path, address: SocketAddr) -> std::result::Result<(), BoxError> {
    let store = Sqlite::open_read_only(path)
        .map_err(|error| io::Error::other(format!("could not open {}: {error}", path.display())))?;
    let listener = TcpListener::bind(address).await?;
    let address = listener.local_addr()?;
    let mut terminate = signal::unix::signal(signal::unix::SignalKind::terminate())?;
    let mut router = Router::builder()
        .with(Viewer {
            store,
            prompt_cache: reuse::PromptCache::default(),
        })
        .layer(LayerFn::new(None::<&str>, viewer_headers))
        .page(browse::home)
        .page(browse::requests_page)
        .page(browse::history)
        .page(browse::sessions_page)
        .page(browse::session_page)
        .route(browse::request_snapshot)
        .page(detail::request_page)
        .page(transcript::transcript)
        .page(transcript::conversation_page)
        .route(transcript::download_atif)
        .route(payload::download_exchange)
        .route(payload::body_preview)
        .route(asset_route(
            STYLESHEET,
            "text/css; charset=utf-8",
            include_bytes!(concat!(env!("OUT_DIR"), "/tailwind.css")),
        ));
    for (path, bytes) in [
        (TIME_SCRIPT, include_bytes!("web/time.js").as_slice()),
        (REQUEST_SCRIPT, include_bytes!("web/request.js").as_slice()),
        (
            TRANSCRIPT_SCRIPT,
            include_bytes!("web/transcript.js").as_slice(),
        ),
    ] {
        router = router.route(asset_route(path, "text/javascript; charset=utf-8", bytes));
    }
    let router = router.build();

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

fn viewer_headers<'a>(cx: &'a Cx, body: Body, next: Next<'a>) -> LayerFuture<'a> {
    Box::pin(async move {
        let response = response_headers(cx);
        for (name, value) in [
            (
                header::CONTENT_SECURITY_POLICY,
                "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'",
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

fn recorded_time(cx: &Cx, nanos: u64, compact: bool) -> impl View + use<> {
    let value = if nanos == 0 {
        "—".to_owned()
    } else {
        super::format_timestamp(nanos).unwrap_or_else(|_| nanos.to_string())
    };
    let cx = cx.clone();
    view! {
        if let Some((date, time)) = value.split_once('T') {
            <time class="recorded-time cell-stack data-value" datetime=(&value) title=(&value)
                if compact { data-compact="true" }>
                <span>(if compact { time.split('.').next().unwrap_or(time).trim_end_matches('Z') } else { time.trim_end_matches('Z') })</span>
                <span class="cell-secondary">(date) (if compact { "" } else { " UTC" })</span>
            </time>
        } else {
            <span class="data-value">(value)</span>
        }
    }
}

fn duration(nanos: u64) -> String {
    let micros = nanos / 1_000;
    format!("{}.{:03} ms", micros / 1_000, micros % 1_000)
}

fn compact_duration(nanos: u64) -> String {
    let millis = nanos / 1_000_000;
    if millis >= 1_000 {
        format!("{}.{:03} s", millis / 1_000, millis % 1_000)
    } else {
        duration(nanos)
    }
}

fn document(
    cx: &Cx,
    title: &'static str,
    script: Option<&'static str>,
    body: impl View,
) -> impl View {
    let path = uri(cx).path();
    let requests = match path {
        "/" | "/requests" | "/history" => Some("page"),
        "/request" | "/transcript" => Some("location"),
        _ => None,
    };
    let sessions = match path {
        "/sessions" => Some("page"),
        "/session" | "/conversation" => Some("location"),
        _ => None,
    };
    view! {
        <!DOCTYPE html>
        <html lang="en">
            <head>
                <meta charset="utf-8">
                <meta name="viewport" content="width=device-width, initial-scale=1">
                <title>(title) " · MPX"</title>
                <link rel="stylesheet" href=(STYLESHEET)>
                <script src=(TIME_SCRIPT) defer="defer"></script>
                if let Some(script) = script {
                    <script src=(script) defer="defer"></script>
                }
            </head>
            <body>
                <a class="skip-link" href="#main-content">"Skip to content"</a>
                <header class="masthead">
                    <nav class="shell masthead-inner" aria-label="Trace navigation">
                        <a href="/" class="brand"><span class="brand-mark">"MPX"</span> <span>"Traces"</span></a>
                        <div class="primary-nav">
                            <a href="/requests" class="nav-link" if let Some(current) = requests { aria-current=(current) }>"Requests"</a>
                            <a href="/sessions" class="nav-link" if let Some(current) = sessions { aria-current=(current) }>"Sessions"</a>
                        </div>
                    </nav>
                </header>
                <main id="main-content" class="shell page-content" tabindex="-1">
                    (body.boxed())
                </main>
            </body>
        </html>
    }
}

fn usd(nano: u128) -> String {
    let fraction = format!("{:09}", nano % 1_000_000_000);
    let fraction = fraction.trim_end_matches('0');
    let whole = nano / 1_000_000_000;
    if fraction.is_empty() {
        format!("${whole}")
    } else {
        format!("${whole}.{fraction}")
    }
}

const fn has_incomplete_attempts(cost: &CostSummary) -> bool {
    cost.partial > 0 || cost.unavailable > 0
}

fn cost_label(cost: Option<&CostSummary>) -> String {
    match cost.and_then(|cost| cost.units.map(|amount| (cost, amount))) {
        Some((cost, amount)) if has_incomplete_attempts(cost) => {
            format!("{} · Partial", usd(amount))
        }
        Some((_, amount)) => usd(amount),
        None if cost.is_some_and(|cost| cost.unavailable > 0) => "Unavailable".into(),
        None => "—".into(),
    }
}

fn number(value: Option<impl ToString>) -> String {
    value.map_or_else(|| "—".to_owned(), |number| number.to_string())
}

#[allow(clippy::cast_precision_loss)]
fn token_percentage(tokens: Option<u128>, prompt_tokens: Option<u128>) -> Option<String> {
    let prompt_tokens = prompt_tokens.filter(|&count| count > 0)?;
    let percent = 100.0 * tokens? as f64 / prompt_tokens as f64;
    Some(format!("{percent:.1}%"))
}

fn outcome_badge(cx: &Cx, outcome: Outcome) -> impl View {
    view! { <span class="outcome" data-outcome=(outcome.as_str())>(outcome.as_str())</span> }
}
