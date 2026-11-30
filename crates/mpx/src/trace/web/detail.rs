use mpx_store::{AttemptLog, Event, RequestLog};
use serde::Deserialize;
use topcoat::{
    Result,
    context::{Cx, context},
    router::{error::not_found, page},
    view::{View, ViewExt, view},
};

use super::payload::download_link;
use super::transcript::conversation_url;
use super::{
    Viewer, document, duration, identifier, number, outcome_badge, query, recorded_time,
    token_percentage, url,
};
use crate::{OWNER, hex_bytes};

#[derive(Debug, Deserialize)]
struct RequestId {
    id: String,
}

#[page("/request")]
pub(super) async fn request_page(cx: &Cx) -> Result<impl View> {
    let RequestId { id } = query(cx)?;
    let (request, attempts) = request_metadata(cx, &id).await?;
    let store = &context::<Viewer>(cx).store;
    let selected = if let Some(key) = &request.conversation {
        store.select_conversation_call(key, Some(&id)).await?
    } else {
        None
    };
    let conversation = request
        .conversation
        .as_ref()
        .zip(selected.as_deref())
        .map(|(key, call)| conversation_url(key, Some(call)));
    Ok(document(
        cx,
        "Request",
        None,
        view! {
            <header class="page-heading">
                <div class="min-w-0">
                    <a href="/requests" class="back-link">"← Requests"</a>
                    <h1 class="page-title">"Request"</h1>
                    <p class="page-identifier">(&id)</p>
                </div>
                if let Some(conversation) = conversation {
                    <div class="heading-actions">
                        <a class="button button-primary" href=(conversation)>"View conversation"</a>
                    </div>
                }
            </header>
            (request_summary(cx, &request.event).boxed())
            <section class="panel inspection-panel" aria-labelledby="gateway-title">
                <header class="section-heading">
                    <h2 id="gateway-title" class="section-title">"Gateway"</h2>
                    (download_link(cx, &id, None).boxed())
                </header>
                (http_details(cx, &request.event).boxed())
                (event_fields(cx, &request.event, false).boxed())
                if let Some(reason) = request.raw_omission {
                    <p class="notice">"Gateway bodies omitted (" (reason) ")."</p>
                }
                if let Some(reason) = request.transcript_omission {
                    <p class="notice">"Transcript omitted (" (reason) ")."</p>
                }
            </section>
            <section class="space-y-3" aria-labelledby="upstream-title">
                <header class="section-heading">
                    <h2 id="upstream-title" class="section-title">"Upstream attempts"</h2>
                    <p class="section-meta">(attempts.len()) (if attempts.len() == 1 { " attempt" } else { " attempts" })</p>
                </header>
                if attempts.is_empty() {
                    <p class="notice">"No upstream attempts were captured."</p>
                }
                for attempt in attempts {
                    <article id=(format!("attempt-{}", attempt.ordinal)) class="panel inspection-panel">
                        <header class="section-heading">
                            <h3 class="font-semibold">"Attempt " (u64::from(attempt.ordinal) + 1)</h3>
                            <div class="heading-actions">
                                (outcome_badge(cx, attempt.event.outcome).boxed())
                                (download_link(cx, &id, Some(attempt.ordinal)).boxed())
                            </div>
                        </header>
                        (http_details(cx, &attempt.event).boxed())
                        (event_fields(cx, &attempt.event, true).boxed())
                        if let Some(estimate) = attempt.estimate {
                            (attempt_rates(cx, estimate).boxed())
                        }
                        if let Some(reason) = attempt.raw_omission {
                            <p class="notice">"Upstream bodies omitted (" (reason) ")."</p>
                        }
                    </article>
                }
            </section>
        },
    ))
}

fn request_summary(cx: &Cx, event: &Event) -> impl View + use<> {
    let fields = primary_fields(event);
    let outcome = event.outcome;
    let cx = cx.clone();
    view! {
        <dl class="summary-grid" aria-label="Request summary">
            <div class="panel metric">
                <dt class="field-label">"Outcome"</dt>
                <dd>(outcome_badge(cx, outcome).boxed())</dd>
            </div>
            for (label, value) in fields {
                <div class="panel metric">
                    <dt class="field-label">(label)</dt>
                    <dd class="metric-value">(value)</dd>
                </div>
            }
        </dl>
    }
}

fn primary_fields(event: &Event) -> [(&'static str, String); 3] {
    let status = event.http.status.map(|code| {
        http::StatusCode::from_u16(code)
            .ok()
            .and_then(|status| status.canonical_reason())
            .map_or_else(|| code.to_string(), |reason| format!("{code} {reason}"))
    });
    [
        ("HTTP status", number(status)),
        ("Duration", duration(event.duration_ns)),
        ("Requested model", number(event.model.as_deref())),
    ]
}

fn http_details(cx: &Cx, event: &Event) -> impl View + use<> {
    let http = event.http.clone();
    let content_types = |types: &[String]| (!types.is_empty()).then(|| types.join(", "));
    let fields = [
        ("Host", http.host),
        ("HTTP version", http.version),
        (
            "Request content type",
            content_types(&http.request_content_types),
        ),
        (
            "Response content type",
            content_types(&http.response_content_types),
        ),
        ("User agent", http.user_agent),
    ];
    let cx = cx.clone();
    view! {
        <div class="http-details">
            <dl>
                <dt class="field-label">"Request URL"</dt>
                <dd class="http-request-line">
                    if let Some(method) = http.method {
                        <span class="http-method">(method)</span>
                    }
                    <code class="data-value wrap-anywhere">(http.url.as_deref().unwrap_or("—"))</code>
                </dd>
            </dl>
            <dl class="event-fields">
                for (label, value) in fields {
                    if let Some(value) = value {
                        <div>
                            <dt class="field-label">(label)</dt>
                            <dd class="data-value wrap-anywhere">(value)</dd>
                        </div>
                    }
                }
            </dl>
        </div>
    }
}

fn attempt_rates(cx: &Cx, estimate: mpx_store::AttemptCost) -> impl View + use<> {
    let cx = cx.clone();
    let rows = if estimate.applied.is_empty() {
        estimate
            .rates
            .into_iter()
            .map(|(bucket, rate)| (bucket, rate, None, false))
            .collect::<Vec<_>>()
    } else {
        estimate
            .applied
            .into_iter()
            .filter_map(|applied| {
                let &rate = estimate.rates.get(&applied.bucket)?;
                Some((
                    applied.bucket,
                    rate,
                    Some(applied.tokens),
                    applied.inferred_lifetime,
                ))
            })
            .collect()
    };
    view! {
        <dl class="event-fields">
            <div class="min-w-0">
                <dt class="field-label">"Priced model"</dt>
                <dd class="data-value wrap-anywhere">(estimate.model)</dd>
            </div>
            <div class="min-w-0">
                <dt class="field-label">"Rate source"</dt>
                <dd class="data-value wrap-anywhere">(estimate.source)</dd>
            </div>
            for (bucket, rate, tokens, inferred) in rows {
                <div class="min-w-0">
                    <dt class="field-label">(bucket.replace('_', " ")) " per 1M tokens"</dt>
                    <dd class="data-value wrap-anywhere">
                        (super::usd(u128::from(rate) * 1_000))
                        if let Some(tokens) = tokens { " · " (tokens) " tokens" }
                        if inferred { " · TTL inferred from request" }
                    </dd>
                </div>
            }
        </dl>
    }
}

fn token_fields(usage: &mpx_protocol::Usage) -> [(&'static str, String); 7] {
    let prompt = usage.reported_prompt_tokens();
    [
        ("Input tokens", number(prompt)),
        ("Uncached input tokens", number(usage.input_tokens)),
        ("Output tokens", number(usage.output_tokens)),
        ("Cache read tokens", number(usage.cached_input_tokens)),
        ("Cache write tokens", number(usage.reported_cache_writes())),
        (
            "Cache hit rate",
            number(token_percentage(
                usage.cached_input_tokens.map(u128::from),
                prompt,
            )),
        ),
        ("Reasoning tokens", number(usage.reasoning_tokens)),
    ]
}

fn event_fields(cx: &Cx, event: &Event, show_primary: bool) -> impl View + use<> {
    let times = [
        ("Started", event.started_at),
        ("Completed", event.observed_at),
    ];
    let fields = [
        ("Protocol", number(event.protocol.as_deref())),
        ("Operation", number(event.operation.as_deref())),
        ("Provider", number(event.provider.as_deref())),
        ("Resolved model", number(event.response_model.as_deref())),
        ("Service tier", number(event.service_tier.as_deref())),
        (
            "Response mode",
            if event.streaming {
                "Streaming"
            } else {
                "Buffered"
            }
            .to_owned(),
        ),
        ("Estimated cost", super::cost_label(event.cost.as_ref())),
    ];
    let timings = [
        (
            "Time to first token",
            number(event.time_to_first_token_ns.map(duration)),
        ),
        (
            "Time per output token",
            number(event.time_per_output_token_ns.map(duration)),
        ),
    ];
    let fields = show_primary
        .then(|| primary_fields(event))
        .into_iter()
        .flatten()
        .chain(fields)
        .chain(token_fields(&event.usage))
        .chain(timings);
    let cache_writes = event.usage.cache_writes.clone();
    let cost_coverage = event
        .cost
        .as_ref()
        .filter(|cost| super::has_incomplete_attempts(cost))
        .map(|cost| (cost.complete, cost.partial, cost.unavailable));
    let trace_id = event.trace.map(|trace| hex_bytes(&trace.trace_id));
    let span_id = event
        .trace
        .and_then(|trace| trace.span_id)
        .map(|id| hex_bytes(&id));
    let correlation = [("Trace ID", trace_id), ("Span ID", span_id)];
    let error = event.error.clone();
    let cx = cx.clone();
    view! {
        if let Some(error) = error {
            <p class="notice error-notice">(error)</p>
        }
        <dl class="event-fields">
            for (label, nanos) in times {
                <div>
                    <dt class="field-label">(label)</dt>
                    <dd>(recorded_time(cx, nanos, false).boxed())</dd>
                </div>
            }
            for (label, value) in fields {
                <div class="min-w-0">
                    <dt class="field-label">(label)</dt>
                    <dd class="data-value wrap-anywhere">(value)</dd>
                </div>
            }
            for write in cache_writes {
                if let Some(seconds) = write.lifetime_seconds {
                    <div>
                        <dt class="field-label">"Cache write tokens (" (seconds) " s TTL)"</dt>
                        <dd class="data-value">(write.tokens)</dd>
                    </div>
                }
            }
            if let Some((priced, partial, unavailable)) = cost_coverage {
                <div>
                    <dt class="field-label">"Cost coverage"</dt>
                    <dd class="data-value">(priced) " priced · " (partial) " partial · " (unavailable) " unavailable"</dd>
                </div>
            }
            for (label, id) in correlation {
                if let Some(id) = id {
                    <div>
                        <dt class="field-label">(label)</dt>
                        <dd class="data-value wrap-anywhere"><code>(id)</code></dd>
                    </div>
                }
            }
        </dl>
    }
}

async fn request_metadata(cx: &Cx, id: &str) -> Result<(RequestLog, Vec<AttemptLog>)> {
    identifier(id)?;
    Ok(context::<Viewer>(cx)
        .store
        .request_metadata(OWNER, id)
        .await?
        .ok_or_else(not_found)?)
}

pub(super) fn detail_heading(
    cx: &Cx,
    title: &'static str,
    request_id: &str,
    selected_id: &str,
) -> impl View + use<> {
    let request = url("/request", [("id", request_id)]);
    let id = selected_id.to_owned();
    let cx = cx.clone();
    view! {
        <header class="page-heading">
            <div class="min-w-0">
                <a href=(request) class="back-link">"← Request"</a>
                <h1 class="page-title">(title)</h1>
                <p class="page-identifier">(id)</p>
            </div>
        </header>
    }
}
