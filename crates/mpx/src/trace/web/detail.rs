use hashlink::{LinkedHashMap, LinkedHashSet, linked_hash_map::Entry};
use mpx_graph::CallKind;
use mpx_protocol::{Diagnostic, DiagnosticKind, DiagnosticSeverity, DiagnosticStage, Protocol};
use mpx_store::{Event, StreamEnd};
use serde::Deserialize;
use topcoat::{
    Result,
    context::{Cx, context},
    router::{error::not_found, page},
    view::{View, ViewExt, view},
};

use super::payload::{body_disclosures, download_link};
use super::transcript::conversation_url;
use super::{
    REQUEST_SCRIPT, Viewer, document, duration, identifier, number, outcome_badge, query,
    recorded_time, token_percentage, url,
};
use crate::{OWNER, hex_bytes};

#[derive(Debug, Deserialize)]
struct RequestId {
    id: String,
}

#[page("/request")]
pub(super) async fn request_page(cx: &Cx) -> Result<impl View> {
    let RequestId { id } = query(cx)?;
    identifier(&id)?;
    let store = &context::<Viewer>(cx).store;
    let (metadata, bodies) = tokio::try_join!(
        store.request_metadata(OWNER, &id),
        store.request_bodies(OWNER, &id),
    )?;
    let (request, attempts) = metadata.ok_or_else(not_found)?;
    let (session, conversation, transcript) = request_links(store, &id, &request).await?;
    Ok(document(
        cx,
        "Request",
        bodies
            .values()
            .any(|body| body.request || body.response)
            .then_some(REQUEST_SCRIPT),
        view! {
            <header class="page-heading">
                <div class="min-w-0">
                    <a href="/requests" class="back-link">"← Requests"</a>
                    <h1 class="page-title">"Request"</h1>
                    <p class="page-identifier">(&id)</p>
                </div>
                <div class="heading-actions">
                    if let Some(session) = session {
                        <a class="button" href=(session)>"View session"</a>
                    }
                    if let Some(conversation) = conversation {
                        <a class="button button-primary" href=(conversation)>"View conversation"</a>
                    }
                    if let Some(transcript) = transcript {
                        <a class="button button-primary" href=(transcript)>"View transcript"</a>
                    }
                </div>
            </header>
            (request_summary(cx, &request.event).boxed())
            (translation_diagnostics(cx, request.diagnostics).boxed())
            <section class="panel inspection-panel" aria-labelledby="gateway-title">
                <header class="section-heading">
                    <h2 id="gateway-title" class="section-title">"Gateway"</h2>
                    (download_link(cx, &id, None).boxed())
                </header>
                (http_details(cx, &request.event).boxed())
                (event_fields(cx, &request.event, false, request.call_kind).boxed())
                if let Some(bodies) = bodies.get(&None).copied() {
                    (body_disclosures(cx, &id, None, bodies).boxed())
                }
                if let Some(reason) = request.raw_omission {
                    <p class="notice">"Gateway bodies omitted (" (reason) ")."</p>
                }
                if request.transcript_omission.as_deref() == Some("conversation_missing") {
                    <p class="notice">"This request has no session ID, so it has no session transcript."</p>
                } else if let Some(reason) = request.transcript_omission {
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
                    <article id=(format!("attempt-{}", attempt.ordinal)) class="panel inspection-panel scroll-mt-4" tabindex="-1">
                        <header class="section-heading">
                            <h3 class="font-semibold">"Attempt " (u64::from(attempt.ordinal) + 1)</h3>
                            <div class="heading-actions">
                                (outcome_badge(cx, attempt.event.outcome).boxed())
                                (download_link(cx, &id, Some(attempt.ordinal)).boxed())
                            </div>
                        </header>
                        (http_details(cx, &attempt.event).boxed())
                        (event_fields(cx, &attempt.event, true, None).boxed())
                        if let Some(estimate) = attempt.estimate {
                            (attempt_rates(cx, estimate).boxed())
                        }
                        if let Some(bodies) = bodies.get(&Some(attempt.ordinal)).copied() {
                            (body_disclosures(cx, &id, Some(attempt.ordinal), bodies).boxed())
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

async fn request_links(
    store: &mpx_store::Sqlite,
    request_id: &str,
    request: &mpx_store::RequestLog,
) -> Result<(Option<String>, Option<String>, Option<String>)> {
    let Some(key) = &request.conversation else {
        return Ok((None, None, None));
    };
    let session = url("/session", [("id", key.conversation.as_str())]);
    let side_request = request.call_kind == Some(CallKind::Auxiliary);
    let conversation = if side_request {
        None
    } else {
        store
            .session_conversation(OWNER, &key.conversation)
            .await?
            .map(|key| conversation_url(&key, None))
    };
    let transcript = side_request.then(|| url("/transcript", [("id", request_id)]));
    Ok((Some(session), conversation, transcript))
}

type DiagnosticGroups =
    LinkedHashMap<(DiagnosticStage, DiagnosticKind, Protocol, String), LinkedHashSet<String>>;

fn translation_diagnostics(cx: &Cx, diagnostics: Vec<Diagnostic>) -> impl View + use<> {
    let mut warnings = DiagnosticGroups::new();
    let mut notes = DiagnosticGroups::new();
    for diagnostic in diagnostics {
        let groups = if diagnostic.severity == DiagnosticSeverity::Warning {
            &mut warnings
        } else {
            &mut notes
        };
        let key = (
            diagnostic.stage,
            diagnostic.kind,
            diagnostic.protocol,
            diagnostic.message,
        );
        // `or_insert_with` moves existing keys to the back of a LinkedHashMap.
        let paths = match groups.entry(key) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(LinkedHashSet::new()),
        };
        let _ = paths.replace(diagnostic.path);
    }
    let cx = cx.clone();
    view! {
        if !warnings.is_empty() {
            <section class="space-y-3" aria-labelledby="translation-warnings-title">
                <h2 id="translation-warnings-title" class="section-title">"Translation warnings"</h2>
                (diagnostic_list(cx, warnings, "notice warning-notice").boxed())
            </section>
        }
        if !notes.is_empty() {
            <details class="disclosure">
                <summary>"Translation notes"</summary>
                <div class="disclosure-body">
                    (diagnostic_list(cx, notes, "notice").boxed())
                </div>
            </details>
        }
    }
}

fn diagnostic_list(cx: &Cx, groups: DiagnosticGroups, class: &'static str) -> impl View + use<> {
    let cx = cx.clone();
    view! {
        <ul class="space-y-2" role="list">
            for ((stage, _, protocol, message), paths) in groups {
                <li class=(class)>
                    <p>(message)</p>
                    <p class="mt-1 text-xs">
                        (stage.as_str()) " · " (protocol.as_str()) " · " <code>(paths.into_iter().collect::<Vec<_>>().join(", "))</code>
                    </p>
                </li>
            }
        </ul>
    }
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
    let http = &event.http;
    let content_types = |types: &[String]| (!types.is_empty()).then(|| types.join(", "));
    let fields = [
        ("Host", http.host.clone()),
        ("HTTP version", http.version.clone()),
        (
            "Request content type",
            content_types(&http.request_content_types),
        ),
        (
            "Response content type",
            content_types(&http.response_content_types),
        ),
        ("User agent", http.user_agent.clone()),
    ];
    let method = http.method.clone();
    let url = http.url.clone();
    let cx = cx.clone();
    view! {
        <div class="http-details">
            <dl>
                <dt class="field-label">"Request URL"</dt>
                <dd class="http-request-line">
                    if let Some(method) = method {
                        <span class="http-method">(method)</span>
                    }
                    <code class="data-value wrap-anywhere">(url.as_deref().unwrap_or("—"))</code>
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
    let prompt = usage.reported_prompt_tokens().map(u128::from);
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

fn model_fields(
    event: &Event,
    call_kind: Option<CallKind>,
) -> impl Iterator<Item = (&'static str, String)> + use<> {
    [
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
    ]
    .into_iter()
    .chain(call_kind.map(|kind| ("Call kind", kind.as_str().to_owned())))
    .chain(
        event
            .stream_end
            .map(|end| ("Stream end", stream_end_label(end).to_owned())),
    )
}

const fn stream_end_label(end: StreamEnd) -> &'static str {
    match end {
        StreamEnd::Complete => "Terminal event received",
        StreamEnd::ClientCancelled => "Client stopped reading",
        StreamEnd::UpstreamTruncated => "Upstream stream truncated",
        StreamEnd::ProviderError => "Provider error",
        StreamEnd::ObservationIncomplete => "Observation incomplete",
    }
}

fn event_fields(
    cx: &Cx,
    event: &Event,
    show_primary: bool,
    call_kind: Option<CallKind>,
) -> impl View + use<> {
    let times = [
        ("Started", event.started_at),
        ("Completed", event.observed_at),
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
        .chain(model_fields(event, call_kind))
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

#[cfg(test)]
mod tests {
    use std::convert::Infallible;

    use bytes::Bytes;
    use http::{Request, Response, StatusCode, header};
    use http_body_util::{BodyExt as _, Full};
    use mpx_protocol::Translator;
    use mpx_store::{Bundle, Recorder, RecorderConfig, RequestQuery, Sqlite, StoreBackend};
    use mpx_tower::{Body, CaptureScope, ClientLayer, IngressLayer, StoreCapture, Upstream};
    use topcoat::router::{Body as ViewBody, Router, to_bytes};
    use tower::{Layer, ServiceExt as _, service_fn};

    use super::*;

    #[tokio::test]
    async fn request_page_displays_ingress_and_stream_translation_warnings() {
        const REPLAY: &str = r#"{
            "model":"m","max_tokens":32,"stream":true,
            "tools":[{"name":"lookup","input_schema":{"type":"object"}}],
            "messages":[{"role":"user","content":"hello"},
                {"role":"assistant","content":[{"type":"tool_use","id":"mpxrt_call_1","name":"lookup","input":{}}]},
                {"role":"user","content":[{"type":"tool_result","tool_use_id":"mpxrt_call_1","content":"found"}]}]
        }"#;
        const UPSTREAM: &str = concat!(
            "data: {\"id\":\"c1\",\"model\":\"m\",\"choices\":[",
            "{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"},",
            "{\"index\":1,\"delta\":{\"content\":\"other\"},\"finish_reason\":\"stop\"}]}",
            "\n\ndata: [DONE]\n\n",
        );
        let store = Sqlite::memory().await.unwrap();
        let recorder = Recorder::new(store.clone(), RecorderConfig::default()).unwrap();
        let transport = service_fn(|_: Request<Body>| async {
            Ok::<_, Infallible>(
                Response::builder()
                    .header(header::CONTENT_TYPE, "text/event-stream")
                    .body(Full::new(Bytes::from_static(UPSTREAM.as_bytes())))
                    .unwrap(),
            )
        });
        let upstream = ClientLayer::new()
            .default_upstream(Upstream::new(
                Protocol::ChatCompletions,
                "https://example.test".parse().unwrap(),
            ))
            .layer(transport);
        let gateway = IngressLayer::new(Translator::default())
            .with_store_capture(StoreCapture::new(recorder.clone()).with_limits(1, 1))
            .layer(upstream);
        let mut request = Request::post("/v1/messages")
            .body(Full::new(Bytes::from_static(REPLAY.as_bytes())))
            .unwrap();
        request.extensions_mut().insert(CaptureScope {
            owner: OWNER.into(),
            conversation: None,
        });
        let response = gateway.oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        response.into_body().collect().await.unwrap();
        assert_eq!(recorder.shutdown().await.committed, 1);

        let warned_id = add_warning_fixtures(&store).await;
        let router = Router::builder()
            .with(Viewer::new(store).await)
            .page(request_page)
            .build();
        for (id, has_warnings) in [
            (warned_id.as_str(), true),
            ("repeated", true),
            ("legacy", false),
        ] {
            let response = router
                .handle(
                    Request::get(format!("/request?id={id}"))
                        .body(ViewBody::empty())
                        .unwrap(),
                )
                .await;
            assert_eq!(response.status(), StatusCode::OK);
            let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
            let html = str::from_utf8(&bytes).unwrap();
            assert!(html.contains("This request has no session ID"));
            assert_eq!(html.contains("Translation warnings"), has_warnings);
            assert_eq!(
                html.matches("without its sealed thinking block").count(),
                usize::from(has_warnings) + usize::from(id == "repeated")
            );
            if id == "repeated" {
                assert_separate_translation_notes(html);
            }
            assert_eq!(html.contains("content.tool_use.id"), has_warnings);
            assert_eq!(html.contains("messages[1].tool_use.id"), id == "repeated");
            assert_eq!(
                html.contains("the model response can represent only one choice"),
                has_warnings
            );
            assert_eq!(html.contains("choices[1]"), has_warnings);
            if has_warnings {
                assert!(html.contains("upstream_response_decode"));
                assert!(
                    html.find("without its sealed thinking block")
                        < html.find("the model response can represent only one choice")
                );
            }
        }
    }

    fn assert_separate_translation_notes(html: &str) {
        let (before_notes, notes) = html
            .split_once(r#"<details class="disclosure"><summary>Translation notes</summary>"#)
            .unwrap();
        let (notes, _) = notes.split_once("</details>").unwrap();
        assert!(before_notes.contains(
            r#"<section class="space-y-3" aria-labelledby="translation-warnings-title">"#
        ));
        assert!(before_notes.contains(r#"id="translation-warnings-title""#));
        assert!(before_notes.contains("without its sealed thinking block"));
        assert!(!before_notes.contains("info-only.path"));
        assert!(notes.contains("without its sealed thinking block"));
        assert!(notes.contains("info-only.path"));
        assert!(!notes.contains("content.tool_use.id"));
        assert!(!notes.contains("warning-notice"));
    }

    async fn add_warning_fixtures(store: &Sqlite) -> String {
        let mut request = store
            .requests(OWNER, RequestQuery::default())
            .await
            .unwrap()
            .pop()
            .unwrap();
        let warned_id = request.request_id.clone();
        let mut repeated = request.clone();
        repeated.request_id = "repeated".into();
        let warning = repeated
            .diagnostics
            .iter()
            .find(|warning| {
                warning
                    .message
                    .contains("without its sealed thinking block")
            })
            .unwrap()
            .clone();
        let mut other_location = warning.clone();
        "messages[1].tool_use.id".clone_into(&mut other_location.path);
        let mut note = warning.clone();
        note.severity = DiagnosticSeverity::Info;
        "info-only.path".clone_into(&mut note.path);
        repeated.diagnostics.extend([warning, other_location, note]);
        request.request_id = "legacy".into();
        request.diagnostics.clear();
        store
            .ingest(
                [request, repeated]
                    .into_iter()
                    .map(|request| Bundle {
                        request,
                        attempts: vec![],
                        call: None,
                    })
                    .collect(),
            )
            .await
            .unwrap();
        warned_id
    }
}
