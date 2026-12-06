use mpx_store::UsageSummary;
use topcoat::{
    context::Cx,
    view::{View, ViewExt, view},
};

use super::super::{
    compact_count, number,
    reuse::{AttemptHit, PrefixReuse},
    token_percentage,
};

pub(super) fn session_metrics(
    cx: &Cx,
    usage: &UsageSummary,
    reuse: &PrefixReuse,
) -> impl View + use<> {
    let prompt = usage.prompt_tokens();
    let total = [prompt, usage.output_tokens]
        .into_iter()
        .flatten()
        .reduce(u128::saturating_add);
    let cost = &usage.cost;
    let estimated = cost
        .units
        .map_or_else(|| super::super::cost_label(Some(cost)), super::super::usd);
    let coverage = [
        (cost.complete, "fully priced"),
        (cost.partial, "partially priced"),
        (cost.unavailable, "unpriced"),
    ]
    .into_iter()
    .filter(|&(count, _)| count > 0)
    .map(|(count, label)| format!("{count} {label}"))
    .collect::<Vec<_>>()
    .join(" · ");
    let coverage_class = if super::super::has_incomplete_attempts(cost) {
        "section-meta text-warning"
    } else {
        "section-meta"
    };
    let output = usage.output_tokens;
    let has_comparison = reuse.prompt > 0;
    let compared_prompt = Some(reuse.prompt);
    let reuse_rate = number(token_percentage(Some(reuse.reusable), compared_prompt));
    let hit_rate = number(token_percentage(Some(reuse.cache_reads), compared_prompt));
    let cx = cx.clone();
    view! {
        <section class="space-y-3" aria-labelledby="session-metrics-title">
            <h2 id="session-metrics-title" class="section-title">"Session metrics"</h2>
            <dl class="grid gap-3 sm:grid-cols-3">
                <div class="panel metric">
                    <dt class="field-label">"Estimated cost"</dt>
                    <dd class="metric-value">(estimated)</dd>
                    if !coverage.is_empty() {
                        <dd class=(coverage_class)>"Attempts · " (coverage)</dd>
                    }
                </div>
                <div class="panel metric">
                    <dt class="field-label">"Total tokens"</dt>
                    <dd class="metric-value">(compact_count(cx, total).boxed())</dd>
                    <dd class="section-meta">
                        (compact_count(cx, prompt).boxed()) " input · " (compact_count(cx, output).boxed()) " output"
                    </dd>
                </div>
                <div class="panel metric">
                    <dt class="field-label">"Observed cache hit rate"</dt>
                    <dd class="metric-value">(hit_rate)</dd>
                    <dd class="section-meta">
                        "Estimated prefix reuse " <strong class="data-value">(reuse_rate)</strong>
                    </dd>
                    if !has_comparison {
                        <dd class="section-meta">"No attempts with both a captured prompt and reported cache reads."</dd>
                    }
                </div>
            </dl>
        </section>
    }
}

pub(super) fn attempt_hit_rate(
    cx: &Cx,
    request_url: &str,
    attempt: AttemptHit,
    label_attempt: bool,
) -> impl View + use<> {
    let AttemptHit {
        ordinal,
        prompt,
        cache_reads,
    } = attempt;
    let observed = number(token_percentage(cache_reads, Some(prompt)));
    let href = format!("{request_url}#attempt-{ordinal}");
    let cx = cx.clone();
    view! {
        <span class="cell-secondary">
            if label_attempt {
                <a class="trace-link" href=(href)>"Attempt " (u64::from(ordinal) + 1)</a> " · "
            }
            <span title="Observed cache hit rate">"Hit " <span class="data-value">(observed)</span></span>
        </span>
    }
}
