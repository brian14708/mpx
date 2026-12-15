use http::{StatusCode, Uri};
use mpx_catalog::{PriceRequest, Pricing};
use mpx_codec::Operation;
use mpx_store::{AppliedRate, AttemptCost, AttemptLog, Bundle, CostSource, CostSummary, Outcome};

use crate::provider::{CatalogOrigin, catalog_origin};

pub(crate) fn price_bundle(pricing: &Pricing, bundle: &mut Bundle) {
    let mut total = CostSummary::default();
    for attempt in &mut bundle.attempts {
        if attempt.event.operation.as_deref() == Some(Operation::Generate.as_str()) {
            let summary = price_attempt(pricing, attempt);
            total.add(&summary);
            attempt.event.cost = Some(summary);
        }
    }
    bundle.request.event.cost = (total != CostSummary::default()).then_some(total);
}

/// Fill only unavailable attempts in a viewer snapshot. Retain frozen rates and
/// any reported costs, including zero-cost rejections and partial estimates.
pub(super) fn fill_missing(
    pricing: &Pricing,
    total: &mut CostSummary,
    attempts: &mut [AttemptLog],
) {
    for attempt in attempts {
        if total.unavailable == 0 {
            break;
        }
        if attempt.estimate.is_some()
            || !attempt
                .event
                .cost
                .as_ref()
                .is_some_and(|cost| cost.unavailable == 1 && cost.units.is_none())
            || attempt.event.operation.as_deref() != Some(Operation::Generate.as_str())
        {
            continue;
        }
        let summary = price_attempt(pricing, attempt);
        if summary.units.is_some() {
            total.unavailable -= 1;
            total.add(&summary);
            attempt.event.cost = Some(summary);
        }
    }
}

fn price_attempt(pricing: &Pricing, attempt: &mut AttemptLog) -> CostSummary {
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
            source: Some(CostSource::Estimated),
            complete: 1,
            ..CostSummary::default()
        };
    }
    let Some((estimate, source)) = estimate(pricing, attempt) else {
        attempt.estimate = None;
        return CostSummary {
            unavailable: 1,
            ..CostSummary::default()
        };
    };
    let complete = attempt.event.outcome == Outcome::Complete
        && !attempt.usage_incomplete
        && !estimate.partial;
    let units = u128::from(estimate.units);
    attempt.estimate = Some(estimate);
    CostSummary {
        units: Some(units),
        source: Some(source),
        complete: u64::from(complete),
        partial: u64::from(!complete),
        unavailable: 0,
    }
}

fn estimate(pricing: &Pricing, attempt: &AttemptLog) -> Option<(AttemptCost, CostSource)> {
    let event = &attempt.event;
    let provider = event.provider.as_deref()?;
    let (provider, source) = match event.http.url.as_deref() {
        Some(url) => match catalog_origin(provider, &url.parse::<Uri>().ok()?)? {
            CatalogOrigin::Known(id) => (id, CostSource::Estimated),
            CatalogOrigin::Reference(id) => (id, CostSource::Reference),
        },
        None => (provider, CostSource::Estimated),
    };
    let protocol = event.protocol.as_deref()?.parse().ok()?;
    let model = event.response_model.as_deref().or(event.model.as_deref())?;
    let cost = pricing.estimate(PriceRequest {
        provider,
        protocol,
        model,
        started_at: event.started_at,
        usage: &event.usage,
        reported_tier: event.service_tier.as_deref(),
        sent_tier: attempt.sent_tier.as_deref(),
        cache_write_hint: attempt.cache_write_hint,
    })?;
    let estimate = AttemptCost {
        units: cost.units,
        partial: cost.partial,
        provider: cost.provider,
        model: cost.model,
        source: cost.source,
        rates: cost.rates,
        applied: cost
            .applied
            .into_iter()
            .map(|rate| AppliedRate {
                bucket: rate.bucket,
                tokens: rate.tokens,
                inferred_lifetime: rate.inferred_lifetime,
            })
            .collect(),
    };
    Some((estimate, source))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use mpx_catalog::ModelsDev;
    use mpx_model::{CacheWriteHint, Protocol, Usage};
    use mpx_tower::BoxError;

    use super::*;

    const CATALOG: &[u8] = br#"{
        "openai": {"models": {"shared": {"cost": {"input": 1, "output": 2}}}},
        "anthropic": {"models": {"shared": {"cost": {"input": 3, "output": 4}}}},
        "google": {"models": {"gemini": {"cost": {"input": 1, "output": 1}}}},
        "openrouter": {"models": {
            "shared": {"cost": {"input": 4, "output": 6}},
            "vendor/model-v1.2-small": {"cost": {"input": 0.05, "output": 0.48, "cache_read": 0.018}}
        }}
    }"#;

    fn input(usage: &Usage, model: &str) -> AttemptLog {
        let start = 0;
        AttemptLog {
            ordinal: 0,
            estimate: None,
            event: mpx_store::RequestCompletion {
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
                extensions: mpx_model::Extensions::new(),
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
    fn only_custom_endpoints_use_openrouter_as_a_reference() -> Result<(), BoxError> {
        let pricing = ModelsDev::parse(CATALOG)?.pricing?;
        let mut attempt = input(
            &Usage::builder().input_tokens(1).output_tokens(1).build(),
            "shared",
        );
        for (host, expected) in [
            (
                "api.openai.com",
                Some(("openai", 3_000, CostSource::Estimated)),
            ),
            (
                "openrouter.ai",
                Some(("openrouter", 10_000, CostSource::Estimated)),
            ),
            (
                "custom.example",
                Some(("openrouter", 10_000, CostSource::Reference)),
            ),
            ("api.anthropic.com", None),
        ] {
            attempt.event.http.url = Some(format!("https://{host}/v1/responses"));
            let estimate = estimate(&pricing, &attempt);
            assert_eq!(
                estimate
                    .as_ref()
                    .map(|(e, source)| (e.provider.as_str(), e.units, *source)),
                expected
            );
        }
        Ok(())
    }

    #[test]
    fn custom_route_prices_the_reported_variant_without_changing_the_wire_ids()
    -> Result<(), BoxError> {
        let pricing = ModelsDev::parse(CATALOG)?.pricing?;
        let usage = Usage::builder()
            .input_tokens(1_000)
            .cached_input_tokens(10_000)
            .output_tokens(200)
            .build();
        let mut attempt = input(&usage, "routed-model");
        attempt.event.response_model = Some("model-v1.2-small-suffix".into());
        attempt.event.protocol = Some(Protocol::ChatCompletions.as_str().into());
        attempt.event.http.url = Some("https://gateway.example/v1/chat/completions".into());
        let cost = price_attempt(&pricing, &mut attempt);
        assert_eq!(cost.source, Some(CostSource::Reference));
        assert_eq!((cost.units, cost.complete), (Some(326_000), 1));
        let matched = attempt.estimate.as_ref().unwrap();
        assert_eq!(matched.provider, "openrouter");
        assert_eq!(matched.model, "vendor/model-v1.2-small");
        assert_eq!(attempt.event.provider.as_deref(), Some("openai"));
        assert_eq!(attempt.event.model.as_deref(), Some("routed-model"));
        assert_eq!(
            attempt.event.response_model.as_deref(),
            Some("model-v1.2-small-suffix")
        );
        attempt.event.http.url = Some("https://api.openai.com/v1/chat/completions".into());
        assert_eq!(price_attempt(&pricing, &mut attempt).unavailable, 1);
        Ok(())
    }

    #[test]
    fn viewer_only_fills_unavailable_attempts_and_counts_them_once() -> Result<(), BoxError> {
        let pricing = ModelsDev::parse(CATALOG)?.pricing?;
        let mut previous = input(
            &Usage::builder().input_tokens(1).output_tokens(1).build(),
            "shared",
        );
        let recorded = CostSummary {
            units: Some(10),
            source: Some(CostSource::Reported),
            complete: 1,
            ..CostSummary::default()
        };
        previous.event.cost = Some(recorded.clone());
        let mut missing = previous.clone();
        missing.event.cost = Some(CostSummary {
            unavailable: 1,
            ..CostSummary::default()
        });
        let mut unknown = missing.clone();
        unknown.event.model = Some("unknown".into());
        let mut attempts = [previous, missing, unknown];
        let mut total = CostSummary {
            unavailable: 2,
            ..recorded
        };
        fill_missing(&pricing, &mut total, &mut attempts);
        assert_eq!(attempts[0].event.cost, Some(recorded));
        assert_eq!(attempts[1].estimate.as_ref().unwrap().units, 3_000);
        assert!(attempts[2].estimate.is_none());
        fill_missing(&pricing, &mut total, &mut attempts);
        assert_eq!(total.units, Some(3_010));
        assert_eq!(total.source, None);
        assert_eq!((total.complete, total.unavailable), (2, 1));
        Ok(())
    }

    #[test]
    fn prices_each_attempt_and_rolls_up_coverage() -> Result<(), BoxError> {
        let pricing = ModelsDev::parse(CATALOG)?.pricing?;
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

        price_bundle(&pricing, &mut bundle);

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
                source: Some(CostSource::Estimated),
                complete: 2,
                partial: 1,
                unavailable: 1,
            })
        );
        Ok(())
    }
}
