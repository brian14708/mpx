use http::{StatusCode, Uri};
use mpx_catalog::{PriceRequest, Pricing};
use mpx_protocol::Operation;
use mpx_store::{AppliedRate, AttemptCost, AttemptLog, Bundle, CostSummary, Outcome};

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
            source: Some(mpx_store::CostSource::Estimated),
            complete: 1,
            ..CostSummary::default()
        };
    }
    attempt.estimate = estimate(pricing, attempt);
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

fn estimate(pricing: &Pricing, attempt: &AttemptLog) -> Option<AttemptCost> {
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
    Some(AttemptCost {
        units: cost.units,
        partial: cost.partial,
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
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use mpx_catalog::ModelsDev;
    use mpx_protocol::{CacheWriteHint, Protocol, Usage};
    use mpx_tower::BoxError;

    use super::*;

    const CATALOG: &[u8] = br#"{
        "openai": {"models": {"shared": {"cost": {"input": 1, "output": 2}}}},
        "anthropic": {"models": {"shared": {"cost": {"input": 3, "output": 4}}}},
        "google": {"models": {"gemini": {"cost": {"input": 1, "output": 1}}}}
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
                source: Some(mpx_store::CostSource::Estimated),
                complete: 2,
                partial: 1,
                unavailable: 1,
            })
        );
        Ok(())
    }
}
