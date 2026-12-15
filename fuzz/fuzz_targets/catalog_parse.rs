//! Exercises models.dev parsing, model resolution, capability lookup, and pricing.
#![no_main]

use std::collections::BTreeMap;

use libfuzzer_sys::fuzz_target;
use mpx_catalog::{ModelsDev, PriceRequest};
use mpx_fuzz::PROTOCOLS;
use mpx_model::{CacheWrite, CacheWriteHint, Usage, capability::ModelMatch};
use serde_json::Value;

const MAX_PROBES: usize = 64;
const MAX_TEXT_BYTES: usize = 512;
const TIERS: [Option<&str>; 7] = [
    None,
    Some("standard"),
    Some("priority"),
    Some("auto"),
    Some("fast"),
    Some("ultrafast"),
    Some("future"),
];

fn usage(control: u64) -> Usage {
    let amount = |shift: u32| match (control >> shift) & 3 {
        0 => 0,
        1 => 1_000_000,
        2 => u64::MAX,
        _ => control,
    };
    let lifetime = match (control >> 8_u32) & 3 {
        0 => None,
        1 => Some(0),
        2 => Some(1800),
        _ => Some(u64::MAX),
    };
    Usage::builder()
        .input_tokens(amount(0))
        .output_tokens(amount(2))
        .cached_input_tokens(amount(4))
        .cache_writes(vec![CacheWrite::new(amount(6), lifetime)])
        .build()
}

fn cache_write_hint(control: u64) -> CacheWriteHint {
    match (control >> 10_u32) & 7 {
        0 => CacheWriteHint::Unknown,
        1 => CacheWriteHint::Mixed,
        2 => CacheWriteHint::Uniform { seconds: 0 },
        3 => CacheWriteHint::Uniform { seconds: 1800 },
        4 => CacheWriteHint::Uniform { seconds: u64::MAX },
        _ => CacheWriteHint::Unknown,
    }
}

fuzz_target!(|data: &[u8]| {
    let Ok(snapshot) = ModelsDev::parse(data) else {
        return;
    };
    let document: BTreeMap<String, Value> =
        serde_json::from_slice(data).expect("a parsed catalog is a provider map");
    let control = data
        .iter()
        .fold(0_u64, |state, byte| state.rotate_left(7) ^ u64::from(*byte));
    let usage = usage(control);
    let started_at = match (control >> 16_u32) & 3 {
        0 => 0,
        1 => control,
        2 => 1_803_888_000_000_000_000,
        _ => u64::MAX,
    };
    let protocol = PROTOCOLS[(control as usize >> 20) % PROTOCOLS.len()];
    let mut probes = 0;

    for (provider, entry) in &document {
        if provider.trim().is_empty() || provider.len() > MAX_TEXT_BYTES {
            continue;
        }
        let Some(models) = entry.get("models").and_then(Value::as_object) else {
            continue;
        };
        for (id, model) in models {
            if !model.is_object() || id.trim().is_empty() || id.len() > MAX_TEXT_BYTES {
                continue;
            }
            let info = snapshot
                .catalog
                .lookup(provider, id)
                .expect("listed model resolves");
            assert_eq!(info.listed_id, *id);
            assert_eq!(
                snapshot.catalog.canonical_name(provider, id),
                Some(info.canonical_name.as_str())
            );
            for protocol in PROTOCOLS {
                let profile = snapshot
                    .catalog
                    .model_capabilities(provider, id, protocol)
                    .expect("listed model has capabilities");
                assert_eq!(profile.max_output_tokens, info.max_output_tokens);
                let route = snapshot.catalog.model_capabilities_for_route(
                    (provider, id),
                    (provider, id),
                    protocol,
                );
                assert_eq!(route.model_match, ModelMatch::Equivalent);
            }
            for query in [
                format!("{provider}/{id}"),
                format!("{id}-2026-12-31"),
                format!("{id}@20240229"),
                format!("route-{id}-serving"),
            ] {
                if let Some(found) = snapshot.catalog.lookup(provider, &query) {
                    assert!(!found.listed_id.is_empty());
                    assert!(!found.canonical_name.is_empty());
                }
            }
            if let Ok(pricing) = &snapshot.pricing {
                assert!(pricing.source().starts_with("models.dev@sha256:"));
                let estimate = pricing.estimate(PriceRequest {
                    provider,
                    protocol,
                    model: id,
                    started_at,
                    usage: &usage,
                    reported_tier: TIERS[(control as usize >> 24) % TIERS.len()],
                    sent_tier: TIERS[(control as usize >> 27) % TIERS.len()],
                    cache_write_hint: cache_write_hint(control),
                });
                if let Some(estimate) = estimate {
                    assert!(!estimate.provider.is_empty());
                    assert_eq!(estimate.source, pricing.source());
                }
            }
            probes += 1;
            if probes >= MAX_PROBES {
                break;
            }
        }
        if probes >= MAX_PROBES {
            break;
        }
    }
});
