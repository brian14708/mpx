use mpx_model::CacheWrite;

use super::{models_dev::ULTRAFAST_RATE_CHANGE, *};

const CATALOG: &[u8] = br#"{
    "openai": {"models": {
        "gpt-6.2-sol": {"cost": {
            "input": 2, "output": 10, "cache_read": 0.1, "cache_write": 2.5,
            "tiers": [{"tier": {"type": "context", "size": 272000},
                       "input": 4, "output": 15, "cache_read": 0.2, "cache_write": 5}]
        }, "experimental": {"modes": {"flex": {
            "provider": {"body": {"service_tier": "flex"}},
            "cost": {"input": 1, "output": 5}
        }}}},
        "gpt-6.2-sol-healthcare": {"cost": {"input": 4, "output": 10}},
        "gpt-5.6-sol": {"cost": {"input": 2, "output": 10, "cache_read": 0.1},
            "experimental": {"modes": {"flex": {
                "provider": {"body": {"service_tier": "flex"}},
                "cost": {"input": 1, "output": 5, "cache_read": 0.05}
            }, "fast": {
                "provider": {"body": {"service_tier": "fast"}},
                "cost": {"input": 3, "output": 15}
            }}}},
        "shared": {"cost": {"input": 1, "output": 2, "cache_read": 0.1}}
    }},
    "anthropic": {"models": {
        "claude-opus-5-5": {"cost": {"input": 4, "output": 20, "cache_read": 0.2, "cache_write": 5},
            "experimental": {"modes": {"fast": {
                "provider": {"body": {"speed": "fast"}},
                "cost": {"input": 8, "output": 40, "cache_read": 0.4, "cache_write": 10}
            }}}},
        "shared": {"cost": {"input": 3, "output": 4}}
    }},
    "google": {"models": {
        "gemini": {"cost": {"input": 1, "output": 2}},
            "shared": {"cost": {"input": 4, "output": 5}},
        "free": {"cost": {"input": 0, "output": 0}}
    }},
    "openrouter": {"models": {
        "vendor/model-v1.2-small": {"cost": {"input": 0.0503, "output": 0.48, "cache_read": 0.018}},
        "vendor/model-v1.2-small:free": {"cost": {"input": 0, "output": 0}},
        "openrouter/free": {"cost": {"input": 0, "output": 0}},
        "other/free": {"cost": {"input": 0.1, "output": 0.2}},
        "openai/shared": {"cost": {"input": 1, "output": 9, "cache_read": 0.05}}
    }}
}"#;

fn parse(bytes: &[u8]) -> Result<Pricing, PricingError> {
    crate::ModelsDev::parse(bytes)?.pricing
}

fn input<'a>(usage: &'a Usage, model: &'a str) -> PriceRequest<'a> {
    PriceRequest {
        provider: "openai",
        protocol: Protocol::Responses,
        model,
        started_at: ULTRAFAST_RATE_CHANGE - 1,
        usage,
        reported_tier: None,
        sent_tier: None,
        cache_write_hint: CacheWriteHint::Unknown,
    }
}

#[test]
fn responds_to_cache_write_lifetime_evidence() -> Result<(), PricingError> {
    let pricing = parse(CATALOG)?;
    let usage = Usage::builder()
        .input_tokens(1_000)
        .output_tokens(200)
        .cached_input_tokens(500)
        .cache_writes(vec![
            CacheWrite::new(3_000, Some(1800)),
            CacheWrite::new(4_000, Some(43200)),
        ])
        .build();
    let mut attempt = input(&usage, "gpt-6.2-sol");
    let cost = pricing.estimate(attempt).unwrap();
    assert_eq!(cost.units, 31_550_000);
    assert!(!cost.partial);
    assert!(
        cost.applied
            .iter()
            .any(|row| row.bucket == "cache_write_43200s"
                && row.tokens == 4_000
                && !row.inferred_lifetime)
    );

    let mut usage_with_hint = usage.clone();
    usage_with_hint.cache_writes = vec![CacheWrite::new(7_000, None)];
    attempt.usage = &usage_with_hint;
    attempt.cache_write_hint = CacheWriteHint::Uniform { seconds: 43_201 };
    let cost = pricing.estimate(attempt).unwrap();
    assert_eq!(cost.units, 39_050_000);
    assert!(!cost.partial);
    assert!(
        cost.applied
            .iter()
            .any(|row| row.bucket == "cache_write_43200s"
                && row.tokens == 7_000
                && row.inferred_lifetime)
    );

    for hint in [CacheWriteHint::Mixed, CacheWriteHint::Unknown] {
        attempt.cache_write_hint = hint;
        let cost = pricing.estimate(attempt).unwrap();
        assert_eq!((cost.units, cost.partial), (21_550_000, false), "{hint:?}");
        assert_eq!(
            cost.applied.last(),
            Some(&AppliedRate {
                bucket: "cache_write_1800s".into(),
                tokens: 7_000,
                inferred_lifetime: false,
            }),
            "{hint:?}"
        );
    }
    attempt.model = "gpt-5.6-sol";
    let cost = pricing.estimate(attempt).unwrap();
    assert_eq!((cost.units, cost.partial), (4_050_000, true));
    Ok(())
}

#[test]
fn falls_back_to_the_lowest_write_price_even_if_its_lifetime_is_longer() {
    let rates = Rates::from([
        (RateBucket::Input, 1),
        (RateBucket::CacheWrite, 3),
        (RateBucket::CacheWriteLifetime(300), 4),
        (RateBucket::CacheWriteLifetime(3600), 2),
    ]);
    assert_eq!(
        cache_write_rate(&rates, None).map(|(&bucket, &rate)| (bucket.key(), rate)),
        Some(("cache_write_3600s".into(), 2))
    );
}

#[test]
fn prices_cache_writes_at_closest_catalog_lifetime() -> Result<(), PricingError> {
    let pricing = parse(CATALOG)?;
    let usage = Usage::builder().input_tokens(0).output_tokens(0).build();
    for (seconds, bucket, units) in [
        (300, "cache_write_1800s", 2_500),
        (22_500, "cache_write_1800s", 2_500),
        (22_501, "cache_write_43200s", 5_000),
        (u64::MAX, "cache_write_43200s", 5_000),
    ] {
        let mut usage = usage.clone();
        usage.cache_writes = vec![CacheWrite::new(1, Some(seconds))];
        let estimate = pricing.estimate(input(&usage, "gpt-6.2-sol")).unwrap();
        assert_eq!(
            (estimate.units, estimate.partial),
            (units, false),
            "{seconds}s"
        );
        assert_eq!(
            estimate.applied,
            [AppliedRate {
                bucket: bucket.into(),
                tokens: 1,
                inferred_lifetime: false,
            }],
            "{seconds}s"
        );
    }
    Ok(())
}

#[test]
fn combines_context_and_documented_processing_tiers() -> Result<(), PricingError> {
    let pricing = parse(CATALOG)?;
    let usage = Usage::builder()
        .input_tokens(270_000)
        .output_tokens(1_000)
        .cached_input_tokens(1_000)
        .cache_writes(vec![CacheWrite::new(1_001, Some(1800))])
        .build();
    let mut attempt = input(&usage, "gpt-6.2-sol");
    let before_change = attempt.started_at;
    let standard_units = 1_100_205_000;
    for (sent, reported, started_at, multiplier) in [
        (None, None, before_change, 1),
        (Some("priority"), None, before_change, 2),
        (Some("priority"), Some("default"), before_change, 1),
        (None, Some("ultrafast"), before_change, 3),
        (None, Some("ultrafast"), ULTRAFAST_RATE_CHANGE, 6),
    ] {
        attempt.sent_tier = sent;
        attempt.reported_tier = reported;
        attempt.started_at = started_at;
        assert_eq!(
            pricing.estimate(attempt).unwrap().units,
            standard_units * multiplier,
            "sent {sent:?}, reported {reported:?}, started at {started_at}"
        );
    }
    Ok(())
}

#[test]
fn limits_base_only_tiers_to_the_standard_context_threshold() -> Result<(), PricingError> {
    let pricing = parse(CATALOG)?;
    let mut usage = Usage::builder().output_tokens(1_000).build();
    for (prompt, standard, flex) in [
        (Some(272_000), Some(554_000_000), Some(277_000_000)),
        (Some(272_001), Some(1_103_004_000), None),
        (None, None, None),
    ] {
        usage.input_tokens = prompt;
        let mut attempt = input(&usage, "gpt-6.2-sol");
        for (tier, expected) in [("standard", standard), ("flex", flex)] {
            attempt.reported_tier = Some(tier);
            assert_eq!(
                pricing.estimate(attempt).map(|cost| cost.units),
                expected,
                "{tier} with {prompt:?} input tokens"
            );
        }
    }
    Ok(())
}

#[test]
fn resolves_catalog_service_tiers() -> Result<(), PricingError> {
    let pricing = parse(CATALOG)?;
    let usage = Usage::builder()
        .input_tokens(300_000)
        .output_tokens(1_000)
        .build();
    let mut attempt = input(&usage, "gpt-5.6-sol");
    for (sent, reported, units) in [
        (None, Some("flex"), Some(305_000_000)),
        (None, Some("fast"), Some(915_000_000)),
        (None, Some("priority"), Some(915_000_000)),
        (None, Some("unknown"), None),
        (Some("auto"), None, None),
    ] {
        attempt.sent_tier = sent;
        attempt.reported_tier = reported;
        assert_eq!(
            pricing.estimate(attempt).map(|cost| cost.units),
            units,
            "sent {sent:?}, reported {reported:?}"
        );
    }
    Ok(())
}

#[test]
fn prices_anthropic_cache_lifetimes_and_fast_mode() -> Result<(), PricingError> {
    let pricing = parse(CATALOG)?;
    let usage = Usage::builder()
        .input_tokens(100)
        .output_tokens(100)
        .cache_writes(vec![
            CacheWrite::new(4_000, Some(300)),
            CacheWrite::new(6_000, Some(3600)),
        ])
        .build();
    let mut attempt = input(&usage, "claude-opus-5-5");
    attempt.provider = "anthropic";
    attempt.protocol = Protocol::Messages;
    let standard = pricing.estimate(attempt).unwrap();
    assert_eq!(standard.units, 70_400_000);
    attempt.reported_tier = Some("fast");
    assert_eq!(pricing.estimate(attempt).unwrap().units, 140_800_000);

    let mut unsplit = usage.clone();
    unsplit.cache_writes = vec![CacheWrite::new(10_000, None)];
    attempt.usage = &unsplit;
    attempt.reported_tier = None;
    let fallback = pricing.estimate(attempt).unwrap();
    assert_eq!((fallback.units, fallback.partial), (52_400_000, false));
    attempt.cache_write_hint = CacheWriteHint::Uniform { seconds: 3600 };
    let inferred = pricing.estimate(attempt).unwrap();
    assert_eq!(inferred.units, 82_400_000);
    assert!(!inferred.partial);
    Ok(())
}

#[test]
fn rates_follow_the_serving_listing_even_when_aliases_and_names_overlap() -> Result<(), PricingError>
{
    let snapshot = crate::ModelsDev::parse(
        br#"{
        "openai":{"models":{
            "shared":{"cost":{"input":1,"output":1}},
            "team/shared":{"cost":{"input":5,"output":1}},
            "free/shared":{}
        }},
        "relay":{"models":{
            "shared":{"canonical_model_id":"openai/shared","cost":{"input":10,"output":1}},
            "id-1.2":{"cost":{"input":2,"output":1}},
            "id-1-2":{},
            "unpriced":{"cost":{"input":"opaque"}}
        }}
    }"#,
    )?;
    let pricing = snapshot.pricing?;
    let usage = Usage::builder()
        .input_tokens(1_000_000)
        .output_tokens(0)
        .build();
    for (provider, name, price) in [
        ("openai", "shared", 1),
        ("openai", "team/shared", 5),
        ("relay", "shared", 10),
        ("relay", "openai/shared", 10),
        ("relay", "id-1.2", 2),
    ] {
        let cost = pricing
            .estimate(PriceRequest {
                provider,
                ..input(&usage, name)
            })
            .unwrap();
        assert_eq!(cost.provider, provider);
        assert_eq!(
            cost.model,
            snapshot.catalog.lookup(provider, name).unwrap().listed_id
        );
        assert_eq!(cost.units, price * 1_000_000_000);
        assert!(!cost.partial);
    }
    for (provider, name) in [
        ("openai", "free/shared"),
        ("relay", "id-1-2"),
        ("relay", "id-1p2"),
        ("relay", "unpriced"),
        ("missing", "shared"),
        ("relay", "team/shared"),
    ] {
        assert!(
            pricing
                .estimate(PriceRequest {
                    provider,
                    ..input(&usage, name)
                })
                .is_none()
        );
    }
    Ok(())
}

#[test]
fn resolves_catalog_names_and_preserves_zero_cost() -> Result<(), PricingError> {
    let pricing = parse(CATALOG)?;
    let usage = Usage::builder().input_tokens(1).output_tokens(1).build();
    for (provider, name, model, units) in [
        ("openai", "gpt-6.2-sol", "gpt-6.2-sol", 12_000),
        ("openai", "gpt-6.2-sol-2026-12-04", "gpt-6.2-sol", 12_000),
        (
            "openai",
            "gpt-6.2-sol-healthcare",
            "gpt-6.2-sol-healthcare",
            14_000,
        ),
        ("google", "google/gemini", "gemini", 3_000),
        ("anthropic", "anthropic/shared@20261204", "shared", 7_000),
        ("google", "google/free", "free", 0),
        ("gemini", "shared", "shared", 9_000),
    ] {
        let cost = pricing
            .estimate(PriceRequest {
                provider,
                ..input(&usage, name)
            })
            .unwrap();
        assert_eq!(
            (cost.model.as_str(), cost.units, cost.partial),
            (model, units, false),
            "{name}"
        );
    }
    for name in [
        "opaque-id",
        "openai/claude-opus-5-5",
        "openai/custom_claude-opus-5-5",
        "relay/gpt-6.2-sol",
        "custom_claude-opus-5-5",
        "gpt-6.2-sol-2026-99-99",
        "relay/custom_shared_v2",
        "google/free",
    ] {
        assert!(pricing.estimate(input(&usage, name)).is_none(), "{name}");
    }
    Ok(())
}

#[test]
fn prices_delimited_model_variants_from_the_base_listing() -> Result<(), PricingError> {
    let pricing = parse(
        br#"{
        "openai": {"models": {
            "base-model": {"cost": {"input": 2, "output": 3}},
            "base-model-mini": {"cost": {"input": 5, "output": 7}}
        }}
    }"#,
    )?;
    let usage = Usage::builder()
        .input_tokens(1_000_000)
        .output_tokens(0)
        .build();
    for (model, expected) in [
        ("base-model-suffix", 2_000_000_000),
        ("route-tenant-base-model-serving-node", 2_000_000_000),
        ("ft:tenant:base-model:customer", 2_000_000_000),
        ("base-model-mini-serving-node", 5_000_000_000),
    ] {
        let cost = pricing
            .estimate(PriceRequest {
                provider: "openai",
                model,
                ..input(&usage, model)
            })
            .unwrap();
        assert_eq!(cost.units, expected, "{model}");
        assert_eq!(
            cost.model,
            if model.contains("mini") {
                "base-model-mini"
            } else {
                "base-model"
            }
        );
    }
    assert!(
        pricing
            .estimate(input(&usage, "route/base-modelx-serving"))
            .is_none()
    );
    Ok(())
}

#[test]
fn prices_openrouter_models_and_preserves_direct_provider_rates() -> Result<(), PricingError> {
    let pricing = parse(CATALOG)?;
    let usage = Usage::builder()
        .input_tokens(1)
        .output_tokens(1)
        .cached_input_tokens(1)
        .build();
    let mut attempt = input(&usage, "model-v1.2-small");
    attempt.protocol = Protocol::ChatCompletions;
    attempt.provider = "openrouter";
    for model in [
        "model-v1.2-small",
        "model-v1.2-small-suffix",
        "team-model-v1.2-small",
        "team-model-v1.2-small-suffix",
        "vendor/model-v1.2-small-suffix",
        "vendor/model-v1.2-small",
        "openrouter/vendor/model-v1.2-small",
    ] {
        attempt.model = model;
        let cost = pricing.estimate(attempt).unwrap();
        assert_eq!(cost.model, "vendor/model-v1.2-small");
        assert_eq!((cost.units, cost.partial), (548, false));
    }
    attempt.model = "other/model-v1.2-small";
    assert!(pricing.estimate(attempt).is_none());
    attempt.model = "openrouter/free";
    assert_eq!(pricing.estimate(attempt).unwrap().units, 0);
    attempt.provider = "openai";
    assert!(pricing.estimate(attempt).is_none());
    attempt.model = "openai/shared";
    let direct = pricing.estimate(attempt).unwrap();
    assert_eq!((direct.model.as_str(), direct.units), ("shared", 3_100));

    attempt.provider = "openrouter";
    let routed = pricing.estimate(attempt).unwrap();
    assert_eq!(
        (routed.model.as_str(), routed.units),
        ("openai/shared", 10_050)
    );
    Ok(())
}

#[test]
fn parse_rejects_empty_catalogs_and_invalid_rates() {
    assert!(parse(br#"{"relay":{"models":{"unknown":{}}}}"#).is_err());
    assert!(parse(br#"{"":{"models":{"free":{"cost":{"input":0,"output":0}}}}}"#).is_err());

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
