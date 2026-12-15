use mpx_model::{
    CacheWrite, CacheWriteHint, EnumToken, Protocol, RequestUsageHints, ServiceTier, Usage,
};
use serde_json::{Map, Value};

pub(crate) fn service_tier(tier: &EnumToken<ServiceTier>) -> &str {
    tier.value()
        .map_or_else(|| tier.text(), AsRef::<str>::as_ref)
}

// Wire totals require the primary counters; reporting rollups can be partial.
pub(crate) fn wire_prompt_tokens(usage: &Usage) -> Option<u64> {
    usage.input_tokens.map(|_| usage.prompt_tokens())
}

pub(crate) fn wire_visible_output_tokens(usage: &Usage) -> Option<u64> {
    usage.output_tokens.map(|_| usage.visible_output_tokens())
}

pub(crate) fn wire_total_tokens(usage: &Usage) -> Option<u64> {
    usage
        .input_tokens
        .zip(usage.output_tokens)
        .map(|_| usage.total_tokens())
}

/// Extracts recognized lifetime counters without discarding unmodeled details.
pub(crate) fn take_cache_writes(
    total: Option<u64>,
    fields: &mut Map<String, Value>,
    detail_key: &str,
    lifetimes: &[(&str, u64)],
) -> Vec<CacheWrite> {
    let mut writes = Vec::new();
    if let Some(details) = fields.get_mut(detail_key).and_then(Value::as_object_mut) {
        for &(key, seconds) in lifetimes {
            if let Some(tokens) = crate::json::take_opt_u64(details, key) {
                writes.push(CacheWrite::new(tokens, Some(seconds)));
            }
        }
        if details.is_empty() {
            fields.remove(detail_key);
        }
    }
    let known = CacheWrite::total(&writes);
    if let Some(total) = total
        && (writes.is_empty() || total > known)
    {
        writes.push(CacheWrite::new(total.saturating_sub(known), None));
    }
    writes
}

/// Reads usage-related options from the encoded upstream request.
/// Unsupported formats and invalid bodies yield empty hints.
#[must_use]
pub fn request_usage_hints(
    protocol: Protocol,
    body: &serde_json::value::RawValue,
) -> RequestUsageHints {
    if !matches!(
        protocol,
        Protocol::Messages | Protocol::Responses | Protocol::ChatCompletions
    ) {
        return RequestUsageHints::default();
    }
    let raw = body.get();
    if let Some(hints) = crate::prompt_cache::unmarked_usage_hints(protocol, body) {
        return hints;
    }
    let Some(fields) = serde_json::from_str::<Value>(raw)
        .ok()
        .filter(Value::is_object)
    else {
        return RequestUsageHints::default();
    };
    usage_hints(
        protocol,
        &fields,
        crate::prompt_cache::request_cache_write_hint(protocol, &fields),
    )
}

pub(crate) fn usage_hints(
    protocol: Protocol,
    fields: &Value,
    cache_write: CacheWriteHint,
) -> RequestUsageHints {
    let string = |key| fields.get(key).and_then(Value::as_str).map(str::to_owned);
    let speed = (protocol == Protocol::Messages)
        .then(|| string("speed"))
        .flatten();
    RequestUsageHints {
        model: string("model"),
        service_tier: speed
            .or_else(|| string("service_tier"))
            .map(EnumToken::parse_text),
        cache_write,
    }
}

#[cfg(test)]
mod tests {
    use super::{CacheWriteHint, Protocol};

    #[test]
    fn usage_hints_recognize_escaped_cache_keys() {
        let body = serde_json::value::RawValue::from_string(
            r#"{"model":"m","prompt\u005fcache_options":{"mode":"implicit","ttl":"12h"}}"#
                .to_owned(),
        )
        .unwrap();
        assert_eq!(
            super::request_usage_hints(Protocol::Responses, &body).cache_write,
            CacheWriteHint::Uniform { seconds: 43_200 },
        );
    }

    #[test]
    fn explicit_responses_cache_ignores_the_unused_default_lifetime() {
        let raw = serde_json::value::RawValue::from_string(
            r#"{
            "model":"gpt-6.2-sol", "prompt_cache_options":{"mode":"explicit","ttl":"12h"},
            "input":[{"role":"user","content":[{"type":"input_text","text":"hello","prompt_cache_breakpoint":{"mode":"explicit","ttl":"30m"}}]}]
        }"#.to_owned(),
        ).unwrap();
        let hints = super::request_usage_hints(Protocol::Responses, &raw);
        assert_eq!(hints.cache_write, CacheWriteHint::Uniform { seconds: 1800 });
    }
}
