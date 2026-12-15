//! Wire helpers shared by `OpenAI` Chat Completions and Responses codecs.

use crate::extensions::WireFields as _;
use serde_json::{Map, Value};

use crate::{CodecContext, Result};
use mpx_model::{
    DiagnosticKind, Extensions, ModelRequest, OutputFormatKind, Protocol, ServiceTier,
};

/// Supply the mention of JSON required in translated JSON mode requests.
pub(crate) fn json_mode_hint(
    req: &ModelRequest,
    protocol: Protocol,
    cx: &CodecContext,
) -> Result<Option<&'static str>> {
    if cx.preserves_native(protocol)
        || !req
            .output_format
            .as_ref()
            .is_some_and(|format| format.kind.is(OutputFormatKind::JsonObject))
    {
        return Ok(None);
    }
    let mentions_json = req
        .messages
        .iter()
        .flat_map(|message| &message.content)
        .any(|block| {
            block
                .as_text()
                .is_some_and(|part| part.text().to_ascii_lowercase().contains("json"))
        });
    if mentions_json {
        return Ok(None);
    }
    cx.diagnose(
        DiagnosticKind::Synthesized,
        protocol,
        "output_format.kind",
        "JSON mode requires a mention of JSON in the prompt, so a JSON instruction was added",
    )?;
    Ok(Some("Respond with a single JSON value."))
}

/// Keep an omitted schema name on native replay and fill it in for translation.
pub(crate) fn default_schema_name(
    schema: &mut Map<String, Value>,
    protocol: Protocol,
    cx: &CodecContext,
) {
    if !cx.preserves_native(protocol) {
        schema.entry("name").or_insert_with(|| {
            // A schema label leaves the requested output constraints intact.
            cx.report_lossless(
                DiagnosticKind::Synthesized,
                protocol,
                "output_format.name",
                "the protocol requires a schema name, so `response` was supplied",
            );
            Value::String("response".to_owned())
        });
    }
}

/// OpenAI-only request fields shared between Chat Completions and Responses.
const OPENAI_LOCAL_FIELDS: [&str; 3] = [
    "safety_identifier",
    "prompt_cache_key",
    "prompt_cache_retention",
];

fn is_recognized_cache_retention(text: &str) -> bool {
    if text == "in_memory" {
        return true;
    }
    [("h", 3600u64), ("m", 60), ("s", 1)]
        .into_iter()
        .any(|(unit, seconds)| {
            text.strip_suffix(unit)
                .and_then(|digits| digits.parse::<u64>().ok())
                .and_then(|value| value.checked_mul(seconds))
                .is_some()
        })
}

/// Moves `service_tier` out of a decoded `OpenAI` body's unknown fields.
/// OpenAI-local fields (`safety_identifier`, `prompt_cache_key`,
/// `prompt_cache_retention`) stay in `extensions` for native replay and
/// targeted OpenAI-to-OpenAI translation.
pub(crate) fn take_service_tier(
    fields: &mut Map<String, Value>,
) -> Option<mpx_model::EnumToken<ServiceTier>> {
    fields.get("service_tier")?.as_str()?;
    crate::json::take_str(fields, "service_tier").map(mpx_model::EnumToken::parse_text)
}

/// Extracts request wire fields for an `OpenAI` protocol, translating
/// OpenAI-local fields (`safety_identifier`, `prompt_cache_key`,
/// `prompt_cache_retention`) from the sibling `OpenAI` protocol without loss.
pub(crate) fn wire_fields_for_openai(
    extensions: &Extensions,
    target: Protocol,
    cx: &CodecContext,
    path: &str,
) -> Result<Map<String, Value>> {
    let sibling = match target {
        Protocol::ChatCompletions => Protocol::Responses,
        Protocol::Responses => Protocol::ChatCompletions,
        _ => return extensions.wire_fields_for(target, cx, path),
    };
    let mut transferred = Map::new();
    let mut map = if extensions.wire(sibling).is_some_and(|fields| {
        OPENAI_LOCAL_FIELDS
            .iter()
            .any(|key| fields.contains_key(*key))
    }) {
        let mut filtered = extensions.clone();
        for key in OPENAI_LOCAL_FIELDS {
            if let Some(value) = filtered.remove_wire_field(sibling, key) {
                transferred.insert(key.to_owned(), value);
            }
        }
        filtered.wire_fields_for(target, cx, path)?
    } else {
        extensions.wire_fields_for(target, cx, path)?
    };
    for (key, value) in transferred {
        map.entry(key).or_insert(value);
    }
    if !cx.preserves_native(target)
        && map
            .get("prompt_cache_retention")
            .and_then(Value::as_str)
            .is_some_and(|text| !is_recognized_cache_retention(text))
    {
        cx.diagnose(
            DiagnosticKind::Dropped,
            target,
            "prompt_cache_retention",
            "unrecognized control cannot be translated to the selected model and protocol",
        )?;
        map.remove("prompt_cache_retention");
    }
    Ok(map)
}

/// Writes `service_tier` into an `OpenAI` request body, enforcing model and
/// shared protocol behavior.
pub(crate) fn put_service_tier(
    req: &ModelRequest,
    protocol: Protocol,
    fields: &mut Map<String, Value>,
    cx: &CodecContext,
) -> Result<()> {
    let Some(tier) = &req.service_tier else {
        return Ok(());
    };
    if cx.preserves_native(protocol) {
        fields.insert(
            "service_tier".to_owned(),
            Value::String(tier.text().to_owned()),
        );
        return Ok(());
    }
    match tier.value() {
        Some(
            ServiceTier::Auto
            | ServiceTier::Default
            | ServiceTier::Flex
            | ServiceTier::Scale
            | ServiceTier::Priority,
        ) => {
            fields.insert(
                "service_tier".to_owned(),
                Value::String(crate::usage::service_tier(tier).to_owned()),
            );
        }
        Some(_) => {
            cx.diagnose(
                DiagnosticKind::Dropped,
                protocol,
                "service_tier",
                "the destination protocol does not support this service tier",
            )?;
        }
        None => {
            cx.diagnose(
                DiagnosticKind::Dropped,
                protocol,
                "service_tier",
                "unrecognized control cannot be translated to the selected model and protocol",
            )?;
        }
    }
    Ok(())
}

/// Builds the `OpenAI` `metadata` object, embedding `session_id` within `OpenAI`'s limits.
pub(crate) fn metadata(req: &ModelRequest) -> Option<Map<String, Value>> {
    let mut metadata = req.metadata.clone();
    // OpenAI allows at most 16 entries and 512 characters per value.
    if let Some(session_id) = &req.session_id
        && !session_id.is_empty()
        && session_id.chars().take(513).count() <= 512
        && (metadata.len() < 16 || metadata.contains_key("session_id"))
    {
        metadata.insert("session_id".to_owned(), Value::String(session_id.clone()));
    }
    (!metadata.is_empty()).then_some(metadata)
}
