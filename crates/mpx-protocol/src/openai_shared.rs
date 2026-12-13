//! Wire helpers shared by `OpenAI` Chat Completions and Responses codecs.

use serde_json::{Map, Value};

use crate::{
    CodecContext, ContentBlock, EnumToken, ModelRequest, OutputFormatKind, PromptCachePolicy,
    Protocol, ReasoningEffort, Result,
    reasoning::{diagnose_effort_mapping, provider_effort_label},
};

pub(crate) const JSON_MODE_HINT: &str = "Respond with a single JSON value.";

/// Maps a known effort to the destination profile and preserves native labels for unknown efforts.
pub(crate) fn reasoning_effort(
    effort: &EnumToken<ReasoningEffort>,
    native: bool,
    protocol: Protocol,
    cx: &CodecContext,
) -> Result<Option<String>> {
    let Some(&requested) = effort.value() else {
        return Ok(native.then(|| effort.text().to_owned()));
    };
    let supported = cx.model_capabilities(protocol).reasoning_efforts;
    let target = supported.nearest(requested).unwrap_or(requested);
    diagnose_effort_mapping(requested, target, protocol, cx)?;
    Ok(Some(provider_effort_label(&target).to_owned()))
}

/// Whether `OpenAI` JSON mode needs the codec to add a mention of JSON.
pub(crate) fn needs_json_hint(req: &ModelRequest) -> bool {
    req.output_format
        .as_ref()
        .is_some_and(|format| format.kind.is(OutputFormatKind::JsonObject))
        && !req
            .messages
            .iter()
            .flat_map(|message| &message.content)
            .any(|block| {
                matches!(block, ContentBlock::Text { text, .. } if text.to_ascii_lowercase().contains("json"))
            })
}

/// Moves the string fields Chat Completions and Responses share out of a
/// decoded body's unknown fields.
pub(crate) fn take_shared_fields(req: &mut ModelRequest, fields: &mut Map<String, Value>) {
    if let Some(Value::String(value)) = fields.get("prompt_cache_retention") {
        req.prompt_cache
            .get_or_insert_with(PromptCachePolicy::default)
            .retention = Some(EnumToken::parse_text(value.clone()));
        fields.remove("prompt_cache_retention");
    }
    if let Some(Value::String(value)) = fields.get("service_tier") {
        req.service_tier = Some(value.as_str().into());
        fields.remove("service_tier");
    }
    if let Some(Value::String(value)) = fields.get("prompt_cache_key") {
        req.prompt_cache
            .get_or_insert_with(PromptCachePolicy::default)
            .key = Some(value.clone());
        fields.remove("prompt_cache_key");
    }
    if let Some(Value::String(value)) = fields.get("safety_identifier") {
        req.safety_identifier = Some(value.clone());
        fields.remove("safety_identifier");
    }
}

/// Writes the fields Chat Completions and Responses share into a body.
pub(crate) fn put_shared_fields(req: &ModelRequest, fields: &mut Map<String, Value>) {
    if let Some(value) = req
        .prompt_cache
        .as_ref()
        .and_then(|cache| cache.key.as_ref())
    {
        fields.insert("prompt_cache_key".to_owned(), Value::String(value.clone()));
    }
    if let Some(value) = &req.safety_identifier {
        fields.insert("safety_identifier".to_owned(), Value::String(value.clone()));
    }
    if let Some(tier) = &req.service_tier {
        fields.insert(
            "service_tier".to_owned(),
            serde_json::json!(tier.wire_text()),
        );
    }
    if let Some(retention) = req
        .prompt_cache
        .as_ref()
        .and_then(|cache| cache.retention.as_ref())
    {
        fields.insert(
            "prompt_cache_retention".to_owned(),
            Value::String(retention.text().to_owned()),
        );
    }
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
