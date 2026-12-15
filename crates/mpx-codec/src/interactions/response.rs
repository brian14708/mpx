use crate::error::ApiErrorDetails as _;
use crate::extensions::WireFields as _;
use http::StatusCode;
use serde_json::{Map, Value, json};
use serde_with::{DeserializeFromStr, SerializeDisplay};
use strum::{AsRefStr, Display, EnumString};

use crate::{CodecContext, Result};
use mpx_model::{ApiError, Block, DiagnosticKind, Extensions, ModelResponse, StopReason, Usage};

use super::{
    PROTOCOL,
    content::{
        decode_content, decode_step, encode_content, encode_step, extra, fields, is_step, items,
        string,
    },
    invalid,
};

pub(super) fn decode(mut wire: Map<String, Value>) -> Result<ModelResponse> {
    let id = string(&mut wire, "id").ok_or_else(|| invalid("expected an interaction id"))?;
    let model = string(&mut wire, "model")
        .or_else(|| wire.get("agent").and_then(Value::as_str).map(str::to_owned))
        .unwrap_or_default();
    let status =
        string(&mut wire, "status").ok_or_else(|| invalid("expected an interaction status"))?;
    if matches!(status.parse(), Ok(InteractionStatus::Other(_))) {
        wire.insert("status".to_owned(), json!(status));
    }
    let mut content = Vec::new();
    for step in items(wire.remove("steps").unwrap_or_default()) {
        // Full interaction resources may include echoed input as well as model output.
        if step["type"] != "user_input" {
            content.extend(decode_step(step)?);
        }
    }
    // The pre-release resource listed `outputs`: content and step-like items.
    for output in items(wire.remove("outputs").unwrap_or_default()) {
        content.extend(decode_output(output)?);
    }
    let usage = decode_usage(crate::json::take_object(&mut wire, "usage"));
    let stop_reason = crate::response::normalize_tool_stop_reason(
        stop_from_status(&status),
        crate::response::has_tool_calls(&content),
    );
    Ok(ModelResponse::builder()
        .id(id)
        .model(model)
        .stop_reason(stop_reason)
        .content(content)
        .usage(usage)
        .protocol(PROTOCOL)
        .extensions(extra(wire))
        .build())
}

/// Decodes one item of the pre-release `outputs` array.
pub(super) fn decode_output(output: Value) -> Result<Vec<Block>> {
    let kind = output["type"].as_str().unwrap_or_default();
    if matches!(
        kind,
        "thought" | "function_call" | "function_result" | "model_output"
    ) || kind.ends_with("_call")
        || kind.ends_with("_result")
    {
        decode_step(output)
    } else {
        decode_content(output).map(|block| vec![block])
    }
}

pub(super) fn encode(
    response: &ModelResponse,
    request_model: &str,
    cx: &CodecContext,
) -> Result<Value> {
    let mut wire = response
        .extensions
        .response_header_wire_for(PROTOCOL, cx, "response")?;
    wire.entry("object").or_insert_with(|| json!("interaction"));
    wire.insert("id".to_owned(), json!(response.id));
    let model = if response.model.is_empty() {
        request_model
    } else {
        &response.model
    };
    if !model.is_empty() && !wire.contains_key("agent") {
        wire.insert("model".to_owned(), json!(model));
    }
    wire.insert(
        "status".to_owned(),
        json!(status_from_stop(
            &response.stop_reason,
            &response.extensions,
            cx
        )?),
    );
    wire.insert(
        "steps".to_owned(),
        json!(encode_steps(&response.content, cx)?),
    );
    wire.insert("usage".to_owned(), encode_usage(&response.usage, cx)?);
    Ok(Value::Object(wire))
}

fn encode_steps(content: &[Block], cx: &CodecContext) -> Result<Vec<Value>> {
    let mut steps = Vec::new();
    let mut output = Vec::new();
    for block in content {
        if is_step(block) {
            if !output.is_empty() {
                steps
                    .push(json!({"type": "model_output", "content": core::mem::take(&mut output)}));
            }
            if let Some(step) = encode_step(block, cx)? {
                steps.push(step);
            }
        } else if let Some(block) = encode_content(block, cx)? {
            output.push(block);
        }
    }
    if !output.is_empty() {
        steps.push(json!({"type": "model_output", "content": output}));
    }
    Ok(steps)
}

#[derive(
    Debug, Clone, PartialEq, Eq, AsRefStr, Display, EnumString, SerializeDisplay, DeserializeFromStr,
)]
#[strum(serialize_all = "snake_case")]
pub(super) enum InteractionStatus {
    InProgress,
    RequiresAction,
    Completed,
    Failed,
    Cancelled,
    Incomplete,
    RequiresContinuation,
    Queued,
    Idle,
    BudgetExceeded,
    #[strum(default, transparent)]
    Other(String),
}

pub(super) fn stop_from_status(status: &str) -> mpx_model::EnumToken<StopReason> {
    let value = match status.parse() {
        Ok(InteractionStatus::Completed) => Some(StopReason::EndTurn),
        Ok(InteractionStatus::RequiresAction) => Some(StopReason::ToolUse),
        Ok(InteractionStatus::Incomplete) => Some(StopReason::Incomplete),
        Ok(InteractionStatus::RequiresContinuation) => Some(StopReason::RequiresContinuation),
        _ => None,
    };
    mpx_model::EnumToken::from_parsed(value, status.to_owned())
}

pub(super) fn status_from_stop(
    reason: &mpx_model::EnumToken<StopReason>,
    extensions: &Extensions,
    cx: &CodecContext,
) -> Result<InteractionStatus> {
    Ok(match reason.value() {
        Some(StopReason::EndTurn | StopReason::StopSequence) => InteractionStatus::Completed,
        Some(StopReason::ToolUse | StopReason::PauseTurn) => InteractionStatus::RequiresAction,
        Some(StopReason::Incomplete | StopReason::MaxTokens | StopReason::Refusal(_)) => {
            InteractionStatus::Incomplete
        }
        Some(StopReason::RequiresContinuation) => InteractionStatus::RequiresContinuation,
        None => {
            let raw = reason.text();
            let status = raw
                .parse()
                .unwrap_or_else(|_| InteractionStatus::Other(raw.to_owned()));
            if matches!(status, InteractionStatus::Other(_))
                && extensions
                    .wire_field(PROTOCOL, "status")
                    .and_then(Value::as_str)
                    != Some(raw)
            {
                cx.diagnose(
                    DiagnosticKind::Approximated,
                    PROTOCOL,
                    "response.status",
                    "unknown stop reason mapped to incomplete",
                )?;
                InteractionStatus::Incomplete
            } else {
                status
            }
        }
    })
}

pub(super) fn decode_usage(mut wire: Map<String, Value>) -> Usage {
    let input = crate::json::take_opt_u64(&mut wire, "total_input_tokens");
    let cached = crate::json::take_opt_u64(&mut wire, "total_cached_tokens");
    let thoughts = crate::json::take_opt_u64(&mut wire, "total_thought_tokens");
    // `total_tokens` is derived from the counts on encode.
    wire.remove("total_tokens");
    Usage::builder()
        .maybe_input_tokens(input.map(|count| count.saturating_sub(cached.unwrap_or(0))))
        .maybe_cached_input_tokens(cached)
        .maybe_output_tokens(
            crate::json::take_opt_u64(&mut wire, "total_output_tokens")
                .map(|count| count.saturating_add(thoughts.unwrap_or(0))),
        )
        .maybe_reasoning_tokens(thoughts)
        .extensions(extra(wire))
        .build()
}

pub(super) fn encode_usage(usage: &Usage, cx: &CodecContext) -> Result<Value> {
    let mut wire = fields(&usage.extensions, cx, "usage")?;
    // An unreported count is left out rather than reported as zero.
    for (key, count) in [
        (
            "total_input_tokens",
            crate::usage::wire_prompt_tokens(usage),
        ),
        ("total_cached_tokens", usage.cached_input_tokens),
        (
            "total_output_tokens",
            crate::usage::wire_visible_output_tokens(usage),
        ),
        ("total_thought_tokens", usage.reasoning_tokens),
        ("total_tokens", crate::usage::wire_total_tokens(usage)),
    ] {
        if let Some(count) = count {
            wire.insert(key.to_owned(), json!(count));
        }
    }
    if usage.cache_write_tokens() != 0 {
        cx.note(
            DiagnosticKind::Approximated,
            PROTOCOL,
            "usage.cache_writes",
            "Interactions includes cache-write tokens in total_input_tokens without a separate cache-write count",
        )?;
    }
    Ok(Value::Object(wire))
}

pub(super) fn api_error(value: &Value, status: StatusCode) -> ApiError {
    let code = value["status"].as_str().or_else(|| value["code"].as_str());
    let kind = crate::error::classify(value, crate::error_kind(status));
    let message = value["message"]
        .as_str()
        .unwrap_or("Gemini interaction failed")
        .to_owned();
    ApiError::new(kind, message)
        .with_code(code)
        .with_details(value)
}
