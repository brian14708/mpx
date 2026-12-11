use http::StatusCode;
use serde_json::{Map, Value, json};
use serde_with::{DeserializeFromStr, SerializeDisplay};
use strum::{AsRefStr, Display, EnumString};

use crate::{
    AdapterContext, ApiError, ApiErrorKind, ContentBlock, DiagnosticKind, Extra, ModelResponse,
    Result, StopReason, Usage,
};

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
    Ok(ModelResponse {
        id,
        model,
        stop_reason: stop_from_status(&status),
        content,
        usage,
        extra: extra(wire),
        ..ModelResponse::default()
    })
}

/// Decodes one item of the pre-release `outputs` array.
pub(super) fn decode_output(output: Value) -> Result<Vec<ContentBlock>> {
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
    cx: &AdapterContext,
) -> Result<Value> {
    let mut wire = Extra::response_header_for(response.extra.as_ref(), PROTOCOL, cx, "response")?
        .into_fields();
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
            response.extra.as_ref(),
            cx
        )?),
    );
    wire.insert(
        "steps".to_owned(),
        json!(encode_steps(&response.content, cx)?),
    );
    wire.insert("usage".to_owned(), encode_usage(&response.usage, cx)?);
    if !response.safety.is_empty() {
        cx.diagnose(
            DiagnosticKind::Dropped,
            PROTOCOL,
            "response.safety",
            "interactions do not expose per-candidate safety ratings",
        )?;
    }
    Ok(Value::Object(wire))
}

fn encode_steps(content: &[ContentBlock], cx: &AdapterContext) -> Result<Vec<Value>> {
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

pub(super) fn stop_from_status(status: &str) -> crate::EnumToken<StopReason> {
    let value = match status.parse() {
        Ok(InteractionStatus::Completed) => Some(StopReason::EndTurn),
        Ok(InteractionStatus::RequiresAction) => Some(StopReason::ToolUse),
        Ok(InteractionStatus::Incomplete) => Some(StopReason::Incomplete),
        Ok(InteractionStatus::RequiresContinuation) => Some(StopReason::RequiresContinuation),
        _ => None,
    };
    crate::EnumToken::from_parsed(value, status.to_owned())
}

pub(super) fn status_from_stop(
    reason: &crate::EnumToken<StopReason>,
    extra: Option<&Extra>,
    cx: &AdapterContext,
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
                && Extra::field_for(extra, PROTOCOL, "status").and_then(Value::as_str) != Some(raw)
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
    Usage {
        input_tokens: input.map(|count| count.saturating_sub(cached.unwrap_or(0))),
        cached_input_tokens: cached,
        // Thought tokens are counted apart from the output; the model response's output
        // includes reasoning.
        output_tokens: crate::json::take_opt_u64(&mut wire, "total_output_tokens")
            .map(|count| count.saturating_add(thoughts.unwrap_or(0))),
        reasoning_tokens: thoughts,
        extra: extra(wire),
        ..Usage::default()
    }
}

pub(super) fn encode_usage(usage: &Usage, cx: &AdapterContext) -> Result<Value> {
    let mut wire = fields(usage.extra.as_ref(), cx, "usage")?;
    // An unreported count is left out rather than reported as zero.
    for (key, count) in [
        ("total_input_tokens", usage.wire_prompt_tokens()),
        ("total_cached_tokens", usage.cached_input_tokens),
        ("total_output_tokens", usage.wire_visible_output_tokens()),
        ("total_thought_tokens", usage.reasoning_tokens),
        ("total_tokens", usage.wire_total_tokens()),
    ] {
        if let Some(count) = count {
            wire.insert(key.to_owned(), json!(count));
        }
    }
    if usage.cache_creation_input() != 0 {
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
    let kind = ApiErrorKind::classify(value, ApiErrorKind::from_status(status));
    let message = value["message"]
        .as_str()
        .unwrap_or("Gemini interaction failed")
        .to_owned();
    ApiError::new(kind, message)
        .with_code(code)
        .with_details(value)
}
