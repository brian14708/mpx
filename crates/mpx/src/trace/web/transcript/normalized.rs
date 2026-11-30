use mpx_protocol::{
    AssistantPrefill, ModelRequest, OutputFormatKind, SamplingParams, StopReason, Tool, ToolChoice,
};
use mpx_store::{CallOutcome, CallRecord, Outcome};
use topcoat::{
    Result,
    context::Cx,
    view::{BoxView, View, ViewExt, view},
};

use super::super::outcome_badge;
use super::{content, display_response};

pub(super) fn details(
    cx: &Cx,
    call: &CallRecord,
    duration: Option<String>,
) -> Result<impl View + use<>> {
    let request = &call.request;
    let instructions = content::blocks(cx, &request.instructions)?;
    let tools = request.tools.iter().map(tool_name).collect::<Vec<_>>();
    let request_fields = request_fields(request);
    let response = display_response(&call.outcome);
    let (status, error) = match &call.outcome {
        CallOutcome::Complete { .. } => (Some(Outcome::Complete), None),
        CallOutcome::Error { error } => (Some(Outcome::Error), Some(error)),
        CallOutcome::Interrupted { error, .. } => (Some(Outcome::Interrupted), error.as_ref()),
        _ => (None, None),
    };
    let partial = status == Some(Outcome::Interrupted) && response.is_some();
    let outcome_fields = [
        (
            "Stop reason",
            response.map(|response| stop_reason(&response.stop_reason).to_owned()),
        ),
        (
            "Response ID",
            response
                .map(|response| response.id.clone())
                .filter(|id| !id.is_empty()),
        ),
        (
            "Error category",
            error.map(|error| error.kind.as_str().to_owned()),
        ),
        ("Error code", error.and_then(|error| error.code.clone())),
        (
            "Error status",
            error
                .and_then(|error| error.status)
                .map(|status| status.to_string()),
        ),
        (
            "Provider request ID",
            error.and_then(|error| error.request_id.clone()),
        ),
        (
            "Error parameter",
            error.and_then(|error| error.param.clone()),
        ),
        (
            "Retry after",
            error
                .and_then(|error| error.retry_after)
                .map(|delay| format!("{} s", delay.as_secs_f64())),
        ),
    ];
    let error_message = error.map(|error| error.message.clone());
    let has_instructions = !request.instructions.is_empty();
    let cx = cx.clone();
    Ok(view! {
        <section class="panel inspection-panel">
            <h2 class="section-title">"Normalized request"</h2>
            (fields(cx, request_fields))
            if has_instructions {
                <details class="disclosure">
                    <summary>"Instructions"</summary>
                    <div class="disclosure-body">(instructions)</div>
                </details>
            }
            if !tools.is_empty() {
                <details class="disclosure">
                    <summary>"Available tools (" (tools.len()) ")"</summary>
                    <ul class="disclosure-body">
                        for name in tools {
                            <li class="data-value wrap-anywhere"><code>(name)</code></li>
                        }
                    </ul>
                </details>
            }
        </section>
        <section class="panel inspection-panel">
            <h2 class="section-title">"Outcome"</h2>
            <div class="flex flex-wrap items-center gap-2">
                if let Some(status) = status {
                    (outcome_badge(cx, status).boxed())
                }
                if partial { <span class="section-meta">"Partial response"</span> }
                if let Some(duration) = duration {
                    <span class="message-time">(duration) " request duration"</span>
                }
            </div>
            if let Some(error) = error_message {
                <p class="notice error-notice">(error)</p>
            }
            if outcome_fields.iter().any(|(_, value)| value.is_some()) {
                (fields(cx, outcome_fields))
            }
        </section>
    })
}

fn request_fields(
    request: &ModelRequest,
) -> impl IntoIterator<Item = (&'static str, Option<String>)> + use<> {
    let format = request.output_format.as_ref();
    let continuation = request.continuation.as_ref();
    [
        (
            "Requested model",
            Some(request.model.clone()).filter(|model| !model.is_empty()),
        ),
        (
            "Submitted messages",
            Some(request.messages.len().to_string()),
        ),
        ("Stream requested", Some(yes_no(request.stream))),
        ("Requested service tier", request.service_tier.clone()),
    ]
    .into_iter()
    .chain(generation_fields(
        &request.sampling,
        request.reasoning.as_ref(),
    ))
    .chain([
        (
            "Tool choice",
            request.tool_choice.as_ref().map(|choice| match choice {
                ToolChoice::Auto => "Auto".to_owned(),
                ToolChoice::None => "None".to_owned(),
                ToolChoice::Required => "Required".to_owned(),
                ToolChoice::Named(name) => name.clone(),
                ToolChoice::Native { protocol, .. } => format!("Provider-defined ({protocol})"),
                _ => "Unknown".to_owned(),
            }),
        ),
        (
            "Parallel tool calls",
            request.parallel_tool_calls.map(yes_no),
        ),
        (
            "Output format",
            format.map(|format| {
                match format.kind {
                    OutputFormatKind::Text => "Text",
                    OutputFormatKind::JsonObject => "JSON object",
                    OutputFormatKind::JsonSchema => "JSON schema",
                    _ => "Unknown",
                }
                .to_owned()
            }),
        ),
        (
            "Output schema",
            format.and_then(|format| format.name.clone()),
        ),
        (
            "Strict output schema",
            format.and_then(|format| format.strict).map(yes_no),
        ),
        (
            "Log probabilities",
            request
                .logprobs
                .and_then(|logprobs| logprobs.enabled)
                .map(yes_no),
        ),
        (
            "Top log probabilities",
            request
                .logprobs
                .and_then(|logprobs| logprobs.top)
                .map(|count| count.to_string()),
        ),
        ("Prompt cache key", request.prompt_cache_key.clone()),
        (
            "Prompt cache retention",
            request
                .prompt_cache_retention
                .as_ref()
                .map(ToString::to_string),
        ),
        (
            "Assistant prefill",
            request.assistant_prefill.map(|prefill| {
                match prefill {
                    AssistantPrefill::Answer => "Answer",
                    AssistantPrefill::Reasoning => "Reasoning",
                    _ => "Unknown",
                }
                .to_owned()
            }),
        ),
        (
            "Previous response ID",
            continuation.map(|state| state.previous_response_id.to_string()),
        ),
        (
            "Store response",
            continuation.and_then(|state| state.store).map(yes_no),
        ),
    ])
}

fn generation_fields(
    sampling: &SamplingParams,
    reasoning: Option<&mpx_protocol::ReasoningParams>,
) -> [(&'static str, Option<String>); 11] {
    [
        (
            "Max output tokens",
            sampling.max_output_tokens.map(|count| count.to_string()),
        ),
        (
            "Temperature",
            sampling.temperature.map(|value| value.to_string()),
        ),
        ("Top P", sampling.top_p.map(|value| value.to_string())),
        ("Top K", sampling.top_k.map(|value| value.to_string())),
        ("Seed", sampling.seed.map(|value| value.to_string())),
        (
            "Presence penalty",
            sampling.presence_penalty.map(|value| value.to_string()),
        ),
        (
            "Frequency penalty",
            sampling.frequency_penalty.map(|value| value.to_string()),
        ),
        (
            "Stop sequences",
            (!sampling.stop_sequences.is_empty()).then(|| {
                sampling
                    .stop_sequences
                    .iter()
                    .map(|sequence| format!("{sequence:?}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            }),
        ),
        (
            "Reasoning effort",
            reasoning.and_then(|reasoning| reasoning.effort.clone()),
        ),
        (
            "Reasoning token budget",
            reasoning
                .and_then(|reasoning| reasoning.budget_tokens)
                .map(|count| count.to_string()),
        ),
        (
            "Reasoning summary",
            reasoning.and_then(|reasoning| reasoning.summary.clone()),
        ),
    ]
}

fn fields(
    cx: &Cx,
    fields: impl IntoIterator<Item = (&'static str, Option<String>)>,
) -> BoxView<'static> {
    let fields = fields
        .into_iter()
        .filter_map(|(label, value)| value.map(|value| (label, value)))
        .collect::<Vec<_>>();
    let cx = cx.clone();
    view! {
        <dl class="event-fields">
            for (label, value) in fields {
                <div>
                    <dt class="field-label">(label)</dt>
                    <dd class="data-value wrap-anywhere">(value)</dd>
                </div>
            }
        </dl>
    }
    .boxed()
}

fn tool_name(tool: &Tool) -> String {
    match tool {
        Tool::Function { name, .. } | Tool::Custom { name, .. } => name.clone(),
        Tool::Hosted { protocol, json } => {
            let kind = json
                .get("type")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("Hosted tool");
            format!("{kind} ({protocol})")
        }
        _ => "Unknown tool".to_owned(),
    }
}

fn yes_no(value: bool) -> String {
    if value { "Yes" } else { "No" }.to_owned()
}

fn stop_reason(reason: &StopReason) -> &str {
    match reason {
        StopReason::EndTurn => "End of turn",
        StopReason::MaxTokens => "Output token limit",
        StopReason::ToolUse => "Tool use",
        StopReason::PauseTurn => "Paused",
        StopReason::StopSequence => "Stop sequence",
        StopReason::Refusal => "Refusal",
        StopReason::ContentFilter => "Content filter",
        StopReason::Incomplete => "Incomplete",
        StopReason::Other(reason) => reason,
        _ => "Unknown",
    }
}
