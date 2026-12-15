use crate::extensions::WireFields as _;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::{
    CodecContext, Endpoint, Error, Result, gemini,
    json::insert_option,
    provider::{encode_effort, encode_summary},
    session::take_session_id,
};
use mpx_model::{
    Block, DiagnosticKind, Extensions, Message, ModelRequest, ModelResponse, OutputFormat,
    OutputFormatKind, ReasoningParams, Role, SamplingParams, StopReason, Tool, ToolChoice,
};

use super::{
    CONTINUATION_TOKEN_FIELD, PROTOCOL,
    content::{
        decode_content, decode_step, encode_content, encode_step, extra, fields, is_step, items,
        merge, string,
    },
    invalid,
};

#[serde_with::skip_serializing_none]
#[derive(Default, Deserialize, Serialize)]
struct GenerationConfig {
    max_output_tokens: Option<u32>,
    seed: Option<i64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    stop_sequences: Vec<String>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    #[serde(default, deserialize_with = "crate::json::present_value")]
    thinking_level: Option<Value>,
    #[serde(default, deserialize_with = "crate::json::present_value")]
    thinking_summaries: Option<Value>,
    tool_choice: Option<Value>,
    #[serde(flatten)]
    extra: Map<String, Value>,
}

pub(crate) fn prepare_continuation(request: &mut ModelRequest, response: &ModelResponse) -> bool {
    if !matches!(
        response.stop_reason.value(),
        Some(StopReason::Incomplete | StopReason::RequiresContinuation)
    ) {
        return false;
    }
    let Some(token) = response
        .extensions
        .wire_field(PROTOCOL, CONTINUATION_TOKEN_FIELD)
        .and_then(Value::as_str)
        .filter(|token| !token.is_empty())
    else {
        return false;
    };

    if !crate::continuation::prepare_continuation_protocol(request, PROTOCOL) {
        return false;
    }
    request
        .extensions
        .insert_wire_field(PROTOCOL, CONTINUATION_TOKEN_FIELD, json!(token));
    request.messages.clear();
    request.previous_response_id = None;
    true
}

#[expect(
    clippy::too_many_lines,
    reason = "request decoding is a single pass over the interaction wire shape"
)]
pub(super) fn decode(
    endpoint: &Endpoint,
    body: &serde_json::value::RawValue,
) -> Result<ModelRequest> {
    let mut fields: Map<String, Value> = crate::json::from_raw(PROTOCOL, body)?;
    let model = string(&mut fields, "model")
        .or_else(|| endpoint.model_from_path().map(str::to_owned))
        .or_else(|| {
            fields
                .get("agent")
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .filter(|model| !model.is_empty())
        .ok_or_else(|| invalid("expected a model or agent"))?;
    let mut messages = decode_input(fields.remove("input").unwrap_or_default())?;
    if let Some(text) = string(&mut fields, "system_instruction") {
        let mut msg = Message::text(Role::System, text);
        msg.protocol = Some(PROTOCOL);
        messages.insert(0, msg);
    }
    let mut tools: Vec<_> = items(fields.remove("tools").unwrap_or_default())
        .into_iter()
        .map(decode_tool)
        .collect();
    let config = fields
        .remove("generation_config")
        .filter(|value| !value.is_null())
        .map(serde_json::from_value::<GenerationConfig>)
        .transpose()
        .map_err(|error| crate::error::json(PROTOCOL, &error))?
        .unwrap_or_default();
    let mut config = config;
    let mut reasoning_extra = Map::new();
    let thinking_level = match config.thinking_level.take() {
        Some(Value::String(text)) => Some(text),
        Some(value) => {
            reasoning_extra.insert("thinking_level".to_owned(), value);
            None
        }
        None => None,
    };
    let thinking_summaries = match config.thinking_summaries.take() {
        Some(Value::String(text)) => Some(text),
        Some(value) => {
            reasoning_extra.insert("thinking_summaries".to_owned(), value);
            None
        }
        None => None,
    };
    let reasoning = if thinking_level.is_some()
        || thinking_summaries.is_some()
        || !reasoning_extra.is_empty()
    {
        Some(
            ReasoningParams::builder()
                .maybe_effort(thinking_level.map(|text| PROTOCOL.decode_reasoning_effort(text)))
                .maybe_summary(thinking_summaries)
                .extensions(Extensions::from_wire(PROTOCOL, reasoning_extra))
                .build(),
        )
    } else {
        None
    };
    let output_format = fields
        .get("response_format")
        .cloned()
        .and_then(decode_format);
    if output_format.is_some() {
        fields.remove("response_format");
    }
    let previous_response_id = match fields.remove("previous_interaction_id") {
        Some(Value::String(id)) => Some(id),
        Some(Value::Null) | None => None,
        Some(_) => return Err(invalid("expected a string previous_interaction_id")),
    };
    let stream = crate::json::take_bool(&mut fields, "stream").unwrap_or_default();
    let metadata = crate::json::take_object(&mut fields, "user_metadata");
    let session_id = fields
        .get_mut("webhook_config")
        .and_then(Value::as_object_mut)
        .and_then(|config| config.get_mut("user_metadata"))
        .and_then(Value::as_object_mut)
        .and_then(take_session_id);
    Ok(ModelRequest::builder()
        .model(model)
        .maybe_session_id(session_id)
        .messages(messages)
        .maybe_tool_choice(
            config
                .tool_choice
                .map(|value| decode_choice(value, &mut tools, &mut config.extra)),
        )
        .tools(tools)
        .sampling(
            SamplingParams::builder()
                .maybe_max_output_tokens(config.max_output_tokens)
                .maybe_temperature(config.temperature)
                .maybe_top_p(config.top_p)
                .stop_sequences(config.stop_sequences)
                .maybe_seed(config.seed)
                .extensions(extra(config.extra))
                .build(),
        )
        .maybe_reasoning(reasoning)
        .maybe_output_format(output_format)
        .stream(stream)
        .maybe_previous_response_id(previous_response_id)
        .metadata(metadata)
        .protocol(PROTOCOL)
        .extensions(extra(fields))
        .build())
}

fn decode_input(input: Value) -> Result<Vec<Message>> {
    let mut messages: Vec<Message> = Vec::new();
    let mut loose_content = Vec::new();
    for item in items(input) {
        let kind = item["type"].as_str().unwrap_or_default();
        let role = match kind {
            "user_input" => Role::User,
            "function_result" => Role::Tool,
            "model_output" | "thought" | "function_call" => Role::Assistant,
            _ if kind.ends_with("_call") || kind.ends_with("_result") => Role::Assistant,
            _ => {
                loose_content.push(decode_content(item)?);
                continue;
            }
        };
        flush_loose_content(&mut messages, &mut loose_content);
        let extensions = if matches!(kind, "user_input" | "model_output") {
            let mut fields = item.as_object().cloned().unwrap_or_default();
            fields.remove("type");
            fields.remove("content");
            extra(fields)
        } else {
            Extensions::new()
        };
        messages.push(
            Message::builder()
                .role(role)
                .content(decode_step(item)?)
                .protocol(PROTOCOL)
                .extensions(extensions)
                .build(),
        );
    }
    flush_loose_content(&mut messages, &mut loose_content);
    Ok(messages)
}

fn flush_loose_content(messages: &mut Vec<Message>, content: &mut Vec<Block>) {
    if !content.is_empty() {
        messages.push(
            Message::builder()
                .role(Role::User)
                .content(core::mem::take(content))
                .protocol(PROTOCOL)
                .build(),
        );
    }
}

fn decode_tool(value: Value) -> Tool {
    if value["type"] == "function"
        && let Value::Object(mut fields) = value.clone()
    {
        fields.remove("type");
        return Tool::Function {
            name: string(&mut fields, "name").unwrap_or_default(),
            description: string(&mut fields, "description"),
            parameters: fields.remove("parameters").unwrap_or(Value::Null),
            strict: None,
            defer_loading: None,
            metadata: None,
            extensions: extra(fields),
        };
    }
    Tool::Hosted {
        protocol: PROTOCOL,
        json: value,
        extensions: Extensions::new(),
    }
}

fn interactions_allowed_tools(json: &Value) -> Option<(&str, &[Value])> {
    let allowed = json.get("allowed_tools")?.as_object()?;
    let mode = allowed.get("mode")?.as_str()?;
    matches!(mode, "any" | "auto" | "validated").then_some(())?;
    Some((mode, allowed.get("tools")?.as_array()?))
}

pub(crate) fn recognizes_choice(json: &Value) -> bool {
    interactions_allowed_tools(json).is_some()
}

fn decode_choice(
    value: Value,
    tools: &mut [Tool],
    extra: &mut Map<String, Value>,
) -> mpx_model::EnumToken<ToolChoice> {
    if let Some((mode, allowed)) = interactions_allowed_tools(&value)
        && let Some(names) = allowed
            .iter()
            .map(|tool| tool.as_str().map(str::to_owned))
            .collect::<Option<Vec<_>>>()
    {
        let choice = ToolChoice::AllowedFunctions {
            names,
            required: mode == "any",
        };
        if mode == "validated" {
            gemini::mark_validated(tools, &choice);
        }
        let choice = mpx_model::EnumToken::with_text(choice, mode.to_owned());
        if let Value::Object(mut fields) = value {
            let mut allowed = crate::json::take_object(&mut fields, "allowed_tools");
            allowed.remove("mode");
            allowed.remove("tools");
            if !allowed.is_empty() {
                fields.insert("allowed_tools".to_owned(), Value::Object(allowed));
            }
            if !fields.is_empty() {
                extra.insert("tool_choice".to_owned(), Value::Object(fields));
            }
        }
        return choice;
    }
    if let Value::String(text) = value {
        let choice = match text.as_str() {
            "auto" => Some(ToolChoice::Auto),
            "validated" => {
                gemini::mark_validated(tools, &ToolChoice::Auto);
                Some(ToolChoice::Auto)
            }
            "none" => Some(ToolChoice::None),
            "any" => Some(ToolChoice::Required),
            _ => None,
        };
        return mpx_model::EnumToken::from_parsed(choice, text);
    }
    let mode = value
        .pointer("/allowed_tools/mode")
        .or_else(|| value.get("mode"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    let choice = ToolChoice::Native {
        protocol: PROTOCOL,
        json: value,
    };
    match mode {
        Some(mode) => mpx_model::EnumToken::with_text(choice, mode),
        None => choice.into(),
    }
}

fn decode_format(mut value: Value) -> Option<OutputFormat> {
    if let Value::Array(formats) = &mut value
        && formats.len() == 1
    {
        value = formats.pop()?;
    }
    let Value::Object(mut fields) = value else {
        return None;
    };
    if fields.remove("type")?.as_str()? != "text" {
        return None;
    }
    let mime = string(&mut fields, "mime_type");
    let schema = fields.remove("schema");
    let kind = match (mime.as_deref(), &schema) {
        (Some("application/json") | None, Some(_)) => Some(OutputFormatKind::JsonSchema),
        (Some("application/json"), None) => Some(OutputFormatKind::JsonObject),
        (Some("text/plain") | None, None) => Some(OutputFormatKind::Text),
        (Some(_), _) => None,
    };
    Some(
        OutputFormat::builder()
            .kind(match (kind, mime) {
                (Some(kind), Some(text)) => mpx_model::EnumToken::with_text(kind, text),
                (Some(kind), None) => kind.into(),
                (None, Some(text)) => mpx_model::EnumToken::unknown(text),
                (None, None) => return None,
            })
            .maybe_schema(schema)
            .extensions(extra(fields))
            .build(),
    )
}

pub(super) fn encode(
    endpoint: &Endpoint,
    req: &ModelRequest,
    cx: &CodecContext,
) -> Result<Map<String, Value>> {
    if req.model.is_empty() {
        return Err(invalid("expected a model or agent"));
    }
    let mut wire = fields(&req.extensions, cx, "request")?;
    let model_key = if wire.contains_key("agent") {
        "agent"
    } else {
        "model"
    };
    wire.insert(model_key.to_owned(), json!(req.model));
    if req.stream {
        wire.insert("stream".to_owned(), Value::Bool(true));
    }
    wire.remove("previous_interaction_id");
    if let Some(id) = &req.previous_response_id {
        wire.insert("previous_interaction_id".to_owned(), json!(id));
    } else if cx
        .source_protocol()
        .is_some_and(|source| source != PROTOCOL)
        && wire.get("background") != Some(&Value::Bool(true))
        && !wire.contains_key(CONTINUATION_TOKEN_FIELD)
    {
        wire.entry("store").or_insert(Value::Bool(false));
    }
    if !req.metadata.is_empty() {
        wire.insert("user_metadata".to_owned(), json!(req.metadata));
    }
    if let Some(session_id) = &req.session_id
        && !session_id.is_empty()
        && let Some(config) = wire
            .get_mut("webhook_config")
            .and_then(Value::as_object_mut)
        && let Some(metadata) = config
            .entry("user_metadata")
            .or_insert_with(|| Value::Object(Map::new()))
            .as_object_mut()
    {
        metadata.insert("session_id".to_owned(), Value::String(session_id.clone()));
    }
    let mut instructions = Vec::new();
    let (leading, history) = crate::message::split_instruction_prefix(&req.messages);
    for message in leading {
        if message.extensions.has_wire_payload_fields() {
            cx.diagnose(
                DiagnosticKind::Dropped,
                PROTOCOL,
                "system_instruction",
                "system instructions do not support message metadata",
            )?;
        }
        append_instructions(&message.content, &mut instructions, cx)?;
    }
    let input = encode_input(history, leading.len(), cx)?;
    insert_option(&mut wire, "input", input);
    if !instructions.is_empty() {
        wire.insert(
            "system_instruction".to_owned(),
            json!(instructions.join("\n\n")),
        );
    }
    let validated = gemini::validated_mode(&req.tools, req.tool_choice(), PROTOCOL, cx)?;
    let tools: Vec<_> = req
        .tools
        .iter()
        .filter_map(|tool| encode_tool(tool, cx).transpose())
        .collect::<Result<_>>()?;
    endpoint.validate_callable(
        req.tool_choice(),
        tools.iter().map(|tool| {
            tool.get("type")
                .filter(|kind| *kind == "function")
                .and_then(|_| tool["name"].as_str())
        }),
    )?;
    let generation_config = encode_config(req, &tools, validated, cx)?;
    if !tools.is_empty() {
        wire.insert("tools".to_owned(), json!(tools));
    }
    if let Some(format) = &req.output_format {
        wire.insert("response_format".to_owned(), encode_format(format, cx)?);
    }
    insert_option(&mut wire, "generation_config", generation_config);
    Ok(wire)
}

fn append_instructions(
    blocks: &[Block],
    instructions: &mut Vec<String>,
    cx: &CodecContext,
) -> Result<()> {
    for block in blocks {
        if let Block::Text(part) = block {
            if part.extensions.has_wire_payload_fields() {
                cx.diagnose(
                    DiagnosticKind::Dropped,
                    PROTOCOL,
                    "system_instruction",
                    "system instructions do not support content metadata",
                )?;
            }
            instructions.push(part.text().to_owned());
        } else {
            cx.diagnose(
                DiagnosticKind::Dropped,
                PROTOCOL,
                "system_instruction",
                "system instructions only support text",
            )?;
        }
    }
    Ok(())
}

fn encode_input(
    messages: &[Message],
    first_turn: usize,
    cx: &CodecContext,
) -> Result<Option<Value>> {
    let mut steps = Vec::new();
    for (index, message) in messages.iter().enumerate() {
        let reminder;
        let message = if message.role.is_instruction() {
            reminder = crate::message::instruction_reminder(
                message,
                PROTOCOL,
                format!("messages[{}].role", first_turn + index),
                cx,
            )?;
            &reminder
        } else {
            message
        };
        let kind = if message.role.is(Role::Assistant) {
            "model_output"
        } else {
            "user_input"
        };
        let mut content = Vec::new();
        for block in &message.content {
            if is_step(block) {
                flush_step(&mut steps, &mut content, kind, message, cx)?;
                if let Some(step) = encode_step(block, cx)? {
                    steps.push(step);
                }
            } else if let Some(value) = encode_content(block, cx)? {
                content.push(value);
            }
        }
        flush_step(&mut steps, &mut content, kind, message, cx)?;
    }
    if let [step] = steps.as_slice()
        && step["type"] == "user_input"
        && step.as_object().is_some_and(|map| map.len() == 2)
    {
        let content = &step["content"];
        if let Some([single]) = content.as_array().map(Vec::as_slice)
            && single["type"] == "text"
            && single.as_object().is_some_and(|map| map.len() == 2)
        {
            return Ok(Some(single["text"].clone()));
        }
        return Ok(Some(content.clone()));
    }
    Ok((!steps.is_empty()).then_some(Value::Array(steps)))
}

fn flush_step(
    steps: &mut Vec<Value>,
    content: &mut Vec<Value>,
    kind: &str,
    message: &Message,
    cx: &CodecContext,
) -> Result<()> {
    if !content.is_empty() {
        steps.push(merge(
            json!({"type": kind, "content": core::mem::take(content)}),
            &message.extensions,
            cx,
            "input",
        )?);
    }
    Ok(())
}

fn encode_tool(tool: &Tool, cx: &CodecContext) -> Result<Option<Value>> {
    match tool {
        Tool::Function {
            name,
            description,
            parameters,
            defer_loading,
            extensions,
            ..
        } => {
            if defer_loading.is_some() {
                cx.diagnose(
                    DiagnosticKind::Dropped,
                    PROTOCOL,
                    "tools",
                    "function tools do not support deferred loading",
                )?;
            }
            let mut value = json!({"type": "function", "name": name});
            if let Some(description) = description {
                value["description"] = json!(description);
            }
            if !parameters.is_null() {
                value["parameters"] = parameters.clone();
            }
            merge(value, extensions, cx, "tools").map(Some)
        }
        Tool::Hosted {
            protocol: PROTOCOL,
            json,
            ..
        } => Ok(Some(json.clone())),
        Tool::Hosted { json, .. }
            if json["type"]
                .as_str()
                .is_some_and(|kind| kind.starts_with("web_search"))
                || json.get("googleSearch").is_some()
                || json.get("google_search").is_some() =>
        {
            cx.diagnose(
                DiagnosticKind::Approximated,
                PROTOCOL,
                "tools",
                "a hosted web-search tool was translated to google_search",
            )?;
            Ok(Some(json!({"type": "google_search"})))
        }
        _ => {
            cx.diagnose(
                DiagnosticKind::Dropped,
                PROTOCOL,
                "tools",
                "unsupported tool declaration",
            )?;
            Ok(None)
        }
    }
}

fn encode_choice(
    choice: &ToolChoice,
    tools: &[Value],
    validated: bool,
    cx: &CodecContext,
) -> Result<Option<Value>> {
    let value = match choice {
        ToolChoice::Auto => json!("auto"),
        ToolChoice::None => json!("none"),
        ToolChoice::Required => json!("any"),
        ToolChoice::Named(name) => json!({"allowed_tools": {"mode": "any", "tools": [name]}}),
        ToolChoice::NamedCustom(_) => {
            return Err(Error::InvalidRequest {
                protocol: Some(PROTOCOL),
                message: "this protocol cannot require a free-form custom tool".to_owned(),
            });
        }
        ToolChoice::AllowedFunctions { names, required } => {
            let names: Vec<_> = names
                .iter()
                .filter(|name| {
                    tools.iter().any(|tool| {
                        tool["type"] == "function" && tool["name"].as_str() == Some(name)
                    })
                })
                .collect();
            if names.is_empty() {
                json!("none")
            } else {
                let mode = if *required {
                    "any"
                } else if validated {
                    "validated"
                } else {
                    "auto"
                };
                json!({"allowed_tools": {"mode":mode, "tools": names}})
            }
        }
        ToolChoice::Native {
            protocol: PROTOCOL,
            json,
            ..
        } => json.clone(),
        ToolChoice::Native { .. } => {
            cx.diagnose(
                DiagnosticKind::Dropped,
                PROTOCOL,
                "tool_choice",
                "tool choice belongs to another protocol",
            )?;
            return Ok(None);
        }
    };
    Ok(Some(value))
}

fn encode_format(format: &OutputFormat, cx: &CodecContext) -> Result<Value> {
    let mime = match format.kind.value() {
        Some(OutputFormatKind::Text) => "text/plain",
        Some(OutputFormatKind::JsonObject | OutputFormatKind::JsonSchema) => "application/json",
        None => format.kind.text(),
    };
    let mut value = json!({"type": "text", "mime_type": mime});
    if let Some(schema) = &format.schema {
        value["schema"] = schema.clone();
    }
    merge(value, &format.extensions, cx, "response_format")
}

#[expect(
    clippy::too_many_lines,
    reason = "configuration encoding keeps related controls together"
)]
fn encode_config(
    req: &ModelRequest,
    tools: &[Value],
    validated: bool,
    cx: &CodecContext,
) -> Result<Option<Value>> {
    let sampling = &req.sampling;
    for (present, name) in [
        (sampling.top_k.is_some(), "top_k"),
        (req.parallel_tool_calls.is_some(), "parallel_tool_calls"),
    ] {
        if present {
            cx.diagnose(
                DiagnosticKind::Dropped,
                PROTOCOL,
                name,
                "generation control is unavailable",
            )?;
        }
    }
    let mut extension = fields(&sampling.extensions, cx, "generation_config")?;
    if let Some(reasoning) = &req.reasoning {
        crate::json::merge_missing(
            &mut extension,
            fields(&reasoning.extensions, cx, "generation_config.reasoning")?,
        );
    }
    let effort = req
        .reasoning
        .as_ref()
        .and_then(|reasoning| reasoning.effort.as_ref());
    let thinking_level = effort
        .map(|effort| encode_effort(effort, PROTOCOL, cx))
        .transpose()?
        .flatten();
    let thinking_off = req.reasoning_effort() == Some(mpx_model::ReasoningEffort::Off)
        || thinking_level.as_deref() == Some("none");
    let thinking_summaries = if thinking_off && !cx.preserves_native(PROTOCOL) {
        if req
            .reasoning
            .as_ref()
            .and_then(|reasoning| reasoning.summary.as_ref())
            .is_some()
        {
            cx.diagnose(
                DiagnosticKind::Dropped,
                PROTOCOL,
                "reasoning.summary",
                "reasoning summary preference was omitted because thinking is disabled",
            )?;
        }
        None
    } else {
        req.reasoning
            .as_ref()
            .and_then(|reasoning| reasoning.summary.as_ref())
            .map(|summary| encode_summary(summary, PROTOCOL, cx))
            .transpose()?
            .flatten()
            .map(str::to_owned)
    };
    if req
        .reasoning
        .as_ref()
        .and_then(|reasoning| reasoning.effort.as_ref())
        .is_some()
    {
        extension.remove("thinking_level");
    }
    if req
        .reasoning
        .as_ref()
        .and_then(|reasoning| reasoning.summary.as_ref())
        .is_some()
    {
        extension.remove("thinking_summaries");
    }
    let controls = crate::provider::SamplingControls::for_target(sampling, PROTOCOL, cx)?;
    let mut choice_extra = crate::json::take_object(&mut extension, "tool_choice");
    let mut config = GenerationConfig {
        max_output_tokens: sampling.max_output_tokens,
        seed: sampling.seed,
        stop_sequences: sampling.stop_sequences.clone(),
        temperature: controls.temperature,
        top_p: controls.top_p,
        thinking_level: thinking_level.map(Value::String),
        thinking_summaries: thinking_summaries.map(Value::String),
        tool_choice: if validated
            && !matches!(req.tool_choice(), Some(ToolChoice::AllowedFunctions { .. }))
        {
            Some(json!("validated"))
        } else {
            req.tool_choice
                .as_ref()
                .map(|choice| {
                    choice.value().map_or_else(
                        || Ok(Some(json!(choice.text()))),
                        |choice| encode_choice(choice, tools, validated, cx),
                    )
                })
                .transpose()?
                .flatten()
        },
        extra: extension,
    };
    if let Some(Value::Object(choice)) = &mut config.tool_choice {
        let allowed_extra = crate::json::take_object(&mut choice_extra, "allowed_tools");
        if let Some(Value::Object(allowed)) = choice.get_mut("allowed_tools") {
            crate::json::merge_missing(allowed, allowed_extra);
        }
        crate::json::merge_missing(choice, choice_extra);
    }
    let value =
        serde_json::to_value(config).map_err(|error| crate::error::json(PROTOCOL, &error))?;
    Ok(value
        .as_object()
        .is_some_and(|fields| !fields.is_empty())
        .then_some(value))
}
