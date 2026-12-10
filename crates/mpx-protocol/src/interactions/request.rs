use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::{
    AdapterContext, ContentBlock, Continuation, DiagnosticKind, Endpoint, Error, Extra, Message,
    ModelRequest, ModelResponse, OutputFormat, OutputFormatKind, Protocol, ReasoningParams, Result,
    Role, SamplingParams, StopReason, Tool, ToolChoice, gemini::ThinkingLevel, json::insert_option,
    reasoning::parse_provider_summary, request::take_session_id,
};

use super::{
    CONTINUATION_TOKEN_FIELD, PROTOCOL,
    content::{
        decode_content, decode_step, encode_content, encode_step, extra, fields, is_step, items,
        merge, string,
    },
    invalid,
};

#[derive(Default, Deserialize, Serialize)]
struct GenerationConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    max_output_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    seed: Option<i64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    stop_sequences: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    top_p: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    thinking_level: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    thinking_summaries: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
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
    let Some(token) = Extra::field_for(response.extra.as_ref(), PROTOCOL, CONTINUATION_TOKEN_FIELD)
        .and_then(Value::as_str)
        .filter(|token| !token.is_empty())
    else {
        return false;
    };

    let Some(extra) = Extra::get_or_insert_for(&mut request.extra, PROTOCOL) else {
        return false;
    };
    extra
        .fields
        .insert(CONTINUATION_TOKEN_FIELD.to_owned(), json!(token));
    request.messages.clear();
    if let Some(store) = request
        .continuation
        .take()
        .and_then(|continuation| continuation.store)
    {
        extra.fields.insert("store".to_owned(), Value::Bool(store));
    }
    true
}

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
    let messages = decode_input(fields.remove("input").unwrap_or_default())?;
    let instructions = string(&mut fields, "system_instruction")
        .map(ContentBlock::text)
        .into_iter()
        .collect();
    let tools = items(fields.remove("tools").unwrap_or_default())
        .into_iter()
        .map(decode_tool)
        .collect();
    let config = fields
        .remove("generation_config")
        .filter(|value| !value.is_null())
        .map(serde_json::from_value::<GenerationConfig>)
        .transpose()
        .map_err(|error| Error::json(PROTOCOL, error))?
        .unwrap_or_default();
    let reasoning = if config.thinking_level.is_some() || config.thinking_summaries.is_some() {
        Some(ReasoningParams {
            effort: config
                .thinking_level
                .as_deref()
                .map(crate::reasoning::parse_provider_effort),
            summary: config
                .thinking_summaries
                .as_deref()
                .map(parse_provider_summary),
            ..ReasoningParams::default()
        })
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
    let continuation = string(&mut fields, "previous_interaction_id").map(|id| Continuation {
        previous_response_id: id.into(),
        store: crate::json::take_bool(&mut fields, "store"),
    });
    let stream = crate::json::take_bool(&mut fields, "stream").unwrap_or_default();
    let metadata = crate::json::take_object(&mut fields, "user_metadata");
    let session_id = fields
        .get_mut("webhook_config")
        .and_then(Value::as_object_mut)
        .and_then(|config| config.get_mut("user_metadata"))
        .and_then(Value::as_object_mut)
        .and_then(take_session_id);
    Ok(ModelRequest {
        model,
        session_id,
        instructions,
        messages,
        tools,
        tool_choice: config.tool_choice.map(decode_choice),
        sampling: SamplingParams {
            max_output_tokens: config.max_output_tokens,
            temperature: config.temperature,
            top_p: config.top_p,
            stop_sequences: config.stop_sequences,
            seed: config.seed,
            extra: extra(config.extra),
            ..SamplingParams::default()
        },
        reasoning,
        output_format,
        stream,
        continuation,
        metadata,
        extra: extra(fields),
        ..ModelRequest::default()
    })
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
        let extension = matches!(kind, "user_input" | "model_output")
            .then(|| {
                let mut fields = item.as_object().cloned().unwrap_or_default();
                fields.remove("type");
                fields.remove("content");
                extra(fields)
            })
            .flatten();
        messages.push(Message {
            role: role.into(),
            content: decode_step(item)?,
            extra: extension,
        });
    }
    flush_loose_content(&mut messages, &mut loose_content);
    Ok(messages)
}

fn flush_loose_content(messages: &mut Vec<Message>, content: &mut Vec<ContentBlock>) {
    if !content.is_empty() {
        messages.push(Message {
            role: Role::User.into(),
            content: core::mem::take(content),
            extra: None,
        });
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
            extra: extra(fields),
        };
    }
    Tool::Hosted {
        protocol: PROTOCOL,
        json: value,
        extra: None,
    }
}

fn decode_choice(value: Value) -> crate::EnumToken<ToolChoice> {
    if let Some(allowed) = value.get("allowed_tools").and_then(Value::as_object)
        && value.as_object().is_some_and(|fields| fields.len() == 1)
        && allowed.len() == 2
        && let Some(mode @ ("any" | "auto")) = allowed.get("mode").and_then(Value::as_str)
        && let Some(names) = allowed
            .get("tools")
            .and_then(Value::as_array)
            .and_then(|tools| {
                tools
                    .iter()
                    .map(|tool| tool.as_str().map(str::to_owned))
                    .collect()
            })
    {
        return crate::EnumToken::with_text(
            ToolChoice::AllowedFunctions {
                names,
                required: mode == "any",
            },
            mode.to_owned(),
        );
    }
    if let Value::String(text) = value {
        let choice = match text.as_str() {
            "auto" => Some(ToolChoice::Auto),
            "none" => Some(ToolChoice::None),
            "any" => Some(ToolChoice::Required),
            _ => None,
        };
        return crate::EnumToken::from_parsed(choice, text);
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
        Some(mode) => crate::EnumToken::with_text(choice, mode),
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
        (Some("application/json") | None, Some(_)) => OutputFormatKind::JsonSchema,
        (Some("application/json"), None) => OutputFormatKind::JsonObject,
        (Some("text/plain") | None, None) => OutputFormatKind::Text,
        _ => return None,
    };
    Some(OutputFormat {
        kind: match mime {
            Some(text) => crate::EnumToken::with_text(kind, text),
            None => kind.into(),
        },
        schema,
        name: None,
        strict: None,
        extra: extra(fields),
    })
}

pub(super) fn encode(
    req: &ModelRequest,
    source: Option<Protocol>,
    cx: &AdapterContext,
) -> Result<Map<String, Value>> {
    if req.model.is_empty() {
        return Err(invalid("expected a model or agent"));
    }
    let mut wire = fields(req.extra.as_ref(), cx, "request")?;
    let model_key = if wire.contains_key("agent") {
        "agent"
    } else {
        "model"
    };
    wire.insert(model_key.to_owned(), json!(req.model));
    if req.stream {
        wire.insert("stream".to_owned(), Value::Bool(true));
    }
    if let Some(continuation) = &req.continuation {
        wire.insert(
            "previous_interaction_id".to_owned(),
            json!(continuation.previous_response_id),
        );
        insert_option(&mut wire, "store", continuation.store.map(Value::Bool));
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
    append_instructions(&req.instructions, &mut instructions, cx)?;
    let (leading, history) = Message::split_instruction_prefix(&req.messages);
    for message in leading {
        if message
            .extra
            .as_ref()
            .is_some_and(|extra| !extra.is_empty())
        {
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
    let tools: Vec<_> = req
        .tools
        .iter()
        .filter_map(|tool| encode_tool(tool, cx).transpose())
        .collect::<Result<_>>()?;
    ToolChoice::validate_callable(
        req.tool_choice(),
        tools.iter().map(|tool| {
            tool.get("type")
                .filter(|kind| *kind == "function")
                .and_then(|_| tool["name"].as_str())
        }),
        PROTOCOL,
        cx,
    )?;
    let generation_config = encode_config(req, &tools, source, cx)?;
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
    blocks: &[ContentBlock],
    instructions: &mut Vec<String>,
    cx: &AdapterContext,
) -> Result<()> {
    for block in blocks {
        if let ContentBlock::Text { text, extra } = block {
            if extra.as_ref().is_some_and(|extra| !extra.is_empty()) {
                cx.diagnose(
                    DiagnosticKind::Dropped,
                    PROTOCOL,
                    "system_instruction",
                    "system instructions do not support content metadata",
                )?;
            }
            instructions.push(text.clone());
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
    cx: &AdapterContext,
) -> Result<Option<Value>> {
    let mut steps = Vec::new();
    for (index, message) in messages.iter().enumerate() {
        let reminder;
        let message = if message.role.is_instruction() {
            reminder = message.instruction_reminder(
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
    cx: &AdapterContext,
) -> Result<()> {
    if !content.is_empty() {
        steps.push(merge(
            json!({"type": kind, "content": core::mem::take(content)}),
            message.extra.as_ref(),
            cx,
            "input",
        )?);
    }
    Ok(())
}

fn encode_tool(tool: &Tool, cx: &AdapterContext) -> Result<Option<Value>> {
    match tool {
        Tool::Function {
            name,
            description,
            parameters,
            strict,
            defer_loading,
            extra,
        } => {
            if strict.is_some() || defer_loading.is_some() {
                cx.diagnose(
                    DiagnosticKind::Dropped,
                    PROTOCOL,
                    "tools",
                    "function tools do not support strict or defer_loading",
                )?;
            }
            let mut value = json!({"type": "function", "name": name});
            if let Some(description) = description {
                value["description"] = json!(description);
            }
            if !parameters.is_null() {
                value["parameters"] = parameters.clone();
            }
            merge(value, extra.as_ref(), cx, "tools").map(Some)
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
    cx: &AdapterContext,
) -> Result<Option<Value>> {
    let value = match choice {
        ToolChoice::Auto => json!("auto"),
        ToolChoice::None => json!("none"),
        ToolChoice::Required => json!("any"),
        ToolChoice::Named(name) => json!({"allowed_tools": {"mode": "any", "tools": [name]}}),
        ToolChoice::NamedCustom(_) => {
            return Err(Error::InvalidRequest {
                protocol: PROTOCOL,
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
                json!({"allowed_tools": {"mode": if *required { "any" } else { "auto" }, "tools": names}})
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

fn encode_format(format: &OutputFormat, cx: &AdapterContext) -> Result<Value> {
    if format.strict.is_some() {
        cx.diagnose(
            DiagnosticKind::Dropped,
            PROTOCOL,
            "response_format.strict",
            "Interactions does not support the strict output-format flag",
        )?;
    }
    if format.name.is_some() {
        cx.note(
            DiagnosticKind::Dropped,
            PROTOCOL,
            "response_format.name",
            "Interactions does not support output-format names",
        )?;
    }
    let mime = match format.kind.value() {
        Some(OutputFormatKind::Text) | None => "text/plain",
        Some(OutputFormatKind::JsonObject | OutputFormatKind::JsonSchema) => "application/json",
    };
    let mut value = json!({"type": "text", "mime_type": mime});
    if let Some(schema) = &format.schema {
        value["schema"] = schema.clone();
    }
    merge(value, format.extra.as_ref(), cx, "response_format")
}

fn encode_config(
    req: &ModelRequest,
    tools: &[Value],
    source: Option<Protocol>,
    cx: &AdapterContext,
) -> Result<Option<Value>> {
    let translated = source != Some(PROTOCOL);
    let sampling = &req.sampling;
    for (present, name) in [
        (sampling.top_k.is_some(), "top_k"),
        (sampling.frequency_penalty.is_some(), "frequency_penalty"),
        (sampling.presence_penalty.is_some(), "presence_penalty"),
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
    let mut extension = fields(sampling.extra.as_ref(), cx, "generation_config")?;
    if let Some(reasoning) = &req.reasoning {
        crate::json::merge_missing(
            &mut extension,
            fields(reasoning.extra.as_ref(), cx, "generation_config.reasoning")?,
        );
    }
    let effort = req
        .reasoning
        .as_ref()
        .and_then(|reasoning| reasoning.effort.as_ref());
    let levels = cx.model_capabilities(PROTOCOL, &req.model).reasoning_levels;
    let thinking_level =
        effort.and_then(|effort| ThinkingLevel::from_effort(effort, translated, levels));
    if translated && effort.is_some() && thinking_level.is_none() {
        cx.diagnose(
            DiagnosticKind::Dropped,
            PROTOCOL,
            "generation_config.thinking_level",
            "an unrecognized reasoning effort was omitted",
        )?;
    }
    let config = GenerationConfig {
        max_output_tokens: sampling.max_output_tokens,
        seed: sampling.seed,
        stop_sequences: sampling.stop_sequences.clone(),
        temperature: sampling.temperature,
        top_p: sampling.top_p,
        thinking_level,
        // The API accepts only `auto` and `none`; other summary modes
        // (`concise`, `detailed`) still ask for summaries.
        thinking_summaries: req
            .reasoning
            .as_ref()
            .and_then(|reasoning| reasoning.summary.as_ref())
            .map(|summary| {
                if !translated {
                    summary
                        .value()
                        .map_or_else(|| summary.text(), AsRef::<str>::as_ref)
                } else if summary
                    .value()
                    .is_none_or(crate::ReasoningSummary::is_visible)
                {
                    "auto"
                } else {
                    "none"
                }
                .to_owned()
            }),
        tool_choice: req
            .tool_choice
            .as_ref()
            .map(|choice| match choice.value() {
                Some(choice) => encode_choice(choice, tools, cx),
                None if !translated => Ok(Some(json!(choice.text()))),
                None if source == Some(Protocol::Responses) => Ok(Some(json!("auto"))),
                None => {
                    cx.diagnose(
                        DiagnosticKind::Dropped,
                        PROTOCOL,
                        "tool_choice",
                        "native tool choice belongs to another protocol",
                    )?;
                    Ok(None)
                }
            })
            .transpose()?
            .flatten(),
        extra: extension,
    };
    let value = serde_json::to_value(config).map_err(|error| Error::json(PROTOCOL, error))?;
    Ok(value
        .as_object()
        .is_some_and(|fields| !fields.is_empty())
        .then_some(value))
}
