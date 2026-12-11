use http::StatusCode;
use serde::Deserialize;
use serde_json::value::RawValue;
use serde_json::{Map, Value, json};

use crate::{
    AdapterContext, ApiError, ApiErrorKind, BlockDelta, ClientContext, ContentBlock,
    DiagnosticKind, Endpoint, Error, Extensions, ImageDetail, MediaSource, Message, ModelRequest,
    ModelResponse, OutputFormat, OutputFormatKind, Protocol, ProtocolAdapter, ReasoningEffort,
    ReasoningParams, RequestUsageHints, Result, Role, SamplingParams, StopReason, Tool,
    ToolArguments, ToolCallId, ToolChoice, Usage,
    error::numeric_status,
    json::{take_bool, take_object, take_str},
    media::{
        decode_data_url, effective_media_type, inline_text, media_type_of_filename,
        omitted_file_note, sniff_base64, url_source,
    },
    prompt_cache::{UnmarkedChatHints, contains_untyped_cache_fields, unmarked_chat_write_hint},
    reasoning::parse_provider_effort,
    request::take_session_id,
    tool::{synthesized_tool_call_id, unique_tool_call_id},
    translator::{json_response, unix_now},
};

use super::{
    ChatCompletionsAdapter,
    stream::{ChatStreamDecoder, ChatStreamEncoder},
    wire::{
        AudioOutputWire, ChatObject, ChoiceWire, ChunkWire, ContentPartKind, ContentPartWire,
        ErrorBodyWire, ErrorEnvelopeWire, ErrorType, FileWire, FinishReason, FunctionCallWire,
        ImageUrlObjectWire, ImageUrlWire, InputAudioWire, MessageContentWire, MessageWire,
        RequestWire, ResponseWire, StreamOptionsWire, ToolCallKind, ToolCallWire, UsageWire,
        WireRole,
    },
};

const URI: &str = "/v1/chat/completions";
const RETIRED_REQUEST_FIELDS: &[(&[&str], &str)] = &[
    (&["functions"], "use tools instead"),
    (&["function_call"], "use tool_choice instead"),
    (&["user"], "use safety_identifier instead"),
    (&["max_tokens"], "use max_completion_tokens instead"),
    (&["reasoning"], "use reasoning_effort instead"),
    (&["thinking"], "use reasoning_effort instead"),
    (&["output_config"], "use reasoning_effort instead"),
    (&["enable_thinking"], "use reasoning_effort instead"),
    (&["thinking_config"], "use reasoning_effort instead"),
    (
        &["prefix"],
        "Chat Completions does not support assistant prefill",
    ),
    (
        &["partial"],
        "Chat Completions does not support assistant prefill",
    ),
    (
        &["chat_template_kwargs", "enable_thinking"],
        "use reasoning_effort instead",
    ),
    (
        &["chat_template_kwargs", "thinking"],
        "use reasoning_effort instead",
    ),
    (
        &["extra_body", "google", "thinking_config"],
        "use reasoning_effort instead",
    ),
];

impl ProtocolAdapter for ChatCompletionsAdapter {
    fn protocol(&self) -> Protocol {
        Protocol::ChatCompletions
    }

    fn decode_request(
        &self,
        endpoint: &Endpoint,
        _parts: &http::request::Parts,
        body: &RawValue,
        cx: &AdapterContext,
    ) -> Result<ModelRequest> {
        let mut wire: RequestWire = crate::json::from_raw(Protocol::ChatCompletions, body)?;
        if let Some((path, replacement)) = RETIRED_REQUEST_FIELDS
            .iter()
            .find(|(path, _)| has_extra_field(&wire.extra, path))
        {
            return Err(Error::InvalidRequest {
                protocol: Some(Protocol::ChatCompletions),
                message: format!("{} is not supported; {replacement}", path.join(".")),
            });
        }
        match wire.extra.remove("n") {
            None => {}
            Some(Value::Number(count)) if count.as_u64() == Some(1) => {}
            Some(_) => {
                return Err(Error::InvalidRequest {
                    protocol: Some(Protocol::ChatCompletions),
                    message: "n must be 1; multiple choices are not supported".to_owned(),
                });
            }
        }
        let model = if wire.model.is_empty() {
            endpoint.model_from_path().unwrap_or_default().to_owned()
        } else {
            wire.model
        };
        let mut messages = Vec::with_capacity(wire.messages.len());
        for (index, message) in wire.messages.into_iter().enumerate() {
            let path = format!("messages[{index}]");
            if message.role.as_ref() == "function" {
                return Err(Error::InvalidRequest {
                    protocol: Some(Protocol::ChatCompletions),
                    message: format!("{path} must use the tool role"),
                });
            }
            validate_message_shape(&message, &path)?;
            if silent_assistant(&message) {
                // Recorded so callers can observe that translation drops it.
                cx.diagnose(
                    DiagnosticKind::Dropped,
                    Protocol::ChatCompletions,
                    &path,
                    "assistant message with no content or tool calls is dropped",
                )?;
            }
            messages.push(decode_message(message, cx, &path, Some(index))?);
        }
        normalize_tool_ids(&mut messages);
        if drop_nameless_calls(&mut messages) {
            cx.diagnose(
                DiagnosticKind::Dropped,
                Protocol::ChatCompletions,
                "messages",
                "tool calls with an empty name and their results were dropped",
            )?;
        }
        let tools = wire
            .tools
            .into_iter()
            .enumerate()
            .map(|(index, tool)| decode_tool(tool, cx, &format!("tools[{index}]")))
            .collect::<Result<Vec<_>>>()?;
        let tool_choice = wire.tool_choice.map(decode_tool_choice);
        let output_format = wire
            .response_format
            .map(|format| decode_output_format(format, cx))
            .transpose()?
            .flatten();
        let reasoning = wire
            .reasoning_effort
            .filter(|effort| !effort.trim().is_empty())
            .map(|effort| ReasoningParams {
                effort: Some(parse_provider_effort(&effort)),
                ..ReasoningParams::default()
            });
        let mut metadata = wire.metadata.unwrap_or_default();
        let session_id = take_session_id(&mut metadata);
        let enabled = take_bool(&mut wire.extra, "logprobs");
        let top = wire
            .extra
            .remove("top_logprobs")
            .and_then(|value| value.as_u64())
            .and_then(|value| u32::try_from(value).ok());
        let mut shared = ModelRequest::default();
        shared.take_openai_shared(&mut wire.extra);
        let extensions = make_extra(wire.extra);
        Ok(ModelRequest {
            protocol: Some(Protocol::ChatCompletions),
            model,
            session_id,
            messages,
            tools,
            tool_choice,
            sampling: SamplingParams {
                max_output_tokens: wire.max_completion_tokens,
                temperature: wire.temperature,
                top_p: wire.top_p,
                top_k: wire.top_k,
                stop_sequences: wire.stop,
                seed: wire.seed,
                presence_penalty: wire.presence_penalty,
                frequency_penalty: wire.frequency_penalty,
                extensions: Extensions::new(),
            },
            reasoning,
            output_format,
            logprobs: crate::Logprobs::from_wire(enabled, top),
            parallel_tool_calls: wire.parallel_tool_calls,
            stream: wire.stream.unwrap_or(false) || endpoint.stream(),
            metadata,
            continuation: None,
            extensions,
            ..shared
        })
    }

    fn encode_request(
        &self,
        req: &ModelRequest,
        client: Option<&ClientContext>,
        cx: &AdapterContext,
    ) -> Result<http::Request<Box<RawValue>>> {
        let portable = crate::media::portable_files(req, Protocol::ChatCompletions, cx)?;
        let req = portable.as_ref().unwrap_or(req);
        encode_chat_request(req, cx, client.map(|client| client.endpoint().protocol()))
    }

    fn decode_response(
        &self,
        _parts: &http::response::Parts,
        body: &RawValue,
        cx: &AdapterContext,
    ) -> Result<ModelResponse> {
        let wire: ResponseWire = crate::json::from_raw(Protocol::ChatCompletions, body)?;
        if has_retired_message_fields(&wire.extra) {
            return Err(retired_chat_shape("response"));
        }
        for (index, choice) in wire.choices.iter().enumerate() {
            validate_message_shape(&choice.message, &format!("choices[{index}].message"))?;
            if has_retired_message_fields(&choice.extra) {
                return Err(retired_chat_shape(&format!("choices[{index}]")));
            }
        }
        if wire.choices.len() > 1 {
            cx.diagnose(
                DiagnosticKind::Dropped,
                Protocol::ChatCompletions,
                "choices",
                "the model response can represent only one choice",
            )?;
        }
        let mut choice = wire
            .choices
            .into_iter()
            .next()
            .ok_or_else(|| Error::Protocol {
                protocol: Protocol::ChatCompletions,
                message: "response does not contain any choices".to_owned(),
            })?;
        let mut message = decode_message(choice.message, cx, "choices[0].message", None)?;
        message.content.retain(
            |block| !matches!(block, ContentBlock::ToolCall { name, .. } if name.is_empty()),
        );
        let has_tool_calls = crate::response::has_tool_calls(&message.content);
        let finish_reason = choice
            .finish_reason
            .filter(|reason| !reason.as_ref().is_empty());
        let mut extra = wire.extra;
        let service_tier = take_str(&mut extra, "service_tier").map(crate::EnumToken::parse_text);
        if let Some(object) = wire.object {
            extra.insert("object".to_owned(), json!(object));
        }
        if let Some(created) = wire.created {
            extra.insert("created".to_owned(), Value::from(created));
        }
        let message_extra = message
            .extensions
            .wire(Protocol::ChatCompletions)
            .cloned()
            .unwrap_or_default();
        let mut logprobs = std::collections::BTreeMap::new();
        if let Some(scores) = choice
            .extra
            .get("logprobs")
            .filter(|value| value.is_object())
        {
            for (key, refusal) in [("content", false), ("refusal", true)] {
                let tokens = crate::logprobs::scores(scores.get(key));
                if !tokens.is_empty()
                    && let Some(index) = message.content.iter().position(|block| {
                        matches!(
                            (refusal, block),
                            (false, ContentBlock::Text { .. })
                                | (true, ContentBlock::Refusal { .. })
                        )
                    })
                {
                    logprobs.insert(index, tokens);
                }
            }
            if !logprobs.is_empty() {
                choice.extra.remove("logprobs");
            }
        }
        Ok(ModelResponse {
            protocol: Some(Protocol::ChatCompletions),
            id: wire.id,
            model: wire.model,
            service_tier,
            content: message.content,
            logprobs,
            citations: Vec::new(),
            prompt_token_ids: Vec::new(),
            completion_token_ids: Vec::new(),
            stop_reason: finish_reason.as_ref().map_or_else(
                || crate::response::inferred_stop_reason(has_tool_calls),
                |finish| {
                    let reason = crate::EnumToken::from(finish);
                    if reason.value() == Some(&StopReason::ToolUse) && !has_tool_calls {
                        reason.with_value(StopReason::EndTurn)
                    } else {
                        reason
                    }
                },
            ),
            usage: decode_usage(wire.usage),
            extensions: response_extras(extra, message_extra, choice.extra),
        })
    }

    fn decode_error(&self, parts: &http::response::Parts, body: &RawValue) -> ApiError {
        let fallback = ApiErrorKind::from_status(parts.status);
        let value = serde_json::from_str::<Value>(body.get()).unwrap_or(Value::Null);
        match ErrorEnvelopeWire::deserialize(&value) {
            Ok(envelope) => ApiError::new(
                ApiErrorKind::classify(&value, fallback),
                if envelope.error.message.is_empty() {
                    fallback_error_message(parts.status, body)
                } else {
                    envelope.error.message
                },
            )
            .with_code(
                error_code(envelope.error.code)
                    .or_else(|| envelope.error.kind.map(|kind| kind.to_string())),
            )
            .with_details(&value),
            Err(_) => ApiError::new(fallback, fallback_error_message(parts.status, body)),
        }
    }

    fn encode_response(
        &self,
        response: &ModelResponse,
        _client: &ClientContext,
        cx: &AdapterContext,
    ) -> Result<http::Response<Box<RawValue>>> {
        let content = client_visible_content(&response.content);
        let mut message = encode_response_message(&content, response.protocol, cx)?;
        let ResponseExtra {
            fields: extra,
            message: message_extra,
            choice: mut choice_extra,
            created,
            object,
        } = split_response_extra(&response.extensions, cx)?;
        if let Some(fields) = message_extra {
            message.extra = fields;
        }
        let mut scores = Map::new();
        for (key, refusal) in [("content", false), ("refusal", true)] {
            let tokens: Vec<_> = response
                .logprobs
                .iter()
                .filter(|(index, _)| {
                    matches!(
                        (refusal, response.content.get(**index)),
                        (false, Some(ContentBlock::Text { .. }))
                            | (true, Some(ContentBlock::Refusal { .. }))
                    )
                })
                .flat_map(|(_, tokens)| tokens)
                .collect();
            if !tokens.is_empty() {
                scores.insert(key.to_owned(), json!(tokens));
            }
        }
        if !scores.is_empty() {
            choice_extra.insert("logprobs".to_owned(), Value::Object(scores));
        }
        let created = created
            .filter(|created| *created != 0)
            .unwrap_or_else(unix_now);
        let object = object.unwrap_or(ChatObject::Completion);
        let finish_reason = match FinishReason::from(&response.stop_reason) {
            FinishReason::ToolCalls if message.tool_calls.is_empty() => FinishReason::Stop,
            reason => reason,
        };
        let mut extra = extra;
        if let Some(tier) = &response.service_tier {
            extra.insert("service_tier".to_owned(), json!(tier.wire_text()));
        }
        let wire = ResponseWire {
            id: if response.id.is_empty() {
                "chatcmpl-0".to_owned()
            } else {
                response.id.clone()
            },
            object: Some(object),
            created: Some(created),
            model: response.model.clone(),
            choices: vec![ChoiceWire {
                index: Some(0),
                message,
                finish_reason: Some(finish_reason),
                extra: choice_extra,
            }],
            usage: Some(encode_usage(&response.usage, cx)?),
            extra,
        };
        Ok(json_response(
            StatusCode::OK,
            crate::json::to_raw(Protocol::ChatCompletions, &wire)?,
        ))
    }

    fn encode_error(&self, error: &ApiError) -> http::Response<Box<RawValue>> {
        let body = serde_json::value::to_raw_value(&error_envelope(error)).unwrap_or_else(|_| {
            RawValue::from_string(
                r#"{"error":{"message":"internal error","type":"server_error","code":"internal"}}"#
                    .to_owned(),
            )
            .expect("static JSON")
        });
        json_response(error.http_status(), body)
    }

    fn stream_decoder(&self) -> Box<dyn crate::StreamDecoder> {
        Box::new(ChatStreamDecoder::new())
    }

    fn stream_encoder(&self, client: &ClientContext) -> Box<dyn crate::StreamEncoder> {
        Box::new(ChatStreamEncoder::new(client))
    }
}

fn has_extra_field(fields: &Map<String, Value>, path: &[&str]) -> bool {
    match path {
        [field] => fields.contains_key(*field),
        [parent, rest @ ..] => fields
            .get(*parent)
            .and_then(Value::as_object)
            .is_some_and(|nested| has_extra_field(nested, rest)),
        [] => false,
    }
}

/// Removes a retired field and prunes parent objects only if that removal
/// emptied them, preserving unrelated extras alongside the field.
fn remove_extra_field(fields: &mut Map<String, Value>, path: &[&str]) -> bool {
    match path {
        [field] => fields.remove(*field).is_some(),
        [parent, rest @ ..] => {
            let Some(nested) = fields.get_mut(*parent).and_then(Value::as_object_mut) else {
                return false;
            };
            let removed = remove_extra_field(nested, rest);
            if removed && nested.is_empty() {
                fields.remove(*parent);
            }
            removed
        }
        [] => false,
    }
}

/// Encodes a request, given the client's protocol when known.
///
/// Translated instructions use the developer role and keep their position.
///
#[allow(clippy::too_many_lines)]
fn encode_chat_request(
    req: &ModelRequest,
    cx: &AdapterContext,
    source: Option<Protocol>,
) -> Result<http::Request<Box<RawValue>>> {
    if req.continuation.is_some() {
        cx.diagnose(
            DiagnosticKind::Dropped,
            Protocol::ChatCompletions,
            "continuation",
            "Chat Completions does not support server-side continuation",
        )?;
    }
    let translated = source != Some(Protocol::ChatCompletions);
    let history: std::borrow::Cow<'_, [Message]> = if req.messages.iter().any(|message| {
        message
            .content
            .iter()
            .any(|block| matches!(block, ContentBlock::ToolCall { name, .. } if name.is_empty()))
    }) {
        let mut messages = req.messages.clone();
        drop_nameless_calls(&mut messages);
        std::borrow::Cow::Owned(messages)
    } else {
        std::borrow::Cow::Borrowed(req.messages.as_slice())
    };
    let reasoning_requested = req.reasoning.as_ref().is_some_and(|reasoning| {
        reasoning.effort.as_ref().and_then(|effort| effort.value()) != Some(&ReasoningEffort::Off)
    });
    let mut messages = WireMessages::default();
    if req.needs_json_hint() {
        let encoded = encode_message(
            &Message::text(Role::System, crate::request::JSON_MODE_HINT),
            cx,
            "response_format",
            &mut messages.seen,
            EncodeMode::History {
                after_tool: false,
                translated,
                reasoning_requested,
            },
        )?;
        messages.extend(encoded);
    }
    let mut after_tool = false;
    for (index, message) in history.iter().enumerate() {
        let encoded = encode_message(
            message,
            cx,
            &format!("messages[{index}]"),
            &mut messages.seen,
            EncodeMode::History {
                after_tool,
                translated,
                reasoning_requested,
            },
        )?;
        messages.extend(encoded);
        after_tool = message.role.is(Role::Tool)
            || message
                .content
                .iter()
                .any(|block| matches!(block, ContentBlock::ToolResult { .. }));
    }
    let messages = messages.finish();

    let mut tools = Vec::with_capacity(req.tools.len());
    for (index, tool) in req.tools.iter().enumerate() {
        if req
            .tool_choice()
            .is_none_or(|choice| choice.allows_declaration(tool))
            && let Some(tool) = encode_tool(tool, cx, &format!("tools[{index}]"))?
        {
            tools.push(tool);
        }
    }
    let named_kind = match req.tool_choice() {
        Some(ToolChoice::Named(_)) => Some("function"),
        Some(ToolChoice::NamedCustom(_)) => Some("custom"),
        _ => None,
    };
    ToolChoice::validate_callable(
        req.tool_choice(),
        tools
            .iter()
            .filter(|tool| tool.is_object() && named_kind.is_none_or(|kind| tool["type"] == kind))
            .map(|tool| {
                tool["function"]["name"]
                    .as_str()
                    .or_else(|| tool["custom"]["name"].as_str())
            }),
        Protocol::ChatCompletions,
        cx,
    )?;
    let tool_choice = req
        .tool_choice
        .as_ref()
        .filter(|choice| {
            !tools.is_empty()
                || !matches!(
                    choice.value(),
                    Some(ToolChoice::AllowedFunctions {
                        required: false,
                        ..
                    })
                )
        })
        .map(|choice| match choice.value() {
            Some(value) => encode_tool_choice(value, cx),
            None if !translated => Ok(Some(json!(choice.text()))),
            None if source == Some(Protocol::Responses) => Ok(Some(json!("auto"))),
            None => {
                cx.diagnose(
                    DiagnosticKind::Dropped,
                    Protocol::ChatCompletions,
                    "tool_choice",
                    "native tool choice belongs to another protocol",
                )?;
                Ok(None)
            }
        })
        .transpose()?
        .flatten();
    let response_format = req
        .output_format
        .as_ref()
        .map(|format| encode_output_format(format, cx))
        .transpose()?
        .flatten();
    let reasoning_effort = encode_reasoning_params(
        req.reasoning.as_ref(),
        source == Some(Protocol::ChatCompletions),
        cx,
    )?;
    let mut extra = same_extra(&req.extensions, cx, "extra")?;
    extra.extend(same_extra(&req.sampling.extensions, cx, "sampling.extra")?);
    if let Some(logprobs) = req.logprobs {
        extra.insert("logprobs".to_owned(), json!(logprobs.is_enabled()));
        if let Some(top) = logprobs.top() {
            extra.insert("top_logprobs".to_owned(), json!(top));
        }
    }
    // The wire struct flattens extensions alongside its modeled fields.
    for field in [
        "model",
        "messages",
        "stream",
        "stream_options",
        "max_completion_tokens",
        "temperature",
        "top_p",
        "top_k",
        "stop",
        "seed",
        "presence_penalty",
        "frequency_penalty",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "response_format",
        "reasoning_effort",
        "metadata",
    ] {
        extra.remove(field);
    }
    for (path, _) in RETIRED_REQUEST_FIELDS {
        remove_extra_field(&mut extra, path);
    }
    req.put_openai_shared(&mut extra);
    let stream_options = req.stream.then(|| StreamOptionsWire {
        include_usage: true,
        extra: Map::new(),
    });
    let wire = RequestWire {
        model: req.model.clone(),
        messages,
        stream: req.stream.then_some(true),
        stream_options,
        max_completion_tokens: req.sampling.max_output_tokens,
        temperature: req.sampling.temperature,
        top_p: req.sampling.top_p,
        top_k: req.sampling.top_k,
        stop: req.sampling.stop_sequences.clone(),
        seed: req.sampling.seed,
        presence_penalty: req.sampling.presence_penalty,
        frequency_penalty: req.sampling.frequency_penalty,
        tools,
        tool_choice,
        parallel_tool_calls: req.parallel_tool_calls,
        response_format,
        reasoning_effort,
        metadata: req.openai_metadata(),
        extra,
    };
    let mut request = crate::translator::json_request(
        URI,
        req.stream,
        crate::json::to_raw(Protocol::ChatCompletions, &wire)?,
    )?;
    if cx.check_unmarked_chat && !has_cache_fields(&wire) {
        let hints = UnmarkedChatHints::new(
            request.body(),
            RequestUsageHints {
                cache_write: unmarked_chat_write_hint(),
                model: Some(wire.model),
                service_tier: wire
                    .extra
                    .get("service_tier")
                    .and_then(Value::as_str)
                    .map(crate::EnumToken::from),
            },
        );
        request.extensions_mut().insert(hints);
    }
    Ok(request)
}

fn has_cache_fields(wire: &RequestWire) -> bool {
    contains_untyped_cache_fields(&wire.extra)
        || wire
            .tools
            .iter()
            .filter_map(Value::as_object)
            .any(contains_untyped_cache_fields)
        || wire.messages.iter().any(|message| {
            contains_untyped_cache_fields(&message.extra)
                || matches!(&message.content, Some(MessageContentWire::Parts(parts))
                    if parts.iter().any(|part| contains_untyped_cache_fields(&part.extra)))
        })
}

/// Encoded messages, with tool-result images carried to a user message.
///
/// A `tool` message holds text only, so images a tool returned follow the
/// tool messages in a user message, merged into the user's own next message
/// when one comes next (some chat templates reject two user turns in a row).
#[derive(Default)]
struct WireMessages {
    messages: Vec<MessageWire>,
    seen: Vec<ContentPartWire>,
}

impl WireMessages {
    fn extend(&mut self, messages: Vec<MessageWire>) {
        for mut message in messages {
            if message.role != WireRole::Tool && !self.seen.is_empty() {
                let mut seen = std::mem::take(&mut self.seen);
                if message.role == WireRole::User {
                    match message.content.take() {
                        Some(MessageContentWire::Text(text)) => {
                            seen.push(text_part(text, Map::new()));
                        }
                        Some(MessageContentWire::Parts(parts)) => seen.extend(parts),
                        None => {}
                    }
                    message.content = Some(MessageContentWire::Parts(seen));
                } else {
                    self.messages.push(user_parts_message(seen));
                }
            }
            self.messages.push(message);
        }
    }

    fn finish(mut self) -> Vec<MessageWire> {
        if !self.seen.is_empty() {
            let seen = std::mem::take(&mut self.seen);
            self.messages.push(user_parts_message(seen));
        }
        drop_silent_assistants(self.messages)
    }
}

fn user_parts_message(parts: Vec<ContentPartWire>) -> MessageWire {
    MessageWire {
        role: WireRole::User,
        content: Some(MessageContentWire::Parts(parts)),
        ..MessageWire::default()
    }
}

/// Whether an assistant message says nothing: no content or blank text, and
/// no tool calls, refusal, or audio.
///
/// Strict upstreams reject such a message with "content or
/// `tool_calls` must be set", and `reasoning_content` does not count as content.
fn silent_assistant(message: &MessageWire) -> bool {
    if message.role != WireRole::Assistant
        || !message.tool_calls.is_empty()
        || message
            .refusal
            .as_ref()
            .is_some_and(|text| !text.is_empty())
        || message.audio.is_some()
    {
        return false;
    }
    if ["audio", "tool_calls"].iter().any(|key| {
        message
            .extra
            .get(*key)
            .is_some_and(|value| !value.is_null())
    }) {
        return false;
    }
    match &message.content {
        None => true,
        Some(MessageContentWire::Text(text)) => text.trim().is_empty(),
        Some(MessageContentWire::Parts(parts)) => parts.iter().all(|part| {
            part.kind == ContentPartKind::Text
                && part
                    .text
                    .as_deref()
                    .is_none_or(|text| text.trim().is_empty())
        }),
    }
}

/// Drops silent assistant messages, joining user messages they separated.
fn drop_silent_assistants(messages: Vec<MessageWire>) -> Vec<MessageWire> {
    if !messages.iter().any(silent_assistant) {
        return messages;
    }
    let mut output: Vec<MessageWire> = Vec::with_capacity(messages.len());
    let mut dropped = false;
    for message in messages {
        if silent_assistant(&message) {
            dropped = true;
            continue;
        }
        if dropped
            && message.role == WireRole::User
            && let Some(previous) = output.last_mut()
            && previous.role == WireRole::User
            && previous.extra.is_empty()
            && message.extra.is_empty()
        {
            previous.content = join_user_content(previous.content.take(), message.content);
            continue;
        }
        dropped = false;
        output.push(message);
    }
    output
}

fn join_user_content(
    first: Option<MessageContentWire>,
    second: Option<MessageContentWire>,
) -> Option<MessageContentWire> {
    match (first, second) {
        (None, other) | (other, None) => other,
        (Some(MessageContentWire::Text(first)), Some(MessageContentWire::Text(second))) => {
            Some(MessageContentWire::Text(format!("{first}\n\n{second}")))
        }
        (Some(first), Some(second)) => {
            let into_parts = |content| match content {
                MessageContentWire::Text(text) => vec![text_part(text, Map::new())],
                MessageContentWire::Parts(parts) => parts,
            };
            let mut parts = into_parts(first);
            parts.extend(into_parts(second));
            Some(MessageContentWire::Parts(parts))
        }
    }
}

pub(crate) fn detect(path: &str) -> Option<Endpoint> {
    let base = path.strip_suffix("/chat/completions")?;
    if (!base.is_empty() && !base.starts_with('/')) || path.contains("/openai/deployments/") {
        return None;
    }
    Some(Protocol::ChatCompletions.into())
}

pub(crate) fn make_extra(fields: Map<String, Value>) -> Extensions {
    Extensions::from_wire(Protocol::ChatCompletions, fields)
}

pub(crate) fn same_extra(
    extensions: &Extensions,
    cx: &AdapterContext,
    path: &str,
) -> Result<Map<String, Value>> {
    let mut fields = extensions.wire_fields_for(Protocol::ChatCompletions, cx, path)?;
    strip_retired_message_fields(&mut fields);
    Ok(fields)
}

/// Sub-object holding the unmodeled fields of `choices[0]`.
const CHOICE: &str = "choice";

pub(super) fn response_extras(
    fields: Map<String, Value>,
    message: Map<String, Value>,
    choice: Map<String, Value>,
) -> Extensions {
    let mut extensions = Extensions::from_wire(Protocol::ChatCompletions, fields);
    if !message.is_empty() {
        extensions.insert_wire_object(Protocol::ChatCompletions, Extensions::MESSAGE, message);
    }
    if !choice.is_empty() {
        extensions.insert_wire_object(Protocol::ChatCompletions, CHOICE, choice);
    }
    extensions
}

/// Model response fields split back into their original wire objects.
pub(super) struct ResponseExtra {
    /// Top-level response fields.
    pub(super) fields: Map<String, Value>,
    pub(super) message: Option<Map<String, Value>>,
    pub(super) choice: Map<String, Value>,
    pub(super) created: Option<u64>,
    pub(super) object: Option<ChatObject>,
}

/// Splits response extra so its message and choice fields return to those objects.
pub(super) fn split_response_extra(
    extensions: &Extensions,
    cx: &AdapterContext,
) -> Result<ResponseExtra> {
    let mut fields =
        extensions.response_header_wire_for(Protocol::ChatCompletions, cx, "extra")?;
    let mut message = take_object(&mut fields, Extensions::MESSAGE);
    let mut choice = take_object(&mut fields, CHOICE);
    for object in [&mut message, &mut choice, &mut fields] {
        strip_retired_message_fields(object);
    }
    let created = crate::json::take_opt_u64(&mut fields, "created");
    let object = take_str(&mut fields, "object").and_then(|value| value.parse::<ChatObject>().ok());
    Ok(ResponseExtra {
        fields,
        message: (!message.is_empty()).then_some(message),
        choice,
        created,
        object,
    })
}

fn validate_message_shape(wire: &MessageWire, path: &str) -> Result<()> {
    if let Some(field) = RETIRED_MESSAGE_FIELDS
        .iter()
        .find(|key| wire.extra.contains_key(**key))
    {
        return Err(retired_chat_shape(&format!("{path}.{field}")));
    }
    if has_thought_signature(&wire.extra)
        || matches!(&wire.content, Some(MessageContentWire::Parts(parts)) if parts.iter().any(retired_content_part))
        || wire.tool_calls.iter().any(|call| {
            has_thought_signature(&call.extra) || has_thought_signature(&call.function.extra)
        })
    {
        return Err(retired_chat_shape(path));
    }
    Ok(())
}

fn decode_message(
    wire: MessageWire,
    cx: &AdapterContext,
    path: &str,
    position: Option<usize>,
) -> Result<Message> {
    let role = match &wire.role {
        WireRole::Developer => crate::EnumToken::with_text(Role::System, "developer"),
        role => AsRef::<str>::as_ref(role).into(),
    };
    let mut extra = wire.extra;
    let mut content = Vec::new();
    if role.is(Role::Tool) {
        let result_content = decode_content(wire.content)?;
        content.push(ContentBlock::ToolResult {
            call_id: ToolCallId::new(wire.tool_call_id.unwrap_or_default()),
            name: wire.name,
            content: result_content,
            is_error: false,
            discovered_tools: None,
            extensions: Extensions::new(),
        });
    } else {
        if let Some(name) = wire.name {
            extra.insert("name".to_owned(), Value::String(name));
        }
        if let Some(text) = wire.reasoning_content.filter(|text| !text.is_empty()) {
            content.push(ContentBlock::Reasoning {
                text,
                summary: Vec::new(),
                seal: None,
                redacted: false,
                extensions: Extensions::new(),
            });
        }
        content.extend(decode_content(wire.content)?);
        if let Some(refusal) = wire.refusal {
            content.push(ContentBlock::Refusal {
                text: refusal,
                extensions: Extensions::new(),
            });
        }
        if let Some(audio) = wire.audio {
            decode_audio_output(audio, &mut content);
        }
        for (index, call) in wire.tool_calls.into_iter().enumerate() {
            let id = position.map_or_else(unique_tool_call_id, |message| {
                synthesized_tool_call_id(format_args!("{message}_{index}"))
            });
            content.push(decode_tool_call(call, id, index, cx, path)?);
        }
    }
    Ok(Message {
        protocol: Some(Protocol::ChatCompletions),
        role,
        content,
        extensions: make_extra(extra),
    })
}

fn decode_content(content: Option<MessageContentWire>) -> Result<Vec<ContentBlock>> {
    match content {
        None => Ok(Vec::new()),
        Some(MessageContentWire::Text(text)) => Ok(vec![ContentBlock::text(text)]),
        Some(MessageContentWire::Parts(parts)) => {
            parts.into_iter().map(decode_content_part).collect()
        }
    }
}

fn decode_content_part(mut part: ContentPartWire) -> Result<ContentBlock> {
    if retired_content_part(&part) {
        return Err(retired_chat_shape("message.content"));
    }
    match &part.kind {
        ContentPartKind::Text | ContentPartKind::OutputText => {
            if let Some(text) = part.text {
                Ok(ContentBlock::Text {
                    text,
                    extensions: make_extra(part.extra),
                })
            } else {
                native_content_part(part)
            }
        }
        ContentPartKind::ImageUrl | ContentPartKind::InputImage => {
            if let Some(image) = part.image_url {
                let (url, detail, mut image_extra) = match image {
                    ImageUrlWire::Url(url) => (url, None, Map::new()),
                    ImageUrlWire::Object(object) => (object.url, object.detail, object.extra),
                };
                let detail = detail.map(crate::EnumToken::parse_text);
                part.extra.append(&mut image_extra);
                let mut extensions = make_extra(part.extra);
                if detail.as_ref().is_some_and(|detail| {
                    matches!(detail.value(), Some(ImageDetail::Original) | None)
                }) {
                    extensions.insert_wire_object(
                        Protocol::ChatCompletions,
                        "image_url",
                        [("detail", Value::Null)],
                    );
                }
                Ok(ContentBlock::Image {
                    source: decode_image_source(url),
                    detail,
                    extensions,
                })
            } else {
                native_content_part(part)
            }
        }
        ContentPartKind::InputAudio => {
            if let Some(mut audio) = part.input_audio {
                part.extra.append(&mut audio.extra);
                Ok(ContentBlock::Audio {
                    source: MediaSource::Base64 {
                        media_type: audio_media_type(audio.format.as_deref().unwrap_or_default()),
                        data: audio.data.into(),
                    },
                    format: audio.format.map(crate::EnumToken::parse_text),
                    extensions: make_extra(part.extra),
                })
            } else {
                native_content_part(part)
            }
        }
        ContentPartKind::File => {
            if let Some(file) = part.file {
                let named_type = file.filename.as_deref().and_then(media_type_of_filename);
                let source = if let Some(data) = file.file_data.filter(|data| !data.is_empty()) {
                    match decode_data_url(&data) {
                        Some((media_type, data)) => MediaSource::Base64 {
                            media_type: media_type
                                .or(named_type)
                                .unwrap_or("application/octet-stream")
                                .to_owned(),
                            data: data.into(),
                        },
                        None => MediaSource::Base64 {
                            media_type: named_type.unwrap_or("application/octet-stream").to_owned(),
                            data: data.into(),
                        },
                    }
                } else if let Some(file_id) = file.file_id {
                    MediaSource::File {
                        file_id,
                        media_type: named_type.map(str::to_owned),
                        owner: Some(Protocol::ChatCompletions),
                    }
                } else {
                    return native_content_part(ContentPartWire {
                        file: Some(FileWire {
                            file_id: None,
                            file_data: None,
                            filename: file.filename,
                            extra: file.extra,
                        }),
                        ..part
                    });
                };
                let mut extra = part.extra;
                extra.extend(file.extra);
                Ok(ContentBlock::File {
                    source,
                    filename: file.filename,
                    extensions: make_extra(extra),
                })
            } else {
                native_content_part(part)
            }
        }
        ContentPartKind::Refusal => Ok(ContentBlock::Refusal {
            text: part.refusal.or(part.text).unwrap_or_default(),
            extensions: make_extra(part.extra),
        }),
        ContentPartKind::Unknown(_) => native_content_part(part),
    }
}

fn native_content_part(part: ContentPartWire) -> Result<ContentBlock> {
    let json = serde_json::to_value(part)
        .map_err(|error| Error::json(Protocol::ChatCompletions, error))?;
    Ok(ContentBlock::native(
        Protocol::ChatCompletions,
        json,
        vec![],
    ))
}

fn decode_image_source(url: String) -> MediaSource {
    if let Some((None, data)) = decode_data_url(&url) {
        return MediaSource::Base64 {
            media_type: sniff_base64(data).unwrap_or("image/*").to_owned(),
            data: data.into(),
        };
    }
    url_source(url, None)
}

fn audio_media_type(format: &str) -> String {
    match format {
        "mp3" | "mpeg" => "audio/mpeg".to_owned(),
        "" => "audio/*".to_owned(),
        other => format!("audio/{other}"),
    }
}

fn audio_format(media_type: &str) -> String {
    match media_type.strip_prefix("audio/").unwrap_or(media_type) {
        "*" => "",
        "mpeg" => "mp3",
        other => other,
    }
    .to_owned()
}

fn decode_audio_output(audio: AudioOutputWire, content: &mut Vec<ContentBlock>) {
    if !audio.data.is_empty() {
        content.push(ContentBlock::Audio {
            source: MediaSource::Base64 {
                media_type: audio_media_type(audio.format.as_deref().unwrap_or_default()),
                data: audio.data.into(),
            },
            format: audio.format.map(crate::EnumToken::parse_text),
            extensions: make_extra(audio.extra),
        });
    }
    if let Some(transcript) = audio.transcript {
        content.push(ContentBlock::text(transcript));
    }
}

fn decode_tool_call(
    call: ToolCallWire,
    fallback_id: String,
    position: usize,
    cx: &AdapterContext,
    path: &str,
) -> Result<ContentBlock> {
    if call
        .kind
        .as_ref()
        .is_some_and(|kind| matches!(kind, ToolCallKind::Unknown(_)))
    {
        cx.diagnose(
            DiagnosticKind::Approximated,
            Protocol::ChatCompletions,
            format!("{path}.tool_calls[{position}]"),
            "non-function tool call was represented as a function call",
        )?;
    }
    if call.id.as_deref().is_none_or(str::is_empty) {
        cx.note(
            DiagnosticKind::Synthesized,
            Protocol::ChatCompletions,
            format!("{path}.tool_calls[{position}].id"),
            "missing tool-call id was synthesized",
        )?;
    }
    let mut extra = call.extra;
    extra.extend(call.function.extra);
    if has_thought_signature(&extra) {
        return Err(retired_chat_shape(&format!(
            "{path}.tool_calls[{position}]"
        )));
    }
    let (name, arguments) = if call.kind == Some(ToolCallKind::Custom) {
        let (name, input) = take_custom_call(&mut extra);
        (
            name.unwrap_or_default(),
            ToolArguments::text(input.unwrap_or_default()),
        )
    } else {
        (
            call.function.name.unwrap_or_default(),
            ToolArguments::json(call.function.arguments.unwrap_or_else(|| "{}".to_owned())),
        )
    };
    Ok(ContentBlock::ToolCall {
        executor: crate::ToolExecutor::Client,
        id: ToolCallId::new(call.id.filter(|id| !id.is_empty()).unwrap_or(fallback_id)),
        name,
        arguments,
        seal: None,
        extensions: make_extra(extra),
    })
}

pub(super) fn take_custom_call(
    fields: &mut Map<String, Value>,
) -> (Option<String>, Option<String>) {
    if let Some(Value::Object(mut custom)) = fields.remove("custom") {
        let name = take_str(&mut custom, "name");
        let input = take_str(&mut custom, "input");
        if !custom.is_empty() {
            fields.insert("custom".to_owned(), Value::Object(custom));
        }
        (name, input)
    } else {
        (None, None)
    }
}

pub(super) fn put_custom_call(
    fields: &mut Map<String, Value>,
    name: Option<&str>,
    input: Option<&str>,
) {
    let custom = fields
        .entry("custom".to_owned())
        .or_insert_with(|| json!({}));
    if !custom.is_object() {
        *custom = json!({});
    }
    if let Some(name) = name {
        custom["name"] = json!(name);
    }
    if let Some(input) = input {
        custom["input"] = json!(input);
    }
}

const RETIRED_MESSAGE_FIELDS: &[&str] = &[
    "function_call",
    "reasoning",
    "reasoning_details",
    "prefix",
    "partial",
    "video_url",
];

fn has_retired_message_fields(fields: &Map<String, Value>) -> bool {
    RETIRED_MESSAGE_FIELDS
        .iter()
        .any(|key| fields.contains_key(*key))
        || has_thought_signature(fields)
}

fn strip_retired_message_fields(fields: &mut Map<String, Value>) {
    for key in RETIRED_MESSAGE_FIELDS {
        fields.remove(*key);
    }
    strip_thought_signature(fields);
}

pub(super) fn retired_chat_shape(path: &str) -> Error {
    Error::InvalidRequest {
        protocol: Some(Protocol::ChatCompletions),
        message: format!("{path} contains a retired Chat compatibility field or content shape"),
    }
}

pub(super) fn has_thought_signature(fields: &Map<String, Value>) -> bool {
    fields
        .get("extra_content")
        .and_then(|value| value.get("google"))
        .and_then(|value| value.get("thought_signature"))
        .is_some()
}

pub(super) fn strip_thought_signature(fields: &mut Map<String, Value>) {
    if let Some(content) = fields
        .get_mut("extra_content")
        .and_then(Value::as_object_mut)
        && let Some(google) = content.get_mut("google").and_then(Value::as_object_mut)
        && google.remove("thought_signature").is_some()
    {
        if google.is_empty() {
            content.remove("google");
        }
        if content.is_empty() {
            fields.remove("extra_content");
        }
    }
}

fn retired_content_part(part: &ContentPartWire) -> bool {
    matches!(
        part.kind.as_ref(),
        "thinking" | "reasoning" | "reasoning_content" | "video_url"
    ) || [
        "thinking",
        "reasoning",
        "reasoning_content",
        "reasoning_details",
        "video_url",
    ]
    .iter()
    .any(|key| part.extra.contains_key(*key))
}

/// Drops tool calls that name no function and the results answering them.
///
/// A nameless call runs nowhere; strict upstreams reject it ("function name
/// cannot be empty") on every later turn of the conversation.
///
/// Returns whether anything was dropped.
fn drop_nameless_calls(messages: &mut Vec<Message>) -> bool {
    let mut gone = Vec::new();
    for message in messages.iter() {
        for block in &message.content {
            if let ContentBlock::ToolCall { id, name, .. } = block
                && name.is_empty()
            {
                gone.push(id.as_str().to_owned());
            }
        }
    }
    if gone.is_empty() {
        return false;
    }
    messages.retain_mut(|message| {
        let before = message.content.len();
        message.content.retain(|block| match block {
            ContentBlock::ToolCall { name, .. } => !name.is_empty(),
            ContentBlock::ToolResult { call_id, .. } => {
                !gone.iter().any(|id| id == call_id.as_str())
            }
            _ => true,
        });
        before == message.content.len() || !message.content.is_empty()
    });
    true
}

fn normalize_tool_ids(messages: &mut [Message]) {
    if !messages
        .iter()
        .flat_map(|message| &message.content)
        .any(|block| match block {
            ContentBlock::ToolCall { id, .. } | ContentBlock::ToolResult { call_id: id, .. } => {
                id.as_str().is_empty()
            }
            _ => false,
        })
    {
        return;
    }
    let mut pending = Vec::new();
    let mut next = 0usize;
    for message in messages {
        for block in &mut message.content {
            match block {
                ContentBlock::ToolCall { id, .. } if id.as_str().is_empty() => {
                    let value = synthesized_tool_call_id(next);
                    next = next.saturating_add(1);
                    *id = ToolCallId::new(value.clone());
                    pending.push(value);
                }
                ContentBlock::ToolCall { id, .. } => pending.push(id.as_str().to_owned()),
                ContentBlock::ToolResult { call_id, .. } if call_id.as_str().is_empty() => {
                    let value = pending.first().cloned().unwrap_or_else(|| {
                        let value = synthesized_tool_call_id(next);
                        next = next.saturating_add(1);
                        value
                    });
                    *call_id = ToolCallId::new(value.clone());
                    if let Some(position) = pending.iter().position(|id| id == &value) {
                        pending.remove(position);
                    }
                }
                ContentBlock::ToolResult { call_id, .. } => {
                    if let Some(position) = pending.iter().position(|id| id == call_id.as_str()) {
                        pending.remove(position);
                    }
                }
                _ => {}
            }
        }
    }
}

/// How a message is being encoded, which decides how much Chat may discard.
#[derive(Clone, Copy)]
enum EncodeMode {
    /// A model response being returned to the client.
    Reply,
    /// Request history being replayed to the provider.
    History {
        after_tool: bool,
        translated: bool,
        reasoning_requested: bool,
    },
}

impl EncodeMode {
    const fn is_reply(self) -> bool {
        matches!(self, Self::Reply)
    }
}

fn encode_message(
    message: &Message,
    cx: &AdapterContext,
    path: &str,
    seen: &mut Vec<ContentPartWire>,
    mode: EncodeMode,
) -> Result<Vec<MessageWire>> {
    if message.role.is(Role::Tool) {
        return encode_tool_message(message, cx, path, seen);
    }
    if message.role.is(Role::User)
        && message
            .content
            .iter()
            .any(|block| matches!(block, ContentBlock::ToolResult { .. }))
    {
        let mut split = Vec::new();
        message.clone().split_tool_results(Role::User, &mut split);
        let mut encoded = Vec::new();
        for message in &split {
            if message.role.is(Role::Tool) {
                encoded.extend(encode_tool_message(message, cx, path, seen)?);
            } else {
                encoded.push(encode_regular_message(message, cx, path, "\n", mode)?);
            }
        }
        return Ok(encoded);
    }
    Ok(vec![encode_regular_message(message, cx, path, "\n", mode)?])
}

#[allow(clippy::too_many_lines)]
fn encode_regular_message(
    message: &Message,
    cx: &AdapterContext,
    path: &str,
    text_separator: &str,
    mode: EncodeMode,
) -> Result<MessageWire> {
    let wire_role = encode_role(&message.role, mode);
    let mut parts = Vec::new();
    let mut tool_calls = Vec::new();
    let mut reasoning = Vec::new();
    let mut refusal = Vec::new();
    let mut audio_output = None;
    for (index, block) in message.content.iter().enumerate() {
        let block_path = format!("{path}.content[{index}]");
        match block {
            ContentBlock::Audio {
                source: MediaSource::Base64 { media_type, data },
                format,
                extensions,
            } if mode.is_reply() && audio_output.is_none() => {
                let mut audio_extra = same_extra(extensions, cx, &format!("{block_path}.extra"))?;
                let transcript = take_str(&mut audio_extra, "transcript");
                let wire_format = format
                    .as_ref()
                    .map(|token| token.text().to_owned())
                    .or_else(|| {
                        let fmt = audio_format(media_type);
                        (!fmt.is_empty()).then_some(fmt)
                    });
                audio_output = Some(AudioOutputWire {
                    data: data.to_string(),
                    transcript,
                    format: wire_format,
                    extra: audio_extra,
                });
            }
            ContentBlock::Text { .. }
            | ContentBlock::Json { .. }
            | ContentBlock::Image { .. }
            | ContentBlock::File { .. }
            | ContentBlock::Audio { .. }
            | ContentBlock::Native { .. } => {
                if let Some(part) = encode_content_part(block, message.protocol, cx, &block_path)? {
                    parts.push(part);
                }
            }
            ContentBlock::Reasoning {
                text,
                summary,
                seal,
                redacted,
                extensions,
            } => {
                if !redacted {
                    reasoning.extend([text.clone(), summary.join("\n")]);
                }
                if seal.is_some() || *redacted || extensions.has_wire_payload_fields() {
                    cx.diagnose(
                        DiagnosticKind::Dropped,
                        Protocol::ChatCompletions,
                        &block_path,
                        "Chat cannot represent opaque reasoning state or reasoning extensions",
                    )?;
                }
            }
            ContentBlock::ToolCall { .. }
                if block.tool_executor() == Some(crate::ToolExecutor::Provider) => {}
            ContentBlock::ToolCall {
                id,
                name,
                arguments,
                seal,
                extensions,
                ..
            } => {
                let mut call_extra = same_extra(extensions, cx, &block_path)?;
                strip_thought_signature(&mut call_extra);
                let name = crate::openai_responses::flat_call_name(name, extensions);
                if seal.is_some() {
                    cx.diagnose(
                        DiagnosticKind::Dropped,
                        Protocol::ChatCompletions,
                        &block_path,
                        "tool-call reasoning seal was omitted",
                    )?;
                }
                let (kind, function) = if arguments.is_text() {
                    put_custom_call(&mut call_extra, Some(&name), Some(arguments.as_str()));
                    (ToolCallKind::Custom, FunctionCallWire::default())
                } else {
                    (
                        ToolCallKind::Function,
                        FunctionCallWire {
                            name: Some(name.into_owned()),
                            arguments: Some(arguments.as_str().to_owned()),
                            extra: Map::new(),
                        },
                    )
                };
                tool_calls.push(ToolCallWire {
                    id: Some(id.as_str().to_owned()),
                    kind: Some(kind),
                    function,
                    extra: call_extra,
                });
            }
            ContentBlock::Refusal { text, .. } => refusal.push(text.clone()),
            ContentBlock::ToolResult { content, .. } => {
                cx.diagnose(
                    DiagnosticKind::Fallback,
                    Protocol::ChatCompletions,
                    &block_path,
                    "tool result outside a tool message was flattened into text",
                )?;
                parts.extend(flatten_result_text(content));
            }
            ContentBlock::WebSearchResult { .. } => {
                if let Some(part) = fallback_part(block, cx, &block_path)? {
                    parts.push(part);
                }
            }
        }
    }
    if let EncodeMode::History {
        after_tool,
        reasoning_requested: true,
        ..
    } = mode
        && message.role.is(Role::Assistant)
        && (after_tool || !tool_calls.is_empty())
        && reasoning.is_empty()
    {
        cx.diagnose(
            DiagnosticKind::Synthesized,
            Protocol::ChatCompletions,
            format!("{path}.reasoning_content"),
            "a missing reasoning history was replaced with a space",
        )?;
        reasoning.push(" ".to_owned());
    }
    let mut extra = same_extra(&message.extensions, cx, &format!("{path}.extra"))?;
    Ok(MessageWire {
        role: wire_role,
        content: parts_to_content_joined(
            parts,
            text_separator,
            cx.preserve_cache_parts && !mode.is_reply(),
        ),
        name: take_str(&mut extra, "name"),
        tool_call_id: None,
        tool_calls,
        refusal: join_nonempty(refusal),
        reasoning_content: join_nonempty(reasoning),
        audio: audio_output,
        extra,
    })
}

fn encode_response_message(
    content: &[ContentBlock],
    source: Option<Protocol>,
    cx: &AdapterContext,
) -> Result<MessageWire> {
    let message = Message {
        protocol: source,
        role: Role::Assistant.into(),
        content: content.to_vec(),
        extensions: Extensions::new(),
    };
    // Join model response text directly because providers can split an answer
    // into blocks mid-sentence, as with Anthropic citations.
    encode_regular_message(&message, cx, "choices[0].message", "", EncodeMode::Reply)
}

fn encode_role(role: &crate::EnumToken<Role>, mode: EncodeMode) -> WireRole {
    let translated = matches!(
        mode,
        EncodeMode::History {
            translated: true,
            ..
        }
    );
    match role.value() {
        Some(Role::System) if translated || role.text() == "developer" => WireRole::Developer,
        Some(Role::System) => WireRole::System,
        Some(Role::User) => WireRole::User,
        Some(Role::Assistant | Role::Tool) => WireRole::Assistant,
        None => WireRole::Unknown(role.text().to_owned()),
    }
}

fn encode_tool_message(
    message: &Message,
    cx: &AdapterContext,
    path: &str,
    seen: &mut Vec<ContentPartWire>,
) -> Result<Vec<MessageWire>> {
    let mut messages = Vec::new();
    for (index, block) in message.content.iter().enumerate() {
        let ContentBlock::ToolResult {
            call_id,
            name,
            content,
            is_error,
            extensions,
            ..
        } = block
        else {
            cx.diagnose(
                DiagnosticKind::Dropped,
                Protocol::ChatCompletions,
                format!("{path}.content[{index}]"),
                "non-result content in a tool message was omitted",
            )?;
            continue;
        };
        if *is_error {
            cx.diagnose(
                DiagnosticKind::Dropped,
                Protocol::ChatCompletions,
                format!("{path}.content[{index}].is_error"),
                "Chat Completions has no tool-result error flag",
            )?;
        }
        let mut message_extra = same_extra(&message.extensions, cx, &format!("{path}.extra"))?;
        message_extra.extend(same_extra(
            extensions,
            cx,
            &format!("{path}.content[{index}]"),
        )?);
        let mut parts = Vec::new();
        let mut images = Vec::new();
        for (content_index, block) in content.iter().enumerate() {
            let content_path = format!("{path}.content[{index}].content[{content_index}]");
            match block {
                ContentBlock::Image { .. } => {
                    if let Some(part) =
                        encode_content_part(block, message.protocol, cx, &content_path)?
                    {
                        images.push(part);
                    }
                }
                ContentBlock::Reasoning { .. } => {
                    cx.diagnose(
                        DiagnosticKind::Dropped,
                        Protocol::ChatCompletions,
                        &content_path,
                        "Chat tool results cannot represent reasoning",
                    )?;
                }
                ContentBlock::Refusal { text, .. } => {
                    parts.push(text_part(text.clone(), Map::new()));
                }
                ContentBlock::ToolResult { .. }
                | ContentBlock::ToolCall { .. }
                | ContentBlock::WebSearchResult { .. } => {
                    if let Some(part) = fallback_part(block, cx, &content_path)? {
                        parts.push(part);
                    }
                }
                _ => {
                    if let Some(part) =
                        encode_content_part(block, message.protocol, cx, &content_path)?
                    {
                        parts.push(part);
                    }
                }
            }
        }
        let name = name.clone().or_else(|| {
            message_extra
                .remove("name")
                .and_then(|value| value.as_str().map(str::to_owned))
        });
        if !images.is_empty() {
            // A tool message holds text only: the images follow in a user message.
            parts.push(text_part(
                if images.len() == 1 {
                    "[The tool returned an image; it follows in the next message.]".to_owned()
                } else {
                    format!(
                        "[The tool returned {} images; they follow in the next message.]",
                        images.len()
                    )
                },
                Map::new(),
            ));
            let source = name.as_ref().map_or_else(
                || format!("tool call {}", call_id.as_str()),
                |name| format!("{name} (tool call {})", call_id.as_str()),
            );
            seen.push(text_part(
                format!("[From the result of {source}:]"),
                Map::new(),
            ));
            seen.append(&mut images);
        }
        messages.push(MessageWire {
            role: WireRole::Tool,
            content: Some(
                parts_to_content_joined(parts, "\n", cx.preserve_cache_parts)
                    .unwrap_or_else(|| MessageContentWire::Text(String::new())),
            ),
            name,
            tool_call_id: Some(call_id.as_str().to_owned()),
            tool_calls: Vec::new(),
            refusal: None,
            reasoning_content: None,
            audio: None,
            extra: message_extra,
        });
    }
    Ok(messages)
}

fn flatten_result_text(content: &[ContentBlock]) -> Vec<ContentPartWire> {
    content
        .iter()
        .filter(|block| !matches!(block, ContentBlock::Reasoning { .. }))
        .map(|block| match block {
            ContentBlock::Json { value, .. } => value.to_string(),
            ContentBlock::Text { text, .. } | ContentBlock::Refusal { text, .. } => text.clone(),
            other => format!("[{}]", other.kind()),
        })
        .map(|text| text_part(text, Map::new()))
        .collect()
}

fn encode_content_part(
    block: &ContentBlock,
    source_protocol: Option<Protocol>,
    cx: &AdapterContext,
    path: &str,
) -> Result<Option<ContentPartWire>> {
    match block {
        ContentBlock::Json { value, extensions } => Ok(Some(text_part(
            value.to_string(),
            same_extra(extensions, cx, path)?,
        ))),
        ContentBlock::Text { text, extensions } => Ok(Some(text_part(
            text.clone(),
            same_extra(extensions, cx, path)?,
        ))),
        ContentBlock::Image {
            source,
            detail,
            extensions,
        } => {
            let mut fields = same_extra(extensions, cx, path)?;
            let unmodeled = take_str(&mut fields, "detail");
            let detail = match detail {
                Some(detail)
                    if source_protocol == Some(Protocol::ChatCompletions)
                        && matches!(detail.value(), Some(ImageDetail::Original) | None)
                        && detail
                            .value()
                            .is_none_or(|value| value.as_str() == detail.text()) =>
                {
                    Some(detail.text().to_owned())
                }
                Some(detail) if detail.is(ImageDetail::Original) => {
                    cx.diagnose(
                        DiagnosticKind::Approximated,
                        Protocol::ChatCompletions,
                        format!("{path}.detail"),
                        "image detail original was sent as high",
                    )?;
                    Some(ImageDetail::High.as_str().to_owned())
                }
                Some(detail) => detail.value().map(|value| value.as_str().to_owned()),
                None => unmodeled,
            };
            let image = match source {
                MediaSource::Url { url, .. } => ImageUrlWire::Object(ImageUrlObjectWire {
                    url: url.clone(),
                    detail,
                    extra: fields,
                }),
                MediaSource::Base64 { media_type, data } => {
                    ImageUrlWire::Object(ImageUrlObjectWire {
                        url: format!("data:{media_type};base64,{data}"),
                        detail,
                        extra: fields,
                    })
                }
                MediaSource::File { file_id, .. } => {
                    cx.diagnose(
                        DiagnosticKind::Fallback,
                        Protocol::ChatCompletions,
                        path,
                        "provider file image was represented by its file identifier URL",
                    )?;
                    ImageUrlWire::Object(ImageUrlObjectWire {
                        url: file_id.clone(),
                        detail,
                        extra: fields,
                    })
                }
                MediaSource::Blob(blob) => {
                    let Some(uri) = blob.uri.as_deref() else {
                        return Err(Error::InvalidRequest {
                            protocol: Some(Protocol::ChatCompletions),
                            message: "blob image reference must be hydrated or carry a URI before encoding"
                                .to_owned(),
                        });
                    };
                    ImageUrlWire::Object(ImageUrlObjectWire {
                        url: uri.to_owned(),
                        detail,
                        extra: fields,
                    })
                }
            };
            Ok(Some(ContentPartWire {
                kind: ContentPartKind::ImageUrl,
                image_url: Some(image),
                ..ContentPartWire::default()
            }))
        }
        ContentBlock::Audio {
            source: MediaSource::Base64 { media_type, data },
            extensions,
            ..
        } => {
            let mut fields = same_extra(extensions, cx, path)?;
            fields.remove("format");
            Ok(Some(ContentPartWire {
                kind: ContentPartKind::InputAudio,
                input_audio: Some(InputAudioWire {
                    data: data.to_string(),
                    format: Some(audio_format(media_type)),
                    extra: fields,
                }),
                ..ContentPartWire::default()
            }))
        }
        ContentBlock::File {
            source,
            filename,
            extensions,
        } => {
            let media_type = effective_media_type(source);
            // Chat reads PDF files only; a provider file's type is its owner's to check.
            if media_type.as_deref() != Some("application/pdf")
                && !matches!(source, MediaSource::File { .. })
            {
                let text = inline_text(source, media_type.as_deref());
                cx.diagnose(
                    DiagnosticKind::Fallback,
                    Protocol::ChatCompletions,
                    path,
                    format!(
                        "a {} file is not readable by Chat Completions and became text",
                        media_type.as_deref().unwrap_or("untyped")
                    ),
                )?;
                return Ok(Some(text_part(
                    text.unwrap_or_else(|| {
                        omitted_file_note(
                            filename.as_deref(),
                            media_type.as_deref(),
                            Protocol::ChatCompletions,
                        )
                    }),
                    Map::new(),
                )));
            }
            let fields = same_extra(extensions, cx, path)?;
            let file = match source {
                MediaSource::File { file_id, .. } => FileWire {
                    file_id: Some(file_id.clone()),
                    file_data: None,
                    filename: filename.clone(),
                    extra: fields,
                },
                MediaSource::Base64 { media_type, data } => FileWire {
                    file_id: None,
                    // OpenAI requires a data URL here, not bare base64.
                    file_data: Some(crate::media::ensure_base64_data_url(media_type, data)),
                    filename: filename.clone(),
                    extra: fields,
                },
                MediaSource::Url { url, .. } => FileWire {
                    file_id: None,
                    file_data: Some(url.clone()),
                    filename: filename.clone(),
                    extra: fields,
                },
                MediaSource::Blob(blob) => {
                    let Some(uri) = blob.uri.as_deref() else {
                        return Err(Error::InvalidRequest {
                            protocol: Some(Protocol::ChatCompletions),
                            message: "blob file reference must be hydrated or carry a URI before encoding"
                                .to_owned(),
                        });
                    };
                    FileWire {
                        file_id: None,
                        file_data: Some(uri.to_owned()),
                        filename: filename.clone(),
                        extra: fields,
                    }
                }
            };
            Ok(Some(ContentPartWire {
                kind: ContentPartKind::File,
                file: Some(file),
                ..ContentPartWire::default()
            }))
        }
        ContentBlock::Native { protocol, json, .. } if *protocol == Protocol::ChatCompletions => {
            ContentPartWire::deserialize(json)
                .ok()
                .filter(|part| !retired_content_part(part))
                .map_or_else(|| fallback_part(block, cx, path), |part| Ok(Some(part)))
        }
        _ => fallback_part(block, cx, path),
    }
}

fn fallback_part(
    block: &ContentBlock,
    cx: &AdapterContext,
    path: &str,
) -> Result<Option<ContentPartWire>> {
    if cx.options.content_fallbacks {
        cx.diagnose(
            DiagnosticKind::Fallback,
            Protocol::ChatCompletions,
            path,
            format!("{} content became descriptive text", block.kind()),
        )?;
        Ok(Some(text_part(
            format!("[Unsupported {} content]", block.kind()),
            Map::new(),
        )))
    } else {
        cx.diagnose(
            DiagnosticKind::Dropped,
            Protocol::ChatCompletions,
            path,
            format!("{} content is not supported", block.kind()),
        )?;
        Ok(None)
    }
}

fn text_part(text: String, extra: Map<String, Value>) -> ContentPartWire {
    ContentPartWire {
        kind: ContentPartKind::Text,
        text: Some(text),
        extra,
        ..ContentPartWire::default()
    }
}

/// Collapses plain text parts into one string joined by `separator`.
///
/// Model request text parts join with a newline, as chat templates render a list of
/// text parts. Model response text parts join directly because providers split one answer
/// into several blocks (Anthropic citations) mid-sentence.
fn parts_to_content_joined(
    parts: Vec<ContentPartWire>,
    separator: &str,
    requires_cache_sites: bool,
) -> Option<MessageContentWire> {
    if parts.is_empty() {
        return None;
    }
    let plain_text = parts.iter().all(|part| {
        matches!(part.kind, ContentPartKind::Text) && part.extra.is_empty() && part.text.is_some()
    });
    if plain_text && (!requires_cache_sites || parts.len() == 1) {
        // Separate parts the way chat templates render a list of text parts.
        let text = parts
            .into_iter()
            .filter_map(|part| part.text)
            .collect::<Vec<_>>()
            .join(separator);
        Some(MessageContentWire::Text(text))
    } else {
        Some(MessageContentWire::Parts(parts))
    }
}

fn join_nonempty(values: Vec<String>) -> Option<String> {
    let values: Vec<_> = values
        .into_iter()
        .filter(|value| !value.is_empty())
        .collect();
    (!values.is_empty()).then(|| values.join("\n"))
}

fn decode_tool(value: Value, cx: &AdapterContext, path: &str) -> Result<Tool> {
    let value = match reshape_function_tool(&value) {
        Some(reshaped) => {
            cx.diagnose(
                DiagnosticKind::Approximated,
                Protocol::ChatCompletions,
                path,
                "tool in another API's shape was reshaped into a Chat function tool",
            )?;
            reshaped
        }
        None => value,
    };
    let Some(object) = value.as_object() else {
        return Ok(Tool::Hosted {
            protocol: Protocol::ChatCompletions,
            json: value,
            extensions: Extensions::new(),
        });
    };
    match object.get("type").and_then(Value::as_str) {
        Some("function") => {
            let function = object.get("function").and_then(Value::as_object);
            let function = function.ok_or_else(|| Error::Protocol {
                protocol: Protocol::ChatCompletions,
                message: format!("{path}.function must be an object"),
            })?;
            let top_extra = object
                .iter()
                .filter(|(key, _)| !matches!(key.as_str(), "type" | "function" | "defer_loading"))
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect::<Map<_, _>>();
            let fn_extra = function
                .iter()
                .filter(|(key, _)| {
                    !matches!(
                        key.as_str(),
                        "name" | "description" | "parameters" | "strict"
                    )
                })
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect::<Map<_, _>>();
            let mut extensions = make_extra(top_extra);
            if !fn_extra.is_empty() {
                extensions.insert_wire_object(Protocol::ChatCompletions, "function", fn_extra);
            }
            Ok(Tool::Function {
                name: function
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
                description: function
                    .get("description")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                parameters: function
                    .get("parameters")
                    .cloned()
                    .unwrap_or_else(|| json!({})),
                strict: function.get("strict").and_then(Value::as_bool),
                defer_loading: object.get("defer_loading").and_then(Value::as_bool),
                metadata: None,
                extensions,
            })
        }
        Some("custom") => {
            let custom = object
                .get("custom")
                .and_then(Value::as_object)
                .ok_or_else(|| Error::Protocol {
                    protocol: Protocol::ChatCompletions,
                    message: format!("{path}.custom must be an object"),
                })?;
            let top_extra = object
                .iter()
                .filter(|(key, _)| key.as_str() != "type" && key.as_str() != "custom")
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect();
            let custom_extra = custom
                .iter()
                .filter(|(key, _)| !matches!(key.as_str(), "name" | "description" | "format"))
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect::<Map<_, _>>();
            let mut extensions = make_extra(top_extra);
            if !custom_extra.is_empty() {
                extensions.insert_wire_object(Protocol::ChatCompletions, "custom", custom_extra);
            }
            Ok(Tool::Custom {
                name: custom
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
                description: custom
                    .get("description")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                format: custom.get("format").cloned(),
                extensions,
            })
        }
        _ => {
            cx.report_lossless(
                DiagnosticKind::Approximated,
                Protocol::ChatCompletions,
                path,
                "extra tool declaration was retained as native content",
            );
            Ok(Tool::Hosted {
                protocol: Protocol::ChatCompletions,
                json: value,
                extensions: Extensions::new(),
            })
        }
    }
}

fn encode_tool(tool: &Tool, cx: &AdapterContext, path: &str) -> Result<Option<Value>> {
    match tool {
        Tool::Function {
            name,
            description,
            parameters,
            strict,
            defer_loading,
            metadata: _,
            extensions,
        } => {
            let mut object = extensions.wire_fields_for(Protocol::ChatCompletions, cx, path)?;
            let mut function = take_object(&mut object, "function");
            function.insert("name".to_owned(), Value::String(name.clone()));
            if let Some(description) = description {
                function.insert("description".to_owned(), Value::String(description.clone()));
            }
            function.insert("parameters".to_owned(), parameters.clone());
            if let Some(strict) = strict {
                function.insert("strict".to_owned(), Value::Bool(*strict));
            }
            object.insert("type".to_owned(), Value::String("function".to_owned()));
            object.insert("function".to_owned(), Value::Object(function));
            if let Some(defer_loading) = defer_loading {
                object.insert("defer_loading".to_owned(), Value::Bool(*defer_loading));
            }
            Ok(Some(Value::Object(object)))
        }
        Tool::Custom {
            name,
            description,
            format,
            extensions,
        } => {
            let mut object = extensions.wire_fields_for(Protocol::ChatCompletions, cx, path)?;
            let mut custom = take_object(&mut object, "custom");
            custom.insert("name".to_owned(), Value::String(name.clone()));
            if let Some(description) = description {
                custom.insert("description".to_owned(), Value::String(description.clone()));
            }
            if let Some(format) = format {
                custom.insert("format".to_owned(), format.clone());
            }
            object.insert("type".to_owned(), Value::String("custom".to_owned()));
            object.insert("custom".to_owned(), Value::Object(custom));
            Ok(Some(Value::Object(object)))
        }
        Tool::Hosted { protocol, json, .. } if *protocol == Protocol::ChatCompletions => Ok(Some(
            reshape_function_tool(json).unwrap_or_else(|| json.clone()),
        )),
        Tool::Hosted { json, .. } => {
            if let Some(tool) = reshape_function_tool(json) {
                return Ok(Some(tool));
            }
            cx.diagnose(
                DiagnosticKind::Dropped,
                Protocol::ChatCompletions,
                path,
                "hosted tool belongs to another protocol",
            )?;
            Ok(None)
        }
    }
}

/// Reshapes a function tool written in another API's shape into Chat's.
///
/// Clients send MCP's `{name, description, inputSchema}`, Anthropic's
/// `input_schema`, a bare `{name, parameters}`, or Responses' flat
/// `{"type":"function","name",...}` on the Chat route. Returns `None` for a
/// tool that already has a `function` object, a hosted tool of another type,
/// or one without a name.
fn reshape_function_tool(value: &Value) -> Option<Value> {
    let object = value.as_object()?;
    if object.contains_key("function")
        || object
            .get("type")
            .is_some_and(|kind| kind.as_str() != Some("function"))
        || object
            .get("name")
            .and_then(Value::as_str)
            .is_none_or(str::is_empty)
    {
        return None;
    }
    let mut rest = object.clone();
    let mut function = Map::new();
    for key in ["name", "description", "strict"] {
        if let Some(value) = rest.remove(key) {
            function.insert(key.to_owned(), value);
        }
    }
    for key in ["parameters", "inputSchema", "input_schema"] {
        if let Some(value) = rest.remove(key) {
            function.entry("parameters").or_insert(value);
        }
    }
    rest.insert("type".to_owned(), Value::String("function".to_owned()));
    rest.insert("function".to_owned(), Value::Object(function));
    Some(Value::Object(rest))
}

fn decode_tool_choice(value: Value) -> crate::EnumToken<ToolChoice> {
    if let Value::String(text) = value {
        let choice = match text.as_str() {
            "auto" => Some(ToolChoice::Auto),
            "none" => Some(ToolChoice::None),
            "required" => Some(ToolChoice::Required),
            _ => None,
        };
        return crate::EnumToken::from_parsed(choice, text);
    }
    let text = value.get("type").and_then(Value::as_str).map(str::to_owned);
    let choice = match text.as_deref() {
        Some("custom") => value
            .as_object()
            .filter(|fields| fields.len() == 2)
            .and_then(|fields| fields.get("custom")?.as_object())
            .filter(|custom| custom.len() == 1)
            .and_then(|custom| custom.get("name")?.as_str())
            .map(|name| ToolChoice::NamedCustom(name.to_owned())),
        Some("function") | None if value.get("type").is_none_or(Value::is_string) => value
            .pointer("/function/name")
            .and_then(Value::as_str)
            .map(|name| ToolChoice::Named(name.to_owned())),
        _ => None,
    }
    .unwrap_or(ToolChoice::Native {
        protocol: Protocol::ChatCompletions,
        json: value,
    });
    match text {
        Some(text) => crate::EnumToken::with_text(choice, text),
        None => choice.into(),
    }
}

fn encode_tool_choice(choice: &ToolChoice, cx: &AdapterContext) -> Result<Option<Value>> {
    match choice {
        ToolChoice::Auto => Ok(Some(Value::String("auto".to_owned()))),
        ToolChoice::None => Ok(Some(Value::String("none".to_owned()))),
        ToolChoice::Required => Ok(Some(Value::String("required".to_owned()))),
        ToolChoice::AllowedFunctions { required, .. } => {
            Ok(Some(json!(if *required { "required" } else { "auto" })))
        }
        ToolChoice::Named(name) => Ok(Some(json!({
            "type": "function",
            "function": {"name": name}
        }))),
        ToolChoice::NamedCustom(name) => Ok(Some(json!({
            "type": "custom",
            "custom": {"name": name}
        }))),
        ToolChoice::Native { protocol, json } if *protocol == Protocol::ChatCompletions => {
            Ok(Some(json.clone()))
        }
        ToolChoice::Native { .. } => {
            cx.diagnose(
                DiagnosticKind::Dropped,
                Protocol::ChatCompletions,
                "tool_choice",
                "native tool choice belongs to another protocol",
            )?;
            Ok(None)
        }
    }
}

fn decode_output_format(value: Value, cx: &AdapterContext) -> Result<Option<OutputFormat>> {
    let mut fields = match value {
        Value::Object(fields) => fields,
        _ => Map::new(),
    };
    let kind = take_str(&mut fields, "type").map(crate::EnumToken::parse_text);
    if kind.as_ref().and_then(crate::EnumToken::value).is_none() {
        cx.diagnose(
            DiagnosticKind::Dropped,
            Protocol::ChatCompletions,
            "response_format",
            "extra response format was omitted",
        )?;
    }
    let Some(kind) = kind else {
        return Ok(None);
    };
    let (schema, name, strict) = if kind.is(OutputFormatKind::JsonSchema)
        && let Some(Value::Object(object)) = fields.get_mut("json_schema")
    {
        let schema = object.remove("schema");
        let name = object
            .get("name")
            .is_some_and(Value::is_string)
            .then(|| take_str(object, "name"))
            .flatten();
        let strict = object
            .get("strict")
            .is_some_and(Value::is_boolean)
            .then(|| take_bool(object, "strict"))
            .flatten();
        if object.is_empty() {
            fields.remove("json_schema");
        }
        (schema, name, strict)
    } else {
        (None, None, None)
    };
    Ok(Some(OutputFormat {
        kind,
        schema,
        name,
        strict,
        extensions: make_extra(fields),
    }))
}

fn encode_output_format(format: &OutputFormat, cx: &AdapterContext) -> Result<Option<Value>> {
    let mut extra = same_extra(&format.extensions, cx, "response_format.extra")?;
    let Some(kind) = format.kind.value() else {
        return Ok(None);
    };
    extra.insert("type".to_owned(), json!(kind));
    if *kind == OutputFormatKind::JsonSchema {
        let mut schema = take_object(&mut extra, "json_schema");
        if let Some(name) = &format.name {
            schema.insert("name".to_owned(), Value::String(name.clone()));
        } else if !schema.contains_key("name") {
            schema.insert("name".to_owned(), Value::String("response".to_owned()));
        }
        if let Some(value) = &format.schema {
            schema.insert("schema".to_owned(), value.clone());
        }
        if let Some(strict) = format.strict {
            schema.insert("strict".to_owned(), Value::Bool(strict));
        }
        extra.insert("json_schema".to_owned(), Value::Object(schema));
    }
    Ok(Some(Value::Object(extra)))
}

/// Encodes reasoning as `reasoning_effort`, the only Chat reasoning field.
///
/// The level is normalized. `max` becomes
/// `xhigh`, the highest level `OpenAI` accepts; `none` and `xhigh` are kept for
/// models that accept them.
fn encode_reasoning_params(
    reasoning: Option<&ReasoningParams>,
    native: bool,
    cx: &AdapterContext,
) -> Result<Option<String>> {
    let Some(reasoning) = reasoning else {
        return Ok(None);
    };
    let fields = same_extra(&reasoning.extensions, cx, "reasoning.extra")?;
    if !fields.is_empty() || reasoning.summary.is_some() {
        cx.diagnose(
            DiagnosticKind::Dropped,
            Protocol::ChatCompletions,
            "reasoning",
            "Chat Completions accepts only reasoning_effort",
        )?;
    }
    let effort = match reasoning.effort.as_ref() {
        Some(effort) if !native && effort.value() == Some(&ReasoningEffort::Max) => {
            cx.diagnose(
                DiagnosticKind::Approximated,
                Protocol::ChatCompletions,
                "reasoning.effort",
                "reasoning effort `max` was mapped to `xhigh` for Chat Completions",
            )?;
            Some("xhigh")
        }
        Some(effort) if native || effort.value().is_some() => {
            Some(crate::reasoning::provider_effort_text(effort))
        }
        Some(_) => {
            cx.diagnose(
                DiagnosticKind::Dropped,
                Protocol::ChatCompletions,
                "reasoning.effort",
                "unrecognized foreign reasoning effort was omitted",
            )?;
            None
        }
        None => None,
    };
    Ok(effort.map(str::to_owned))
}

/// Reads a vendor's count from a usage object's unmodeled fields.
/// Decodes usage, including other vendors' cache and reasoning field names.
///
/// `prompt_tokens` includes cache reads and writes, as `OpenAI` counts them,
/// unless only Anthropic's names report the cache and `prompt_tokens` is
/// smaller than their sum (a relay counting as Anthropic does).
pub(crate) fn decode_usage(usage: Option<UsageWire>) -> Usage {
    let Some(usage) = usage else {
        return Usage::default();
    };
    let mut extra = usage.extra;
    // A count reported under an alias replaces an unreported or zero count.
    let replace = |count: &mut Option<u64>, alias: Option<u64>| {
        if count.unwrap_or(0) == 0 && alias.is_some() {
            *count = alias;
        }
    };
    let mut cache_read = usage
        .prompt_tokens_details
        .as_ref()
        .and_then(|details| details.cached_tokens);
    let mut cache_write = usage
        .prompt_tokens_details
        .as_ref()
        .and_then(|details| details.cache_write_tokens);
    for key in [
        "prompt_cache_hit_tokens",
        "cached_tokens",
        "num_cached_tokens",
    ] {
        replace(&mut cache_read, crate::json::take_opt_u64(&mut extra, key));
    }
    replace(
        &mut cache_write,
        crate::json::take_opt_u64(&mut extra, "cache_write_tokens"),
    );
    let anthropic_read = crate::json::take_opt_u64(&mut extra, "cache_read_input_tokens");
    let anthropic_write = crate::json::take_opt_u64(&mut extra, "cache_creation_input_tokens");
    let anthropic_counts = cache_read.unwrap_or(0) == 0 && cache_write.unwrap_or(0) == 0;
    if anthropic_counts {
        replace(&mut cache_read, anthropic_read);
        replace(&mut cache_write, anthropic_write);
    }
    let cache_writes = crate::anthropic_messages::take_cache_writes(cache_write, &mut extra);
    let written = crate::usage::cache_write_tokens(&cache_writes);
    let input_tokens = usage.prompt_tokens.map(|count| {
        let cached = cache_read.unwrap_or(0).saturating_add(written);
        if !anthropic_counts || count >= cached {
            count.saturating_sub(cached)
        } else {
            count
        }
    });
    let mut reasoning_tokens = usage
        .completion_tokens_details
        .as_ref()
        .and_then(|details| details.reasoning_tokens);
    replace(
        &mut reasoning_tokens,
        crate::json::take_opt_u64(&mut extra, "reasoning_tokens"),
    );
    if let Some(details) = usage.prompt_tokens_details
        && !details.extra.is_empty()
    {
        extra.insert(
            "prompt_tokens_details".to_owned(),
            Value::Object(details.extra),
        );
    }
    if let Some(details) = usage.completion_tokens_details
        && !details.extra.is_empty()
    {
        extra.insert(
            "completion_tokens_details".to_owned(),
            Value::Object(details.extra),
        );
    }
    Usage {
        input_tokens,
        output_tokens: usage.completion_tokens,
        cached_input_tokens: cache_read,
        cache_writes,
        reasoning_tokens,
        granular: Vec::new(),
        extensions: make_extra(extra),
    }
}

/// Encodes usage; `prompt_tokens` counts cache reads and writes.
pub(crate) fn encode_usage(usage: &Usage, cx: &AdapterContext) -> Result<UsageWire> {
    let mut extra = same_extra(&usage.extensions, cx, "usage.extra")?;
    extra.remove("total_tokens");
    let prompt_extra = extra
        .remove("prompt_tokens_details")
        .and_then(|value| value.as_object().cloned())
        .unwrap_or_default();
    let completion_extra = extra
        .remove("completion_tokens_details")
        .and_then(|value| value.as_object().cloned())
        .unwrap_or_default();
    // An unreported count is left out rather than reported as zero.
    let cache_write = usage.reported_cache_writes();
    Ok(UsageWire {
        prompt_tokens: usage.wire_prompt_tokens(),
        completion_tokens: usage.output_tokens,
        total_tokens: usage.wire_total_tokens(),
        prompt_tokens_details: (usage.cached_input_tokens.is_some()
            || cache_write.is_some()
            || !prompt_extra.is_empty())
        .then_some(super::wire::PromptTokensDetailsWire {
            cached_tokens: usage.cached_input_tokens,
            cache_write_tokens: cache_write,
            extra: prompt_extra,
        }),
        completion_tokens_details: (usage.reasoning_tokens.is_some()
            || !completion_extra.is_empty())
        .then_some(super::wire::CompletionTokensDetailsWire {
            reasoning_tokens: usage.reasoning_tokens,
            extra: completion_extra,
        }),
        extra,
    })
}

fn error_code(code: Option<Value>) -> Option<String> {
    code.and_then(|value| match value {
        Value::String(code) => Some(code),
        Value::Number(code) => Some(code.to_string()),
        _ => None,
    })
}

fn fallback_error_message(status: StatusCode, body: &RawValue) -> String {
    let text = crate::json::raw_error_text(body);
    if !text.trim().is_empty() {
        return text.into_owned();
    }
    status
        .canonical_reason()
        .unwrap_or("Chat Completions request failed")
        .to_owned()
}

/// Decodes an error a Chat stream carries in a chunk's `error` member.
///
/// A numeric `status` or `code` beside the `error` object counts as well as
/// one inside it.
pub(crate) fn stream_error(chunk: &ChunkWire) -> Option<ApiError> {
    let value = chunk.extra.get("error")?;
    let error = ErrorBodyWire::deserialize(value).ok()?;
    let status = numeric_status(&chunk.extra);
    let fallback = status
        .and_then(|code| StatusCode::from_u16(code).ok())
        .map_or(ApiErrorKind::Upstream, ApiErrorKind::from_status);
    let mut api_error = ApiError::new(ApiErrorKind::classify(value, fallback), error.message)
        .with_code(error_code(error.code).or_else(|| error.kind.map(|kind| kind.to_string())))
        .with_details(value);
    api_error.status = api_error.status.or(status);
    Some(api_error)
}

/// Returns the `OpenAI` error `type` for an error category.
const fn error_type(kind: ApiErrorKind) -> ErrorType {
    match kind {
        ApiErrorKind::InvalidRequest
        | ApiErrorKind::Unsupported
        | ApiErrorKind::BodyTooLarge
        | ApiErrorKind::ContextLengthExceeded => ErrorType::InvalidRequest,
        ApiErrorKind::Authentication => ErrorType::Authentication,
        ApiErrorKind::Permission => ErrorType::Permission,
        ApiErrorKind::NotFound => ErrorType::NotFound,
        ApiErrorKind::RateLimit => ErrorType::RateLimit,
        ApiErrorKind::Overloaded
        | ApiErrorKind::Timeout
        | ApiErrorKind::BadResponse
        | ApiErrorKind::Interrupted
        | ApiErrorKind::Upstream
        | ApiErrorKind::Internal => ErrorType::Server,
    }
}

/// Builds an `OpenAI` error envelope.
///
/// A context overflow uses `OpenAI`'s exact `context_length_exceeded` code,
/// which clients such as Codex match to auto-compact.
pub(crate) fn error_envelope(error: &ApiError) -> Value {
    let code = if error.kind == ApiErrorKind::ContextLengthExceeded {
        Some("context_length_exceeded".to_owned())
    } else {
        error.code.clone()
    };
    let mut envelope = serde_json::to_value(ErrorEnvelopeWire {
        error: ErrorBodyWire {
            message: error.message.clone(),
            kind: Some(error_type(error.kind)),
            code: code.map(Value::String),
            param: error.param.clone().map(Value::String),
        },
    })
    .expect("error envelope serializes");
    if let Some(millis) = crate::error::retry_after_millis(error) {
        envelope["retry_after_ms"] = json!(millis);
    }
    envelope
}

/// Whether a tool call must not reach a Chat client as a function call.
///
/// Anthropic server tools run on the provider and a nameless call runs
/// nowhere; a client would try to execute either.
pub(crate) fn hidden_tool_call(name: &str, block: &ContentBlock) -> bool {
    name.is_empty() || block.tool_executor() == Some(crate::ToolExecutor::Provider)
}

/// Model response content without hidden tool calls and their results.
fn client_visible_content(content: &[ContentBlock]) -> Vec<ContentBlock> {
    let hidden: Vec<&str> = content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::ToolCall { id, name, .. } if hidden_tool_call(name, block) => {
                Some(id.as_str())
            }
            _ => None,
        })
        .collect();
    let server_result = |extensions: &Extensions| {
        extensions
            .wire_field(Protocol::Messages, "tool_use_id")
            .and_then(Value::as_str)
            .is_some_and(|id| hidden.contains(&id))
    };
    content
        .iter()
        .filter(|block| match block {
            ContentBlock::ToolCall { name, .. } => !hidden_tool_call(name, block),
            ContentBlock::ToolResult { call_id, .. } => !hidden.contains(&call_id.as_str()),
            ContentBlock::WebSearchResult { extensions, .. } => !server_result(extensions),
            _ => true,
        })
        .cloned()
        .collect()
}

pub(crate) fn delta_for_native(fields: Map<String, Value>) -> (ContentBlock, BlockDelta) {
    let json = Value::Object(fields);
    (
        ContentBlock::native(Protocol::ChatCompletions, json.clone(), vec![]),
        BlockDelta::Native {
            protocol: Protocol::ChatCompletions,
            json,
        },
    )
}
