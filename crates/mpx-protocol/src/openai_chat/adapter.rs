use bytes::Bytes;
use http::{Method, StatusCode};
use serde_json::{Map, Value, json};

use crate::{
    AdapterContext, ApiError, ApiErrorKind, BlockDelta, ClientContext, ContentBlock,
    DiagnosticKind, Endpoint, Error, Extra, ImageDetail, MediaSource, Message, ModelRequest,
    ModelResponse, OutputFormat, OutputFormatKind, Protocol, ProtocolAdapter, ReasoningParams,
    ReasoningSeal, Result, Role, SamplingParams, StopReason, Tool, ToolArguments, ToolCallId,
    ToolChoice, Usage,
    json::{take_bool, take_object, take_str},
    media::{
        decode_data_url, effective_media_type, inline_text, is_video, media_type_of_filename,
        media_type_of_url, omitted_file_note, sniff_base64, url_source,
    },
    request::take_session_id,
    tool::{
        effort_of_budget, normalize_effort, requested_effort, synthesized_tool_call_id,
        unique_tool_call_id,
    },
    translator::{json_response, unix_now},
};

use super::{
    ChatCompletionsAdapter,
    stream::{ChatStreamDecoder, ChatStreamEncoder},
    wire::{
        AudioOutputWire, ChoiceWire, ChunkWire, ContentPartKind, ContentPartWire, ErrorBodyWire,
        ErrorEnvelopeWire, FileWire, FinishReason, FunctionCallWire, ImageUrlObjectWire,
        ImageUrlWire, InputAudioWire, MessageContentWire, MessageWire, RequestWire, ResponseWire,
        StopWire, StreamOptionsWire, ToolCallKind, ToolCallWire, UsageWire, WireRole,
    },
};

/// Request markers recording the client's wire spelling; see [`Extra::mark`].
const LEGACY_MAX_TOKENS: &str = "marker:max_tokens";
/// The client asked for usage in its stream (`stream_options.include_usage`).
pub(crate) const INCLUDE_USAGE: &str = "marker:include_usage";
/// The prefilled assistant message used `partial` rather than `prefix`.
const PARTIAL_PREFILL: &str = "marker:partial";

const URI: &str = "/v1/chat/completions";

impl ProtocolAdapter for ChatCompletionsAdapter {
    fn protocol(&self) -> Protocol {
        Protocol::ChatCompletions
    }

    fn decode_request(
        &self,
        endpoint: &Endpoint,
        _parts: &http::request::Parts,
        body: &[u8],
        cx: &AdapterContext,
    ) -> Result<ModelRequest> {
        let mut wire: RequestWire = crate::json::from_slice(Protocol::ChatCompletions, body)?;
        if wire
            .extra
            .get("n")
            .and_then(Value::as_u64)
            .is_some_and(|count| count > 1)
        {
            return Err(Error::InvalidRequest {
                protocol: Protocol::ChatCompletions,
                message: "n exceeds the supported single choice".to_owned(),
            });
        }
        let model = if wire.model.is_empty() {
            endpoint.model_from_path().unwrap_or_default().to_owned()
        } else {
            wire.model
        };
        let mut messages = Vec::with_capacity(wire.messages.len());
        let last_index = wire.messages.len().saturating_sub(1);
        let mut assistant_prefill = None;
        let mut chat_partial_prefill = false;
        for (index, mut message) in wire.messages.into_iter().enumerate() {
            let prefix = message.extra.get("prefix") == Some(&Value::Bool(true));
            let partial = message.extra.get("partial") == Some(&Value::Bool(true));
            if (prefix || partial) && (index != last_index || message.role != WireRole::Assistant) {
                return Err(Error::InvalidRequest {
                    protocol: Protocol::ChatCompletions,
                    message: "prefill requires the final assistant message".to_owned(),
                });
            }
            if silent_assistant(&message) {
                // Recorded so the request is re-encoded (which drops it) rather
                // than replayed byte-for-byte to a Chat upstream.
                cx.diagnose(
                    DiagnosticKind::Dropped,
                    Protocol::ChatCompletions,
                    format!("messages[{index}]"),
                    "assistant message with no content or tool calls is dropped",
                )?;
            }
            if prefix || partial {
                message.extra.remove("prefix");
                message.extra.remove("partial");
                chat_partial_prefill = partial && !prefix;
            }
            messages.push(decode_message(
                message,
                cx,
                &format!("messages[{index}]"),
                Some(index),
            )?);
            if prefix || partial {
                assistant_prefill =
                    Some(crate::AssistantPrefill::infer(&messages).ok_or_else(|| {
                        Error::InvalidRequest {
                            protocol: Protocol::ChatCompletions,
                            message: "prefill requires answer or reasoning text without tool calls"
                                .to_owned(),
                        }
                    })?);
            }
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
        let mut instructions = Vec::new();
        while messages
            .first()
            .is_some_and(|message| message.role == Role::System)
        {
            let message = messages.remove(0);
            instructions.extend(message.content);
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
        let reasoning = decode_reasoning_params(wire.reasoning_effort, wire.reasoning, &wire.extra);
        let stop_sequences = match wire.stop {
            Some(StopWire::One(stop)) => vec![stop],
            Some(StopWire::Many(stops)) => stops,
            None => Vec::new(),
        };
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
        let mut extra = make_extra(wire.extra);
        for (marker, used) in [
            (
                LEGACY_MAX_TOKENS,
                wire.max_tokens.is_some() && wire.max_completion_tokens.is_none(),
            ),
            (
                INCLUDE_USAGE,
                wire.stream_options
                    .as_ref()
                    .is_some_and(|options| options.include_usage),
            ),
            (PARTIAL_PREFILL, chat_partial_prefill),
        ] {
            if used {
                Extra::mark(&mut extra, Protocol::ChatCompletions, marker);
            }
        }
        Ok(ModelRequest {
            model,
            session_id,
            instructions,
            messages,
            assistant_prefill,
            tools,
            tool_choice,
            sampling: SamplingParams {
                max_output_tokens: wire.max_completion_tokens.or(wire.max_tokens),
                temperature: wire.temperature,
                top_p: wire.top_p,
                top_k: wire.top_k,
                stop_sequences,
                seed: wire.seed,
                presence_penalty: wire.presence_penalty,
                frequency_penalty: wire.frequency_penalty,
                extra: None,
            },
            reasoning,
            output_format,
            logprobs: (enabled.is_some() || top.is_some())
                .then_some(crate::Logprobs { enabled, top }),
            parallel_tool_calls: wire.parallel_tool_calls,
            stream: wire.stream.unwrap_or(false) || endpoint.stream(),
            metadata,
            continuation: None,
            extra,
            ..shared
        })
    }

    fn replay_request(
        &self,
        req: &ModelRequest,
        body: Bytes,
    ) -> Option<Result<http::Request<Bytes>>> {
        Some(crate::translator::json_request(URI, req.stream, body))
    }

    fn encode_request(
        &self,
        req: &ModelRequest,
        client: Option<&ClientContext>,
        cx: &AdapterContext,
    ) -> Result<http::Request<Bytes>> {
        let portable = crate::media::portable_files(req, Protocol::ChatCompletions, cx)?;
        let req = portable.as_ref().unwrap_or(req);
        encode_chat_request(req, cx, client.map(|client| client.endpoint().protocol()))
    }

    fn decode_response(
        &self,
        _parts: &http::response::Parts,
        body: &[u8],
        cx: &AdapterContext,
    ) -> Result<ModelResponse> {
        let wire: ResponseWire = crate::json::from_slice(Protocol::ChatCompletions, body)?;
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
            .filter(|reason| !reason.as_str().is_empty());
        let mut extra = wire.extra;
        let service_tier = take_str(&mut extra, "service_tier");
        if let Some(object) = wire.object {
            extra.insert("object".to_owned(), Value::String(object));
        }
        if let Some(created) = wire.created {
            extra.insert("created".to_owned(), Value::from(created));
        }
        let message_extra = message.extra.map_or_else(Map::new, |extra| extra.fields);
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
            id: wire.id,
            model: wire.model,
            service_tier,
            content: message.content,
            logprobs,
            stop_reason: finish_reason.as_ref().map_or_else(
                || decode_stop_reason(None, has_tool_calls),
                |reason| match StopReason::from(reason) {
                    StopReason::ToolUse if !has_tool_calls => StopReason::EndTurn,
                    reason => reason,
                },
            ),
            usage: decode_usage(wire.usage),
            safety: Vec::new(),
            extra: response_extras(extra, message_extra, choice.extra),
        })
    }

    fn decode_error(&self, parts: &http::response::Parts, body: &[u8]) -> ApiError {
        let fallback = ApiErrorKind::from_status(parts.status);
        let value = serde_json::from_slice::<Value>(body).unwrap_or(Value::Null);
        match serde_json::from_value::<ErrorEnvelopeWire>(value.clone()) {
            Ok(envelope) => ApiError::new(
                ApiErrorKind::classify(&value, fallback),
                if envelope.error.message.is_empty() {
                    fallback_error_message(parts.status, body)
                } else {
                    envelope.error.message
                },
            )
            .with_code(error_code(envelope.error.code).or(envelope.error.kind))
            .with_details(&value),
            Err(_) => ApiError::new(fallback, fallback_error_message(parts.status, body)),
        }
    }

    fn encode_response(
        &self,
        response: &ModelResponse,
        _client: &ClientContext,
        cx: &AdapterContext,
    ) -> Result<http::Response<Bytes>> {
        let content = client_visible_content(&response.content);
        let mut message = encode_response_message(&content, cx)?;
        let ResponseExtra {
            fields: extra,
            message: message_extra,
            choice: mut choice_extra,
            created,
            object,
        } = split_response_extra(response.extra.as_ref(), cx)?;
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
        let object = object.unwrap_or_else(|| "chat.completion".to_owned());
        let finish_reason = match FinishReason::from(&response.stop_reason) {
            FinishReason::ToolCalls if message.tool_calls.is_empty() => FinishReason::Stop,
            reason => reason,
        };
        let mut extra = extra;
        if let Some(tier) = &response.service_tier {
            extra.insert("service_tier".to_owned(), Value::String(tier.clone()));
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
            crate::json::to_bytes(Protocol::ChatCompletions, &wire)?,
        ))
    }

    fn encode_error(&self, error: &ApiError) -> http::Response<Bytes> {
        let envelope = error_envelope(error);
        let body = serde_json::to_vec(&envelope).map_or_else(
            |_| {
                Bytes::from_static(
                    br#"{"error":{"message":"internal error","type":"server_error","code":"internal"}}"#,
                )
            },
            Bytes::from,
        );
        json_response(error.status(), body)
    }

    fn stream_decoder(&self) -> Box<dyn crate::StreamDecoder> {
        Box::new(ChatStreamDecoder::new())
    }

    fn stream_encoder(&self, client: &ClientContext) -> Box<dyn crate::StreamEncoder> {
        Box::new(ChatStreamEncoder::new(client))
    }
}

/// Instruction appended when JSON mode is requested without mentioning JSON.
///
/// `OpenAI` rejects `response_format: {"type":"json_object"}` unless a
/// message contains the word "json".
const JSON_MODE_HINT: &str = "Respond with a single JSON value.";

/// Encodes a request, given the client's protocol when known.
///
/// A request from another protocol merges every system and developer
/// message into one leading `system` message, since many Chat-compatible
/// upstreams reject `developer` or a system message after the first turn. A
/// Chat client's own `developer` messages are kept as sent.
///
/// Token limits use `max_completion_tokens`, which `OpenAI` requires for its
/// reasoning models; a Chat client that sent only the legacy `max_tokens`
/// keeps that field, since its upstream may only accept that one.
#[allow(clippy::too_many_lines)]
fn encode_chat_request(
    req: &ModelRequest,
    cx: &AdapterContext,
    source: Option<Protocol>,
) -> Result<http::Request<Bytes>> {
    if Extra::field_for(req.extra.as_ref(), Protocol::ChatCompletions, "n")
        .and_then(Value::as_u64)
        .is_some_and(|count| count > 1)
    {
        return Err(Error::InvalidRequest {
            protocol: Protocol::ChatCompletions,
            message: "n exceeds the supported single choice".to_owned(),
        });
    }
    if req.continuation.is_some() {
        cx.diagnose(
            DiagnosticKind::Dropped,
            Protocol::ChatCompletions,
            "continuation",
            "Chat Completions does not support server-side continuation",
        )?;
    }
    let same_protocol = source.is_none_or(|source| source == Protocol::ChatCompletions);
    let history = if req.messages.iter().any(|message| {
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

    let mut system = req.instructions.clone();
    if !same_protocol {
        for message in history.iter() {
            if matches!(message.role, Role::System | Role::Developer) {
                system.extend(message.content.iter().cloned());
            }
        }
    }
    if needs_json_hint(req) {
        system.push(ContentBlock::text(JSON_MODE_HINT));
    }
    let mut messages = WireMessages::default();
    if !system.is_empty() {
        let instructions = Message {
            role: Role::System,
            content: system,
            extra: None,
        };
        let encoded = encode_message(&instructions, cx, "instructions", &mut messages.seen)?;
        messages.extend(encoded);
    }
    for (index, message) in history.iter().enumerate() {
        if !same_protocol && matches!(message.role, Role::System | Role::Developer) {
            continue;
        }
        let mut encoded = encode_message(
            message,
            cx,
            &format!("messages[{index}]"),
            &mut messages.seen,
        )?;
        if req.assistant_prefill.is_some()
            && index + 1 == history.len()
            && let Some(message) = encoded.last_mut()
        {
            let marker = if Extra::has_marker(
                req.extra.as_ref(),
                Protocol::ChatCompletions,
                PARTIAL_PREFILL,
            ) {
                "partial"
            } else {
                "prefix"
            };
            message.extra.insert(marker.to_owned(), Value::Bool(true));
        }
        messages.extend(encoded);
    }
    let messages = messages.finish();

    let mut tools = Vec::with_capacity(req.tools.len());
    for (index, tool) in req.tools.iter().enumerate() {
        if let Some(tool) = encode_tool(tool, cx, &format!("tools[{index}]"))? {
            tools.push(tool);
        }
    }
    let tool_choice = req
        .tool_choice
        .as_ref()
        .map(|choice| encode_tool_choice(choice, cx))
        .transpose()?
        .flatten();
    let response_format = req
        .output_format
        .as_ref()
        .map(|format| encode_output_format(format, cx))
        .transpose()?
        .flatten();
    let reasoning_effort = encode_reasoning_params(req.reasoning.as_ref(), cx)?;
    let mut extra = same_extra(req.extra.as_ref(), cx, "extra")?;
    extra.extend(same_extra(
        req.sampling.extra.as_ref(),
        cx,
        "sampling.extra",
    )?);
    if let Some(logprobs) = req.logprobs {
        if let Some(enabled) = logprobs.enabled.or_else(|| logprobs.top.map(|_| true)) {
            extra.insert("logprobs".to_owned(), json!(enabled));
        }
        if let Some(top) = logprobs.top {
            extra.insert("top_logprobs".to_owned(), json!(top));
        }
    }
    // The wire struct flattens extensions alongside its modeled fields.
    for field in [
        "model",
        "messages",
        "stream",
        "stream_options",
        "max_tokens",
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
        "reasoning",
        "metadata",
    ] {
        extra.remove(field);
    }
    req.put_openai_shared(&mut extra);
    let token_limit = req.sampling.max_output_tokens;
    let legacy_token_limit = same_protocol
        && Extra::has_marker(
            req.extra.as_ref(),
            Protocol::ChatCompletions,
            LEGACY_MAX_TOKENS,
        );
    let stop = match req.sampling.stop_sequences.as_slice() {
        [] => None,
        [stop] => Some(StopWire::One(stop.clone())),
        stops => Some(StopWire::Many(stops.to_vec())),
    };
    let stream_options = req.stream.then(|| StreamOptionsWire {
        include_usage: true,
        extra: Map::new(),
    });
    let wire = RequestWire {
        model: req.model.clone(),
        messages,
        stream: req.stream.then_some(true),
        stream_options,
        max_tokens: token_limit.filter(|_| legacy_token_limit),
        max_completion_tokens: token_limit.filter(|_| !legacy_token_limit),
        temperature: req.sampling.temperature,
        top_p: req.sampling.top_p,
        top_k: req.sampling.top_k,
        stop,
        seed: req.sampling.seed,
        presence_penalty: req.sampling.presence_penalty,
        frequency_penalty: req.sampling.frequency_penalty,
        tools,
        tool_choice,
        parallel_tool_calls: req.parallel_tool_calls,
        response_format,
        reasoning_effort,
        reasoning: None,
        metadata: req.openai_metadata(),
        extra,
    };
    crate::translator::json_request(
        URI,
        req.stream,
        crate::json::to_bytes(Protocol::ChatCompletions, &wire)?,
    )
}

/// Whether JSON mode is requested while no text mentions JSON.
fn needs_json_hint(req: &ModelRequest) -> bool {
    if req
        .output_format
        .as_ref()
        .is_none_or(|format| format.kind != OutputFormatKind::JsonObject)
    {
        return false;
    }
    let mentions = |blocks: &[ContentBlock]| {
        blocks.iter().any(|block| match block {
            ContentBlock::Text { text, .. } => text.to_ascii_lowercase().contains("json"),
            _ => false,
        })
    };
    !(mentions(&req.instructions)
        || req
            .messages
            .iter()
            .any(|message| mentions(&message.content)))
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
/// no tool calls, refusal, audio, or prefill marker.
///
/// Strict upstreams (`DeepSeek`, Kimi) reject such a message with "content or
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
    if ["prefix", "partial", "function_call", "audio", "tool_calls"]
        .iter()
        .any(|key| {
            message
                .extra
                .get(*key)
                .is_some_and(|value| !value.is_null())
        })
    {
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

pub(crate) fn detect(parts: &http::request::Parts) -> Option<Endpoint> {
    if parts.method != Method::POST {
        return None;
    }
    let path = parts.uri.path();
    let base = path.strip_suffix("/chat/completions")?;
    if !base.is_empty() && !base.starts_with('/') {
        return None;
    }
    let model_from_path = base
        .rsplit_once("/openai/deployments/")
        .and_then(|(_, deployment)| {
            if deployment.is_empty() || deployment.contains('/') {
                return None;
            }
            percent_encoding::percent_decode_str(deployment)
                .decode_utf8()
                .ok()
                .map(std::borrow::Cow::into_owned)
        });
    let endpoint = Endpoint::from(Protocol::ChatCompletions);
    Some(if let Some(model) = model_from_path {
        endpoint.with_model_from_path(model)
    } else {
        endpoint
    })
}

pub(crate) fn make_extra(fields: Map<String, Value>) -> Option<Extra> {
    Extra::from_unknown(Protocol::ChatCompletions, fields)
}

pub(crate) fn same_extra(
    extra: Option<&Extra>,
    cx: &AdapterContext,
    path: &str,
) -> Result<Map<String, Value>> {
    Extra::fields_for(extra, Protocol::ChatCompletions, cx, path)
}

// Responses serialized before `Extra::nested` kept the message and choice
// sub-objects under these top-level keys.
const LEGACY_MESSAGE_EXTRA: &str = "__mpx_chat_message_extra";
const LEGACY_CHOICE_EXTRA: &str = "__mpx_chat_choice_extra";
/// Sub-object holding the unmodeled fields of `choices[0]`.
const CHOICE: &str = "choice";

pub(super) fn response_extras(
    fields: Map<String, Value>,
    message: Map<String, Value>,
    choice: Map<String, Value>,
) -> Option<Extra> {
    let mut extra = Extra::with_fields(Protocol::ChatCompletions, fields);
    insert_response_sub_objects(&mut extra, message, choice);
    (!extra.is_empty()).then_some(extra)
}

/// Records a response's message and choice sub-objects.
///
/// Once either sub-object is recorded, even empty, top-level fields named like
/// the legacy keys are ordinary upstream fields rather than old nested ones.
pub(crate) fn insert_response_sub_objects(
    extra: &mut Extra,
    message: Map<String, Value>,
    choice: Map<String, Value>,
) {
    let legacy_named = extra.fields.contains_key(LEGACY_MESSAGE_EXTRA)
        || extra.fields.contains_key(LEGACY_CHOICE_EXTRA);
    if !message.is_empty() {
        extra.insert_sub_object(Extra::MESSAGE, message);
    }
    if !choice.is_empty() || legacy_named {
        extra.insert_sub_object(CHOICE, choice);
    }
}

/// Model response fields split back into their original wire objects.
pub(super) struct ResponseExtra {
    /// Top-level response fields.
    pub(super) fields: Map<String, Value>,
    pub(super) message: Option<Map<String, Value>>,
    pub(super) choice: Map<String, Value>,
    pub(super) created: Option<u64>,
    pub(super) object: Option<String>,
}

/// Splits response extra so its message and choice fields return to those objects.
pub(super) fn split_response_extra(
    extra: Option<&Extra>,
    cx: &AdapterContext,
) -> Result<ResponseExtra> {
    let mut extra = Extra::cloned_for(extra, Protocol::ChatCompletions, cx, "extra")?;
    let (message, choice) =
        if extra.sub_object(Extra::MESSAGE).is_some() || extra.sub_object(CHOICE).is_some() {
            let message = extra.take_sub_object(Extra::MESSAGE);
            (
                (!message.is_empty()).then_some(message),
                extra.take_sub_object(CHOICE),
            )
        } else {
            (
                take_internal_extra(&mut extra.fields, LEGACY_MESSAGE_EXTRA),
                take_internal_extra(&mut extra.fields, LEGACY_CHOICE_EXTRA).unwrap_or_default(),
            )
        };
    let mut fields = extra.fields;
    let created = fields.remove("created").and_then(|value| value.as_u64());
    let object = take_str(&mut fields, "object");
    Ok(ResponseExtra {
        fields,
        message,
        choice,
        created,
        object,
    })
}

fn take_internal_extra(fields: &mut Map<String, Value>, key: &str) -> Option<Map<String, Value>> {
    match fields.remove(key)? {
        Value::Object(map) => Some(map),
        _ => None,
    }
}

/// Decodes one message.
///
/// `position` is the message's index in a request, used to give id-less tool
/// calls identifiers unique within it; `None` (a response) uses random ones.
fn decode_message(
    mut wire: MessageWire,
    cx: &AdapterContext,
    path: &str,
    position: Option<usize>,
) -> Result<Message> {
    let role = decode_role(&wire.role, cx, path)?;
    let mut content = Vec::new();
    if role == Role::Tool {
        let result_content = decode_content(wire.content)?;
        content.push(ContentBlock::ToolResult {
            call_id: ToolCallId::new(wire.tool_call_id.unwrap_or_default()),
            name: wire.name.clone(),
            content: result_content,
            is_error: false,
            discovered_tools: None,
            extra: None,
        });
        if let Some(details) = wire.reasoning_details {
            wire.extra.insert("reasoning_details".to_owned(), details);
        }
    } else {
        let reasoning_content = wire.reasoning_content.filter(|text| !text.is_empty());
        let duplicate = matches!(
            (&reasoning_content, &wire.reasoning),
            (Some(text), Some(Value::String(other))) if text == other
        );
        let has_reasoning = reasoning_content.is_some() || wire.reasoning.is_some();
        if let Some(reasoning) = reasoning_content {
            content.push(reasoning_block(reasoning, Vec::new(), false, Map::new()));
        }
        if let Some(reasoning) = wire.reasoning.filter(|_| !duplicate) {
            content.push(decode_reasoning_block(reasoning));
        }
        match wire.reasoning_details {
            Some(details) if has_reasoning || details.is_null() => {
                wire.extra.insert("reasoning_details".to_owned(), details);
            }
            Some(details) => {
                let text = reasoning_details_text(&details);
                let mut extra = Map::new();
                extra.insert("reasoning_details".to_owned(), details);
                content.push(reasoning_block(text, Vec::new(), false, extra));
            }
            None => {}
        }
        content.extend(decode_content(wire.content)?);
        if let Some(refusal) = wire.refusal {
            content.push(ContentBlock::Refusal {
                text: refusal,
                extra: None,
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
        role,
        content,
        extra: make_extra(wire.extra),
    })
}

/// Joins the readable text of `OpenRouter`-style `reasoning_details`.
pub(crate) fn reasoning_details_text(details: &Value) -> String {
    let Some(details) = details.as_array() else {
        return String::new();
    };
    details
        .iter()
        .filter_map(|detail| {
            detail
                .get("text")
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
                .or_else(|| detail.get("summary").and_then(Value::as_str))
        })
        .collect()
}

fn decode_role(role: &WireRole, cx: &AdapterContext, path: &str) -> Result<Role> {
    match role {
        WireRole::System => Ok(Role::System),
        WireRole::Developer => Ok(Role::Developer),
        WireRole::User => Ok(Role::User),
        WireRole::Assistant => Ok(Role::Assistant),
        WireRole::Tool | WireRole::Function => Ok(Role::Tool),
        WireRole::Unknown(role) => {
            cx.diagnose(
                DiagnosticKind::Approximated,
                Protocol::ChatCompletions,
                format!("{path}.role"),
                format!("unknown role `{role}` was treated as user"),
            )?;
            Ok(Role::User)
        }
    }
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
    match &part.kind {
        ContentPartKind::Text | ContentPartKind::OutputText => {
            if let Some(text) = part.text {
                Ok(ContentBlock::Text {
                    text,
                    extra: make_extra(part.extra),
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
                let detail = detail.and_then(|detail| {
                    let parsed = ImageDetail::parse(&detail);
                    if parsed.is_none() {
                        image_extra.insert("detail".to_owned(), Value::String(detail));
                    }
                    parsed
                });
                part.extra.append(&mut image_extra);
                Ok(ContentBlock::Image {
                    source: decode_image_source(&url),
                    detail,
                    extra: make_extra(part.extra),
                })
            } else {
                native_content_part(part)
            }
        }
        ContentPartKind::InputAudio => {
            if let Some(audio) = part.input_audio {
                let mut extra = part.extra;
                extra.append(&mut audio.extra.clone());
                Ok(ContentBlock::Audio {
                    source: MediaSource::Base64 {
                        media_type: audio_media_type(&audio.format),
                        data: audio.data.into(),
                    },
                    extra: make_extra(extra),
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
                    extra: make_extra(extra),
                })
            } else {
                native_content_part(part)
            }
        }
        ContentPartKind::Refusal => Ok(ContentBlock::Refusal {
            text: part.refusal.or(part.text).unwrap_or_default(),
            extra: make_extra(part.extra),
        }),
        ContentPartKind::Reasoning | ContentPartKind::ReasoningContent => {
            if let Some(text) = part.reasoning_content.clone().or_else(|| part.text.clone()) {
                Ok(reasoning_block(text, Vec::new(), false, part.extra))
            } else if let Some(reasoning) = part.reasoning {
                Ok(decode_reasoning_block(reasoning))
            } else {
                native_content_part(part)
            }
        }
        ContentPartKind::Unknown(kind) if kind == "video_url" => match decode_video_part(&mut part)
        {
            Some(block) => Ok(block),
            None => native_content_part(part),
        },
        ContentPartKind::Unknown(_) => native_content_part(part),
    }
}

fn native_content_part(part: ContentPartWire) -> Result<ContentBlock> {
    let json = serde_json::to_value(part)
        .map_err(|error| Error::json(Protocol::ChatCompletions, error))?;
    Ok(ContentBlock::Native {
        protocol: Protocol::ChatCompletions,
        json,
    })
}

fn decode_image_source(url: &str) -> MediaSource {
    if let Some((None, data)) = decode_data_url(url) {
        return MediaSource::Base64 {
            media_type: sniff_base64(data).unwrap_or("image/*").to_owned(),
            data: data.into(),
        };
    }
    url_source(url.to_owned(), None)
}

/// Decodes an `OpenRouter`- and vLLM-style `video_url` part as a video file.
fn decode_video_part(part: &mut ContentPartWire) -> Option<ContentBlock> {
    let mut video = match part.extra.remove("video_url")? {
        Value::String(url) => Map::from_iter([("url".to_owned(), Value::String(url))]),
        Value::Object(video) => video,
        other => {
            part.extra.insert("video_url".to_owned(), other);
            return None;
        }
    };
    let Some(Value::String(url)) = video.remove("url").filter(Value::is_string) else {
        part.extra
            .insert("video_url".to_owned(), Value::Object(video));
        return None;
    };
    let named = decode_data_url(&url)
        .and_then(|(media_type, _)| media_type)
        .filter(|media_type| media_type.starts_with("video/"))
        .or_else(|| media_type_of_url(&url).filter(|media_type| media_type.starts_with("video/")))
        .unwrap_or("video/mp4")
        .to_owned();
    let source = match url_source(url, Some(named.clone())) {
        MediaSource::Base64 { data, .. } => MediaSource::Base64 {
            media_type: named,
            data,
        },
        source => source,
    };
    let mut extra = std::mem::take(&mut part.extra);
    if !video.is_empty() {
        extra.insert("video_url".to_owned(), Value::Object(video));
    }
    Some(ContentBlock::File {
        source,
        filename: None,
        extra: make_extra(extra),
    })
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
        "mpeg" => "mp3".to_owned(),
        "*" => String::new(),
        other => other.to_owned(),
    }
}

fn decode_audio_output(audio: AudioOutputWire, content: &mut Vec<ContentBlock>) {
    if !audio.data.is_empty() {
        let mut extra = audio.extra;
        if let Some(format) = audio.format.clone() {
            extra.insert("format".to_owned(), Value::String(format));
        }
        content.push(ContentBlock::Audio {
            source: MediaSource::Base64 {
                media_type: audio_media_type(audio.format.as_deref().unwrap_or_default()),
                data: audio.data.into(),
            },
            extra: make_extra(extra),
        });
    }
    if let Some(transcript) = audio.transcript {
        content.push(ContentBlock::text(transcript));
    }
}

pub(crate) fn decode_reasoning_block(value: Value) -> ContentBlock {
    match value {
        Value::String(text) => reasoning_block(text, Vec::new(), false, Map::new()),
        Value::Object(mut object) => {
            let text = take_str(&mut object, "text")
                .or_else(|| take_str(&mut object, "content"))
                .or_else(|| take_str(&mut object, "reasoning_content"))
                .unwrap_or_default();
            let summary = match object.remove("summary") {
                Some(Value::String(summary)) => vec![summary],
                Some(Value::Array(values)) => values
                    .into_iter()
                    .filter_map(|value| value.as_str().map(str::to_owned))
                    .collect(),
                _ => Vec::new(),
            };
            let redacted = take_bool(&mut object, "redacted").unwrap_or(false);
            reasoning_block(text, summary, redacted, object)
        }
        other => reasoning_block(other.to_string(), Vec::new(), false, Map::new()),
    }
}

pub(crate) fn reasoning_block(
    text: String,
    summary: Vec<String>,
    redacted: bool,
    extra: Map<String, Value>,
) -> ContentBlock {
    ContentBlock::Reasoning {
        text,
        summary,
        seal: None,
        redacted,
        extra: make_extra(extra),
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
        cx.diagnose(
            DiagnosticKind::Synthesized,
            Protocol::ChatCompletions,
            format!("{path}.tool_calls[{position}].id"),
            "missing tool-call id was synthesized",
        )?;
    }
    let mut extra = call.extra;
    extra.extend(call.function.extra);
    let seal = take_thought_signature(&mut extra);
    let (name, arguments) = if call.kind == Some(ToolCallKind::Custom) {
        let (name, input) = take_custom_call(&mut extra);
        (
            name.unwrap_or_default(),
            ToolArguments::text(input.unwrap_or_default()),
        )
    } else {
        (
            call.function.name.unwrap_or_default(),
            ToolArguments::new(call.function.arguments.unwrap_or_else(|| "{}".to_owned())),
        )
    };
    Ok(ContentBlock::ToolCall {
        executor: crate::ToolExecutor::Client,
        id: ToolCallId::new(call.id.filter(|id| !id.is_empty()).unwrap_or(fallback_id)),
        name,
        arguments,
        seal,
        extra: make_extra(extra),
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

/// Takes Gemini's `extra_content.google.thought_signature` off a tool call.
///
/// Gemini's OpenAI-compatible API signs tool calls there and requires the
/// signature back; it becomes the call's `GenerateContent` reasoning seal so
/// it also survives a round trip through Gemini's native protocol.
pub(crate) fn take_thought_signature(extra: &mut Map<String, Value>) -> Option<ReasoningSeal> {
    let content = extra.get_mut("extra_content")?.as_object_mut()?;
    let google = content.get_mut("google")?.as_object_mut()?;
    let Some(Value::String(signature)) = google.remove("thought_signature") else {
        return None;
    };
    if google.is_empty() {
        content.remove("google");
    }
    if content.is_empty() {
        extra.remove("extra_content");
    }
    Some(ReasoningSeal::new(Protocol::GenerateContent, signature))
}

/// Puts a Gemini reasoning seal back as `extra_content.google.thought_signature`.
///
/// Returns whether the seal was representable.
pub(crate) fn put_thought_signature(
    extra: &mut Map<String, Value>,
    seal: Option<&ReasoningSeal>,
) -> bool {
    let Some(seal) = seal else {
        return true;
    };
    if seal.protocol != Protocol::GenerateContent {
        return false;
    }
    let content = extra
        .entry("extra_content")
        .or_insert_with(|| Value::Object(Map::new()));
    if !content.is_object() {
        *content = Value::Object(Map::new());
    }
    let google = content
        .as_object_mut()
        .map(|content| {
            content
                .entry("google")
                .or_insert_with(|| Value::Object(Map::new()))
        })
        .filter(|google| google.is_object());
    if let Some(Value::Object(google)) = google {
        google.insert(
            "thought_signature".to_owned(),
            Value::String(seal.value.clone()),
        );
        true
    } else {
        false
    }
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

fn encode_message(
    message: &Message,
    cx: &AdapterContext,
    path: &str,
    seen: &mut Vec<ContentPartWire>,
) -> Result<Vec<MessageWire>> {
    if message.role == Role::Tool {
        return encode_tool_message(message, cx, path, seen);
    }
    if message.role == Role::User
        && message
            .content
            .iter()
            .any(|block| matches!(block, ContentBlock::ToolResult { .. }))
    {
        let mut split = Vec::new();
        message.clone().split_tool_results(&mut split);
        let mut encoded = Vec::new();
        for message in &split {
            if message.role == Role::Tool {
                encoded.extend(encode_tool_message(message, cx, path, seen)?);
            } else {
                encoded.push(encode_regular_message(message, cx, path, "\n")?);
            }
        }
        return Ok(encoded);
    }
    Ok(vec![encode_regular_message(message, cx, path, "\n")?])
}

#[allow(clippy::too_many_lines)]
fn encode_regular_message(
    message: &Message,
    cx: &AdapterContext,
    path: &str,
    text_separator: &str,
) -> Result<MessageWire> {
    let role = encode_role(message.role);
    let mut parts = Vec::new();
    let mut tool_calls = Vec::new();
    let mut reasoning = Vec::new();
    let mut reasoning_details: Vec<Value> = Vec::new();
    let mut refusal = Vec::new();
    for (index, block) in message.content.iter().enumerate() {
        let block_path = format!("{path}.content[{index}]");
        match block {
            ContentBlock::Text { .. }
            | ContentBlock::Json { .. }
            | ContentBlock::Image { .. }
            | ContentBlock::File { .. }
            | ContentBlock::Audio { .. }
            | ContentBlock::Native { .. } => {
                if let Some(part) = encode_content_part(block, cx, &block_path)? {
                    parts.push(part);
                }
            }
            ContentBlock::Reasoning {
                text,
                summary,
                seal,
                redacted,
                extra,
            } => {
                let mut fields = Extra::owned_fields(extra.as_ref(), Protocol::ChatCompletions);
                if let Some(details) = fields.remove("reasoning_details") {
                    // Decoded from `reasoning_details` alone: send it back as it came.
                    match details {
                        Value::Array(details) => reasoning_details.extend(details),
                        other => reasoning_details.push(other),
                    }
                } else {
                    if !text.is_empty() {
                        reasoning.push(text.clone());
                    }
                    if !summary.is_empty() {
                        reasoning.push(summary.join("\n"));
                    }
                }
                let foreign_extra = extra.as_ref().is_some_and(|extra| {
                    extra.protocol != Protocol::ChatCompletions && !extra.fields.is_empty()
                });
                if seal.is_some() || *redacted || !fields.is_empty() || foreign_extra {
                    cx.diagnose(
                        DiagnosticKind::Dropped,
                        Protocol::ChatCompletions,
                        &block_path,
                        "reasoning seals, redaction state, and extension fields are not representable in message reasoning_content",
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
                extra,
                ..
            } => {
                let mut call_extra = same_extra(extra.as_ref(), cx, &block_path)?;
                if !put_thought_signature(&mut call_extra, seal.as_ref()) {
                    cx.diagnose(
                        DiagnosticKind::Dropped,
                        Protocol::ChatCompletions,
                        &block_path,
                        "tool-call reasoning seal was omitted",
                    )?;
                }
                let (kind, function) = if arguments.is_text() {
                    put_custom_call(&mut call_extra, Some(name), Some(arguments.as_str()));
                    (ToolCallKind::Custom, FunctionCallWire::default())
                } else {
                    (
                        ToolCallKind::Function,
                        FunctionCallWire {
                            name: Some(name.clone()),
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
    Ok(MessageWire {
        role,
        content: parts_to_content_joined(parts, text_separator),
        name: None,
        tool_call_id: None,
        tool_calls,
        refusal: join_nonempty(refusal),
        reasoning_content: join_nonempty(reasoning),
        reasoning: None,
        reasoning_details: (!reasoning_details.is_empty())
            .then_some(Value::Array(reasoning_details)),
        audio: None,
        extra: same_extra(message.extra.as_ref(), cx, &format!("{path}.extra"))?,
    })
}

fn encode_response_message(content: &[ContentBlock], cx: &AdapterContext) -> Result<MessageWire> {
    let message = Message {
        role: Role::Assistant,
        content: content.to_vec(),
        extra: None,
    };
    // Join model response text directly because providers can split an answer
    // into blocks mid-sentence, as with Anthropic citations.
    encode_regular_message(&message, cx, "choices[0].message", "")
}

const fn encode_role(role: Role) -> WireRole {
    match role {
        Role::System => WireRole::System,
        Role::Developer => WireRole::Developer,
        Role::User => WireRole::User,
        Role::Assistant | Role::Tool => WireRole::Assistant,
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
            extra,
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
        let mut message_extra = same_extra(message.extra.as_ref(), cx, &format!("{path}.extra"))?;
        message_extra.extend(same_extra(
            extra.as_ref(),
            cx,
            &format!("{path}.content[{index}]"),
        )?);
        let mut parts = Vec::new();
        let mut images = Vec::new();
        for (content_index, block) in content.iter().enumerate() {
            let content_path = format!("{path}.content[{index}].content[{content_index}]");
            match block {
                ContentBlock::Image { .. } => {
                    if let Some(part) = encode_content_part(block, cx, &content_path)? {
                        images.push(part);
                    }
                }
                ContentBlock::Reasoning { text, summary, .. } => {
                    let mut text = text.clone();
                    if !summary.is_empty() {
                        if !text.is_empty() {
                            text.push('\n');
                        }
                        text.push_str(&summary.join("\n"));
                    }
                    parts.push(text_part(text, Map::new()));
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
                    if let Some(part) = encode_content_part(block, cx, &content_path)? {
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
                parts_to_content(parts).unwrap_or_else(|| MessageContentWire::Text(String::new())),
            ),
            name,
            tool_call_id: Some(call_id.as_str().to_owned()),
            tool_calls: Vec::new(),
            refusal: None,
            reasoning_content: None,
            reasoning: None,
            reasoning_details: None,
            audio: None,
            extra: message_extra,
        });
    }
    Ok(messages)
}

fn flatten_result_text(content: &[ContentBlock]) -> Vec<ContentPartWire> {
    content
        .iter()
        .map(|block| match block {
            ContentBlock::Json { value, .. } => value.to_string(),
            ContentBlock::Text { text, .. }
            | ContentBlock::Refusal { text, .. }
            | ContentBlock::Reasoning { text, .. } => text.clone(),
            other => format!("[{}]", other.kind()),
        })
        .map(|text| text_part(text, Map::new()))
        .collect()
}

fn encode_content_part(
    block: &ContentBlock,
    cx: &AdapterContext,
    path: &str,
) -> Result<Option<ContentPartWire>> {
    match block {
        ContentBlock::Json { value, extra } => Ok(Some(text_part(
            value.to_string(),
            same_extra(extra.as_ref(), cx, path)?,
        ))),
        ContentBlock::Text { text, extra } => Ok(Some(text_part(
            text.clone(),
            same_extra(extra.as_ref(), cx, path)?,
        ))),
        ContentBlock::Image {
            source,
            detail,
            extra,
        } => {
            let mut fields = same_extra(extra.as_ref(), cx, path)?;
            let unmodeled = fields
                .remove("detail")
                .and_then(|value| value.as_str().map(str::to_owned));
            let detail = match detail {
                // Chat has no original resolution; high is the closest.
                Some(ImageDetail::Original) => {
                    cx.diagnose(
                        DiagnosticKind::Approximated,
                        Protocol::ChatCompletions,
                        format!("{path}.detail"),
                        "image detail original was sent as high",
                    )?;
                    Some(ImageDetail::High.as_str().to_owned())
                }
                Some(detail) => Some(detail.as_str().to_owned()),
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
            };
            Ok(Some(ContentPartWire {
                kind: ContentPartKind::ImageUrl,
                image_url: Some(image),
                ..ContentPartWire::default()
            }))
        }
        ContentBlock::Audio {
            source: MediaSource::Base64 { media_type, data },
            extra,
        } => {
            let mut fields = same_extra(extra.as_ref(), cx, path)?;
            fields.remove("format");
            Ok(Some(ContentPartWire {
                kind: ContentPartKind::InputAudio,
                input_audio: Some(InputAudioWire {
                    data: data.to_string(),
                    format: audio_format(media_type),
                    extra: fields,
                }),
                ..ContentPartWire::default()
            }))
        }
        ContentBlock::File {
            source,
            filename,
            extra,
        } => {
            let media_type = effective_media_type(source);
            if is_video(media_type.as_deref()) && !matches!(source, MediaSource::File { .. }) {
                return encode_video_part(source, media_type.as_deref(), extra.as_ref(), cx, path)
                    .map(Some);
            }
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
            let fields = same_extra(extra.as_ref(), cx, path)?;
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
                    file_data: Some(if data.starts_with("data:") {
                        data.to_string()
                    } else {
                        format!("data:{media_type};base64,{data}")
                    }),
                    filename: filename.clone(),
                    extra: fields,
                },
                MediaSource::Url { url, .. } => FileWire {
                    file_id: None,
                    file_data: Some(url.clone()),
                    filename: filename.clone(),
                    extra: fields,
                },
            };
            Ok(Some(ContentPartWire {
                kind: ContentPartKind::File,
                file: Some(file),
                ..ContentPartWire::default()
            }))
        }
        ContentBlock::Native { protocol, json } if *protocol == Protocol::ChatCompletions => {
            serde_json::from_value(json.clone())
                .map_or_else(|_| fallback_part(block, cx, path), |part| Ok(Some(part)))
        }
        _ => fallback_part(block, cx, path),
    }
}

/// Encodes a video as the `video_url` part Chat-compatible APIs that read
/// video (`OpenRouter`, vLLM, `DashScope`) accept.
fn encode_video_part(
    source: &MediaSource,
    media_type: Option<&str>,
    extra: Option<&Extra>,
    cx: &AdapterContext,
    path: &str,
) -> Result<ContentPartWire> {
    let mut fields = same_extra(extra, cx, path)?;
    let mut video = match fields.remove("video_url") {
        Some(Value::Object(video)) => video,
        _ => Map::new(),
    };
    let url = match source {
        MediaSource::Base64 { data, .. } => {
            format!("data:{};base64,{data}", media_type.unwrap_or("video/mp4"))
        }
        MediaSource::Url { url, .. } | MediaSource::File { file_id: url, .. } => url.clone(),
    };
    video.insert("url".to_owned(), Value::String(url));
    fields.insert("video_url".to_owned(), Value::Object(video));
    Ok(ContentPartWire {
        kind: ContentPartKind::Unknown("video_url".to_owned()),
        extra: fields,
        ..ContentPartWire::default()
    })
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

fn parts_to_content(parts: Vec<ContentPartWire>) -> Option<MessageContentWire> {
    parts_to_content_joined(parts, "\n")
}

/// Collapses plain text parts into one string joined by `separator`.
///
/// Model request text parts join with a newline, as chat templates render a list of
/// text parts. Model response text parts join directly because providers split one answer
/// into several blocks (Anthropic citations) mid-sentence.
fn parts_to_content_joined(
    parts: Vec<ContentPartWire>,
    separator: &str,
) -> Option<MessageContentWire> {
    if parts.is_empty() {
        return None;
    }
    let plain_text = parts.iter().all(|part| {
        matches!(part.kind, ContentPartKind::Text) && part.extra.is_empty() && part.text.is_some()
    });
    if plain_text {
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
        });
    };
    match object.get("type").and_then(Value::as_str) {
        Some("function") => {
            let function = object.get("function").and_then(Value::as_object);
            let function = function.ok_or_else(|| Error::Protocol {
                protocol: Protocol::ChatCompletions,
                message: format!("{path}.function must be an object"),
            })?;
            let mut extra = object
                .iter()
                .filter(|(key, _)| key.as_str() != "type" && key.as_str() != "function")
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect::<Map<_, _>>();
            extra.extend(
                function
                    .iter()
                    .filter(|(key, _)| {
                        !matches!(
                            key.as_str(),
                            "name" | "description" | "parameters" | "strict"
                        )
                    })
                    .map(|(key, value)| (key.clone(), value.clone())),
            );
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
                extra: make_extra(extra),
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
            let extra = object
                .iter()
                .filter(|(key, _)| key.as_str() != "type" && key.as_str() != "custom")
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect();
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
                extra: make_extra(extra),
            })
        }
        _ => {
            cx.diagnostics.push(crate::Diagnostic {
                kind: DiagnosticKind::Approximated,
                protocol: Protocol::ChatCompletions,
                path: path.to_owned(),
                message: "unknown tool declaration was retained as native content".to_owned(),
            });
            Ok(Tool::Hosted {
                protocol: Protocol::ChatCompletions,
                json: value,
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
            extra,
        } => {
            let extra = same_extra(extra.as_ref(), cx, path)?;
            let mut function = Map::new();
            function.insert("name".to_owned(), Value::String(name.clone()));
            if let Some(description) = description {
                function.insert("description".to_owned(), Value::String(description.clone()));
            }
            function.insert("parameters".to_owned(), parameters.clone());
            if let Some(strict) = strict {
                function.insert("strict".to_owned(), Value::Bool(*strict));
            }
            for (key, value) in extra {
                if key != "type" && key != "function" && key != "defer_loading" {
                    function.insert(key, value);
                }
            }
            let mut object = Map::new();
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
            extra,
        } => {
            let mut custom = same_extra(extra.as_ref(), cx, path)?;
            custom.insert("name".to_owned(), Value::String(name.clone()));
            if let Some(description) = description {
                custom.insert("description".to_owned(), Value::String(description.clone()));
            }
            if let Some(format) = format {
                custom.insert("format".to_owned(), format.clone());
            }
            Ok(Some(json!({"type": "custom", "custom": custom})))
        }
        Tool::Hosted { protocol, json } if *protocol == Protocol::ChatCompletions => Ok(Some(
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

fn decode_tool_choice(value: Value) -> ToolChoice {
    let named = value
        .get("function")
        .and_then(|function| function.get("name"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    match value.as_str() {
        Some("auto") => ToolChoice::Auto,
        Some("none") => ToolChoice::None,
        Some("required") => ToolChoice::Required,
        _ => named.map_or(
            ToolChoice::Native {
                protocol: Protocol::ChatCompletions,
                json: value,
            },
            ToolChoice::Named,
        ),
    }
}

fn encode_tool_choice(choice: &ToolChoice, cx: &AdapterContext) -> Result<Option<Value>> {
    match choice {
        ToolChoice::Auto => Ok(Some(Value::String("auto".to_owned()))),
        ToolChoice::None => Ok(Some(Value::String("none".to_owned()))),
        ToolChoice::Required => Ok(Some(Value::String("required".to_owned()))),
        ToolChoice::Named(name) => Ok(Some(json!({
            "type": "function",
            "function": {"name": name}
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
    let kind = value
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or_default();
    match kind {
        "text" => Ok(Some(OutputFormat {
            kind: OutputFormatKind::Text,
            schema: None,
            name: None,
            strict: None,
            extra: object_extra(value, &["type"]),
        })),
        "json_object" => Ok(Some(OutputFormat {
            kind: OutputFormatKind::JsonObject,
            schema: None,
            name: None,
            strict: None,
            extra: object_extra(value, &["type"]),
        })),
        "json_schema" => {
            let schema_object = value.get("json_schema").and_then(Value::as_object);
            Ok(Some(OutputFormat {
                kind: OutputFormatKind::JsonSchema,
                schema: schema_object
                    .and_then(|object| object.get("schema"))
                    .cloned(),
                name: schema_object
                    .and_then(|object| object.get("name"))
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                strict: schema_object
                    .and_then(|object| object.get("strict"))
                    .and_then(Value::as_bool),
                extra: object_extra(value, &["type"]),
            }))
        }
        _ => {
            cx.diagnose(
                DiagnosticKind::Dropped,
                Protocol::ChatCompletions,
                "response_format",
                "unknown response format was omitted",
            )?;
            Ok(None)
        }
    }
}

fn object_extra(value: Value, known: &[&str]) -> Option<Extra> {
    let Value::Object(object) = value else {
        return None;
    };
    make_extra(
        object
            .into_iter()
            .filter(|(key, _)| !known.contains(&key.as_str()))
            .collect(),
    )
}

fn encode_output_format(format: &OutputFormat, cx: &AdapterContext) -> Result<Option<Value>> {
    let mut extra = same_extra(format.extra.as_ref(), cx, "response_format.extra")?;
    let value = match format.kind {
        OutputFormatKind::Text => {
            extra.insert("type".to_owned(), Value::String("text".to_owned()));
            Value::Object(extra)
        }
        OutputFormatKind::JsonObject => {
            extra.insert("type".to_owned(), Value::String("json_object".to_owned()));
            Value::Object(extra)
        }
        OutputFormatKind::JsonSchema => {
            let mut schema = take_object(&mut extra, "json_schema");
            if let Some(name) = &format.name {
                schema.insert("name".to_owned(), Value::String(name.clone()));
            }
            if let Some(value) = &format.schema {
                schema.insert("schema".to_owned(), value.clone());
            }
            if let Some(strict) = format.strict {
                schema.insert("strict".to_owned(), Value::Bool(strict));
            }
            extra.insert("type".to_owned(), Value::String("json_schema".to_owned()));
            extra.insert("json_schema".to_owned(), Value::Object(schema));
            Value::Object(extra)
        }
    };
    Ok(Some(value))
}

/// Decodes the requested reasoning level.
///
/// `reasoning_effort` is the client's word when present. Otherwise the level
/// comes from where relays put a translated client's: `reasoning.effort`
/// (`OpenRouter`, new-api), Claude's `output_config.effort`, or a `thinking`
/// budget. `reasoning_effort: "none"` and disabled thinking turn reasoning off.
fn decode_reasoning_params(
    effort: Option<String>,
    reasoning: Option<Value>,
    fields: &Map<String, Value>,
) -> Option<ReasoningParams> {
    let effort = effort
        .filter(|effort| !effort.trim().is_empty())
        .map(|effort| normalize_effort(&effort).map_or(effort, str::to_owned));
    let mut object = match reasoning {
        Some(Value::Object(object)) => object,
        Some(Value::String(value)) if effort.is_none() => {
            return Some(ReasoningParams {
                effort: Some(normalize_effort(&value).map_or(value, str::to_owned)),
                budget_tokens: None,
                summary: None,
                extra: None,
            });
        }
        Some(Value::Null) | None => Map::new(),
        Some(other) => {
            let mut fields = Map::new();
            fields.insert("value".to_owned(), other);
            fields
        }
    };
    let object_effort = take_str(&mut object, "effort")
        .and_then(|effort| normalize_effort(&effort).map(str::to_owned));
    let disabled = object.get("enabled") == Some(&Value::Bool(false));
    let budget_of = |value: Option<Value>| {
        value
            .and_then(|value| value.as_u64())
            .and_then(|value| u32::try_from(value).ok())
    };
    let mut budget_tokens = budget_of(object.remove("budget_tokens"));
    let summary = take_str(&mut object, "summary");
    let config_effort = fields
        .get("output_config")
        .and_then(|config| config.get("effort"))
        .and_then(Value::as_str)
        .and_then(normalize_effort)
        .map(str::to_owned);
    let thinking = fields.get("thinking").and_then(Value::as_object);
    let thinking_type = thinking
        .and_then(|thinking| thinking.get("type"))
        .and_then(Value::as_str);
    if budget_tokens.is_none() && thinking_type == Some("enabled") {
        budget_tokens = budget_of(
            thinking
                .and_then(|thinking| thinking.get("budget_tokens"))
                .cloned(),
        );
    }
    let thinking_off = thinking_type == Some("disabled");
    let effort = effort.or(object_effort).or(config_effort).or_else(|| {
        if disabled || thinking_off {
            Some("none".to_owned())
        } else {
            budget_tokens.map(|budget| effort_of_budget(budget).to_owned())
        }
    });
    if effort.is_none() && budget_tokens.is_none() && summary.is_none() && object.is_empty() {
        return thinking_toggles(fields);
    }
    Some(ReasoningParams {
        effort,
        budget_tokens,
        summary,
        extra: make_extra(object),
    })
}

/// Marks reasoning read from vendor thinking toggles, which return to a
/// Chat upstream as the request's own fields rather than `reasoning_effort`.
const THINKING_TOGGLE: &str = "marker:thinking_toggle";

/// Reads vendor thinking switches: Qwen's `enable_thinking`, a chat
/// template's `chat_template_kwargs.enable_thinking` or `thinking` (vLLM,
/// `SGLang`), and Gemini's `thinking_config`, top-level or in
/// `extra_body.google` (Gemini's OpenAI-compatible API).
fn thinking_toggles(fields: &Map<String, Value>) -> Option<ReasoningParams> {
    let kwargs = fields.get("chat_template_kwargs");
    let switch = [
        fields.get("enable_thinking"),
        kwargs.and_then(|kwargs| kwargs.get("enable_thinking")),
        kwargs.and_then(|kwargs| kwargs.get("thinking")),
    ]
    .into_iter()
    .flatten()
    .find_map(Value::as_bool);
    let gemini = fields
        .get("extra_body")
        .and_then(|body| body.get("google"))
        .and_then(|google| google.get("thinking_config"))
        .or_else(|| fields.get("thinking_config"))
        .and_then(Value::as_object);
    if switch.is_none() && gemini.is_none() {
        return None;
    }
    let field = |snake: &str, camel: &str| {
        gemini.and_then(|config| config.get(snake).or_else(|| config.get(camel)))
    };
    let budget = field("thinking_budget", "thinkingBudget").and_then(Value::as_i64);
    let level = field("thinking_level", "thinkingLevel")
        .and_then(Value::as_str)
        .and_then(normalize_effort);
    let include = field("include_thoughts", "includeThoughts").and_then(Value::as_bool);
    let budget_tokens = budget
        .filter(|budget| *budget > 0)
        .and_then(|budget| u32::try_from(budget).ok());
    let effort = if switch == Some(false) || budget == Some(0) {
        Some("none")
    } else {
        level.or_else(|| budget_tokens.map(effort_of_budget))
    };
    let mut extra = None;
    Extra::mark(&mut extra, Protocol::ChatCompletions, THINKING_TOGGLE);
    Some(ReasoningParams {
        effort: effort.map(str::to_owned),
        budget_tokens,
        summary: include.map(|include| if include { "auto" } else { "none" }.to_owned()),
        extra,
    })
}

/// Encodes reasoning as `reasoning_effort`, the only Chat reasoning field.
///
/// The level is normalized, or derived from a thinking budget. `max` becomes
/// `xhigh`, the highest level `OpenAI` accepts; `none` and `xhigh` are kept for
/// models that accept them.
fn encode_reasoning_params(
    reasoning: Option<&ReasoningParams>,
    cx: &AdapterContext,
) -> Result<Option<String>> {
    let Some(reasoning) = reasoning else {
        return Ok(None);
    };
    if Extra::has_marker(
        reasoning.extra.as_ref(),
        Protocol::ChatCompletions,
        THINKING_TOGGLE,
    ) {
        // The toggles themselves return with the request's fields.
        return Ok(None);
    }
    let fields = same_extra(reasoning.extra.as_ref(), cx, "reasoning.extra")?;
    if !fields.is_empty() || reasoning.summary.is_some() {
        cx.diagnostics.push(crate::Diagnostic {
            kind: DiagnosticKind::Dropped,
            protocol: Protocol::ChatCompletions,
            path: "reasoning".to_owned(),
            message: "Chat Completions accepts only reasoning_effort".to_owned(),
        });
    }
    Ok(requested_effort(reasoning).map(|effort| {
        if effort == "max" {
            "xhigh".to_owned()
        } else {
            effort.to_owned()
        }
    }))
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
    let written = cache_writes
        .iter()
        .map(|write| write.tokens)
        .fold(0, u64::saturating_add);
    let input_tokens = if !anthropic_counts
        || usage.prompt_tokens >= cache_read.unwrap_or(0).saturating_add(written)
    {
        usage
            .prompt_tokens
            .saturating_sub(cache_read.unwrap_or(0))
            .saturating_sub(written)
    } else {
        usage.prompt_tokens
    };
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
        extra: make_extra(extra),
    }
}

/// Encodes usage; `prompt_tokens` counts cache reads and writes.
pub(crate) fn encode_usage(usage: &Usage, cx: &AdapterContext) -> Result<UsageWire> {
    let mut extra = same_extra(usage.extra.as_ref(), cx, "usage.extra")?;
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
    let cache_write = (!usage.cache_writes.is_empty()).then(|| usage.cache_creation_input());
    Ok(UsageWire {
        prompt_tokens: usage.prompt_tokens(),
        completion_tokens: usage.output_tokens,
        total_tokens: Some(usage.total_tokens()),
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

pub(crate) fn decode_stop_reason(finish_reason: Option<&str>, has_tool_calls: bool) -> StopReason {
    let reason = match finish_reason {
        Some("stop") => StopReason::EndTurn,
        Some("length") => StopReason::MaxTokens,
        Some("tool_calls" | "function_call") => StopReason::ToolUse,
        Some("content_filter") => StopReason::ContentFilter,
        Some("refusal") => StopReason::Refusal,
        Some("pause") => StopReason::PauseTurn,
        Some(other) => StopReason::Other(other.to_owned()),
        None => StopReason::EndTurn,
    };
    crate::response::normalize_tool_stop_reason(reason, has_tool_calls)
}

fn error_code(code: Option<Value>) -> Option<String> {
    code.and_then(|value| match value {
        Value::String(code) => Some(code),
        Value::Number(code) => Some(code.to_string()),
        _ => None,
    })
}

fn fallback_error_message(status: StatusCode, body: &[u8]) -> String {
    if !body.is_empty() {
        let text = String::from_utf8_lossy(body);
        if !text.trim().is_empty() {
            return text.into_owned();
        }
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
    let error: ErrorBodyWire = serde_json::from_value(value.clone()).ok()?;
    let mut fallback = ApiErrorKind::Upstream;
    let mut status = None;
    for field in ["status", "code"] {
        if let Some(code) = chunk.extra.get(field).and_then(Value::as_u64)
            && let Ok(code) = u16::try_from(code)
            && let Ok(code) = StatusCode::from_u16(code)
            && (code.is_client_error() || code.is_server_error())
        {
            fallback = ApiErrorKind::from_status(code);
            status = Some(code.as_u16());
            break;
        }
    }
    let mut api_error = ApiError::new(ApiErrorKind::classify(value, fallback), error.message)
        .with_code(error_code(error.code).or(error.kind))
        .with_details(value);
    api_error.status = api_error.status.or(status);
    Some(api_error)
}

/// Returns the `OpenAI` error `type` for an error category.
const fn error_type(kind: ApiErrorKind) -> &'static str {
    match kind {
        ApiErrorKind::InvalidRequest
        | ApiErrorKind::Unsupported
        | ApiErrorKind::BodyTooLarge
        | ApiErrorKind::ContextLengthExceeded => "invalid_request_error",
        ApiErrorKind::Authentication => "authentication_error",
        ApiErrorKind::Permission => "permission_error",
        ApiErrorKind::NotFound => "not_found_error",
        ApiErrorKind::RateLimit => "rate_limit_error",
        ApiErrorKind::Overloaded
        | ApiErrorKind::Timeout
        | ApiErrorKind::BadResponse
        | ApiErrorKind::Interrupted
        | ApiErrorKind::Upstream
        | ApiErrorKind::Internal => "server_error",
    }
}

/// Builds an `OpenAI` error envelope.
///
/// A context overflow uses `OpenAI`'s exact `context_length_exceeded` code,
/// which clients such as Codex match to auto-compact.
pub(crate) fn error_envelope(error: &ApiError) -> ErrorEnvelopeWire {
    let code = if error.kind == ApiErrorKind::ContextLengthExceeded {
        Some("context_length_exceeded".to_owned())
    } else {
        error.code.clone()
    };
    ErrorEnvelopeWire {
        error: ErrorBodyWire {
            message: error.message.clone(),
            kind: Some(error_type(error.kind).to_owned()),
            code: code.map(Value::String),
            param: error.param.clone().map(Value::String),
        },
    }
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
    let server_result = |extra: Option<&Extra>| {
        Extra::field_for(extra, Protocol::Messages, "tool_use_id")
            .and_then(Value::as_str)
            .is_some_and(|id| hidden.contains(&id))
    };
    content
        .iter()
        .filter(|block| match block {
            ContentBlock::ToolCall { name, .. } => !hidden_tool_call(name, block),
            ContentBlock::ToolResult { call_id, .. } => !hidden.contains(&call_id.as_str()),
            ContentBlock::WebSearchResult { extra, .. } => !server_result(extra.as_ref()),
            _ => true,
        })
        .cloned()
        .collect()
}

pub(crate) fn delta_for_native(fields: Map<String, Value>) -> (ContentBlock, BlockDelta) {
    let json = Value::Object(fields);
    (
        ContentBlock::Native {
            protocol: Protocol::ChatCompletions,
            json: json.clone(),
        },
        BlockDelta::Native {
            protocol: Protocol::ChatCompletions,
            json,
        },
    )
}
