use crate::error::ApiErrorDetails as _;
use crate::extensions::WireFields as _;
use serde_with::{DeserializeFromStr, SerializeDisplay};
use std::{borrow::Cow, collections::HashMap};
use strum::{AsRefStr, Display, EnumString};

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use http::StatusCode;
use serde_json::value::RawValue;
use serde_json::{Map, Value, json};

use crate::json::{insert_option, take_object, take_str};
use crate::{
    ClientContext, Codec, CodecContext, Endpoint, Error, Result, StreamDecoder, StreamEncoder,
    anthropic_messages::{
        policy, signature,
        stream::{MessagesStreamDecoder, MessagesStreamEncoder},
        wire::{self, MessagesRequest, MessagesResponse, WireMessage, WireUsage},
    },
    provider::{encode_effort, encode_summary},
    response::normalize_tool_stop_reason,
    session::session_id_field,
    tool::unique_tool_call_id,
};
use mpx_model::{
    ApiError, Block, DiagnosticKind, EnumToken, Extensions, MediaSource, Message, ModelRequest,
    ModelResponse, OutputFormat, OutputFormatKind, Protocol, ReasoningEffort, ReasoningParams,
    ReasoningSeal, Role, SamplingParams, SearchResult, StopReason, Tool, ToolArguments, ToolCallId,
    ToolChoice, Usage,
};

// Records where a control was supplied, independently of provider fields.
const ORIGIN: &str = "mpx.messages";
const THINKING_REPLAY_MARK: &str = "mpxrt_";

/// Whether a block is encoded for an upstream request or a client response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Target {
    /// Conversation history sent to an Anthropic upstream.
    Request,
    /// Response content returned to an Anthropic client.
    Response,
}

/// Sans-IO codec for Anthropic Messages.
#[derive(Debug, Clone)]
pub(crate) struct MessagesCodec;

pub(crate) fn prepare_continuation(request: &mut ModelRequest, response: &ModelResponse) -> bool {
    if !response.stop_reason.is(StopReason::PauseTurn) {
        return false;
    }
    let mut message = response.to_message();
    // ModelResponse envelope fields such as stop_sequence do not belong in a history message.
    message.extensions = Extensions::new();
    request.messages.push(message);
    true
}

/// Lists the session identifiers embedded in a decoded request's `metadata.user_id`.
pub(crate) fn body_session_ids(request: &ModelRequest) -> Vec<String> {
    request
        .metadata
        .get("user_id")
        .and_then(claude_session_id)
        .into_iter()
        .collect()
}

fn claude_session_id(user_id: &Value) -> Option<String> {
    if let Some(fields) = user_id.as_object() {
        return session_id_field(fields);
    }
    let user_id = user_id.as_str()?.trim();
    if user_id.starts_with('{') {
        let fields = serde_json::from_str(user_id).ok()?;
        return session_id_field(&fields);
    }
    None
}

impl Codec for MessagesCodec {
    #[expect(
        clippy::too_many_lines,
        reason = "request decoding is a single pass over the Messages wire shape"
    )]
    fn decode_request(
        &self,
        _endpoint: &Endpoint,
        body: &RawValue,
        cx: &CodecContext,
    ) -> Result<ModelRequest> {
        let wire: MessagesRequest = crate::json::from_raw(Protocol::Messages, body)?;
        let mut messages =
            Vec::with_capacity(wire.messages.len() + usize::from(wire.system.is_some()));
        if let Some(value) = wire.system {
            let content = decode_content(value, cx)?;
            if !content.is_empty() {
                let extensions = Extensions::new().with_namespace(
                    ORIGIN,
                    Map::from_iter([("system".to_owned(), Value::Bool(true))]),
                );
                messages.push(
                    Message::builder()
                        .role(Role::System)
                        .content(content)
                        .protocol(Protocol::Messages)
                        .extensions(extensions)
                        .build(),
                );
            }
        }
        for message in wire.messages {
            let role = EnumToken::<Role>::from(AsRef::<str>::as_ref(&message.role));
            crate::message::split_tool_results(
                Message::builder()
                    .role(role)
                    .content(decode_content(message.content, cx)?)
                    .protocol(Protocol::Messages)
                    .extensions(wire::extra_fields(message.extra))
                    .build(),
                Role::User,
                &mut messages,
            );
        }
        crate::tool::resolve_history_ids(&mut messages, Protocol::Messages, cx)?;
        let mut tools = Vec::new();
        for tool in wire.tools.unwrap_or_default() {
            tools.push(decode_tool(tool));
        }
        let (tool_choice, parallel_from_choice) =
            wire.tool_choice.map_or((None, None), decode_tool_choice);
        let (mut reasoning, thinking_off, opaque_thinking) = decode_reasoning(wire.thinking)?;
        let (output_format, effort, mut output_config) = decode_output_config(wire.output_config);
        match &mut reasoning {
            Some(reasoning) if thinking_off => {
                reasoning.effort = Some(ReasoningEffort::Off.into());
                if let Some(effort) = effort {
                    output_config.insert("effort".to_owned(), Value::String(effort));
                }
            }
            Some(reasoning) => {
                if let Some(effort) = effort {
                    reasoning.effort = Some(Protocol::Messages.decode_reasoning_effort(effort));
                } else if let Some(effort) = turn_effort(&messages) {
                    reasoning.effort = Some(effort);
                    reasoning.extensions.insert_namespace(
                        ORIGIN,
                        Map::from_iter([("turn_effort".to_owned(), Value::Bool(true))]),
                    );
                }
            }
            // Effort without thinking (Claude Code's title requests) does not
            // ask for reasoning; it stays a native output setting.
            None => {
                if let Some(effort) = effort {
                    output_config.insert("effort".to_owned(), Value::String(effort));
                }
            }
        }
        let mut extra = wire.extra;
        if let Some(value) = opaque_thinking {
            extra.insert("thinking".to_owned(), value);
        }
        let service_tier = take_str(&mut extra, "service_tier").map(EnumToken::parse_text);
        if !output_config.is_empty() {
            extra.insert("output_config".to_owned(), Value::Object(output_config));
        }
        let metadata = wire.metadata.unwrap_or_default();
        let session_id = session_id_field(&metadata)
            .or_else(|| metadata.get("user_id").and_then(claude_session_id));
        let extensions = wire::extra_fields(extra);
        Ok(ModelRequest::builder()
            .model(wire.model)
            .maybe_session_id(session_id)
            .messages(messages)
            .tools(tools)
            .maybe_tool_choice(tool_choice)
            .sampling(
                SamplingParams::builder()
                    .maybe_max_output_tokens(wire.max_tokens)
                    .maybe_temperature(wire.temperature)
                    .maybe_top_p(wire.top_p)
                    .maybe_top_k(wire.top_k)
                    .stop_sequences(wire.stop_sequences.unwrap_or_default())
                    .build(),
            )
            .maybe_reasoning(reasoning)
            .maybe_output_format(output_format)
            .maybe_parallel_tool_calls(parallel_from_choice)
            .stream(wire.stream.unwrap_or(false))
            .metadata(metadata)
            .maybe_service_tier(service_tier)
            .protocol(Protocol::Messages)
            .extensions(extensions)
            .build())
    }

    fn encode_request(
        &self,
        endpoint: &Endpoint,
        req: &ModelRequest,
        cx: &CodecContext,
    ) -> Result<http::Request<Box<RawValue>>> {
        let body = encode_messages_request(endpoint, req, cx)?;
        let path = if endpoint.is_count_tokens() {
            "/v1/messages/count_tokens"
        } else {
            "/v1/messages"
        };
        let mut request = crate::transcoder::json_request(
            path,
            req.stream,
            crate::json::to_raw(Protocol::Messages, &body)?,
        )?;
        request.headers_mut().insert(
            "anthropic-version",
            http::HeaderValue::from_static("2023-06-01"),
        );
        Ok(request)
    }

    fn decode_response(&self, body: &RawValue, cx: &CodecContext) -> Result<ModelResponse> {
        let mut wire: MessagesResponse = crate::json::from_raw(Protocol::Messages, body)?;
        let service_tier = wire.usage.as_mut().and_then(|usage| {
            take_str(&mut usage.extra, "service_tier").map(EnumToken::parse_text)
        });
        let mut content = Vec::new();
        decode_blocks(wire.content, &mut content, cx)?;
        for block in &mut content {
            crate::tool::resolve_reply_id(block, Protocol::Messages, cx)?;
        }
        let has_tool_calls = crate::response::has_tool_calls(&content);
        let stop_reason = wire.stop_reason.as_ref().map_or_else(
            || crate::response::inferred_stop_reason(has_tool_calls),
            |reason| normalize_tool_stop_reason(reason.into(), has_tool_calls),
        );
        Ok(ModelResponse::builder()
            .id(wire.id)
            .model(wire.model)
            .maybe_service_tier(service_tier)
            .content(content)
            .stop_reason(stop_reason)
            .usage(decode_usage(wire.usage.unwrap_or_default()))
            .protocol(Protocol::Messages)
            .extensions(wire::extra_fields(wire.extra))
            .build())
    }

    fn decode_error(&self, status: StatusCode, body: &RawValue) -> ApiError {
        let value: Value = serde_json::from_str(body.get()).unwrap_or(Value::Null);
        let error = value.get("error").unwrap_or(&value);
        let message = error
            .get("message")
            .and_then(Value::as_str)
            .map_or_else(|| fallback_error_message(status), str::to_owned);
        let code = error.get("type").and_then(Value::as_str).map(str::to_owned);
        let kind = crate::error::classify(&value, crate::error_kind(status));
        ApiError::new(kind, message)
            .with_code(code)
            .with_details(&value)
    }

    fn encode_response(
        &self,
        response: &ModelResponse,
        _client: &ClientContext,
        cx: &CodecContext,
    ) -> Result<Box<RawValue>> {
        let mut content = Vec::new();
        let mut expects_thinking = false;
        for block in &response.content {
            let mut block = Cow::Borrowed(block);
            if response.protocol == Some(Protocol::Responses)
                && block.extensions().is_some_and(|ext| !ext.is_empty())
            {
                crate::openai_responses::strip_block_bookkeeping(block.to_mut());
            }
            let mut blocks = encode_blocks(&block, Target::Response, cx)?;
            expects_thinking |= has_responses_reasoning(&block);
            if block.as_tool_call().map(|call| call.executor)
                == Some(mpx_model::ToolExecutor::Client)
                && let Some(wire) = blocks.first_mut()
                && std::mem::take(&mut expects_thinking)
            {
                mark_thinking_replay(wire, cx)?;
            }
            content.extend(blocks);
        }
        let mut object = response_extra(&response.extensions, cx)?;
        object.insert(
            "id".to_owned(),
            Value::String(policy::message_id(response.id.as_str())),
        );
        object.insert("type".to_owned(), Value::String("message".to_owned()));
        object.insert("role".to_owned(), Value::String("assistant".to_owned()));
        object.insert("model".to_owned(), Value::String(response.model.clone()));
        object.insert("content".to_owned(), Value::Array(content));
        object.insert(
            "stop_reason".to_owned(),
            json!(wire::StopReason::from(&response.stop_reason)),
        );
        object.insert(
            "usage".to_owned(),
            encode_usage(&response.usage, response.service_tier.as_ref()),
        );
        crate::json::to_raw(Protocol::Messages, &object)
    }

    fn encode_error(&self, error: &ApiError) -> Box<RawValue> {
        serde_json::value::to_raw_value(&policy::error_body(error)).expect("JSON value")
    }

    fn stream_decoder(&self) -> Box<dyn StreamDecoder> {
        Box::new(MessagesStreamDecoder::new())
    }

    fn stream_encoder(&self, client: &ClientContext) -> Box<dyn StreamEncoder> {
        Box::new(MessagesStreamEncoder::new(client))
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "request encoding keeps model fields and protocol translation together"
)]
fn encode_messages_request(
    endpoint: &Endpoint,
    req: &ModelRequest,
    cx: &CodecContext,
) -> Result<Map<String, Value>> {
    let source = cx.source_protocol();
    let mut object = request_extra(&req.extensions, cx)?;
    object.insert("model".to_owned(), Value::String(req.model.clone()));
    let plan = encode_reasoning(
        req.reasoning.as_ref(),
        cx.preserves_native(Protocol::Messages),
        cx,
    )?;
    encode_service_tier(req.service_tier.as_ref(), &mut object, cx)?;
    if endpoint.is_count_tokens() {
        for field in [
            "max_tokens",
            "stream",
            "temperature",
            "top_p",
            "top_k",
            "stop_sequences",
        ] {
            object.remove(field);
        }
    } else {
        let max_tokens = if let Some(value) = req.sampling.max_output_tokens {
            value
        } else {
            cx.diagnose(
                DiagnosticKind::Synthesized,
                Protocol::Messages,
                "max_tokens",
                "required max_tokens was missing and the configured default was used",
            )?;
            let profile = cx.model_capabilities(Protocol::Messages);
            profile.limit_output(
                cx.options
                    .default_max_tokens
                    .unwrap_or(profile.default_max_output_tokens),
            )
        };
        object.insert("max_tokens".to_owned(), json!(max_tokens));
        object.insert("stream".to_owned(), Value::Bool(req.stream));
        encode_sampling(&mut object, req, plan.enabled, cx)?;
        if !req.sampling.stop_sequences.is_empty() {
            object.insert(
                "stop_sequences".to_owned(),
                json!(req.sampling.stop_sequences),
            );
        }
    }
    let native_session = source.is_none_or(|protocol| protocol == Protocol::Messages);
    let session_id = native_session
        .then_some(req.session_id.as_deref())
        .flatten();
    if let Some(metadata) = encode_metadata(&req.metadata, session_id, cx)? {
        object.insert("metadata".to_owned(), Value::Object(metadata));
    }

    let choice = req.tool_choice();
    let mut encoded_tools: Vec<Value> = Vec::new();
    for tool in &req.tools {
        if choice.is_none_or(|choice| choice.allows_declaration(tool))
            && let Some(tool) = encode_tool(tool, cx)?
        {
            let duplicate_search =
                is_web_search_tool(&tool) && encoded_tools.iter().any(is_web_search_tool);
            if !duplicate_search {
                encoded_tools.push(tool);
            }
        }
    }
    endpoint.validate_callable(
        choice,
        encoded_tools.iter().map(|tool| tool["name"].as_str()),
    )?;
    let stubbed = encoded_tools.is_empty() && {
        let names = history_tool_names(req);
        if !names.is_empty() {
            cx.diagnose(
                DiagnosticKind::Synthesized,
                Protocol::Messages,
                "tools",
                "tools called in history were declared so the history is accepted",
            )?;
        }
        for name in names {
            encoded_tools.push(json!({
                "name": name,
                "description": policy::STUB_TOOL_DESCRIPTION,
                "input_schema": {"type": "object"},
            }));
        }
        !encoded_tools.is_empty()
    };
    let tool_choice = if stubbed {
        Some(json!({"type":"none"}))
    } else if encoded_tools.is_empty() {
        if matches!(
            choice,
            Some(
                ToolChoice::Required
                    | ToolChoice::Named(_)
                    | ToolChoice::NamedCustom(_)
                    | ToolChoice::Native { .. }
            )
        ) {
            cx.diagnose(
                DiagnosticKind::Dropped,
                Protocol::Messages,
                "tool_choice",
                "tool_choice was omitted because the request declares no tools",
            )?;
        }
        None
    } else {
        encode_tool_choice(choice, req.parallel_tool_calls, cx)?
    };
    if !encoded_tools.is_empty() {
        object.insert("tools".to_owned(), Value::Array(encoded_tools));
    }
    if let Some(choice) = tool_choice {
        object.insert("tool_choice".to_owned(), choice);
    }
    if let Some(thinking) = plan.thinking {
        object.insert("thinking".to_owned(), thinking);
    }
    if let Some(effort) = plan.effort {
        let mut output = take_object(&mut object, "output_config");
        output.insert("effort".to_owned(), Value::String(effort));
        object.insert("output_config".to_owned(), Value::Object(output));
    } else {
        map_output_efforts(std::iter::once(&mut object), None, cx)?;
    }
    let mut format_instruction = None;
    if let Some(format) = &req.output_format {
        match encode_output_format(format, cx)? {
            FormatPlan::Field(value) => {
                let mut output = take_object(&mut object, "output_config");
                output.insert("format".to_owned(), value);
                object.insert("output_config".to_owned(), Value::Object(output));
            }
            FormatPlan::Instruction(text) => format_instruction = Some(text),
            FormatPlan::None => {}
        }
    }

    let mut system = Vec::new();
    let translated = source.is_some_and(|source| source != Protocol::Messages);
    // Keep later updates in the conversation to preserve earlier cached turns.
    let (prefix, _) = crate::message::split_instruction_prefix(&req.messages);
    let leading = prefix
        .iter()
        .take_while(|message| {
            message
                .extensions
                .namespace(ORIGIN)
                .is_some_and(|fields| fields.get("system") == Some(&Value::Bool(true)))
                || (source != Some(Protocol::Messages)
                    && !message.extensions.has_wire_payload_fields()
                    && message
                        .content
                        .iter()
                        .all(|block| matches!(block, Block::Text(_))))
        })
        .count();
    let (instructions, messages) = req.messages.split_at(leading);
    for message in instructions {
        for block in &message.content {
            system.extend(encode_blocks(block, Target::Request, cx)?);
        }
    }
    if let Some(text) = format_instruction {
        system.push(json!({"type":"text","text":text}));
    }
    if !system.is_empty() {
        object.insert("system".to_owned(), Value::Array(system));
    }
    let messages = encode_messages(messages, translated, plan.turn, cx)?;
    object.insert("messages".to_owned(), Value::Array(messages));
    Ok(object)
}

/// Encodes the `service_tier` control for Anthropic Messages (`auto` or `standard_only`).
fn encode_service_tier(
    tier: Option<&EnumToken<mpx_model::ServiceTier>>,
    object: &mut Map<String, Value>,
    cx: &CodecContext,
) -> Result<()> {
    let Some(tier) = tier else {
        return Ok(());
    };
    if cx.preserves_native(Protocol::Messages) {
        object.insert(
            "service_tier".to_owned(),
            Value::String(tier.text().to_owned()),
        );
        return Ok(());
    }
    match tier.value() {
        Some(mpx_model::ServiceTier::Auto | mpx_model::ServiceTier::StandardOnly) => {
            object.insert(
                "service_tier".to_owned(),
                Value::String(crate::usage::service_tier(tier).to_owned()),
            );
        }
        Some(_) => {
            cx.diagnose(
                DiagnosticKind::Dropped,
                Protocol::Messages,
                "service_tier",
                "the destination protocol does not support this service tier",
            )?;
        }
        None => {
            cx.diagnose(
                DiagnosticKind::Dropped,
                Protocol::Messages,
                "service_tier",
                "unrecognized control cannot be translated to the selected model and protocol",
            )?;
        }
    }
    Ok(())
}

/// Encodes the sampling controls Anthropic accepts for the request.
fn encode_sampling(
    object: &mut Map<String, Value>,
    req: &ModelRequest,
    thinking: bool,
    cx: &CodecContext,
) -> Result<()> {
    let sampling = &req.sampling;
    if sampling.seed.is_some() {
        cx.diagnose(
            DiagnosticKind::Dropped,
            Protocol::Messages,
            "sampling.seed",
            "Anthropic Messages does not support this sampling control",
        )?;
    }
    let _ = sampling
        .extensions
        .wire_fields_for(Protocol::Messages, cx, "sampling.extra")?;
    let mut controls =
        crate::provider::SamplingControls::for_target(sampling, Protocol::Messages, cx)?;
    if !cx.preserves_native(Protocol::Messages) {
        if thinking {
            return controls.diagnose_dropped(
                Protocol::Messages,
                cx,
                "Messages does not accept sampling controls with extended thinking",
            );
        }
        if controls.temperature.is_some() && controls.top_p.take().is_some() {
            cx.diagnose(
                DiagnosticKind::Dropped,
                Protocol::Messages,
                "sampling.top_p",
                "Messages accepts only one of temperature and top_p, so temperature was kept",
            )?;
        }
    }
    insert_option(object, "temperature", controls.temperature.map(Value::from));
    insert_option(object, "top_p", controls.top_p.map(Value::from));
    insert_option(object, "top_k", controls.top_k.map(Value::from));
    Ok(())
}

/// Returns the metadata fields Anthropic accepts, including MPX's session marker.
fn encode_metadata(
    metadata: &Map<String, Value>,
    session_id: Option<&str>,
    cx: &CodecContext,
) -> Result<Option<Map<String, Value>>> {
    let mut encoded = Map::new();
    let mut dropped = false;
    for (key, value) in metadata {
        match (key.as_str(), value) {
            ("user_id", Value::String(_)) => {
                encoded.insert(key.clone(), value.clone());
            }
            ("user_id" | "session_id", Value::Null) | ("session_id", Value::String(_)) => {}
            ("user_id", value) => {
                encoded.insert(key.clone(), Value::String(value.to_string()));
            }
            _ => dropped = true,
        }
    }
    if let Some(session_id) = session_id.filter(|session_id| !session_id.is_empty())
        && encoded
            .get("user_id")
            .and_then(claude_session_id)
            .as_deref()
            != Some(session_id)
    {
        encoded.insert(
            "session_id".to_owned(),
            Value::String(session_id.to_owned()),
        );
    }
    if dropped {
        cx.diagnose(
            DiagnosticKind::Dropped,
            Protocol::Messages,
            "metadata",
            "Anthropic metadata accepts only user_id",
        )?;
    }
    Ok((!encoded.is_empty()).then_some(encoded))
}

/// Names of client tools the history calls, in first-call order.
fn history_tool_names(req: &ModelRequest) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for message in &req.messages {
        for block in &message.content {
            if let Block::ToolCall(mpx_model::ToolCallBlock {
                name: mpx_model::ToolName { local: name, .. },
                ..
            }) = block
                && block.as_tool_call().map(|call| call.executor)
                    == Some(mpx_model::ToolExecutor::Client)
                && policy::valid_tool_name(name)
                && !names.contains(name)
            {
                names.push(name.clone());
            }
        }
    }
    names
}

fn is_web_search_tool(tool: &Value) -> bool {
    tool.get("type")
        .and_then(Value::as_str)
        .is_some_and(|kind| kind.starts_with("web_search_"))
}

/// Returns the effort a message-level `output_config` carries; the last wins.
fn turn_effort(messages: &[Message]) -> Option<EnumToken<ReasoningEffort>> {
    messages
        .iter()
        .rev()
        .filter_map(|message| {
            message
                .extensions
                .wire_field(Protocol::Messages, "output_config")
        })
        .find_map(|config| config.get("effort").and_then(Value::as_str))
        .map(|text| Protocol::Messages.decode_reasoning_effort(text))
}

/// Reserve the last effort override for typed edits, including removal. Other
/// output settings keep their own values and are projected in request order.
fn map_output_efforts<'a>(
    fields: impl DoubleEndedIterator<Item = &'a mut Map<String, Value>>,
    turn: Option<&ReasoningParams>,
    cx: &CodecContext,
) -> Result<()> {
    let mut configs = fields.filter_map(|fields| fields.get_mut("output_config")?.as_object_mut());
    let edited = turn.and_then(|turn| {
        let config = configs.rfind(|config| config.get("effort").is_some_and(Value::is_string))?;
        Some((config, turn))
    });
    for config in configs {
        if let Some(Value::String(text)) = config.get_mut("effort") {
            let original = Protocol::Messages.decode_reasoning_effort(std::mem::take(text));
            set_output_effort(config, Some(&original), cx)?;
        }
    }
    if let Some((config, turn)) = edited {
        // An edit to Off moves the control into thinking.type.
        let level = turn
            .effort
            .as_ref()
            .filter(|level| !level.is(ReasoningEffort::Off));
        set_output_effort(config, level, cx)?;
    }
    Ok(())
}

fn set_output_effort(
    config: &mut Map<String, Value>,
    effort: Option<&EnumToken<ReasoningEffort>>,
    cx: &CodecContext,
) -> Result<()> {
    if let Some(effort) = effort
        && let Some(label) = encode_effort(effort, Protocol::Messages, cx)?
    {
        config.insert("effort".to_owned(), Value::String(label));
    } else {
        config.remove("effort");
    }
    Ok(())
}

pub(crate) fn decode_content(value: Value, cx: &CodecContext) -> Result<Vec<Block>> {
    match value {
        Value::String(text) => Ok(vec![Block::text(text)]),
        Value::Array(blocks) => {
            let mut content = Vec::with_capacity(blocks.len());
            decode_blocks(blocks, &mut content, cx)?;
            Ok(content)
        }
        Value::Null => Ok(Vec::new()),
        other => Err(Error::Protocol {
            protocol: Protocol::Messages,
            message: format!("message content must be text or an array, got {other}"),
        }),
    }
}

fn decode_blocks(blocks: Vec<Value>, content: &mut Vec<Block>, cx: &CodecContext) -> Result<()> {
    for block in blocks {
        if block["type"] == "tool_use"
            && block["id"]
                .as_str()
                .is_some_and(|id| id.starts_with(THINKING_REPLAY_MARK))
            && !content
                .iter()
                .rev()
                .take_while(|block| {
                    block.as_tool_call().map(|call| call.executor)
                        != Some(mpx_model::ToolExecutor::Client)
                })
                .any(has_responses_reasoning)
        {
            cx.diagnose(
                DiagnosticKind::Dropped,
                Protocol::Messages,
                "content.tool_use.id",
                "the client replayed a marked tool call without its sealed thinking block",
            )?;
        }
        content.push(decode_block(block, cx)?);
    }
    Ok(())
}

#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    AsRefStr,
    Display,
    EnumString,
    SerializeDisplay,
    DeserializeFromStr,
)]
#[strum(serialize_all = "snake_case")]
enum BlockKind {
    Text,
    Document,
    ToolReference,
    Image,
    Thinking,
    RedactedThinking,
    ToolUse,
    ServerToolUse,
    ToolResult,
    WebSearchToolResult,
}

#[expect(
    clippy::too_many_lines,
    reason = "block decoding is a single exhaustive Messages match"
)]
pub(crate) fn decode_block(value: Value, cx: &CodecContext) -> Result<Block> {
    let Value::Object(mut map) = value else {
        return Ok(Block::native(Protocol::Messages, value, vec![]));
    };
    let kind = wire::take_string(&mut map, "type").unwrap_or_default();
    match kind.parse::<BlockKind>().ok() {
        Some(BlockKind::Text) => Ok(Block::Text(crate::annotation_wire::decode_text(
            wire::take_string(&mut map, "text").unwrap_or_default(),
            wire::extra_fields(map),
            Protocol::Messages,
            None,
        ))),
        Some(BlockKind::Document)
            if map
                .get("source")
                .is_some_and(|source| source["type"] == "content") =>
        {
            // Citation locations in custom documents refer to source block
            // indices. Keep the exact source and project its parts in order.
            map.insert("type".to_owned(), Value::String(kind));
            let document = Value::Object(map);
            let fallback = match &document["source"]["content"] {
                Value::String(text) => vec![Block::text(text)],
                Value::Array(parts) => parts
                    .iter()
                    .filter(|part| matches!(part["type"].as_str(), Some("text" | "image")))
                    .map(|part| decode_block(part.clone(), cx))
                    .collect::<Result<Vec<_>>>()?,
                _ => Vec::new(),
            };
            Ok(Block::native(Protocol::Messages, document, fallback))
        }
        Some(BlockKind::Document)
            if map
                .get("source")
                .is_some_and(|source| source["type"] == "text") =>
        {
            let text = map
                .get_mut("source")
                .and_then(Value::as_object_mut)
                .and_then(|source| take_str(source, "data"))
                .unwrap_or_default();
            map.insert("type".to_owned(), Value::String(kind));
            Ok(Block::Text(
                mpx_model::TextBlock::new(text).with_extensions(wire::extra_fields(map)),
            ))
        }
        Some(BlockKind::ToolReference) => {
            // Claude Code's ToolSearch result: other protocols read it as text.
            let name = map
                .get("tool_name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            map.insert("type".to_owned(), Value::String(kind));
            Ok(Block::Text(
                mpx_model::TextBlock::new(format!("Tool {name} is loaded and can be called now."))
                    .with_extensions(wire::extra_fields(map)),
            ))
        }
        Some(block_kind @ (BlockKind::Image | BlockKind::Document)) => {
            let is_document = block_kind == BlockKind::Document;
            let filename = if is_document {
                wire::take_string(&mut map, "title")
            } else {
                None
            };
            let source = decode_media_source(map.remove("source").unwrap_or(Value::Null));
            let block = if is_document {
                Block::File(mpx_model::FileBlock {
                    source,
                    filename,
                    extensions: wire::extra_fields(map),
                })
            } else {
                Block::Image(mpx_model::ImageBlock {
                    source,
                    detail: None,
                    extensions: wire::extra_fields(map),
                })
            };
            Ok(block)
        }
        Some(BlockKind::Thinking) => {
            let text = wire::take_string(&mut map, "thinking")
                .or_else(|| wire::take_string(&mut map, "text"))
                .unwrap_or_default();
            let mut block = mpx_model::ReasoningBlock::visible(text);
            if let Some(signature) =
                wire::take_string(&mut map, "signature").filter(|value| !value.is_empty())
            {
                block = block
                    .with_seal(signature::decode_signature(signature)?)
                    .map_err(|err| Error::Protocol {
                        protocol: Protocol::Messages,
                        message: err.to_string(),
                    })?;
            }
            Ok(Block::Reasoning(
                block.with_extensions(wire::extra_fields(map)),
            ))
        }
        Some(BlockKind::RedactedThinking) => {
            let mut seal = wire::take_string(&mut map, "data")
                .map(signature::decode_signature)
                .transpose()?;
            if let Some(seal) = &mut seal
                && seal.protocol == Protocol::Messages
            {
                seal.kind = mpx_model::SealKind::RedactedContent;
            }
            Ok(Block::Reasoning(
                mpx_model::ReasoningBlock::redacted(seal).with_extensions(wire::extra_fields(map)),
            ))
        }
        Some(block_kind @ (BlockKind::ToolUse | BlockKind::ServerToolUse)) => {
            let id = ToolCallId::new(wire::take_string(&mut map, "id").unwrap_or_default());
            let (id, seal) = decode_call_id(id, cx)?;
            let input = map.remove("input").unwrap_or_else(|| json!({}));
            Ok(Block::ToolCall(mpx_model::ToolCallBlock {
                executor: if matches!(block_kind, BlockKind::ServerToolUse) {
                    mpx_model::ToolExecutor::Provider
                } else {
                    mpx_model::ToolExecutor::Client
                },
                id,
                name: mpx_model::ToolName::new(
                    wire::take_string(&mut map, "name").unwrap_or_default(),
                ),
                arguments: ToolArguments::json(input.to_string()),
                seal: seal.map(Box::new),
                extensions: wire::extra_fields(map),
            }))
        }
        Some(BlockKind::ToolResult) => {
            let content = decode_content(map.remove("content").unwrap_or(Value::Null), cx)?;
            let call_id =
                ToolCallId::new(wire::take_string(&mut map, "tool_use_id").unwrap_or_default());
            let (call_id, _) = decode_call_id(call_id, cx)?;
            Ok(Block::ToolResult(mpx_model::ToolResultBlock {
                call_id,
                name: wire::take_string(&mut map, "name"),
                output: crate::tool::decode_output(content, Protocol::Messages)?,
                status: wire::take_bool(&mut map, "is_error").into(),
                extensions: wire::extra_fields(map),
            }))
        }
        Some(BlockKind::WebSearchToolResult) => {
            let query = wire::take_string(&mut map, "query");
            let results = match map.remove("content") {
                Some(Value::Array(values)) => {
                    values.into_iter().map(decode_search_result).collect()
                }
                Some(value) => {
                    map.insert("content".to_owned(), value);
                    Vec::new()
                }
                None => Vec::new(),
            };
            Ok(Block::WebSearchResult(mpx_model::WebSearchResultBlock {
                call_id: wire::take_string(&mut map, "tool_use_id").map(Into::into),
                query,
                results,
                extensions: wire::extra_fields(map),
            }))
        }
        _ => {
            map.insert("type".to_owned(), Value::String(kind));
            Ok(Block::native(
                Protocol::Messages,
                Value::Object(map),
                vec![],
            ))
        }
    }
}

fn decode_search_result(value: Value) -> SearchResult {
    let Value::Object(mut map) = value else {
        return SearchResult::builder().text(value.to_string()).build();
    };
    let _kind = map.remove("type");
    SearchResult::builder()
        .maybe_title(wire::take_string(&mut map, "title"))
        .maybe_url(wire::take_string(&mut map, "url"))
        .maybe_text(
            wire::take_string(&mut map, "snippet").or_else(|| wire::take_string(&mut map, "text")),
        )
        .extensions(wire::extra_fields(map))
        .build()
}

/// Re-encodes a text block that came from a native non-text Messages block.
fn native_text_block(text: &str, extensions: &Extensions) -> Option<Value> {
    let fields = extensions.wire(Protocol::Messages)?;
    let mut block = fields.clone();
    match fields.get("type").and_then(Value::as_str)? {
        "tool_reference" => {}
        "document" => {
            let source = block.get_mut("source")?.as_object_mut()?;
            if source.get("type")?.as_str()? != "text" {
                return None;
            }
            source.insert("data".to_owned(), Value::String(text.to_owned()));
        }
        _ => return None,
    }
    Some(Value::Object(block))
}

fn decode_media_source(value: Value) -> MediaSource {
    let Value::Object(mut map) = value else {
        return MediaSource::Base64 {
            media_type: "application/octet-stream".to_owned(),
            data: "".into(),
        };
    };
    match wire::take_string(&mut map, "type").as_deref() {
        Some("url") => MediaSource::Url {
            url: wire::take_string(&mut map, "url").unwrap_or_default(),
            media_type: wire::take_string(&mut map, "media_type"),
        },
        Some("file") => MediaSource::File {
            file_id: wire::take_string(&mut map, "file_id").unwrap_or_default(),
            media_type: wire::take_string(&mut map, "media_type"),
            owner: Some(Protocol::Messages.file_store()),
        },
        _ => MediaSource::Base64 {
            media_type: wire::take_string(&mut map, "media_type")
                .unwrap_or_else(|| "application/octet-stream".to_owned()),
            data: wire::take_string(&mut map, "data")
                .unwrap_or_default()
                .into(),
        },
    }
}

/// Encodes a block for an Anthropic client response.
pub(crate) fn encode_block(block: &Block, cx: &CodecContext) -> Result<Option<Value>> {
    encode_block_for(block, Target::Response, cx)
}

/// Encodes a block as zero or more Anthropic blocks.
///
/// A web search result from another protocol becomes, in a response, a
/// `server_tool_use` call followed by its `web_search_tool_result`, as
/// Anthropic pairs them; in a request it becomes descriptive text.
pub(crate) fn encode_blocks(
    block: &Block,
    target: Target,
    cx: &CodecContext,
) -> Result<Vec<Value>> {
    if let Block::WebSearchResult(mpx_model::WebSearchResultBlock {
        call_id: None,
        query,
        results,
        ..
    }) = block
    {
        return match target {
            Target::Response => {
                let id = server_tool_use_id();
                Ok(vec![
                    search_call_block(&id, query.as_deref()),
                    search_result_block(&id, results),
                ])
            }
            Target::Request => {
                cx.diagnose(
                    DiagnosticKind::Fallback,
                    Protocol::Messages,
                    "content.web_search_tool_result",
                    "a web search from another provider was described as text",
                )?;
                Ok(vec![search_text_block(query.as_deref(), results)])
            }
        };
    }
    Ok(encode_block_for(block, target, cx)?.into_iter().collect())
}

/// Returns a fresh Anthropic server tool call identifier.
pub(crate) fn server_tool_use_id() -> String {
    format!(
        "srvtoolu_{}",
        unique_tool_call_id().trim_start_matches("call_")
    )
}

/// Builds the `server_tool_use` block that precedes a synthesized search result.
pub(crate) fn search_call_block(id: &str, query: Option<&str>) -> Value {
    let input = query.map_or_else(|| json!({}), |query| json!({"query": query}));
    json!({"type":"server_tool_use","id":id,"name":"web_search","input":input})
}

/// Builds a `web_search_tool_result` in Anthropic's exact shape.
///
/// Another provider's encrypted content is never forwarded: it is sealed for
/// the vendor that searched.
pub(crate) fn search_result_block(id: &str, results: &[SearchResult]) -> Value {
    let content = results
        .iter()
        .map(|result| {
            let page_age = result
                .extensions
                .wire_field(Protocol::Messages, "page_age")
                .cloned()
                .unwrap_or(Value::Null);
            json!({
                "type": "web_search_result",
                "url": result.url.clone().unwrap_or_default(),
                "title": result.title.clone().unwrap_or_default(),
                "encrypted_content": "",
                "page_age": page_age,
            })
        })
        .collect::<Vec<_>>();
    json!({"type":"web_search_tool_result","tool_use_id":id,"content":content})
}

fn search_text_block(query: Option<&str>, results: &[SearchResult]) -> Value {
    let mut text = query.map_or_else(
        || "Web search results:".to_owned(),
        |query| format!("Web search results for \"{query}\":"),
    );
    for result in results {
        text.push_str("\n- ");
        if let Some(title) = &result.title {
            text.push_str(title);
        }
        if let Some(url) = &result.url {
            text.push_str(" <");
            text.push_str(url);
            text.push('>');
        }
        if let Some(snippet) = &result.text {
            text.push_str(": ");
            text.push_str(snippet);
        }
    }
    json!({"type":"text","text":text})
}

/// Parses tool-call arguments into the object Anthropic requires as `input`.
///
/// Free-form arguments, such as a Codex custom tool's patch text, are wrapped
/// as `{"input": ...}`, the shape the free-form tool declaration takes.
fn tool_input(arguments: &str, cx: &CodecContext) -> Result<Value> {
    if arguments.trim().is_empty() {
        return Ok(json!({}));
    }
    let value = match serde_json::from_str::<Value>(arguments) {
        Ok(Value::Object(map)) => return Ok(Value::Object(map)),
        Ok(value) => value,
        Err(_) => Value::String(arguments.to_owned()),
    };
    cx.diagnose(
        DiagnosticKind::Approximated,
        Protocol::Messages,
        "content.tool_use.input",
        "tool-call arguments that are not a JSON object were wrapped as {\"input\": ...}",
    )?;
    Ok(json!({"input": value}))
}

/// Encodes one block for a request or a response.
#[expect(
    clippy::too_many_lines,
    reason = "block encoding is a single exhaustive model-to-Messages match"
)]
pub(crate) fn encode_block_for(
    block: &Block,
    target: Target,
    cx: &CodecContext,
) -> Result<Option<Value>> {
    match block {
        Block::Json(mpx_model::JsonBlock { value, extensions }) => Ok(Some(with_extra(
            json!({"type":"text","text":value.to_string()}),
            extensions,
            cx,
            "content.text",
        )?)),
        Block::Text(part_text) => {
            let text = part_text.text();
            let extensions = &part_text.extensions;
            if let Some(native) = native_text_block(text, extensions) {
                return Ok(Some(native));
            }
            // Anthropic rejects empty text blocks in requests.
            if target == Target::Request && text.trim().is_empty() {
                return Ok(None);
            }
            let mut value = with_extra(
                json!({"type":"text","text":text}),
                extensions,
                cx,
                "content.text",
            )?;
            let citations = crate::annotation_wire::encode_all(part_text, Protocol::Messages);
            if !citations.is_empty() {
                value["citations"] = Value::Array(citations);
            }
            Ok(Some(value))
        }
        Block::Image(mpx_model::ImageBlock {
            source, extensions, ..
        }) => Ok(Some(with_extra(
            json!({"type":"image","source":encode_media_source(source)}),
            extensions,
            cx,
            "content.image",
        )?)),
        Block::File(mpx_model::FileBlock {
            source,
            filename,
            extensions,
        }) => {
            let Some(source) = encode_document_source(source, filename.as_deref(), cx)? else {
                let media_type = crate::media::effective_media_type(source);
                return Ok(Some(
                    json!({"type":"text","text":crate::media::omitted_file_note(
                        filename.as_deref(),
                        media_type.as_deref(),
                        Protocol::Messages,
                    )}),
                ));
            };
            let mut value = json!({"type":"document","source":source});
            if let Some(filename) = filename {
                value["title"] = Value::String(filename.clone());
            }
            Ok(Some(with_extra(value, extensions, cx, "content.document")?))
        }
        Block::Audio(_) => fallback_block(block, cx),
        Block::Reasoning(part) => {
            let (text, summary) = part.content().parts();
            encode_reasoning_block(
                block,
                text,
                summary,
                part.seal(),
                part.content().is_redacted(),
                &part.extensions,
                target,
                cx,
            )
        }
        Block::ToolCall(mpx_model::ToolCallBlock {
            id,
            name,
            arguments,
            seal,
            extensions,
            ..
        }) => {
            let input = tool_input(arguments.as_str(), cx)?;
            encode_tool_use(
                id,
                name,
                &input,
                seal.as_deref(),
                extensions,
                block
                    .as_tool_call()
                    .map(|call| call.executor)
                    .unwrap_or_default(),
                cx,
            )
            .map(Some)
        }
        Block::ToolResult(mpx_model::ToolResultBlock {
            call_id,
            name,
            output,
            status,
            extensions,
            ..
        }) => encode_tool_result(
            call_id,
            name.as_deref(),
            output.blocks(),
            status.error_flag(),
            extensions,
            None,
            cx,
        )
        .map(Some),
        Block::WebSearchResult(mpx_model::WebSearchResultBlock {
            call_id,
            query: _,
            results,
            extensions,
        }) => {
            let native_content = extensions
                .wire_field(Protocol::Messages, "content")
                .filter(|_| results.is_empty());
            let id = call_id.as_ref().map_or("", ToolCallId::as_str);
            let mut value = native_content.map_or_else(
                || {
                    let mut value = search_result_block(id, results);
                    // Keep each native result's own fields, such as its encrypted content.
                    if let Some(content) = value["content"].as_array_mut() {
                        for (encoded, result) in content.iter_mut().zip(results) {
                            if let (Value::Object(encoded), Some(fields)) =
                                (encoded, result.extensions.wire(Protocol::Messages))
                            {
                                for (key, field) in fields {
                                    encoded.insert(key.clone(), field.clone());
                                }
                            }
                        }
                    }
                    value
                },
                |content| {
                    json!({"type":"web_search_tool_result","tool_use_id":id,"content":content})
                },
            );
            if let Value::Object(map) = &mut value
                && let Some(fields) = extensions.wire(Protocol::Messages)
            {
                for (key, field) in fields {
                    if key != "content" {
                        map.entry(key.clone()).or_insert_with(|| field.clone());
                    }
                }
            }
            Ok(Some(value))
        }
        Block::Refusal(mpx_model::RefusalBlock {
            text, extensions, ..
        }) => {
            cx.diagnose(
                DiagnosticKind::Approximated,
                Protocol::Messages,
                "content.refusal",
                "refusal was represented as a text block",
            )?;
            Ok(Some(with_extra(
                json!({"type":"text","text":text}),
                extensions,
                cx,
                "content.refusal",
            )?))
        }
        Block::Native(mpx_model::NativeBlock { protocol, json, .. })
            if *protocol == Protocol::Messages =>
        {
            Ok(Some(json.clone()))
        }
        Block::Native(_) => {
            cx.diagnose(
                DiagnosticKind::Dropped,
                Protocol::Messages,
                "content.native",
                "native block belongs to another protocol",
            )?;
            Ok(None)
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "reasoning encoding needs block fields together with protocol options and codec context"
)]
fn encode_reasoning_block(
    block: &Block,
    text: &str,
    summary: &[mpx_model::ReasoningSummary],
    seal: Option<&ReasoningSeal>,
    redacted: bool,
    extensions: &Extensions,
    target: Target,
    cx: &CodecContext,
) -> Result<Option<Value>> {
    let foreign_seal =
        seal.filter(|seal| target == Target::Response && signature::is_foreign_seal(seal));
    let signature = foreign_seal.map_or_else(
        || {
            seal.filter(|seal| seal.protocol == Protocol::Messages && !seal.value.is_empty())
                .map(|seal| seal.value.clone())
        },
        |seal| Some(signature::wrap_foreign_seal(seal, extensions)),
    );
    // The Responses item ID is carried in the signature. Responses item
    // metadata does not belong on the Messages thinking block itself.
    let filtered;
    let extensions = if target == Target::Response && extensions.wire(Protocol::Responses).is_some()
    {
        filtered = if extensions.len() == 1 {
            Extensions::new()
        } else {
            let mut ext = extensions.clone();
            ext.remove_namespace(Extensions::wire_namespace(Protocol::Responses));
            ext
        };
        &filtered
    } else {
        extensions
    };
    if redacted {
        if let Some(data) = signature {
            return Ok(Some(with_extra(
                json!({"type":"redacted_thinking","data":data}),
                extensions,
                cx,
                "content.redacted_thinking",
            )?));
        }
        if target == Target::Request {
            cx.diagnose(
                DiagnosticKind::Dropped,
                Protocol::Messages,
                "content.redacted_thinking",
                "redacted reasoning from another provider cannot be sent to Anthropic",
            )?;
            return Ok(None);
        }
        return fallback_block(block, cx);
    }
    if signature.is_none() {
        let message = if seal.is_some_and(|seal| seal.protocol != Protocol::Messages) {
            "cross-protocol reasoning seal cannot be emitted as an Anthropic signature"
        } else {
            "reasoning has no Anthropic signature"
        };
        if target == Target::Request {
            // Anthropic rejects thinking blocks without a valid signature.
            cx.diagnose(
                DiagnosticKind::Dropped,
                Protocol::Messages,
                "content.thinking",
                format!("{message}; the thinking block was omitted"),
            )?;
            return Ok(None);
        }
        if seal.is_some() {
            cx.diagnose(
                DiagnosticKind::Dropped,
                Protocol::Messages,
                "content.thinking.signature",
                message,
            )?;
        }
    }
    let text = if text.is_empty() {
        summary.join("\n")
    } else if summary.is_empty() {
        text.to_owned()
    } else if signature.is_some() {
        cx.diagnose(
            DiagnosticKind::Dropped,
            Protocol::Messages,
            "content.thinking.summary",
            "signed thinking text cannot be changed to include a summary",
        )?;
        text.to_owned()
    } else {
        cx.diagnose(
            DiagnosticKind::Approximated,
            Protocol::Messages,
            "content.thinking.summary",
            "reasoning summaries were appended to unsigned thinking text",
        )?;
        format!("{text}\n{}", summary.join("\n"))
    };
    // Anthropic always writes the signature field, empty while it streams.
    let value = json!({
        "type": "thinking",
        "thinking": text,
        "signature": signature.unwrap_or_default(),
    });
    Ok(Some(with_extra(value, extensions, cx, "content.thinking")?))
}

pub(super) fn encode_tool_use(
    id: &ToolCallId,
    name: &mpx_model::ToolName,
    input: &Value,
    seal: Option<&ReasoningSeal>,
    extensions: &Extensions,
    executor: mpx_model::ToolExecutor,
    cx: &CodecContext,
) -> Result<Value> {
    let id = encode_call_id(id, seal, cx)?;
    let name = crate::openai_responses::qualify_name(name.namespace.as_deref(), &name.local);
    let kind = if executor == mpx_model::ToolExecutor::Provider {
        "server_tool_use"
    } else {
        "tool_use"
    };
    with_extra(
        json!({"type":kind,"id":id,"name":name,"input":input}),
        extensions,
        cx,
        "content.tool_use",
    )
}

fn encode_tool_result(
    call_id: &ToolCallId,
    _name: Option<&str>,
    content: &[Block],
    is_error: Option<bool>,
    extensions: &Extensions,
    seal: Option<&ReasoningSeal>,
    cx: &CodecContext,
) -> Result<Value> {
    let mut encoded = Vec::new();
    for block in content {
        encoded.extend(encode_blocks(block, Target::Request, cx)?);
    }
    let call_id = encode_call_id(call_id, seal, cx)?;
    let mut result = json!({"type":"tool_result","tool_use_id":call_id,"content":encoded});
    if let Some(failed) = is_error {
        result["is_error"] = Value::Bool(failed);
    }
    with_extra(result, extensions, cx, "content.tool_result")
}

fn fallback_block(block: &Block, cx: &CodecContext) -> Result<Option<Value>> {
    if !cx.options.content_fallbacks {
        cx.diagnose(
            DiagnosticKind::Dropped,
            Protocol::Messages,
            "content",
            format!("unsupported {} block was dropped", block.kind()),
        )?;
        return Ok(None);
    }
    cx.diagnose(
        DiagnosticKind::Fallback,
        Protocol::Messages,
        "content",
        format!("{} block became descriptive text", block.kind()),
    )?;
    Ok(Some(
        json!({"type":"text","text":format!("[{} content]", block.kind())}),
    ))
}

/// Encodes an image source with only the fields Anthropic's schema allows.
fn encode_media_source(source: &MediaSource) -> Value {
    match source {
        MediaSource::Url { url, .. } => json!({"type":"url","url":url}),
        MediaSource::Base64 { data, .. } => {
            let media_type = crate::media::effective_media_type(source);
            json!({"type":"base64","media_type":media_type,"data":data})
        }
        MediaSource::File { file_id, .. } => json!({"type":"file","file_id":file_id}),
        MediaSource::Blob(blob) => {
            let url = blob
                .uri
                .as_deref()
                .or(blob.digest.as_deref())
                .unwrap_or_default();
            json!({"type":"url","url":url})
        }
    }
}

/// Encodes a document source, or returns  for a file Anthropic cannot
/// read: documents are PDFs or plain text.
fn encode_document_source(
    source: &MediaSource,
    filename: Option<&str>,
    cx: &CodecContext,
) -> Result<Option<Value>> {
    let media_type = crate::media::effective_media_type(source);
    let pdf = media_type.as_deref() == Some("application/pdf");
    let encoded = match source {
        MediaSource::File { .. } => Some(encode_media_source(source)),
        MediaSource::Url { .. } if pdf || media_type.is_none() => Some(encode_media_source(source)),
        MediaSource::Base64 { data, .. } if pdf => {
            Some(json!({"type":"base64","media_type":"application/pdf","data":data}))
        }
        MediaSource::Base64 { .. } => crate::media::inline_text(source, media_type.as_deref())
            .map(|text| json!({"type":"text","media_type":"text/plain","data":text})),
        MediaSource::Url { .. } | MediaSource::Blob(_) => None,
    };
    if encoded.is_none() {
        cx.diagnose(
            DiagnosticKind::Fallback,
            Protocol::Messages,
            "content.document",
            format!(
                "{} is a {} file, which Anthropic documents cannot carry; a note replaced it",
                filename.unwrap_or("a document"),
                media_type.as_deref().unwrap_or("untyped"),
            ),
        )?;
    }
    Ok(encoded)
}

fn encode_messages(
    history: &[Message],
    translated: bool,
    turn: Option<&ReasoningParams>,
    cx: &CodecContext,
) -> Result<Vec<Value>> {
    let mut seals = HashMap::new();
    for message in history {
        for block in &message.content {
            if let Block::ToolCall(mpx_model::ToolCallBlock {
                id,
                seal: Some(seal),
                ..
            }) = block
            {
                seals.insert(id, seal.as_ref());
            }
        }
    }
    let mut messages: Vec<WireMessage> = Vec::new();
    for message in history {
        let role = match message.role.value() {
            Some(Role::Assistant) => wire::WireRole::Assistant,
            Some(Role::System) => wire::WireRole::System,
            Some(Role::User | Role::Tool) => wire::WireRole::User,
            None => wire::WireRole::Unknown(message.role.text().to_owned()),
        };
        let mut content = Vec::new();
        for block in &message.content {
            if let Block::ToolResult(mpx_model::ToolResultBlock {
                call_id,
                name,
                output: mpx_model::ToolOutput::Content(result_content),
                status,
                extensions,
                ..
            }) = block
            {
                content.push(encode_tool_result(
                    call_id,
                    name.as_deref(),
                    result_content,
                    status.error_flag(),
                    extensions,
                    seals.get(call_id).copied(),
                    cx,
                )?);
            } else {
                content.extend(encode_blocks(block, Target::Request, cx)?);
            }
        }
        let extra = message
            .extensions
            .wire_fields_for(Protocol::Messages, cx, "messages.extra")?;
        // Anthropic rejects messages without content. Empty system turns
        // remain available for provider-native message metadata.
        if content.is_empty() && role != wire::WireRole::System {
            continue;
        }
        let insert_at = if translated && role == wire::WireRole::User {
            // A system update must precede an assistant turn or end the history.
            let position = messages
                .iter()
                .rposition(|message| message.role != wire::WireRole::System)
                .map_or(0, |position| position + 1);
            if position < messages.len() {
                cx.diagnose(
                    DiagnosticKind::Approximated,
                    Protocol::Messages,
                    "messages",
                    "system updates moved after the user turn to satisfy Anthropic message order",
                )?;
            }
            position
        } else {
            messages.len()
        };
        // Adjacent same-role messages can share one wire message.
        if role != wire::WireRole::System
            && let Some(last) = messages[..insert_at].last_mut()
            && last.role == role
        {
            if let Some(array) = last.content.as_array_mut() {
                array.extend(content);
            }
            crate::json::merge_missing(&mut last.extra, extra);
            continue;
        }
        messages.insert(
            insert_at,
            WireMessage {
                role,
                content: Value::Array(content),
                extra,
            },
        );
    }
    order_tool_results(&mut messages);
    map_output_efforts(
        messages.iter_mut().map(|message| &mut message.extra),
        turn,
        cx,
    )?;
    messages
        .into_iter()
        .map(|message| serde_json::to_value(message).map_err(|error| wire::json_error(&error)))
        .collect()
}

/// Puts each user message's tool results first, in the order of the calls
/// the preceding assistant message made, as Anthropic requires.
fn order_tool_results(messages: &mut [WireMessage]) {
    let mut calls: Vec<String> = Vec::new();
    for message in messages {
        let Some(blocks) = message.content.as_array_mut() else {
            continue;
        };
        match message.role {
            wire::WireRole::Assistant => {
                calls = blocks
                    .iter()
                    .filter(|block| block.get("type").and_then(Value::as_str) == Some("tool_use"))
                    .filter_map(|block| block.get("id").and_then(Value::as_str))
                    .map(str::to_owned)
                    .collect();
            }
            wire::WireRole::User => {
                let is_result = |block: &Value| {
                    block.get("type").and_then(Value::as_str) == Some("tool_result")
                };
                if !blocks.iter().any(is_result) {
                    continue;
                }
                let position = |block: &Value| {
                    if !is_result(block) {
                        return usize::MAX;
                    }
                    block
                        .get("tool_use_id")
                        .and_then(Value::as_str)
                        .and_then(|id| calls.iter().position(|call| call == id))
                        .unwrap_or(calls.len())
                };
                blocks.sort_by_key(position);
            }
            _ => {}
        }
    }
}

fn decode_tool(value: Value) -> Tool {
    let Value::Object(mut map) = value else {
        return Tool::Hosted {
            protocol: Protocol::Messages,
            json: value,
            extensions: Extensions::new(),
        };
    };
    let kind = wire::take_string(&mut map, "type");
    let is_function =
        kind.as_deref().is_none_or(|kind| kind == "custom") && map.contains_key("input_schema");
    if is_function {
        Tool::Function {
            name: wire::take_string(&mut map, "name").unwrap_or_default(),
            description: wire::take_string(&mut map, "description"),
            parameters: map.remove("input_schema").unwrap_or_else(|| json!({})),
            strict: wire::take_bool(&mut map, "strict"),
            defer_loading: wire::take_bool(&mut map, "defer_loading"),
            metadata: None,
            extensions: wire::extra_fields(map),
        }
    } else {
        if let Some(kind) = kind {
            map.insert("type".to_owned(), Value::String(kind));
        }
        Tool::Hosted {
            protocol: Protocol::Messages,
            json: Value::Object(map),
            extensions: Extensions::new(),
        }
    }
}

fn encode_tool(tool: &Tool, cx: &CodecContext) -> Result<Option<Value>> {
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
            let schema = policy::object_schema(parameters);
            if &schema != parameters {
                cx.diagnose(
                    DiagnosticKind::Approximated,
                    Protocol::Messages,
                    "tools.input_schema",
                    format!("tool `{name}` input schema was made an object schema"),
                )?;
            }
            let mut value = json!({"name":name,"input_schema":schema});
            if let Some(description) = description {
                value["description"] = Value::String(description.clone());
            }
            if let Some(strict) = strict {
                value["strict"] = Value::Bool(*strict);
            }
            if let Some(defer_loading) = defer_loading {
                value["defer_loading"] = Value::Bool(*defer_loading);
            }
            Ok(Some(with_extra(value, extensions, cx, "tools")?))
        }
        Tool::Custom {
            name,
            description,
            extensions,
            ..
        } => {
            cx.diagnose(
                DiagnosticKind::Fallback,
                Protocol::Messages,
                "tools.custom",
                "free-form tool became a function taking one input string",
            )?;
            let mut value = json!({"type":"custom","name":name,"input_schema":{"type":"object","properties":{"input":{"type":"string"}},"required":["input"]}});
            if let Some(description) = description {
                value["description"] = Value::String(description.clone());
            }
            Ok(Some(with_extra(value, extensions, cx, "tools")?))
        }
        Tool::Hosted { protocol, json, .. } if *protocol == Protocol::Messages => {
            Ok(Some(json.clone()))
        }
        Tool::Hosted { json, .. } if is_foreign_web_search(json) => {
            cx.diagnose(
                DiagnosticKind::Approximated,
                Protocol::Messages,
                "tools.hosted",
                "hosted web search became Anthropic's web_search tool",
            )?;
            Ok(Some(
                json!({"type":"web_search_20250305","name":"web_search"}),
            ))
        }
        Tool::Hosted { .. } => {
            cx.diagnose(
                DiagnosticKind::Dropped,
                Protocol::Messages,
                "tools.hosted",
                "hosted tool belongs to another protocol",
            )?;
            Ok(None)
        }
    }
}

/// Whether a hosted tool is another provider's web search: a Responses
/// `web_search*` tool or Gemini's Google Search grounding.
fn is_foreign_web_search(json: &Value) -> bool {
    let kind = json.get("type").and_then(Value::as_str).unwrap_or_default();
    kind.starts_with("web_search")
        || kind == "google_search"
        || [
            "googleSearch",
            "google_search",
            "googleSearchRetrieval",
            "google_search_retrieval",
        ]
        .iter()
        .any(|key| json.get(*key).is_some())
}

fn decode_tool_choice(value: Value) -> (Option<EnumToken<ToolChoice>>, Option<bool>) {
    let Value::Object(mut map) = value else {
        return (None, None);
    };
    let kind = map.get("type").and_then(Value::as_str).map(str::to_owned);
    let parallel = wire::take_bool(&mut map, "disable_parallel_tool_use").map(|value| !value);
    let choice = match kind.as_deref() {
        Some("auto") => Some(ToolChoice::Auto),
        Some("none") => Some(ToolChoice::None),
        Some("any") => Some(ToolChoice::Required),
        Some("tool") => map
            .get("name")
            .and_then(Value::as_str)
            .map(|name| ToolChoice::Named(name.to_owned())),
        _ => None,
    }
    .unwrap_or(ToolChoice::Native {
        protocol: Protocol::Messages,
        json: Value::Object(map),
    });
    let token = match kind {
        Some(kind) => EnumToken::with_text(choice, kind),
        None => choice.into(),
    };
    (Some(token), parallel)
}

fn encode_tool_choice(
    choice: Option<&ToolChoice>,
    parallel: Option<bool>,
    cx: &CodecContext,
) -> Result<Option<Value>> {
    let mut value = match choice {
        Some(ToolChoice::Auto) => json!({"type":"auto"}),
        Some(ToolChoice::None) => json!({"type":"none"}),
        Some(ToolChoice::Required) => json!({"type":"any"}),
        Some(ToolChoice::AllowedFunctions { required, .. }) => {
            json!({"type": if *required { "any" } else { "auto" }})
        }
        Some(ToolChoice::Named(name) | ToolChoice::NamedCustom(name)) => {
            json!({"type":"tool","name":name})
        }
        Some(ToolChoice::Native { protocol, json }) if *protocol == Protocol::Messages => {
            json.clone()
        }
        Some(ToolChoice::Native { .. }) => {
            cx.diagnose(
                DiagnosticKind::Dropped,
                Protocol::Messages,
                "tool_choice",
                "native tool choice belongs to another protocol",
            )?;
            json!({"type":"auto"})
        }
        None if parallel.is_some() => json!({"type":"auto"}),
        None => return Ok(None),
    };
    // tool_choice none takes no parallel-use setting.
    if let Some(parallel) = parallel
        && value.get("type").and_then(Value::as_str) != Some("none")
    {
        value["disable_parallel_tool_use"] = Value::Bool(!parallel);
    }
    Ok(Some(value))
}

#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    AsRefStr,
    Display,
    EnumString,
    SerializeDisplay,
    DeserializeFromStr,
)]
#[strum(serialize_all = "snake_case")]
enum ThinkingMode {
    Adaptive,
    BetweenTools,
    Disabled,
    Enabled,
}

/// Decodes `thinking`, returning the reasoning and whether it turns thinking off.
fn decode_reasoning(
    value: Option<Value>,
) -> Result<(Option<ReasoningParams>, bool, Option<Value>)> {
    let Some(value) = value else {
        return Ok((None, false, None));
    };
    let Value::Object(mut map) = value else {
        return Ok((None, false, Some(value)));
    };
    let mode = map
        .get("type")
        .and_then(Value::as_str)
        .and_then(|value| value.parse::<ThinkingMode>().ok());
    let off = matches!(
        mode,
        Some(ThinkingMode::Disabled | ThinkingMode::BetweenTools)
    );
    if map.contains_key("budget_tokens") || mode == Some(ThinkingMode::Enabled) {
        return Err(Error::InvalidRequest {
            protocol: Some(Protocol::Messages),
            message: "Messages reasoning uses adaptive thinking and output_config.effort"
                .to_owned(),
        });
    }
    let summary = take_str(&mut map, "display");
    Ok((
        Some(
            ReasoningParams::builder()
                .maybe_summary(summary)
                .extensions(wire::extra_fields(map))
                .build(),
        ),
        off,
        None,
    ))
}

/// Whether Responses already represents this Messages thinking field through
/// the normalized reasoning controls.
pub(crate) fn is_translated_thinking_field(key: &str, value: &Value) -> bool {
    key == "type"
        && matches!(
            value
                .as_str()
                .and_then(|value| value.parse::<ThinkingMode>().ok()),
            Some(ThinkingMode::Adaptive | ThinkingMode::Disabled)
        )
}

/// The thinking mode and effort sent in a Messages request.
struct ThinkingPlan<'a> {
    thinking: Option<Value>,
    effort: Option<String>,
    turn: Option<&'a ReasoningParams>,
    enabled: bool,
}

fn encode_reasoning<'a>(
    reasoning: Option<&'a ReasoningParams>,
    native: bool,
    cx: &CodecContext,
) -> Result<ThinkingPlan<'a>> {
    let mut plan = ThinkingPlan {
        thinking: None,
        effort: None,
        turn: None,
        enabled: false,
    };
    let Some(reasoning) = reasoning else {
        return Ok(plan);
    };
    let mut map = reasoning
        .extensions
        .wire_fields_for(Protocol::Messages, cx, "thinking")?;
    // A per-turn effort stays on the message that supplied it.
    plan.turn = reasoning
        .extensions
        .namespace(ORIGIN)
        .filter(|fields| fields.get("turn_effort") == Some(&Value::Bool(true)))
        .map(|_| reasoning);
    let wire_type = map.get("type").and_then(Value::as_str);
    let thinking_type = wire_type.and_then(|value| value.parse::<ThinkingMode>().ok());
    let was_off = matches!(
        thinking_type,
        Some(ThinkingMode::Disabled | ThinkingMode::BetweenTools)
    );
    let off = reasoning
        .effort()
        .map_or(was_off, |level| level == ReasoningEffort::Off);
    let preserve_type = native && wire_type.is_some() && off == was_off;
    if off {
        if preserve_type {
            if let Some(summary) = &reasoning.summary
                && let Some(text) = encode_summary(summary, Protocol::Messages, cx)?
            {
                map.insert("display".to_owned(), json!(text));
            }
            plan.thinking = Some(Value::Object(map));
        } else {
            if reasoning.summary.is_some() {
                cx.diagnose(
                    DiagnosticKind::Dropped,
                    Protocol::Messages,
                    "reasoning.summary",
                    "reasoning summary preference was omitted because thinking is disabled",
                )?;
            }
            // between_tools (Sonnet 5.5's thinking off) takes no other field.
            let kind = if thinking_type == Some(ThinkingMode::BetweenTools) {
                ThinkingMode::BetweenTools
            } else {
                ThinkingMode::Disabled
            };
            plan.thinking = Some(json!({"type": kind}));
        }
        return Ok(plan);
    }
    if let Some(summary) = &reasoning.summary
        && let Some(text) = encode_summary(summary, Protocol::Messages, cx)?
    {
        map.insert("display".to_owned(), json!(text));
    }
    if plan.turn.is_none()
        && let Some(effort) = &reasoning.effort
    {
        plan.effort = encode_effort(effort, Protocol::Messages, cx)?;
    }
    // A dropped control alone cannot opt the caller into extended thinking
    // and thereby suppress otherwise valid sampling settings.
    if !native && map.is_empty() && plan.effort.is_none() {
        return Ok(plan);
    }
    if !preserve_type {
        map.insert("type".to_owned(), json!(ThinkingMode::Adaptive));
    }
    plan.thinking = Some(Value::Object(map));
    plan.enabled = true;
    Ok(plan)
}

fn decode_output_config(
    value: Option<Value>,
) -> (Option<OutputFormat>, Option<String>, Map<String, Value>) {
    let Some(Value::Object(mut map)) = value else {
        return (None, None, Map::new());
    };
    let effort = take_str(&mut map, "effort");
    let format = map
        .remove("format")
        .and_then(|value| crate::provider::decode_flat_output_format(Protocol::Messages, value));
    (format, effort, map)
}

/// How a requested output format reaches Anthropic.
enum FormatPlan {
    /// An `output_config.format` value.
    Field(Value),
    /// An instruction appended to the system prompt.
    Instruction(String),
    /// Nothing to send.
    None,
}

/// Instruction asking for JSON when no schema can constrain the output.
const JSON_INSTRUCTION: &str = "Respond with a single JSON object and nothing else.";

fn encode_output_format(format: &OutputFormat, cx: &CodecContext) -> Result<FormatPlan> {
    if cx.preserves_native(Protocol::Messages) {
        let fields = crate::provider::encode_flat_output_format(
            format,
            Protocol::Messages,
            cx,
            "output_config.format.extra",
        )?;
        return Ok(FormatPlan::Field(Value::Object(fields)));
    }
    let _ =
        format
            .extensions
            .wire_fields_for(Protocol::Messages, cx, "output_config.format.extra")?;
    match (format.kind.value(), &format.schema) {
        (Some(OutputFormatKind::JsonSchema), Some(schema)) if !schema.is_null() => {
            // output_config.format takes only a type and a schema.
            Ok(FormatPlan::Field(
                json!({"type":"json_schema","schema":schema}),
            ))
        }
        (Some(OutputFormatKind::JsonSchema | OutputFormatKind::JsonObject), _) => {
            cx.diagnose(
                DiagnosticKind::Fallback,
                Protocol::Messages,
                "output_config.format",
                "a JSON format without a schema was requested in the system prompt",
            )?;
            Ok(FormatPlan::Instruction(JSON_INSTRUCTION.to_owned()))
        }
        (Some(OutputFormatKind::Text), _) => Ok(FormatPlan::None),
        (None, _) => {
            cx.diagnose(
                DiagnosticKind::Dropped,
                Protocol::Messages,
                "output_config.format",
                format!(
                    "unsupported output format `{}` was omitted",
                    format.kind.text()
                ),
            )?;
            Ok(FormatPlan::None)
        }
    }
}

pub(crate) fn decode_usage(mut usage: WireUsage) -> Usage {
    let reasoning_tokens = take_thinking_tokens(&mut usage.extra);
    let cache_writes = take_cache_writes(usage.cache_creation_input_tokens, &mut usage.extra);
    Usage::builder()
        .maybe_input_tokens(usage.input_tokens)
        .maybe_output_tokens(usage.output_tokens)
        .maybe_cached_input_tokens(usage.cache_read_input_tokens)
        .cache_writes(cache_writes)
        .maybe_reasoning_tokens(reasoning_tokens)
        .extensions(wire::extra_fields(usage.extra))
        .build()
}

pub(crate) fn take_cache_writes(
    total: Option<u64>,
    fields: &mut Map<String, Value>,
) -> Vec<mpx_model::CacheWrite> {
    crate::usage::take_cache_writes(total, fields, "cache_creation", &CACHE_WRITE_LIFETIMES)
}

const CACHE_WRITE_LIFETIMES: [(&str, u64); 2] = [
    ("ephemeral_5m_input_tokens", 300),
    ("ephemeral_1h_input_tokens", 3600),
];

/// Takes `output_tokens_details.thinking_tokens`, the output tokens Claude
/// spent thinking, off a usage object's unmodeled fields.
fn take_thinking_tokens(fields: &mut Map<String, Value>) -> Option<u64> {
    let details = fields.get_mut("output_tokens_details")?.as_object_mut()?;
    let tokens = details.get("thinking_tokens")?.as_u64()?;
    details.remove("thinking_tokens");
    if details.is_empty() {
        fields.remove("output_tokens_details");
    }
    Some(tokens)
}

pub(crate) fn encode_usage(
    usage: &Usage,
    service_tier: Option<&EnumToken<mpx_model::ServiceTier>>,
) -> Value {
    let mut map = usage
        .extensions
        .wire(Protocol::Messages)
        .cloned()
        .unwrap_or_default();
    for (key, count) in [
        ("input_tokens", usage.input_tokens),
        ("output_tokens", usage.output_tokens),
    ] {
        if let Some(count) = count {
            map.insert(key.to_owned(), json!(count));
        }
    }
    if let Some(tokens) = usage.reasoning_tokens {
        let details = map
            .entry("output_tokens_details".to_owned())
            .or_insert_with(|| json!({}));
        if !details.is_object() {
            *details = json!({});
        }
        details["thinking_tokens"] = json!(tokens);
    }
    // An unreported cache count is left out rather than reported as a miss.
    if let Some(tokens) = usage.reported_cache_writes() {
        map.insert("cache_creation_input_tokens".to_owned(), json!(tokens));
        let mut split = map
            .remove("cache_creation")
            .and_then(|value| value.as_object().cloned())
            .unwrap_or_default();
        for (key, seconds) in CACHE_WRITE_LIFETIMES {
            let count = usage
                .cache_writes
                .iter()
                .filter(|write| write.lifetime_seconds == Some(seconds))
                .map(|write| write.tokens)
                .reduce(u64::saturating_add);
            if let Some(count) = count.or_else(|| (tokens == 0).then_some(0)) {
                split.insert(key.to_owned(), json!(count));
            }
        }
        if !split.is_empty() {
            map.insert("cache_creation".to_owned(), Value::Object(split));
        }
    }
    if let Some(tokens) = usage.cached_input_tokens {
        map.insert("cache_read_input_tokens".to_owned(), json!(tokens));
    }
    if let Some(tier) = service_tier {
        map.insert(
            "service_tier".to_owned(),
            json!(crate::usage::service_tier(tier)),
        );
    }
    Value::Object(map)
}

fn request_extra(extensions: &Extensions, cx: &CodecContext) -> Result<Map<String, Value>> {
    extra_map(extensions, cx, "request.extra")
}

fn response_extra(extensions: &Extensions, cx: &CodecContext) -> Result<Map<String, Value>> {
    extensions.response_header_wire_for(Protocol::Messages, cx, "response.extra")
}

fn extra_map(extensions: &Extensions, cx: &CodecContext, path: &str) -> Result<Map<String, Value>> {
    extensions.wire_fields_for(Protocol::Messages, cx, path)
}

pub(crate) fn with_extra(
    value: Value,
    extensions: &Extensions,
    cx: &CodecContext,
    path: &str,
) -> Result<Value> {
    extensions.merge_wire_into(value, Protocol::Messages, cx, path)
}

fn fallback_error_message(status: StatusCode) -> String {
    format!("upstream returned HTTP {}", status.as_u16())
}

fn encode_call_id(
    id: &ToolCallId,
    seal: Option<&ReasoningSeal>,
    cx: &CodecContext,
) -> Result<String> {
    let valid = !id.as_str().is_empty()
        && !id.as_str().starts_with(THINKING_REPLAY_MARK)
        && id
            .as_str()
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '-');
    let seal = match seal {
        Some(seal)
            if cx.options.seal_reasoning_in_tool_ids && seal.protocol != Protocol::Messages =>
        {
            Some(seal)
        }
        Some(seal) => {
            let message = if seal.protocol == Protocol::Messages {
                "Messages cannot represent a native reasoning seal on a tool call"
            } else {
                "reasoning seal was omitted because tool-call ID sealing is disabled"
            };
            cx.diagnose(
                DiagnosticKind::Dropped,
                Protocol::Messages,
                "content.tool_use.id",
                message,
            )?;
            None
        }
        None => None,
    };
    if valid && seal.is_none() {
        return Ok(id.as_str().to_owned());
    }
    let payload = json!({"v":1,"id":id.as_str(),"seal":seal});
    let encoded = format!("mp_{}", URL_SAFE_NO_PAD.encode(payload.to_string()));
    if seal.is_some() && encoded.len() > cx.options.max_sealed_id_bytes {
        cx.diagnose(
            DiagnosticKind::Dropped,
            Protocol::Messages,
            "content.tool_use.id",
            "sealed tool-call ID exceeded max_sealed_id_bytes",
        )?;
        if valid {
            return Ok(id.as_str().to_owned());
        }
        let id_only = json!({"v":1,"id":id.as_str()});
        return Ok(format!(
            "mp_{}",
            URL_SAFE_NO_PAD.encode(id_only.to_string())
        ));
    }
    Ok(encoded)
}

pub(super) fn carries_reasoning(seal: &ReasoningSeal) -> bool {
    seal.protocol == Protocol::Responses && !seal.value.is_empty()
}

fn has_responses_reasoning(block: &Block) -> bool {
    block
        .as_reasoning()
        .and_then(mpx_model::ReasoningBlock::seal)
        .is_some_and(carries_reasoning)
}

pub(super) fn mark_thinking_replay(block: &mut Value, cx: &CodecContext) -> Result<()> {
    let id = block["id"].as_str().unwrap_or_default();
    if !cx.options.seal_reasoning_in_tool_ids {
        return Ok(());
    }
    if id.len().saturating_add(THINKING_REPLAY_MARK.len()) > cx.options.max_sealed_id_bytes {
        cx.diagnose(
            DiagnosticKind::Fallback,
            Protocol::Messages,
            "content.tool_use.id",
            "cannot track whether the client replays thinking because the marked tool-call ID would exceed max_sealed_id_bytes",
        )?;
    } else {
        block["id"] = Value::String(format!("{THINKING_REPLAY_MARK}{id}"));
    }
    Ok(())
}

fn call_id_fields(id: &str) -> Option<Map<String, Value>> {
    let encoded = id.strip_prefix("mp_")?;
    let bytes = URL_SAFE_NO_PAD.decode(encoded).ok()?;
    let fields: Map<String, Value> = serde_json::from_slice(&bytes).ok()?;
    (fields.get("v").and_then(Value::as_u64) == Some(1)
        && fields.get("id").is_some_and(Value::is_string))
    .then_some(fields)
}

fn decode_call_id(
    id: ToolCallId,
    cx: &CodecContext,
) -> Result<(ToolCallId, Option<ReasoningSeal>)> {
    let unmarked = id
        .as_str()
        .strip_prefix(THINKING_REPLAY_MARK)
        .filter(|id| !id.is_empty())
        .map(ToolCallId::new);
    let id = unmarked.unwrap_or(id);
    if !cx.options.seal_reasoning_in_tool_ids || id.as_str().len() > cx.options.max_sealed_id_bytes
    {
        return Ok((id, None));
    }
    let Some(mut map) = call_id_fields(id.as_str()) else {
        return Ok((id, None));
    };
    let Some(original) = wire::take_string(&mut map, "id") else {
        return Ok((id, None));
    };
    let seal = map.remove("seal").filter(|value| !value.is_null());
    let seal = seal
        .map(serde_json::from_value::<ReasoningSeal>)
        .transpose();
    let seal = if let Ok(seal) = seal {
        seal
    } else {
        cx.diagnose(
            DiagnosticKind::Dropped,
            Protocol::Messages,
            "content.tool_use.id",
            "could not recover a reasoning seal from an invalid MPX tool-call ID payload",
        )?;
        None
    };
    Ok((ToolCallId::new(original), seal))
}
