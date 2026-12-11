use serde::Deserialize;
use serde_with::{DeserializeFromStr, SerializeDisplay};
use std::time::{Duration, Instant};
use strum::{AsRefStr, Display, EnumString};

use http::StatusCode;
use serde_json::value::RawValue;
use serde_json::{Map, Value, json};

use crate::json::{insert_option, take_array, take_object, take_str};
use crate::{
    AdapterContext, ApiError, ApiErrorKind, CacheWrite, ClientContext, ContentBlock, Continuation,
    Diagnostic, DiagnosticKind, DiagnosticStage, Endpoint, Error, Extensions, MediaSource, Message,
    ModelRequest, ModelResponse, OutputFormat, Protocol, ProtocolAdapter,
    ReasoningEffort, ReasoningParams, ReasoningSeal, ReasoningSummary, RefusalCause,
    RequestContext, RequestExt, ResponseId, Result, Role, SamplingParams, SearchResult, StopReason,
    StreamDecoder, StreamEncoder, Tool, ToolArguments, ToolCallId, ToolChoice, UpstreamScope,
    Usage,
    prompt_cache::PromptBoundary,
    openai_responses::{
        ResponseEcho, additional_tools,
        stream::{ResponsesStreamDecoder, ResponsesStreamEncoder},
        wire::{
            self, IncompleteReason, MessagePhase, ResponseStatus, ResponsesRequest, ResponsesUsage,
            ToolCallKind,
        },
    },
    reasoning::{parse_provider_effort, parse_provider_summary, provider_effort_label},
    request::{session_id_field, take_session_id},
    response::{has_tool_calls, normalize_tool_stop_reason},
    tool::{synthesized_tool_call_id, wants_visible_reasoning},
    translator::{json_response, unix_now},
    upstream_cache::UpstreamCache,
};

/// Lists the session identifiers a decoded request carries in its extension
/// fields: a top-level `session_id` and `client_metadata.session_id`.
pub(crate) fn body_session_ids(request: &ModelRequest) -> Vec<String> {
    let Some(wire) = request.extensions.wire(Protocol::Responses) else {
        return Vec::new();
    };
    let top_level = wire
        .get("session_id")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let client_metadata = wire
        .get("client_metadata")
        .and_then(Value::as_object)
        .and_then(session_id_field);
    top_level.into_iter().chain(client_metadata).collect()
}

/// Sans-IO adapter for `OpenAI` Responses.
#[derive(Debug)]
pub(crate) struct ResponsesAdapter {
    // Each translator registers its own adapter. Its clones share this cache.
    reasoning_efforts: UpstreamCache<String, SupportedEfforts>,
}

impl Default for ResponsesAdapter {
    fn default() -> Self {
        Self {
            reasoning_efforts: UpstreamCache::new(256, Duration::from_mins(15)),
        }
    }
}

impl ProtocolAdapter for ResponsesAdapter {
    fn protocol(&self) -> Protocol {
        Protocol::Responses
    }

    fn prepare_retry(
        &self,
        request: &mut http::Request<ModelRequest>,
        upstream: &UpstreamScope,
        error: &ApiError,
    ) -> bool {
        self.repair_rejection(request, error, Some(upstream))
    }

    fn apply_cached_repair(
        &self,
        request: &mut http::Request<ModelRequest>,
        upstream: &UpstreamScope,
    ) -> bool {
        let key = (upstream.clone(), request.body().model.clone());
        let Some(effort) = request_wire_effort(request) else {
            return false;
        };
        if !EFFORTS.contains(&effort) {
            return false;
        }
        self.reasoning_efforts
            .get(&key, Instant::now())
            .is_some_and(|allowed| repair_effort(request, allowed, RepairSource::Cache))
    }

    fn decode_request(
        &self,
        _endpoint: &Endpoint,
        _parts: &http::request::Parts,
        body: &RawValue,
        _cx: &AdapterContext,
    ) -> Result<ModelRequest> {
        let wire: ResponsesRequest = crate::json::from_raw(Protocol::Responses, body)?;
        if wire.extra.contains_key("user") {
            return Err(Error::InvalidRequest {
                protocol: Some(Protocol::Responses),
                message: "Responses uses safety_identifier for end-user identification".to_owned(),
            });
        }
        let reasoning = wire.reasoning.and_then(decode_reasoning);
        let (output_format, text_extra) = wire.text.map_or_else(|| (None, Map::new()), decode_text);
        let mut extra = wire.extra;
        let mut shared = ModelRequest::default();
        shared.take_openai_shared(&mut extra);
        let mut enabled = None;
        if let Some(include) = extra.get_mut("include").and_then(Value::as_array_mut) {
            let count = include.len();
            include.retain(|value| value.as_str() != Some("message.output_text.logprobs"));
            if include.len() != count {
                enabled = Some(true);
                if include.is_empty() {
                    extra.remove("include");
                }
            }
        }
        let top = extra
            .remove("top_logprobs")
            .and_then(|value| value.as_u64())
            .and_then(|value| u32::try_from(value).ok());
        if wire.previous_response_id.is_none() {
            insert_option(&mut extra, "store", wire.store.map(Value::Bool));
        }
        if !text_extra.is_empty() {
            extra.insert("text".to_owned(), Value::Object(text_extra));
        }
        let mut metadata = wire.metadata.unwrap_or_default();
        let session_id = take_session_id(&mut metadata).or_else(|| {
            extra
                .get("client_metadata")
                .and_then(Value::as_object)
                .and_then(session_id_field)
        });
        let mut extensions = wire::extra_fields(extra);
        let mut tools =
            additional_tools::decode_tools(wire.tools.unwrap_or_default(), &mut extensions);
        let tool_choice = wire.tool_choice.map(decode_tool_choice);
        let mut messages = match wire.input {
            Value::String(text) => vec![Message {
                protocol: Some(Protocol::Responses),
                role: Role::User.into(),
                content: vec![ContentBlock::text(text)],
                extensions: Extensions::new(),
            }],
            Value::Array(mut items) => {
                additional_tools::lift(&mut items, &mut tools, &mut extensions);
                decode_input_items(items)
            }
            Value::Null => Vec::new(),
            value => vec![Message {
                protocol: Some(Protocol::Responses),
                role: Role::User.into(),
                content: vec![ContentBlock::native(Protocol::Responses, value, vec![])],
                extensions: Extensions::new(),
            }],
        };
        if let Some(value) = wire.instructions {
            let content = decode_instruction_content(value);
            if !content.is_empty() {
                let mut msg_extensions = Extensions::new();
                msg_extensions.wire_object_or_insert(Protocol::Responses, "instructions");
                messages.insert(
                    0,
                    Message {
                        protocol: Some(Protocol::Responses),
                        role: Role::System.into(),
                        content,
                        extensions: msg_extensions,
                    },
                );
            }
        }
        Ok(ModelRequest {
            protocol: Some(Protocol::Responses),
            model: wire.model,
            session_id,
            messages,
            tools,
            tool_choice,
            sampling: SamplingParams {
                max_output_tokens: wire.max_output_tokens,
                temperature: wire.temperature,
                top_p: wire.top_p,
                ..SamplingParams::default()
            },
            reasoning,
            output_format,
            logprobs: crate::Logprobs::from_wire(enabled, top),
            parallel_tool_calls: wire.parallel_tool_calls,
            stream: wire.stream.unwrap_or(false),
            metadata,
            continuation: wire.previous_response_id.map(|id| Continuation {
                previous_response_id: ResponseId::new(id),
                store: wire.store,
            }),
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
        let (parts, body) = encode_responses_request(req, client, cx)?.into_parts();
        Ok(http::Request::from_parts(
            parts,
            crate::json::to_raw(Protocol::Responses, &body)?,
        ))
    }

    fn decode_response(
        &self,
        _parts: &http::response::Parts,
        body: &RawValue,
        _cx: &AdapterContext,
    ) -> Result<ModelResponse> {
        let Value::Object(mut map) = crate::json::from_raw(Protocol::Responses, body)? else {
            return Err(Error::Protocol {
                protocol: Protocol::Responses,
                message: "response must be a JSON object".to_owned(),
            });
        };
        let status = map
            .remove("status")
            .map(serde_json::from_value::<Option<ResponseStatus>>)
            .transpose()
            .map_err(wire::json_error)?
            .flatten();
        if status == Some(ResponseStatus::Failed) {
            let message = map
                .get("error")
                .and_then(|error| error.get("message"))
                .and_then(Value::as_str)
                .unwrap_or("Responses response.failed")
                .to_owned();
            return Err(Error::Protocol {
                protocol: Protocol::Responses,
                message,
            });
        }
        let id = wire::take_string(&mut map, "id").unwrap_or_default();
        let model = wire::take_string(&mut map, "model").unwrap_or_default();
        let service_tier = take_str(&mut map, "service_tier").map(crate::EnumToken::parse_text);
        let output = take_array(&mut map, "output");
        let mut content = Vec::new();
        let mut logprobs = std::collections::BTreeMap::new();
        for item in output {
            for mut block in decode_item(item).1 {
                let tokens = take_logprobs(&mut block);
                if !tokens.is_empty() {
                    logprobs.insert(content.len(), tokens);
                }
                content.push(block);
            }
        }
        let usage = map
            .remove("usage")
            .filter(|value| !value.is_null())
            .map(|value| serde_json::from_value::<ResponsesUsage>(value).map_err(wire::json_error))
            .transpose()?
            .map(decode_usage)
            .unwrap_or_default();
        let has_tool_calls = has_tool_calls(&content);
        let stop_reason = match status {
            None => crate::response::inferred_stop_reason(has_tool_calls),
            Some(ResponseStatus::Completed) => {
                crate::EnumToken::with_text(StopReason::EndTurn, "completed")
            }
            Some(ResponseStatus::Incomplete) => stop_reason(true, map.get("incomplete_details")),
            Some(status) => {
                map.insert("status".to_owned(), json!(status));
                crate::EnumToken::unknown(status.to_string())
            }
        };
        let stop_reason = normalize_tool_stop_reason(stop_reason, has_tool_calls);
        Ok(ModelResponse {
            protocol: Some(Protocol::Responses),
            id,
            model,
            service_tier,
            content,
            logprobs,
            citations: Vec::new(),
            prompt_token_ids: Vec::new(),
            completion_token_ids: Vec::new(),
            stop_reason,
            usage,
            extensions: wire::extra_fields(map),
        })
    }

    fn decode_error(&self, parts: &http::response::Parts, body: &RawValue) -> ApiError {
        decode_openai_error(parts.status, body)
    }

    fn encode_response(
        &self,
        response: &ModelResponse,
        client: &ClientContext,
        cx: &AdapterContext,
    ) -> Result<http::Response<Box<RawValue>>> {
        let object = response_object(response, client, cx)?;
        Ok(json_response(
            StatusCode::OK,
            crate::json::to_raw(Protocol::Responses, &Value::Object(object))?,
        ))
    }

    fn encode_error(&self, error: &ApiError) -> http::Response<Box<RawValue>> {
        let (kind, code) = error_type_code(error);
        let param = error.param.as_deref().or_else(|| {
            (code.as_deref() == Some("previous_response_not_found"))
                .then_some("previous_response_id")
        });
        json_response(
            error.http_status(),
            serde_json::value::to_raw_value(
                &{
                    let mut body = json!({"error":{"message":error.message,"type":kind,"param":param,"code":code}});
                    if let Some(millis) = crate::error::retry_after_millis(error) {
                        body["retry_after_ms"] = json!(millis);
                    }
                    body
                },
            )
            .expect("JSON value"),
        )
    }

    fn stream_decoder(&self) -> Box<dyn StreamDecoder> {
        Box::new(ResponsesStreamDecoder::new())
    }
    fn stream_encoder(&self, client: &ClientContext) -> Box<dyn StreamEncoder> {
        Box::new(ResponsesStreamEncoder::new(client))
    }
}

pub(super) fn take_logprobs(block: &mut ContentBlock) -> Vec<crate::TokenLogprob> {
    let (ContentBlock::Text { extensions, .. } | ContentBlock::Refusal { extensions, .. }) = block
    else {
        return Vec::new();
    };
    let tokens = crate::logprobs::scores(extensions.wire_field(Protocol::Responses, "logprobs"));
    if !tokens.is_empty() {
        extensions.remove_wire_field(Protocol::Responses, "logprobs");
    }
    tokens
}

#[derive(Debug)]
pub(crate) struct DecodedItem(
    pub(crate) crate::EnumToken<Role>,
    pub(crate) Vec<ContentBlock>,
    pub(crate) Extensions,
);

fn encode_responses_request(
    req: &ModelRequest,
    client: Option<&ClientContext>,
    cx: &AdapterContext,
) -> Result<http::Request<Value>> {
    let portable = crate::media::portable_files(req, Protocol::Responses, cx)?;
    let req = portable.as_ref().unwrap_or(req);
    let mut object = extra_map(&req.extensions, cx, "request.extra")?;
    if let Some(logprobs) = req.logprobs {
        if logprobs.is_enabled() {
            let include = object.entry("include").or_insert_with(|| json!([]));
            if let Some(include) = include.as_array_mut()
                && !include
                    .iter()
                    .any(|value| value.as_str() == Some("message.output_text.logprobs"))
            {
                include.push(json!("message.output_text.logprobs"));
            }
        }
        if let Some(top) = logprobs.top() {
            object.insert("top_logprobs".to_owned(), json!(top));
        }
    }
    object.insert("model".to_owned(), Value::String(req.model.clone()));
    req.put_openai_shared(&mut object);
    object.insert("stream".to_owned(), Value::Bool(req.stream));
    let source = client.map(|client| client.endpoint().protocol());
    let translated = source.is_some_and(|protocol| protocol != Protocol::Responses);
    let mut input = encode_request_input(req, source, &mut object, cx)?;
    let (tools, additional_tools) = additional_tools::encode(req, cx)?;
    let declared = tools
        .iter()
        .flatten()
        .chain(
            additional_tools
                .iter()
                .flat_map(|item| crate::json::array(item.get("tools"))),
        )
        .filter(|tool| tool.is_object());
    let named_kind = match req.tool_choice() {
        Some(ToolChoice::Named(_) | ToolChoice::AllowedFunctions { .. }) => Some("function"),
        Some(ToolChoice::NamedCustom(_)) => Some("custom"),
        _ => None,
    };
    ToolChoice::validate_callable(
        req.tool_choice(),
        declared
            .clone()
            .filter(|tool| named_kind.is_none_or(|kind| tool["type"] == kind))
            .map(|tool| tool["name"].as_str()),
        Protocol::Responses,
        cx,
    )?;
    if let Some(choice) = &req.tool_choice {
        object.insert(
            "tool_choice".to_owned(),
            match choice.value() {
                Some(choice) => encode_tool_choice(choice, declared, cx)?,
                None if !translated => json!("auto"),
                None => {
                    cx.diagnose(
                        DiagnosticKind::Dropped,
                        Protocol::Responses,
                        "tool_choice",
                        "native tool choice belongs to another protocol",
                    )?;
                    json!("auto")
                }
            },
        );
    }
    if let Some(item) = additional_tools {
        input.insert(0, item);
    }
    object.insert("input".to_owned(), Value::Array(input));
    if let Some(tools) = tools {
        object.insert("tools".to_owned(), Value::Array(tools));
    }
    diagnose_unsupported_sampling(req, cx)?;
    insert_option(
        &mut object,
        "max_output_tokens",
        req.sampling.max_output_tokens.map(Value::from),
    );
    insert_option(
        &mut object,
        "temperature",
        req.sampling.temperature.map(Value::from),
    );
    insert_option(&mut object, "top_p", req.sampling.top_p.map(Value::from));
    insert_option(
        &mut object,
        "parallel_tool_calls",
        req.parallel_tool_calls.map(Value::Bool),
    );
    insert_option(
        &mut object,
        "metadata",
        req.openai_metadata().map(Value::Object),
    );
    if let Some(continuation) = &req.continuation {
        object.insert(
            "previous_response_id".to_owned(),
            Value::String(continuation.previous_response_id.as_str().to_owned()),
        );
        insert_option(&mut object, "store", continuation.store.map(Value::Bool));
    }
    if let Some(reasoning) = &req.reasoning {
        let native =
            client.is_some_and(|client| client.endpoint().protocol() == Protocol::Responses);
        object.insert(
            "reasoning".to_owned(),
            encode_reasoning(reasoning, native, cx)?,
        );
    }
    if let Some(format) = &req.output_format {
        let mut text = take_object(&mut object, "text");
        text.insert("format".to_owned(), encode_output_format(format, cx)?);
        object.insert("text".to_owned(), Value::Object(text));
    }
    if translated {
        translated_defaults(req, &mut object);
    }
    crate::translator::json_request("/v1/responses", req.stream, Value::Object(object))
}

fn decode_input_items(items: Vec<Value>) -> Vec<Message> {
    // Keep system items as messages so Responses can restore their position in input.
    let mut messages: Vec<Message> = Vec::new();
    for item in items {
        let DecodedItem(role, blocks, extensions) = decode_item(item);
        if matches!(role.value(), Some(Role::Assistant | Role::Tool))
            && let Some(last) = messages.last_mut()
            && last.role.value() == role.value()
        {
            last.content.extend(blocks);
            last.extensions.extend_from(extensions);
            continue;
        }
        messages.push(Message {
            protocol: Some(Protocol::Responses),
            role,
            content: blocks,
            extensions,
        });
    }
    messages
}

fn decode_instruction_content(value: Value) -> Vec<ContentBlock> {
    match value {
        Value::String(text) => vec![ContentBlock::text(text)],
        Value::Array(parts) => parts.into_iter().map(decode_content_part).collect(),
        other => vec![ContentBlock::native(Protocol::Responses, other, vec![])],
    }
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
enum ResponseItemKind {
    Message,
    AgentMessage,
    FunctionCall,
    CustomToolCall,
    ToolSearchCall,
    ToolSearchOutput,
    FunctionCallOutput,
    CustomToolCallOutput,
    Reasoning,
    WebSearchCall,
}

pub(crate) fn decode_item(value: Value) -> DecodedItem {
    let Value::Object(mut map) = value else {
        return DecodedItem(
            Role::Assistant.into(),
            vec![ContentBlock::native(Protocol::Responses, value, vec![])],
            Extensions::new(),
        );
    };
    let kind = wire::take_string(&mut map, "type").unwrap_or_else(|| "message".to_owned());
    match kind.parse::<ResponseItemKind>().ok() {
        Some(ResponseItemKind::Message) => {
            let role = match take_str(&mut map, "role") {
                Some(role) if role == "developer" => {
                    crate::EnumToken::with_text(Role::System, "developer")
                }
                Some(role) => role.into(),
                None => Role::User.into(),
            };
            let content = match map.remove("content") {
                Some(Value::String(text)) => vec![ContentBlock::text(text)],
                Some(Value::Array(parts)) => parts.into_iter().map(decode_content_part).collect(),
                _ => Vec::new(),
            };
            DecodedItem(role, content, wire::extra_fields(map))
        }
        Some(ResponseItemKind::AgentMessage) => {
            map.insert("type".to_owned(), Value::String(kind));
            let json = Value::Object(map);
            let fallback = wire::PlainAgentMessage::deserialize(&json)
                .map(|message| {
                    message
                        .content
                        .into_iter()
                        .map(|wire::AgentMessageText::InputText { text }| text)
                        .filter(|text| !text.trim().is_empty())
                        .map(ContentBlock::text)
                        .collect()
                })
                .unwrap_or_default();
            DecodedItem(
                Role::User.into(),
                vec![ContentBlock::native(Protocol::Responses, json, fallback)],
                Extensions::new(),
            )
        }
        Some(ResponseItemKind::FunctionCall | ResponseItemKind::CustomToolCall) => {
            let call_id = wire::take_string(&mut map, "call_id")
                .or_else(|| wire::take_string(&mut map, "id"))
                .filter(|id| !id.is_empty())
                .unwrap_or_else(|| synthesized_tool_call_id(0));
            let arguments = if kind == "custom_tool_call" {
                ToolArguments::text(wire::take_string(&mut map, "input").unwrap_or_default())
            } else {
                ToolArguments::json(wire::take_string(&mut map, "arguments").unwrap_or_default())
            };
            let name = wire::take_string(&mut map, "name").unwrap_or_default();
            DecodedItem(
                Role::Assistant.into(),
                vec![ContentBlock::ToolCall {
                    executor: crate::ToolExecutor::Client,
                    id: ToolCallId::new(call_id),
                    name,
                    arguments,
                    seal: None,
                    extensions: wire::extra_fields(map),
                }],
                Extensions::new(),
            )
        }
        Some(ResponseItemKind::ToolSearchCall) => {
            let call_id = wire::take_string(&mut map, "call_id")
                .or_else(|| wire::take_string(&mut map, "id"))
                .filter(|id| !id.is_empty())
                .unwrap_or_else(|| synthesized_tool_call_id(0));
            let arguments = match map.remove("arguments") {
                Some(Value::String(text)) => text,
                Some(Value::Null) | None => "{}".to_owned(),
                Some(value) => value.to_string(),
            };
            map.insert("type".to_owned(), Value::String(kind));
            DecodedItem(
                Role::Assistant.into(),
                vec![ContentBlock::ToolCall {
                    executor: crate::ToolExecutor::Client,
                    id: ToolCallId::new(call_id),
                    name: super::namespace::TOOL_SEARCH.to_owned(),
                    arguments: ToolArguments::json(arguments),
                    seal: None,
                    extensions: wire::extra_fields(map),
                }],
                Extensions::new(),
            )
        }
        Some(ResponseItemKind::ToolSearchOutput) => {
            let call_id = wire::take_string(&mut map, "call_id")
                .filter(|id| !id.is_empty())
                .unwrap_or_else(|| synthesized_tool_call_id(0));
            let declarations = match map.remove("tools") {
                Some(Value::Array(tools)) => Some(tools),
                Some(other) => {
                    map.insert("tools".to_owned(), other);
                    None
                }
                None => None,
            };
            map.insert("type".to_owned(), Value::String(kind));
            let mut extensions = wire::extra_fields(map);
            let discovered_tools =
                declarations.map(|tools| additional_tools::decode_tools(tools, &mut extensions));
            let text = search_found(discovered_tools.as_deref().unwrap_or_default());
            DecodedItem(
                Role::Tool.into(),
                vec![ContentBlock::ToolResult {
                    call_id: ToolCallId::new(call_id),
                    name: Some(super::namespace::TOOL_SEARCH.to_owned()),
                    content: vec![ContentBlock::text(text)],
                    discovered_tools,
                    is_error: false,
                    extensions,
                }],
                Extensions::new(),
            )
        }
        Some(ResponseItemKind::FunctionCallOutput | ResponseItemKind::CustomToolCallOutput) => {
            let call_id = wire::take_string(&mut map, "call_id")
                .filter(|id| !id.is_empty())
                .unwrap_or_else(|| synthesized_tool_call_id(0));
            if kind == "custom_tool_call_output" {
                map.insert("type".to_owned(), Value::String(kind));
            }
            let output = map.remove("output").unwrap_or(Value::Null);
            let content = match output {
                Value::String(text) => vec![ContentBlock::text(text)],
                Value::Array(parts) => parts.into_iter().map(decode_content_part).collect(),
                other => vec![ContentBlock::native(Protocol::Responses, other, vec![])],
            };
            DecodedItem(
                Role::Tool.into(),
                vec![ContentBlock::ToolResult {
                    call_id: ToolCallId::new(call_id),
                    name: wire::take_string(&mut map, "name"),
                    content,
                    is_error: wire::take_bool(&mut map, "is_error").unwrap_or(false),
                    discovered_tools: None,
                    extensions: wire::extra_fields(map),
                }],
                Extensions::new(),
            )
        }
        Some(ResponseItemKind::Reasoning) => {
            let summary = take_array(&mut map, "summary")
                .into_iter()
                .filter_map(|value| value.get("text").and_then(Value::as_str).map(str::to_owned))
                .collect();
            let text = take_array(&mut map, "content")
                .into_iter()
                .filter_map(|value| value.get("text").and_then(Value::as_str).map(str::to_owned))
                .collect::<String>();
            let encrypted = wire::take_string(&mut map, "encrypted_content");
            if let Some(foreign) = encrypted.as_deref().and_then(open_foreign_seal) {
                // A seal this adapter carried for another protocol: the block
                // goes back as that provider wrote it.
                return DecodedItem(
                    Role::Assistant.into(),
                    vec![ContentBlock::Reasoning {
                        text: foreign.text,
                        summary: Vec::new(),
                        seal: Some(Box::new(foreign.seal)),
                        redacted: foreign.redacted,
                        extensions: Extensions::new(),
                    }],
                    Extensions::new(),
                );
            }
            let seal = encrypted.map(|value| {
                let mut seal = ReasoningSeal::new(Protocol::Responses, value);
                seal.item_id = map.get("id").and_then(Value::as_str).map(str::to_owned);
                Box::new(seal)
            });
            DecodedItem(
                Role::Assistant.into(),
                vec![ContentBlock::Reasoning {
                    text,
                    summary,
                    seal,
                    redacted: false,
                    extensions: wire::extra_fields(map),
                }],
                Extensions::new(),
            )
        }
        Some(ResponseItemKind::WebSearchCall) => {
            let action = map.remove("action").unwrap_or(Value::Null);
            let query = action
                .get("query")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let results = action
                .get("sources")
                .and_then(Value::as_array)
                .map(|sources| {
                    sources
                        .iter()
                        .map(|source| SearchResult {
                            title: source
                                .get("title")
                                .and_then(Value::as_str)
                                .map(str::to_owned),
                            url: source.get("url").and_then(Value::as_str).map(str::to_owned),
                            text: None,
                            extensions: Extensions::new(),
                        })
                        .collect()
                })
                .unwrap_or_default();
            DecodedItem(
                Role::Assistant.into(),
                vec![ContentBlock::WebSearchResult {
                    query,
                    results,
                    extensions: wire::extra_fields(map),
                }],
                Extensions::new(),
            )
        }
        _ => {
            map.insert("type".to_owned(), Value::String(kind));
            let json = Value::Object(map);
            let role = match json["role"].as_str() {
                Some("developer") => crate::EnumToken::with_text(Role::System, "developer"),
                Some(role) => role.into(),
                None => Role::Assistant.into(),
            };
            DecodedItem(
                role,
                vec![ContentBlock::native(Protocol::Responses, json, vec![])],
                Extensions::new(),
            )
        }
    }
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
enum ContentPartKind {
    InputText,
    OutputText,
    Text,
    Refusal,
    InputImage,
    Image,
    InputFile,
    File,
    InputAudio,
    Audio,
}

pub(crate) fn decode_content_part(value: Value) -> ContentBlock {
    let Value::Object(mut map) = value else {
        return ContentBlock::native(Protocol::Responses, value, vec![]);
    };
    let kind = wire::take_string(&mut map, "type").unwrap_or_default();
    match kind.parse::<ContentPartKind>().ok() {
        Some(ContentPartKind::InputText | ContentPartKind::OutputText | ContentPartKind::Text) => {
            ContentBlock::Text {
                text: wire::take_string(&mut map, "text").unwrap_or_default(),
                extensions: wire::extra_fields(map),
            }
        }
        Some(ContentPartKind::Refusal) => ContentBlock::Refusal {
            text: wire::take_string(&mut map, "refusal")
                .or_else(|| wire::take_string(&mut map, "text"))
                .unwrap_or_default(),
            extensions: wire::extra_fields(map),
        },
        Some(ContentPartKind::InputImage | ContentPartKind::Image) => {
            let source = if let Some(id) = wire::take_string(&mut map, "file_id") {
                MediaSource::File {
                    file_id: id,
                    media_type: None,
                    owner: Some(Protocol::Responses),
                }
            } else {
                let url = wire::take_string(&mut map, "image_url")
                    .or_else(|| wire::take_string(&mut map, "url"))
                    .unwrap_or_default();
                decode_url_source(url)
            };
            let detail = match map.remove("detail") {
                Some(Value::String(detail)) => Some(crate::EnumToken::parse_text(detail)),
                Some(other) => {
                    map.insert("detail".to_owned(), other);
                    None
                }
                None => None,
            };
            let mut extensions = wire::extra_fields(map);
            if detail
                .as_ref()
                .is_some_and(|detail| detail.value().is_none())
            {
                extensions.insert_wire_object(
                    Protocol::Responses,
                    "input_image",
                    [("detail", Value::Null)],
                );
            }
            ContentBlock::Image {
                source,
                detail,
                extensions,
            }
        }
        Some(ContentPartKind::InputFile | ContentPartKind::File) => {
            let filename = wire::take_string(&mut map, "filename");
            let named = filename
                .as_deref()
                .and_then(crate::media::media_type_of_filename);
            let source = if let Some(id) = wire::take_string(&mut map, "file_id") {
                MediaSource::File {
                    file_id: id,
                    media_type: named.map(str::to_owned),
                    owner: Some(Protocol::Responses),
                }
            } else if let Some(data) = wire::take_string(&mut map, "file_data") {
                let (given, data) = match crate::media::decode_data_url(&data) {
                    Some((given, payload)) => (given.map(str::to_owned), payload.to_owned()),
                    None => (None, data),
                };
                MediaSource::Base64 {
                    media_type: given
                        .or_else(|| named.map(str::to_owned))
                        .or_else(|| crate::media::sniff_base64(&data).map(str::to_owned))
                        .unwrap_or_else(|| "application/octet-stream".to_owned()),
                    data: data.into(),
                }
            } else if let Some(url) = wire::take_string(&mut map, "file_url") {
                let named = named.or_else(|| crate::media::media_type_of_url(&url));
                crate::media::url_source(url, named.map(str::to_owned))
            } else {
                MediaSource::Base64 {
                    media_type: "application/octet-stream".to_owned(),
                    data: "".into(),
                }
            };
            ContentBlock::File {
                source,
                filename,
                extensions: wire::extra_fields(map),
            }
        }
        Some(ContentPartKind::InputAudio | ContentPartKind::Audio) => {
            let data = wire::take_string(&mut map, "data").unwrap_or_default();
            let format = take_str(&mut map, "format");
            ContentBlock::Audio {
                source: MediaSource::Base64 {
                    media_type: format!("audio/{}", format.as_deref().unwrap_or("wav")),
                    data: data.into(),
                },
                format: format.map(crate::EnumToken::parse_text),
                extensions: wire::extra_fields(map),
            }
        }
        _ => {
            map.insert("type".to_owned(), Value::String(kind));
            ContentBlock::native(Protocol::Responses, Value::Object(map), vec![])
        }
    }
}

fn decode_url_source(url: String) -> MediaSource {
    if let Some(rest) = url.strip_prefix("data:")
        && let Some((media_type, data)) = rest.split_once(";base64,")
    {
        return MediaSource::Base64 {
            media_type: if media_type.is_empty() {
                crate::media::sniff_base64(data)
                    .unwrap_or("image/*")
                    .to_owned()
            } else {
                media_type.to_owned()
            },
            data: data.into(),
        };
    }
    crate::media::url_source(url, None)
}

/// Whether items are encoded for an upstream request or a client response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ItemTarget {
    /// Input items sent to a Responses API.
    Request,
    /// Output items returned to a Responses client.
    Response,
}

pub(crate) fn encode_message_items(
    message: &Message,
    cx: &AdapterContext,
    target: ItemTarget,
) -> Result<Vec<Value>> {
    encode_message_items_with_scores(message, cx, target, None)
}

fn encode_input(messages: &[Message], input: &mut Vec<Value>, cx: &AdapterContext) -> Result<()> {
    let mut custom_calls = std::collections::HashSet::new();
    for message in messages {
        for mut item in encode_message_items(message, cx, ItemTarget::Request)? {
            if let Some(id) = item.get("call_id").and_then(Value::as_str) {
                match item["type"].as_str() {
                    Some("custom_tool_call") => {
                        custom_calls.insert(id.to_owned());
                    }
                    Some("function_call" | "tool_search_call") => {
                        custom_calls.remove(id);
                    }
                    Some("function_call_output") if custom_calls.contains(id) => {
                        item["type"] = json!("custom_tool_call_output");
                    }
                    _ => {}
                }
            }
            input.push(item);
        }
    }
    Ok(())
}

fn encode_message_items_with_scores(
    message: &Message,
    cx: &AdapterContext,
    target: ItemTarget,
    scores: Option<&std::collections::BTreeMap<usize, Vec<crate::TokenLogprob>>>,
) -> Result<Vec<Value>> {
    let mut items = Vec::new();
    let mut ordinary = Vec::new();
    let assistant = message.role.is(Role::Assistant);
    let flush =
        |items: &mut Vec<Value>, ordinary: &mut Vec<Value>, cx: &AdapterContext| -> Result<()> {
            if !ordinary.is_empty() {
                let role = match message.role.value() {
                    Some(Role::System) if message.role.text() == "developer" => "developer",
                    Some(role) => role.as_str(),
                    None => message.role.text(),
                };
                let mut value =
                    json!({"type":"message","role":role,"content":std::mem::take(ordinary)});
                if !message.extensions.is_empty() {
                    value = with_extra(value, &message.extensions, cx, "input.message")?;
                }
                items.push(value);
            }
            Ok(())
        };
    for (index, block) in message.content.iter().enumerate() {
        match block {
            ContentBlock::ToolCall { .. }
            | ContentBlock::Reasoning { .. }
            | ContentBlock::WebSearchResult { .. }
            | ContentBlock::Native { .. } => {
                flush(&mut items, &mut ordinary, cx)?;
                if let Some(item) =
                    encode_standalone_item(block, message.protocol, cx, target)?
                {
                    items.push(item);
                }
            }
            ContentBlock::ToolResult {
                call_id,
                content,
                is_error,
                discovered_tools,
                extensions,
                ..
            } => {
                flush(&mut items, &mut ordinary, cx)?;
                if *is_error {
                    cx.diagnose(
                        DiagnosticKind::Dropped,
                        Protocol::Responses,
                        "input.function_call_output.is_error",
                        "Responses tool outputs do not carry an is_error flag",
                    )?;
                }
                let kind = extensions
                    .wire_field(Protocol::Responses, "type")
                    .and_then(Value::as_str);
                let value = if kind == Some("tool_search_output") || discovered_tools.is_some() {
                    let mut value = json!({"type":"tool_search_output","call_id":call_id.as_str()});
                    if let Some(tools) = discovered_tools {
                        let encoded = additional_tools::encode_declarations(
                            tools,
                            extensions,
                            additional_tools::TOOL_NAMESPACES,
                            cx,
                        )?;
                        value["tools"] = Value::Array(encoded);
                    }
                    value
                } else {
                    let output = if let [ContentBlock::Text { text, .. }] = content.as_slice() {
                        Value::String(text.clone())
                    } else {
                        Value::Array(encode_content_parts(content, message.protocol, cx)?)
                    };
                    let kind = if kind == Some("custom_tool_call_output") {
                        "custom_tool_call_output"
                    } else {
                        "function_call_output"
                    };
                    json!({"type":kind,"call_id":call_id.as_str(),"output":output})
                };
                items.push(with_extra(
                    value,
                    extensions,
                    cx,
                    "input.function_call_output",
                )?);
            }
            _ => {
                if let Some(mut part) =
                    encode_content_part(block, message.protocol, cx, assistant)?
                {
                    if let Some(tokens) = scores.and_then(|scores| scores.get(&index))
                        && part["type"] == "output_text"
                    {
                        part["logprobs"] = json!(tokens);
                    }
                    ordinary.push(part);
                }
            }
        }
    }
    flush(&mut items, &mut ordinary, cx)?;
    Ok(items)
}

fn encode_content_parts(
    blocks: &[ContentBlock],
    source: Option<Protocol>,
    cx: &AdapterContext,
) -> Result<Vec<Value>> {
    let mut output = Vec::new();
    for block in blocks {
        if let Some(part) = encode_content_part(block, source, cx, false)? {
            output.push(part);
        }
    }
    Ok(output)
}

fn encode_text_part(
    text: &str,
    extensions: &Extensions,
    cx: &AdapterContext,
    assistant: bool,
) -> Result<Value> {
    let kind = if assistant {
        "output_text"
    } else {
        "input_text"
    };
    let mut part = with_extra(
        json!({"type":kind,"text":text}),
        extensions,
        cx,
        "content.text",
    )?;
    drop_offsetless_citations(&mut part, cx)?;
    Ok(part)
}

fn encode_content_part(
    block: &ContentBlock,
    source_protocol: Option<Protocol>,
    cx: &AdapterContext,
    assistant: bool,
) -> Result<Option<Value>> {
    match block {
        ContentBlock::Json { value, extensions } => {
            encode_text_part(&value.to_string(), extensions, cx, assistant).map(Some)
        }
        ContentBlock::Text { text, extensions } => {
            encode_text_part(text, extensions, cx, assistant).map(Some)
        }
        ContentBlock::Refusal { text, extensions } => Ok(Some(with_extra(
            json!({"type":"refusal","refusal":text}),
            extensions,
            cx,
            "content.refusal",
        )?)),
        ContentBlock::Image {
            source,
            detail,
            extensions,
        } => {
            let mut value = json!({"type":"input_image"});
            match source {
                MediaSource::Url { url, .. } => value["image_url"] = Value::String(url.clone()),
                MediaSource::Base64 { data, .. } => {
                    let media_type = crate::media::effective_media_type(source)
                        .unwrap_or_else(|| "image/png".to_owned());
                    value["image_url"] = Value::String(format!("data:{media_type};base64,{data}"));
                }
                MediaSource::File { file_id, .. } => {
                    value["file_id"] = Value::String(file_id.clone());
                }
                MediaSource::Blob(blob) => {
                    let Some(uri) = blob.uri.as_deref() else {
                        return Err(Error::InvalidRequest {
                            protocol: Some(Protocol::Responses),
                            message: "blob image reference must be hydrated or carry a URI before encoding"
                                .to_owned(),
                        });
                    };
                    value["image_url"] = Value::String(uri.to_owned());
                }
            }
            // Strict Responses servers require `detail`; `auto` is the default.
            if let Some(detail) = detail {
                if let Some(value_detail) = detail.value() {
                    value["detail"] = json!(value_detail.as_str());
                } else if source_protocol == Some(Protocol::Responses) {
                    value["detail"] = json!(detail.text());
                } else {
                    value["detail"] = json!(crate::ImageDetail::Auto.as_str());
                }
            } else if extensions.wire_field(Protocol::Responses, "detail").is_none() {
                value["detail"] = json!(crate::ImageDetail::Auto.as_str());
            }
            Ok(Some(with_extra(value, extensions, cx, "content.image")?))
        }
        ContentBlock::File {
            source,
            filename,
            extensions,
        } => {
            let media_type = crate::media::effective_media_type(source);
            if crate::media::is_video(media_type.as_deref()) {
                cx.diagnose(
                    DiagnosticKind::Fallback,
                    Protocol::Responses,
                    "content.file",
                    "Responses cannot carry video; a note replaced it",
                )?;
                return Ok(Some(json!({
                    "type": if assistant { "output_text" } else { "input_text" },
                    "text": crate::media::omitted_file_note(
                        filename.as_deref(),
                        media_type.as_deref(),
                        Protocol::Responses,
                    ),
                })));
            }
            let mut value = json!({"type":"input_file"});
            match source {
                MediaSource::Url { url, .. } => value["file_url"] = Value::String(url.clone()),
                MediaSource::Base64 { data, .. } => {
                    // `file_data` is a data URL, not bare base64.
                    value["file_data"] = Value::String(crate::media::ensure_base64_data_url(
                        media_type.as_deref().unwrap_or("application/octet-stream"),
                        data,
                    ));
                }
                MediaSource::File { file_id, .. } => {
                    value["file_id"] = Value::String(file_id.clone());
                }
                MediaSource::Blob(blob) => {
                    let Some(uri) = blob.uri.as_deref() else {
                        return Err(Error::InvalidRequest {
                            protocol: Some(Protocol::Responses),
                            message: "blob file reference must be hydrated or carry a URI before encoding"
                                .to_owned(),
                        });
                    };
                    value["file_url"] = Value::String(uri.to_owned());
                }
            }
            if let Some(filename) = filename {
                value["filename"] = Value::String(filename.clone());
            }
            Ok(Some(with_extra(value, extensions, cx, "content.file")?))
        }
        ContentBlock::Audio {
            source, extensions, ..
        } => {
            let MediaSource::Base64 { media_type, data } = source else {
                cx.diagnose(
                    DiagnosticKind::Dropped,
                    Protocol::Responses,
                    "content.audio",
                    "only inline Responses audio can be encoded",
                )?;
                return Ok(None);
            };
            let format = media_type.split('/').next_back().unwrap_or("wav");
            Ok(Some(with_extra(
                json!({"type":"input_audio","data":data,"format":format}),
                extensions,
                cx,
                "content.audio",
            )?))
        }
        ContentBlock::Native { protocol, json, .. } if *protocol == Protocol::Responses => {
            Ok(Some(json.clone()))
        }
        ContentBlock::Native { .. } => {
            cx.diagnose(
                DiagnosticKind::Dropped,
                Protocol::Responses,
                "content.native",
                "native content belongs to another protocol",
            )?;
            Ok(None)
        }
        _ => Ok(None),
    }
}

/// Returns the Responses item kind a tool call is encoded as.
pub(super) fn call_kind(arguments: &ToolArguments, extensions: &Extensions) -> ToolCallKind {
    if arguments.is_text() {
        return ToolCallKind::Custom;
    }
    match extensions
        .wire_field(Protocol::Responses, "type")
        .and_then(Value::as_str)
        .and_then(|value| value.parse::<ToolCallKind>().ok())
    {
        Some(ToolCallKind::Search) => ToolCallKind::Search,
        _ => ToolCallKind::Function,
    }
}

/// Returns the arguments a done function call reports: `{}` for none.
pub(crate) fn whole_arguments(arguments: &str) -> &str {
    if arguments.trim().is_empty() {
        "{}"
    } else {
        arguments
    }
}

/// Returns `tool_search_call` arguments as the JSON object Responses sends.
fn search_arguments(arguments: &str) -> Value {
    serde_json::from_str(whole_arguments(arguments))
        .unwrap_or_else(|_| Value::String(arguments.to_owned()))
}

fn encode_tool_call(
    id: &ToolCallId,
    name: &str,
    arguments: &ToolArguments,
    extensions: &Extensions,
    cx: &AdapterContext,
) -> Result<Option<Value>> {
    let value = tool_call_item(
        call_kind(arguments, extensions),
        id.as_str(),
        name,
        Some(arguments.as_str()),
    );
    Ok(Some(with_extra(
        value,
        extensions,
        cx,
        "output.function_call",
    )?))
}

/// Builds a tool item with completed arguments, or empty arguments at stream start.
pub(super) fn tool_call_item(
    kind: ToolCallKind,
    call_id: &str,
    name: &str,
    arguments: Option<&str>,
) -> Value {
    match kind {
        ToolCallKind::Custom => {
            json!({"type":kind,"call_id":call_id,"name":name,"input":arguments.unwrap_or_default()})
        }
        ToolCallKind::Search => {
            json!({"type":kind,"call_id":call_id,"execution":"client","arguments":arguments.map_or_else(|| json!({}), search_arguments)})
        }
        ToolCallKind::Function => {
            json!({"type":kind,"call_id":call_id,"name":name,"arguments":arguments.map_or("", whole_arguments)})
        }
    }
}

fn summary_parts(summary: &[String]) -> Vec<Value> {
    summary
        .iter()
        .map(|text| json!({"type":"summary_text","text":text}))
        .collect()
}

pub(super) fn reasoning_output_item(
    summary: &[String],
    text: &str,
    native: bool,
    seal: Option<&ReasoningSeal>,
    redacted: bool,
) -> Value {
    let mut value = json!({"type":"reasoning","summary":summary_parts(summary)});
    if native && !text.is_empty() {
        value["content"] = json!([{"type":"reasoning_text","text":text}]);
    }
    if let Some(seal) = seal {
        value["encrypted_content"] = Value::String(if seal.protocol == Protocol::Responses {
            seal.value.clone()
        } else {
            wrap_foreign_seal(seal, text, redacted)
        });
    }
    value
}

fn encode_reasoning_item(
    block: &ContentBlock,
    source: Option<Protocol>,
    cx: &AdapterContext,
    target: ItemTarget,
) -> Result<Option<Value>> {
    let ContentBlock::Reasoning {
        text,
        summary,
        seal,
        redacted,
        extensions,
    } = block
    else {
        return Ok(None);
    };
    let own_seal = seal
        .as_ref()
        .filter(|seal| seal.protocol == Protocol::Responses);
    let foreign_seal = seal
        .as_ref()
        .filter(|seal| seal.protocol != Protocol::Responses);
    let native = source == Some(Protocol::Responses) || own_seal.is_some();
    if target == ItemTarget::Request {
        // A Responses API reads back only its own sealed reasoning: text it
        // did not seal, or another provider's seal, would be refused.
        let has_id = extensions.wire_field(Protocol::Responses, "id").is_some();
        if own_seal.is_none() && !has_id {
            cx.diagnose(
                DiagnosticKind::Dropped,
                Protocol::Responses,
                "input.reasoning",
                if foreign_seal.is_some() {
                    "reasoning seal belongs to another protocol"
                } else {
                    "unsealed reasoning cannot be replayed to a Responses API"
                },
            )?;
            return Ok(None);
        }
        let summary = if own_seal.is_some()
            && summary.is_empty()
            && !text.is_empty()
            && source != Some(Protocol::Responses)
        {
            // A Messages client replays the displayed reasoning as thinking text.
            summary_parts(std::slice::from_ref(text))
        } else {
            summary_parts(summary)
        };
        let mut value = json!({"type":"reasoning","summary":summary});
        if let Some(seal) = own_seal {
            value["encrypted_content"] = Value::String(seal.value.clone());
            if !has_id && let Some(id) = &seal.item_id {
                value["id"] = Value::String(id.clone());
            }
        }
        let mut extensions = extensions.clone();
        extensions.remove_wire_field(Protocol::Responses, "content");
        return Ok(Some(with_extra(
            value,
            &extensions,
            cx,
            "input.reasoning",
        )?));
    }
    // Another provider's thinking is shown as the item's summary, which
    // is what a Responses client displays.
    let summary = if native || text.is_empty() {
        summary.as_slice()
    } else {
        std::slice::from_ref(text)
    };
    let value = reasoning_output_item(summary, text, native, seal.as_deref(), *redacted);
    Ok(Some(with_extra(value, extensions, cx, "output.reasoning")?))
}

pub(crate) fn encode_standalone_item(
    block: &ContentBlock,
    source: Option<Protocol>,
    cx: &AdapterContext,
    target: ItemTarget,
) -> Result<Option<Value>> {
    match block {
        ContentBlock::ToolCall { .. }
            if block.tool_executor() == Some(crate::ToolExecutor::Provider) =>
        {
            Ok(None)
        }
        ContentBlock::ToolCall {
            id,
            name,
            arguments,
            seal,
            extensions,
            ..
        } => {
            if seal.is_some() {
                cx.diagnose(
                    DiagnosticKind::Dropped,
                    Protocol::Responses,
                    "input.function_call.seal",
                    "tool-call reasoning seal cannot be represented on Responses function calls",
                )?;
            }
            encode_tool_call(id, name, arguments, extensions, cx)
        }
        ContentBlock::Reasoning { .. } => encode_reasoning_item(block, source, cx, target),
        ContentBlock::WebSearchResult {
            query,
            results,
            extensions,
        } => {
            let sources = results
                .iter()
                .map(|result| json!({"type":"url","title":result.title,"url":result.url}))
                .collect::<Vec<_>>();
            let queries = query.iter().collect::<Vec<_>>();
            Ok(Some(with_extra(
                json!({"type":"web_search_call","status":"completed","action":{"type":"search","query":query,"queries":queries,"sources":sources}}),
                extensions,
                cx,
                "output.web_search_call",
            )?))
        }
        ContentBlock::Native { protocol, json, .. } if *protocol == Protocol::Responses => {
            Ok(Some(json.clone()))
        }
        ContentBlock::Native { .. } => {
            cx.diagnose(
                DiagnosticKind::Dropped,
                Protocol::Responses,
                "output.native",
                "native item belongs to another protocol",
            )?;
            Ok(None)
        }
        _ => Ok(None),
    }
}

/// Prefix of `encrypted_content` carrying another protocol's reasoning seal.
const FOREIGN_SEAL: &str = "mpx-seal1:";

/// Another provider's reasoning, carried through a Responses client.
pub(crate) struct ForeignSeal {
    pub(crate) seal: ReasoningSeal,
    pub(crate) text: String,
    pub(crate) redacted: bool,
}

/// Wraps another protocol's seal, with the text it signs, as opaque
/// `encrypted_content`, which a Responses client such as Codex keeps and
/// sends back even with `store: false`.
pub(crate) fn wrap_foreign_seal(seal: &ReasoningSeal, text: &str, redacted: bool) -> String {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    let payload = json!({"seal":seal,"text":text,"redacted":redacted});
    format!("{FOREIGN_SEAL}{}", STANDARD.encode(payload.to_string()))
}

/// Opens a seal written by [`wrap_foreign_seal`].
pub(crate) fn open_foreign_seal(encrypted: &str) -> Option<ForeignSeal> {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    let bytes = STANDARD
        .decode(encrypted.strip_prefix(FOREIGN_SEAL)?)
        .ok()?;
    let mut payload: Map<String, Value> = serde_json::from_slice(&bytes).ok()?;
    Some(ForeignSeal {
        seal: serde_json::from_value(payload.remove("seal")?).ok()?,
        text: wire::take_string(&mut payload, "text").unwrap_or_default(),
        redacted: wire::take_bool(&mut payload, "redacted").unwrap_or(false),
    })
}

/// Describes the tools a client tool search found, for another protocol.
fn search_found(tools: &[Tool]) -> String {
    let names: Vec<_> = tools
        .iter()
        .filter_map(|tool| {
            Some(super::namespace::qualify_name(
                tool.namespace(),
                tool.name()?,
            ))
        })
        .collect();
    if names.is_empty() {
        "No tools matched the search.".to_owned()
    } else {
        format!(
            "These tools are now available to call: {}",
            names.join(", ")
        )
    }
}

pub(super) fn decode_tool(value: Value) -> Tool {
    let Value::Object(mut map) = value else {
        return Tool::Hosted {
            protocol: Protocol::Responses,
            json: value,
            extensions: Extensions::new(),
        };
    };
    match map.get("type").and_then(Value::as_str) {
        Some("function") => {
            map.remove("type");
            Tool::Function {
                name: wire::take_string(&mut map, "name").unwrap_or_default(),
                description: wire::take_string(&mut map, "description"),
                parameters: map.remove("parameters").unwrap_or_else(|| json!({})),
                strict: wire::take_bool(&mut map, "strict"),
                defer_loading: wire::take_bool(&mut map, "defer_loading"),
                metadata: None,
                extensions: wire::extra_fields(map),
            }
        }
        Some("custom") => {
            map.remove("type");
            Tool::Custom {
                name: wire::take_string(&mut map, "name").unwrap_or_default(),
                description: wire::take_string(&mut map, "description"),
                format: map.remove("format"),
                extensions: wire::extra_fields(map),
            }
        }
        _ => Tool::Hosted {
            protocol: Protocol::Responses,
            json: Value::Object(map),
            extensions: Extensions::new(),
        },
    }
}

pub(super) fn encode_tool(tool: &Tool, cx: &AdapterContext) -> Result<Option<Value>> {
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
            let mut value = json!({"type":"function","name":name,"parameters":parameters});
            if let Some(description) = description {
                value["description"] = Value::String(description.clone());
            }
            // Left out, some Responses backends hold the schema to strict
            // mode's rules, so strict is always said.
            value["strict"] = Value::Bool(strict.unwrap_or(false));
            if let Some(defer_loading) = defer_loading {
                value["defer_loading"] = Value::Bool(*defer_loading);
            }
            Ok(Some(with_extra(value, extensions, cx, "tools.function")?))
        }
        Tool::Custom {
            name,
            description,
            format,
            extensions,
        } => {
            let mut value = json!({"type":"custom","name":name});
            if let Some(description) = description {
                value["description"] = Value::String(description.clone());
            }
            if let Some(format) = format {
                value["format"] = format.clone();
            }
            Ok(Some(with_extra(value, extensions, cx, "tools.custom")?))
        }
        Tool::Hosted { protocol, json, .. } if *protocol == Protocol::Responses => {
            Ok(Some(json.clone()))
        }
        Tool::Hosted { .. } => {
            cx.diagnose(
                DiagnosticKind::Dropped,
                Protocol::Responses,
                "tools.hosted",
                "hosted tool belongs to another protocol",
            )?;
            Ok(None)
        }
    }
}

fn decode_tool_choice(value: Value) -> crate::EnumToken<ToolChoice> {
    if let Value::String(text) = value {
        let value = match text.as_str() {
            "auto" => Some(ToolChoice::Auto),
            "none" => Some(ToolChoice::None),
            "required" => Some(ToolChoice::Required),
            _ => None,
        };
        return crate::EnumToken::from_parsed(value, text);
    }
    let text = value.get("type").and_then(Value::as_str).map(str::to_owned);
    let choice = match &value {
        Value::Object(fields) if text.as_deref() == Some("custom") && fields.len() == 2 => fields
            .get("name")
            .and_then(Value::as_str)
            .map(|name| ToolChoice::NamedCustom(name.to_owned())),
        Value::Object(fields)
            if !fields.contains_key("namespace")
                && (!fields.contains_key("type") || text.as_deref() == Some("function")) =>
        {
            fields
                .get("name")
                .and_then(Value::as_str)
                .map(|name| ToolChoice::Named(name.to_owned()))
        }
        _ => None,
    }
    .unwrap_or(ToolChoice::Native {
        protocol: Protocol::Responses,
        json: value,
    });
    match text {
        Some(text) => crate::EnumToken::with_text(choice, text),
        None => choice.into(),
    }
}

fn encode_tool_choice<'a>(
    choice: &ToolChoice,
    declared: impl Iterator<Item = &'a Value>,
    cx: &AdapterContext,
) -> Result<Value> {
    match choice {
        ToolChoice::Auto => Ok(Value::String("auto".to_owned())),
        ToolChoice::None => Ok(Value::String("none".to_owned())),
        ToolChoice::Required => Ok(Value::String("required".to_owned())),
        ToolChoice::Named(name) => Ok(json!({"type":"function","name":name})),
        ToolChoice::NamedCustom(name) => Ok(json!({"type":"custom","name":name})),
        ToolChoice::AllowedFunctions { names, required } => {
            let tools: Vec<_> = declared
                .filter_map(|tool| {
                    let name = tool["name"].as_str()?;
                    (tool["type"] == "function" && names.iter().any(|allowed| allowed == name))
                        .then(|| json!({"type":"function","name":name}))
                })
                .collect();
            if tools.is_empty() {
                Ok(json!("none"))
            } else {
                Ok(
                    json!({"type":"allowed_tools","mode":if *required {"required"} else {"auto"},"tools":tools}),
                )
            }
        }
        ToolChoice::Native { protocol, json } if *protocol == Protocol::Responses => {
            Ok(json.clone())
        }
        ToolChoice::Native { .. } => {
            cx.diagnose(
                DiagnosticKind::Dropped,
                Protocol::Responses,
                "tool_choice",
                "native tool choice belongs to another protocol",
            )?;
            Ok(Value::String("auto".to_owned()))
        }
    }
}

fn decode_reasoning(value: Value) -> Option<ReasoningParams> {
    let Value::Object(mut map) = value else {
        return None;
    };
    Some(ReasoningParams {
        effort: take_str(&mut map, "effort")
            .as_deref()
            .map(parse_provider_effort),
        budget: None,
        summary: take_str(&mut map, "summary")
            .as_deref()
            .map(parse_provider_summary),
        extensions: wire::extra_fields(map),
    })
}

/// Encodes `reasoning`.
///
/// Native requests keep unknown labels. Translated requests use the levels
/// accepted by the destination.
fn encode_reasoning(
    reasoning: &ReasoningParams,
    native: bool,
    cx: &AdapterContext,
) -> Result<Value> {
    let mut map = reasoning
        .extensions
        .wire(Protocol::Responses)
        .cloned()
        .unwrap_or_default();
    let responses_ns = Extensions::wire_namespace(Protocol::Responses);
    let messages_ns = Extensions::wire_namespace(Protocol::Messages);
    let has_foreign = reasoning.extensions.iter().any(|(ns, fields)| {
        ns.starts_with(crate::WIRE_NAMESPACE_PREFIX)
            && ns != responses_ns
            && fields.iter().any(|(key, value)| {
                ns != messages_ns
                    || !crate::anthropic_messages::is_translated_thinking_field(key, value)
            })
    });
    if has_foreign {
        cx.diagnose(
            DiagnosticKind::Dropped,
            Protocol::Responses,
            "reasoning",
            "reasoning extension belongs to another protocol",
        )?;
    }
    let effort = wire_effort(reasoning, native, cx.retry_effort_as_is);
    if let Some(label) = &reasoning.effort
        && effort.is_none()
    {
        cx.diagnose(
            DiagnosticKind::Dropped,
            Protocol::Responses,
            "reasoning.effort",
            format!("extra effort `{}` was omitted", label.text()),
        )?;
    }
    if let Some(effort) = effort {
        map.insert(
            "effort".to_owned(),
            json!(crate::reasoning::provider_effort_text(&effort)),
        );
    }
    if let Some(summary) = &reasoning.summary {
        // Responses has no hidden mode: hiding is leaving the summary out.
        let summary = match (native, summary.value()) {
            (_, None) => Some(summary.text()),
            (true, Some(value))
            | (
                _,
                Some(
                    value @ (ReasoningSummary::Auto
                    | ReasoningSummary::Concise
                    | ReasoningSummary::Detailed),
                ),
            ) => Some(value.as_ref()),
            (_, Some(ReasoningSummary::None)) => None,
            _ => Some("auto"),
        };
        if let Some(summary) = summary {
            map.insert("summary".to_owned(), json!(summary));
        } else {
            map.remove("summary");
        }
    }
    Ok(Value::Object(map))
}

fn wire_effort(
    reasoning: &ReasoningParams,
    native: bool,
    retry_as_is: bool,
) -> Option<crate::EnumToken<ReasoningEffort>> {
    let effort = reasoning.effort.as_ref()?;
    if native || retry_as_is {
        return Some(effort.clone());
    }
    match effort.value()? {
        ReasoningEffort::Max => Some(ReasoningEffort::XHigh.into()),
        _ => Some(effort.clone()),
    }
}

const EFFORTS: [ReasoningEffort; 7] = [
    ReasoningEffort::Off,
    ReasoningEffort::Minimal,
    ReasoningEffort::Low,
    ReasoningEffort::Medium,
    ReasoningEffort::High,
    ReasoningEffort::XHigh,
    ReasoningEffort::Max,
];

#[derive(Debug, Clone, Copy)]
struct SupportedEfforts([bool; EFFORTS.len()]);

impl SupportedEfforts {
    fn replacement(self, effort: ReasoningEffort) -> Option<ReasoningEffort> {
        let index = EFFORTS.iter().position(|candidate| *candidate == effort)?;
        if self.0[index] {
            return None;
        }
        EFFORTS
            .into_iter()
            .zip(self.0)
            .find_map(|(effort, allowed)| allowed.then_some(effort))
    }
}

impl ResponsesAdapter {
    fn repair_rejection(
        &self,
        request: &mut http::Request<ModelRequest>,
        error: &ApiError,
        upstream: Option<&UpstreamScope>,
    ) -> bool {
        let Some(allowed) =
            request_wire_effort(request).and_then(|rejected| supported_efforts(error, rejected))
        else {
            return false;
        };
        if let Some(upstream) = upstream {
            let key = (upstream.clone(), request.body().model.clone());
            self.reasoning_efforts.insert(key, allowed, Instant::now());
        }
        repair_effort(request, allowed, RepairSource::Rejection)
    }
}

fn request_wire_effort(request: &http::Request<ModelRequest>) -> Option<ReasoningEffort> {
    wire_effort(
        request.body().reasoning.as_ref()?,
        responses_source(request),
        request
            .context()
            .is_some_and(RequestContext::retry_effort_as_is),
    )?
    .into_value()
}

fn responses_source(request: &http::Request<ModelRequest>) -> bool {
    request
        .context()
        .and_then(RequestContext::endpoint)
        .is_some_and(|endpoint| endpoint.protocol() == Protocol::Responses)
}

enum RepairSource {
    Cache,
    Rejection,
}

fn repair_effort(
    request: &mut http::Request<ModelRequest>,
    allowed: SupportedEfforts,
    source: RepairSource,
) -> bool {
    let native = responses_source(request);
    let Some(rejected) = request_wire_effort(request) else {
        return false;
    };
    let Some(replacement) = allowed.replacement(rejected) else {
        return false;
    };
    let rejected_label = provider_effort_label(&rejected);
    let replacement_label = provider_effort_label(&replacement);
    let message = match source {
        RepairSource::Cache => format!(
            "upstream previously reported effort `{rejected_label}` as unsupported, using `{replacement_label}`"
        ),
        RepairSource::Rejection => {
            format!(
                "upstream rejected effort `{rejected_label}`; retrying at `{replacement_label}`"
            )
        }
    };
    let preserve_visibility = !native && rejected == ReasoningEffort::Off;
    let retry_as_is = replacement == ReasoningEffort::Max && !native;
    PromptBoundary::edit_request(request.body_mut(), |request| {
        let reasoning = request
            .reasoning
            .as_mut()
            .expect("wire effort has reasoning");
        if preserve_visibility && reasoning.summary.is_none() {
            // Preserve the client's original visibility on the repaired turn.
            reasoning.summary = Some(ReasoningSummary::None.into());
        }
        reasoning.effort = Some(replacement.into());
    });
    if retry_as_is {
        // The provider explicitly advertised max, so retry it verbatim.
        request.context_mut().retry_effort_as_is = true;
    }
    request.context_mut().diagnostics().push(
        Diagnostic::builder()
            .stage(DiagnosticStage::UpstreamRequestEncode)
            .kind(DiagnosticKind::Approximated)
            .protocol(Protocol::Responses)
            .path("reasoning.effort")
            .message(message)
            .build(),
    );
    true
}

fn supported_efforts(error: &ApiError, rejected: ReasoningEffort) -> Option<SupportedEfforts> {
    if error.kind != ApiErrorKind::InvalidRequest || !EFFORTS.contains(&rejected) {
        return None;
    }
    let effort_param = match error.param.as_deref() {
        Some("reasoning.effort" | "reasoning_effort") => true,
        None | Some("None" | "null") => false,
        Some(_) => return None,
    };
    let message = error.message.to_ascii_lowercase();
    let (refusal, choices) = message
        .split_once("supported values are:")
        .or_else(|| message.split_once("expected one of"))?;
    // Some OpenAI Responses errors report a placeholder param and identify
    // the refused value in the message, followed by the allowed values.
    if refusal.trim_start().starts_with("unsupported value:")
        && refusal.contains("is not supported with the")
    {
        if refusal.split(['\'', '"', '`']).nth(1) != Some(provider_effort_label(&rejected)) {
            return None;
        }
    } else if !effort_param {
        return None;
    }
    let choices = choices.split(['.', '\n', ';', ']']).next()?;
    let mut allowed = [false; EFFORTS.len()];
    for word in choices.split(|ch: char| {
        ch.is_ascii_whitespace() || matches!(ch, '[' | ',' | '\'' | '"' | '`' | ':' | '|')
    }) {
        if !matches!(word, "" | "and" | "or") {
            allowed[EFFORTS
                .iter()
                .position(|effort| provider_effort_label(effort) == word)?] = true;
        }
    }
    let allowed = SupportedEfforts(allowed);
    allowed.replacement(rejected).map(|_| allowed)
}

fn decode_text(value: Value) -> (Option<OutputFormat>, Map<String, Value>) {
    let Value::Object(mut map) = value else {
        return (None, Map::new());
    };
    let format = map
        .remove("format")
        .and_then(|value| crate::tool::decode_flat_output_format(Protocol::Responses, value));
    (format, map)
}

fn encode_output_format(format: &OutputFormat, cx: &AdapterContext) -> Result<Value> {
    let mut map = format
        .extensions
        .wire_fields_for(Protocol::Responses, cx, "text.format.extra")?;
    map.insert("type".to_owned(), json!(format.kind.text()));
    if let Some(schema) = &format.schema {
        map.insert("schema".to_owned(), schema.clone());
    }
    if let Some(name) = &format.name {
        map.insert("name".to_owned(), Value::String(name.clone()));
    } else if format.kind.value() == Some(&crate::OutputFormatKind::JsonSchema)
        && !map.contains_key("name")
    {
        map.insert("name".to_owned(), Value::String("response".to_owned()));
    }
    if let Some(strict) = format.strict {
        map.insert("strict".to_owned(), Value::Bool(strict));
    }
    Ok(Value::Object(map))
}

const CACHE_WRITE_LIFETIMES: [(&str, u64); 2] =
    [("ttl_30m_tokens", 1800), ("ttl_12h_tokens", 43200)];

pub(crate) fn decode_usage(mut usage: ResponsesUsage) -> Usage {
    let cached = usage
        .input_tokens_details
        .as_ref()
        .and_then(|details| details.cached_tokens);
    let reasoning = usage
        .output_tokens_details
        .as_ref()
        .and_then(|details| details.reasoning_tokens);
    let cache_writes = usage
        .input_tokens_details
        .as_mut()
        .map_or_else(Vec::new, |details| decode_cache_writes(&mut details.extra));
    let written = crate::usage::cache_write_tokens(&cache_writes);
    let mut extra = usage.extra;
    if let Some(details) = usage.input_tokens_details
        && !details.extra.is_empty()
    {
        extra.insert(
            "input_tokens_details".to_owned(),
            Value::Object(details.extra),
        );
    }
    if let Some(details) = usage.output_tokens_details
        && !details.extra.is_empty()
    {
        extra.insert(
            "output_tokens_details".to_owned(),
            Value::Object(details.extra),
        );
    }
    Usage {
        input_tokens: usage.input_tokens.map(|count| {
            count
                .saturating_sub(cached.unwrap_or(0))
                .saturating_sub(written)
        }),
        output_tokens: usage.output_tokens,
        cached_input_tokens: cached,
        cache_writes,
        reasoning_tokens: reasoning,
        granular: Vec::new(),
        extensions: wire::extra_fields(extra),
    }
}

fn decode_cache_writes(fields: &mut Map<String, Value>) -> Vec<CacheWrite> {
    let total = crate::json::take_opt_u64(fields, "cache_write_tokens");
    crate::usage::take_cache_writes(
        total,
        fields,
        "cache_write_tokens_details",
        &CACHE_WRITE_LIFETIMES,
    )
}

pub(crate) fn encode_usage(usage: &Usage) -> Value {
    let mut map = usage
        .extensions
        .wire(Protocol::Responses)
        .cloned()
        .unwrap_or_default();
    // Responses counts every prompt token in input_tokens, cache reads and
    // writes included, and reasoning within output_tokens.
    for (key, count) in [
        ("input_tokens", usage.wire_prompt_tokens()),
        ("output_tokens", usage.output_tokens),
        ("total_tokens", usage.wire_total_tokens()),
    ] {
        if let Some(count) = count {
            map.insert(key.to_owned(), json!(count));
        }
    }
    // An unreported count is left out rather than reported as zero.
    for (details, field, count) in [
        (
            "input_tokens_details",
            "cached_tokens",
            usage.cached_input_tokens,
        ),
        (
            "output_tokens_details",
            "reasoning_tokens",
            usage.reasoning_tokens,
        ),
    ] {
        let mut object = take_object(&mut map, details);
        if let Some(count) = count {
            object.insert(field.to_owned(), json!(count));
        }
        if details == "input_tokens_details"
            && let Some(total) = usage.reported_cache_writes()
        {
            object.insert("cache_write_tokens".to_owned(), json!(total));
            let mut breakdown = take_object(&mut object, "cache_write_tokens_details");
            if usage
                .cache_writes
                .iter()
                .all(|write| matches!(write.lifetime_seconds, Some(1800 | 43200)))
            {
                for (field, seconds) in CACHE_WRITE_LIFETIMES {
                    let count = usage
                        .cache_writes
                        .iter()
                        .filter(|write| write.lifetime_seconds == Some(seconds))
                        .map(|write| write.tokens)
                        .fold(0, u64::saturating_add);
                    breakdown.insert(field.to_owned(), json!(count));
                }
            }
            if !breakdown.is_empty() {
                object.insert(
                    "cache_write_tokens_details".to_owned(),
                    Value::Object(breakdown),
                );
            }
        }
        if !object.is_empty() {
            map.insert(details.to_owned(), Value::Object(object));
        }
    }
    Value::Object(map)
}

pub(crate) fn response_object(
    response: &ModelResponse,
    client: &ClientContext,
    cx: &AdapterContext,
) -> Result<Map<String, Value>> {
    let mut object = response_header(response, client.responses_echo(), cx)?;
    let message = Message {
        protocol: response.protocol,
        role: Role::Assistant.into(),
        content: response.content.clone(),
        extensions: Extensions::new(),
    };
    let mut output = Vec::new();
    let items = encode_message_items_with_scores(
        &message,
        cx,
        ItemTarget::Response,
        Some(&response.logprobs),
    )?;
    for (index, mut item) in items.into_iter().enumerate() {
        if item.get("type").and_then(Value::as_str) == Some("message") {
            if let Some(content) = item.get_mut("content").and_then(Value::as_array_mut) {
                for part in content.iter_mut().filter_map(Value::as_object_mut) {
                    output_text_shape(part);
                }
            }
            item["status"] = Value::String("completed".to_owned());
        }
        if let Some(fields) = item.as_object_mut() {
            let prefix = match fields.get("type").and_then(Value::as_str) {
                Some("message") => "msg",
                Some("function_call") => "fc",
                Some("custom_tool_call") => "ctc",
                Some("tool_search_call") => "tsc",
                Some("web_search_call") => "ws",
                Some("reasoning") => "rs",
                _ => "item",
            };
            fields
                .entry("id")
                .or_insert_with(|| json!(output_id(&response.id, prefix, index)));
        }
        output.push(item);
    }
    phase_output(&mut output, !is_incomplete(&response.stop_reason));
    object.insert("output".to_owned(), Value::Array(output));
    object.insert("error".to_owned(), Value::Null);
    object.insert("usage".to_owned(), encode_usage(&response.usage));
    apply_incomplete_details(&response.stop_reason, &mut object);
    Ok(object)
}

pub(super) fn output_id(response_id: &str, prefix: &str, index: impl std::fmt::Display) -> String {
    if response_id.is_empty() {
        format!("{prefix}_{index}")
    } else {
        format!("{prefix}_{response_id}_{index}")
    }
}

pub(crate) fn stop_reason(
    incomplete: bool,
    details: Option<&Value>,
) -> crate::EnumToken<StopReason> {
    if !incomplete {
        return StopReason::EndTurn.into();
    }
    let text = details
        .and_then(|details| details.get("reason"))
        .and_then(Value::as_str);
    let Some(text) = text else {
        return crate::EnumToken::with_text(StopReason::Incomplete, "incomplete");
    };
    let reason = match text.parse::<IncompleteReason>() {
        Ok(IncompleteReason::MaxOutputTokens) => StopReason::MaxTokens,
        Ok(IncompleteReason::ContentFilter) => StopReason::Refusal(RefusalCause::ContentFilter),
        _ => StopReason::Incomplete,
    };
    crate::EnumToken::with_text(reason, text.to_owned())
}

pub(crate) const fn is_incomplete(reason: &crate::EnumToken<StopReason>) -> bool {
    matches!(
        reason.value(),
        Some(
            StopReason::Incomplete
                | StopReason::RequiresContinuation
                | StopReason::MaxTokens
                | StopReason::Refusal(RefusalCause::ContentFilter)
        )
    )
}

pub(crate) fn apply_incomplete_details(
    reason: &crate::EnumToken<StopReason>,
    object: &mut Map<String, Value>,
) {
    let reason = match reason.value() {
        Some(StopReason::MaxTokens) => IncompleteReason::MaxOutputTokens,
        Some(StopReason::Refusal(RefusalCause::ContentFilter)) => IncompleteReason::ContentFilter,
        _ => return,
    };
    object.insert("incomplete_details".to_owned(), json!({"reason":reason}));
}

pub(crate) fn response_header(
    response: &ModelResponse,
    echo: Option<&ResponseEcho>,
    cx: &AdapterContext,
) -> Result<Map<String, Value>> {
    let mut object = echo.map_or_else(Map::new, ResponseEcho::fields);
    for (key, value) in extra_map(&response.extensions, cx, "response.extra")? {
        object.insert(key, value);
    }
    if let Some(tier) = &response.service_tier {
        object.insert("service_tier".to_owned(), json!(tier.wire_text()));
    }
    object.insert("id".to_owned(), Value::String(response.id.clone()));
    object.insert("object".to_owned(), Value::String("response".to_owned()));
    object
        .entry("created_at".to_owned())
        .or_insert_with(|| json!(unix_now()));
    for (field, default) in [
        ("tools", json!([])),
        ("tool_choice", json!("auto")),
        ("parallel_tool_calls", json!(true)),
    ] {
        object.entry(field).or_insert(default);
    }
    let original_status = take_str(&mut object, "status");
    let status = match (&response.stop_reason, original_status) {
        (reason, Some(status)) if reason.value().is_none() && reason.text() == status => {
            status.parse().unwrap_or(ResponseStatus::Other(status))
        }
        (reason, _) if is_incomplete(reason) => ResponseStatus::Incomplete,
        _ => ResponseStatus::Completed,
    };
    object.insert("status".to_owned(), json!(status));
    object.insert("model".to_owned(), Value::String(response.model.clone()));
    Ok(object)
}

fn is_internal_extra_key(key: &str) -> bool {
    key.starts_with(INTERNAL)
        || matches!(
            key,
            additional_tools::ADDITIONAL_TOOLS
                | additional_tools::TOOL_NAMESPACES
                | "instructions"
                | "input_image"
        )
}

pub(crate) fn extra_map(
    extensions: &Extensions,
    cx: &AdapterContext,
    path: &str,
) -> Result<Map<String, Value>> {
    let mut fields = extensions.wire_fields_for(Protocol::Responses, cx, path)?;
    fields.retain(|key, _| !is_internal_extra_key(key));
    Ok(fields)
}

pub(crate) fn with_extra(
    value: Value,
    extensions: &Extensions,
    cx: &AdapterContext,
    path: &str,
) -> Result<Value> {
    if extensions
        .wire(Protocol::Responses)
        .is_some_and(|wire| wire.keys().any(|key| is_internal_extra_key(key)))
    {
        let mut extensions = extensions.clone();
        extensions.retain_wire_fields(Protocol::Responses, |key, _| !is_internal_extra_key(key));
        return extensions.merge_wire_into(value, Protocol::Responses, cx, path);
    }
    extensions.merge_wire_into(value, Protocol::Responses, cx, path)
}

/// Removes `url_citation` annotations without both character offsets.
///
/// `OpenAI` requires `start_index` and `end_index` and rejects a replayed
/// citation lacking them; some compatible providers omit them.
fn drop_offsetless_citations(part: &mut Value, cx: &AdapterContext) -> Result<()> {
    let Some(annotations) = part.get_mut("annotations").and_then(Value::as_array_mut) else {
        return Ok(());
    };
    let count = annotations.len();
    annotations.retain(|annotation| !is_offsetless_citation(annotation));
    if annotations.len() == count {
        return Ok(());
    }
    cx.diagnose(
        DiagnosticKind::Dropped,
        Protocol::Responses,
        "content.text.annotations",
        "url_citation annotations without start_index and end_index were dropped",
    )
}

fn is_offsetless_citation(annotation: &Value) -> bool {
    annotation.get("type").and_then(Value::as_str) == Some("url_citation")
        && !(annotation.get("start_index").is_some_and(Value::is_u64)
            && annotation.get("end_index").is_some_and(Value::is_u64))
}

/// Prefix of extra fields this adapter keeps for itself.
pub(crate) const INTERNAL: &str = "_mpx_";

/// Gives an `output_text` part the lists typed clients require.
pub(crate) fn output_text_shape(part: &mut Map<String, Value>) {
    if part.get("type").and_then(Value::as_str) == Some("output_text") {
        for field in ["annotations", "logprobs"] {
            part.entry(field)
                .or_insert_with(|| Value::Array(Vec::new()));
        }
    }
}

/// Gives each assistant message without a phase its phase, as `OpenAI`'s
/// models write it: `commentary` before a later item, `final_answer` for
/// the last item of a completed response.
///
/// Codex folds commentary under its progress display and reads a message
/// without a phase as an answer.
pub(crate) fn phase_output(output: &mut [Value], completed: bool) {
    let last = output
        .iter()
        .rposition(|item| item.get("type").and_then(Value::as_str) != Some("reasoning"));
    for (index, item) in output.iter_mut().enumerate() {
        if !unphased(item) {
            continue;
        }
        if Some(index) < last {
            item["phase"] = json!(MessagePhase::Commentary);
        } else if Some(index) == last && completed {
            item["phase"] = json!(MessagePhase::FinalAnswer);
        }
    }
}

/// Returns whether an item is an assistant message without a phase.
pub(crate) fn unphased(item: &Value) -> bool {
    item.get("type").and_then(Value::as_str) == Some("message")
        && item
            .get("role")
            .and_then(Value::as_str)
            .is_none_or(|role| role == "assistant")
        && item
            .get("phase")
            .and_then(Value::as_str)
            .is_none_or(str::is_empty)
}

// Responses applies the wire instructions field to the current request only.
pub(crate) fn is_request_instruction(message: &Message) -> bool {
    message.role.is(Role::System)
        && message.protocol == Some(Protocol::Responses)
        && message
            .extensions
            .wire_object(Protocol::Responses, "instructions")
            .is_some()
}

fn encode_request_input(
    req: &ModelRequest,
    source: Option<Protocol>,
    body: &mut Map<String, Value>,
    cx: &AdapterContext,
) -> Result<Vec<Value>> {
    let mut history = req.messages.as_slice();
    let mut instructions = None;
    let mut input = Vec::new();
    if let [first, rest @ ..] = history {
        let native = is_request_instruction(first);
        // Responses inputs and directly authored messages can have in-band cache marks.
        let can_promote = source.is_some_and(|protocol| protocol != Protocol::Responses)
            && req.continuation.is_none()
            && first.role.is(Role::System)
            && first.role.text() == "system"
            && !first.extensions.has_wire_payload_fields();
        if (native || can_promote) && !first.content.is_empty() {
            instructions = first
                .content
                .iter()
                .map(|block| match block {
                    ContentBlock::Text { text, extensions }
                        if !extensions.has_wire_payload_fields() =>
                    {
                        Some(text.as_str())
                    }
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()
                .map(|parts| parts.join("\n"));
            if instructions.is_some() {
                history = rest;
            } else if native || source == Some(Protocol::ChatCompletions) {
                cx.note(
                    DiagnosticKind::Approximated,
                    Protocol::Responses,
                    "instructions",
                    "instructions that cannot be represented as plain text were sent as a developer message",
                )?;
                let mut message = first.clone();
                message.role = crate::EnumToken::with_text(Role::System, "developer");
                input = encode_message_items(&message, cx, ItemTarget::Request)?;
                history = rest;
            }
        }
    }
    if source != Some(Protocol::Responses) && req.needs_json_hint() {
        let text = instructions.get_or_insert_with(String::new);
        if !text.is_empty() {
            text.push('\n');
        }
        text.push_str(crate::request::JSON_MODE_HINT);
    }
    insert_option(body, "instructions", instructions.map(Value::String));
    encode_input(history, &mut input, cx)?;
    Ok(input)
}

fn diagnose_unsupported_sampling(req: &ModelRequest, cx: &AdapterContext) -> Result<()> {
    let sampling = &req.sampling;
    for (path, supplied) in [
        (
            "sampling.stop_sequences",
            !sampling.stop_sequences.is_empty(),
        ),
        ("sampling.top_k", sampling.top_k.is_some()),
        ("sampling.seed", sampling.seed.is_some()),
        (
            "sampling.presence_penalty",
            sampling.presence_penalty.is_some(),
        ),
        (
            "sampling.frequency_penalty",
            sampling.frequency_penalty.is_some(),
        ),
    ] {
        if supplied {
            cx.diagnose(
                DiagnosticKind::Dropped,
                Protocol::Responses,
                path,
                "Responses does not support this sampling control",
            )?;
        }
    }
    Ok(())
}

pub(crate) fn decode_openai_error(status: StatusCode, body: &RawValue) -> ApiError {
    let value: Value = serde_json::from_str(body.get()).unwrap_or(Value::Null);
    let error = value.get("error").unwrap_or(&value);
    let code = error
        .get("code")
        .and_then(Value::as_str)
        .or_else(|| error.get("type").and_then(Value::as_str))
        .map(str::to_owned);
    let message = error.get("message").and_then(Value::as_str).map_or_else(
        || format!("upstream returned HTTP {}", status.as_u16()),
        str::to_owned,
    );
    let kind = ApiErrorKind::classify(&value, ApiErrorKind::from_status(status));
    ApiError::new(kind, message)
        .with_code(code)
        .with_details(&value)
}

/// Returns the `OpenAI` error `type` and `code` a Responses client expects.
///
/// Clients such as Codex act on the code: `context_length_exceeded` starts
/// a compaction and `server_is_overloaded` a retry.
pub(crate) fn error_type_code(error: &ApiError) -> (&'static str, Option<String>) {
    let own = || error.code.clone();
    match error.kind {
        ApiErrorKind::ContextLengthExceeded => (
            "invalid_request_error",
            Some("context_length_exceeded".to_owned()),
        ),
        ApiErrorKind::InvalidRequest
        | ApiErrorKind::Unsupported
        | ApiErrorKind::NotFound
        | ApiErrorKind::BodyTooLarge => ("invalid_request_error", own()),
        ApiErrorKind::Authentication => {
            ("invalid_request_error", Some("invalid_api_key".to_owned()))
        }
        ApiErrorKind::Permission => ("permission_error", own()),
        ApiErrorKind::RateLimit => ("rate_limit_error", Some("rate_limit_exceeded".to_owned())),
        ApiErrorKind::Overloaded => ("server_error", Some("server_is_overloaded".to_owned())),
        _ => ("server_error", Some("server_error".to_owned())),
    }
}

/// Fields a translated request needs for a Responses API.
///
/// The conversation is the gateway's to keep, so nothing is stored, and
/// reasoning comes back sealed for the client to send in the next turn.
/// Reasoning the client asked for without hiding it is summarized, as the
/// client's own protocol would show it.
fn translated_defaults(req: &ModelRequest, object: &mut Map<String, Value>) {
    if let Some(reasoning) = &req.reasoning
        && reasoning.summary.is_none()
        && wants_visible_reasoning(reasoning)
        && let Some(Value::Object(wire)) = object.get_mut("reasoning")
    {
        wire.entry("summary")
            .or_insert_with(|| json!(ReasoningSummary::Auto));
    }
    if req.continuation.is_none() {
        object.entry("store").or_insert(Value::Bool(false));
    }
    let reasoning = req
        .reasoning
        .as_ref()
        .is_some_and(|reasoning| reasoning.effort() != Some(&ReasoningEffort::Off))
        || req
            .messages
            .iter()
            .flat_map(|message| &message.content)
            .any(|block| matches!(block, ContentBlock::Reasoning { .. }));
    if object.get("store") == Some(&Value::Bool(false)) || reasoning {
        const SEALED: &str = "reasoning.encrypted_content";
        let include = object
            .entry("include")
            .or_insert_with(|| Value::Array(Vec::new()));
        if let Some(include) = include.as_array_mut()
            && !include.iter().any(|value| value == SEALED)
        {
            include.push(Value::String(SEALED.to_owned()));
        }
    }
}
