use std::{
    fmt::Write as _,
    time::{Duration, Instant},
};

use bytes::Bytes;
use http::StatusCode;
use serde_json::{Map, Value, json};

use crate::json::{insert_option, take_array, take_object};
use crate::{
    AdapterContext, ApiError, ApiErrorKind, CacheWrite, ClientContext, ContentBlock, Continuation,
    Diagnostic, DiagnosticKind, Endpoint, Error, Extra, MediaSource, Message, ModelRequest,
    ModelResponse, OutputFormat, OutputFormatKind, Protocol, ProtocolAdapter, ReasoningParams,
    ReasoningSeal, RequestExt, ResponseId, Result, Role, SamplingParams, SearchResult, StopReason,
    StreamDecoder, StreamEncoder, Tool, ToolArguments, ToolCallId, ToolChoice, UpstreamScope,
    Usage,
    openai_responses::{
        ResponseEcho,
        stream::{ResponsesStreamDecoder, ResponsesStreamEncoder},
        wire::{self, ResponsesRequest, ResponsesUsage},
    },
    request::{session_id_field, take_session_id},
    response::{has_tool_calls, normalize_tool_stop_reason},
    tool::{
        normalize_effort, requested_effort, summary_visible, synthesized_tool_call_id,
        wants_visible_reasoning,
    },
    translator::{json_response, unix_now},
    upstream_cache::UpstreamCache,
};

const RETRY_EFFORT: &str = "retry_effort";
const CACHE_CONTROL: &str = "cache_control";
const CACHE_BREAKPOINT: &str = "prompt_cache_breakpoint";
const CACHE_OPTIONS: &str = "prompt_cache_options";

/// Lists the session identifiers a decoded request carries in its extension
/// fields: a top-level `session_id` and `client_metadata.session_id`.
pub(crate) fn body_session_ids(request: &ModelRequest) -> Vec<String> {
    let Some(extra) = &request.extra else {
        return Vec::new();
    };
    let top_level = extra
        .fields
        .get("session_id")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let client_metadata = extra
        .fields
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
    rejected_cache_breakpoints: UpstreamCache<String, ()>,
}

impl Default for ResponsesAdapter {
    fn default() -> Self {
        Self {
            reasoning_efforts: UpstreamCache::new(256, Duration::from_mins(15)),
            rejected_cache_breakpoints: UpstreamCache::new(256, Duration::from_mins(15)),
        }
    }
}

impl ProtocolAdapter for ResponsesAdapter {
    fn protocol(&self) -> Protocol {
        Protocol::Responses
    }

    fn prepare_retry(&self, request: &mut http::Request<ModelRequest>, error: &ApiError) -> bool {
        self.repair_rejection(request, error, None)
    }

    fn apply_cached_repair(
        &self,
        request: &mut http::Request<ModelRequest>,
        upstream: &UpstreamScope,
    ) -> bool {
        let key = (upstream.clone(), request.body().model.clone());
        let cache_repaired = self
            .rejected_cache_breakpoints
            .get(&key, Instant::now())
            .is_some()
            && remove_cache_breakpoint(request);
        let Some(effort) = request_wire_effort(request) else {
            return cache_repaired;
        };
        if !EFFORTS.contains(&effort) {
            return cache_repaired;
        }
        let effort_repaired = self
            .reasoning_efforts
            .get(&key, Instant::now())
            .is_some_and(|allowed| repair_effort(request, allowed, RepairSource::Cache));
        cache_repaired || effort_repaired
    }

    fn prepare_retry_for_upstream(
        &self,
        request: &mut http::Request<ModelRequest>,
        upstream: &UpstreamScope,
        error: &ApiError,
    ) -> bool {
        self.repair_rejection(request, error, Some(upstream))
    }

    fn decode_request(
        &self,
        _endpoint: &Endpoint,
        _parts: &http::request::Parts,
        body: &[u8],
        _cx: &AdapterContext,
    ) -> Result<ModelRequest> {
        let wire: ResponsesRequest = crate::json::from_slice(Protocol::Responses, body)?;
        let instructions = match wire.instructions {
            Some(value) => decode_instruction_content(value),
            None => Vec::new(),
        };
        let messages = match wire.input {
            Value::String(text) => vec![Message::text(Role::User, text)],
            Value::Array(items) => decode_input_items(items),
            Value::Null => Vec::new(),
            value => vec![Message {
                role: Role::User,
                content: vec![ContentBlock::Native {
                    protocol: Protocol::Responses,
                    json: value,
                }],
                extra: None,
            }],
        };
        // Leading `system` input items stay messages: encoders place system
        // messages natively, and folding them into `instructions` cannot be
        // undone when the request is re-encoded for Responses.
        let tools = wire
            .tools
            .unwrap_or_default()
            .into_iter()
            .map(decode_tool)
            .collect();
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
        Ok(ModelRequest {
            model: wire.model,
            session_id,
            instructions,
            messages,
            assistant_prefill: None,
            tools,
            tool_choice: wire.tool_choice.map(decode_tool_choice),
            sampling: SamplingParams {
                max_output_tokens: wire.max_output_tokens,
                temperature: wire.temperature,
                top_p: wire.top_p,
                ..SamplingParams::default()
            },
            reasoning,
            output_format,
            logprobs: (enabled.is_some() || top.is_some())
                .then_some(crate::Logprobs { enabled, top }),
            parallel_tool_calls: wire.parallel_tool_calls,
            stream: wire.stream.unwrap_or(false),
            metadata,
            continuation: wire.previous_response_id.map(|id| Continuation {
                previous_response_id: ResponseId::new(id),
                store: wire.store,
            }),
            extra: wire::extra_fields(extra),
            ..shared
        })
    }

    fn can_replay_request(&self, req: &ModelRequest) -> bool {
        !req.messages
            .iter()
            .flat_map(|message| &message.content)
            .chain(&req.instructions)
            .any(|block| {
                let ContentBlock::Text { extra, .. } = block else {
                    return false;
                };
                Extra::field_for(extra.as_ref(), Protocol::Responses, "annotations")
                    .and_then(Value::as_array)
                    .is_some_and(|annotations| annotations.iter().any(is_offsetless_citation))
            })
    }

    fn replay_request(
        &self,
        req: &ModelRequest,
        body: Bytes,
    ) -> Option<Result<http::Request<Bytes>>> {
        Some(crate::translator::json_request(
            "/v1/responses",
            req.stream,
            body,
        ))
    }

    fn encode_request(
        &self,
        req: &ModelRequest,
        client: Option<&ClientContext>,
        cx: &AdapterContext,
    ) -> Result<http::Request<Bytes>> {
        let portable = crate::media::portable_files(req, Protocol::Responses, cx)?;
        let req = portable.as_ref().unwrap_or(req);
        let mut object = extra_map(req.extra.as_ref(), cx, "request.extra")?;
        if let Some(logprobs) = req.logprobs {
            if logprobs.enabled.unwrap_or_else(|| logprobs.top.is_some()) {
                let include = object.entry("include").or_insert_with(|| json!([]));
                if let Some(include) = include.as_array_mut()
                    && !include
                        .iter()
                        .any(|value| value.as_str() == Some("message.output_text.logprobs"))
                {
                    include.push(json!("message.output_text.logprobs"));
                }
            }
            if let Some(top) = logprobs.top {
                object.insert("top_logprobs".to_owned(), json!(top));
            }
        }
        object.insert("model".to_owned(), Value::String(req.model.clone()));
        req.put_openai_shared(&mut object);
        object.insert("stream".to_owned(), Value::Bool(req.stream));
        let translated =
            client.is_some_and(|client| client.endpoint().protocol() != Protocol::Responses);
        let (instructions, messages) = if translated {
            fold_system_turns(req, cx)?
        } else {
            (
                std::borrow::Cow::Borrowed(req.instructions.as_slice()),
                std::borrow::Cow::Borrowed(req.messages.as_slice()),
            )
        };
        let mut input = encode_instructions(req, client, &instructions, &mut object, cx)?;
        input.extend(encode_input(&messages, cx)?);
        object.insert("input".to_owned(), Value::Array(input));
        if !req.tools.is_empty() {
            let mut tools = Vec::new();
            for tool in &req.tools {
                if let Some(tool) = encode_tool(tool, cx)? {
                    tools.push(tool);
                }
            }
            object.insert("tools".to_owned(), Value::Array(tools));
        }
        if let Some(choice) = &req.tool_choice {
            object.insert("tool_choice".to_owned(), encode_tool_choice(choice, cx)?);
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
            text.insert("format".to_owned(), encode_output_format(format));
            object.insert("text".to_owned(), Value::Object(text));
        }
        if client.is_some_and(|client| client.endpoint().protocol() != Protocol::Responses) {
            translated_defaults(req, &mut object);
        }
        crate::translator::json_request(
            "/v1/responses",
            req.stream,
            Bytes::from(Value::Object(object).to_string()),
        )
    }

    fn decode_response(
        &self,
        _parts: &http::response::Parts,
        body: &[u8],
        _cx: &AdapterContext,
    ) -> Result<ModelResponse> {
        let Value::Object(mut map) = crate::json::from_slice(Protocol::Responses, body)? else {
            return Err(Error::Protocol {
                protocol: Protocol::Responses,
                message: "response must be a JSON object".to_owned(),
            });
        };
        if map.get("status").and_then(Value::as_str) == Some("failed") {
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
        let status = wire::take_string(&mut map, "status");
        let service_tier = crate::json::take_str(&mut map, "service_tier");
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
            .map_or_default(decode_usage);
        let mut stop_reason = stop_reason(
            status.as_deref() == Some("incomplete"),
            map.get("incomplete_details"),
        );
        stop_reason = normalize_tool_stop_reason(stop_reason, has_tool_calls(&content));
        Ok(ModelResponse {
            id,
            model,
            service_tier,
            content,
            logprobs,
            stop_reason,
            usage,
            safety: Vec::new(),
            extra: wire::extra_fields(map),
        })
    }

    fn decode_error(&self, parts: &http::response::Parts, body: &[u8]) -> ApiError {
        decode_openai_error(parts.status, body)
    }

    fn encode_response(
        &self,
        response: &ModelResponse,
        client: &ClientContext,
        cx: &AdapterContext,
    ) -> Result<http::Response<Bytes>> {
        let object = response_object(response, client, cx)?;
        Ok(json_response(
            StatusCode::OK,
            Bytes::from(Value::Object(object).to_string()),
        ))
    }

    fn encode_error(&self, error: &ApiError) -> http::Response<Bytes> {
        let (kind, code) = error_type_code(error);
        let param = error.param.as_deref().or_else(|| {
            (code.as_deref() == Some("previous_response_not_found"))
                .then_some("previous_response_id")
        });
        json_response(
            error.status(),
            Bytes::from(
                json!({"error":{"message":error.message,"type":kind,"param":param,"code":code}})
                    .to_string(),
            ),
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
    let (ContentBlock::Text {
        extra: Some(extra), ..
    }
    | ContentBlock::Refusal {
        extra: Some(extra), ..
    }) = block
    else {
        return Vec::new();
    };
    let tokens = crate::logprobs::scores(extra.fields.get("logprobs"));
    if !tokens.is_empty() {
        extra.fields.remove("logprobs");
    }
    tokens
}

#[derive(Debug)]
pub(crate) struct DecodedItem(
    pub(crate) Role,
    pub(crate) Vec<ContentBlock>,
    pub(crate) Option<Extra>,
);

fn decode_input_items(items: Vec<Value>) -> Vec<Message> {
    let mut messages: Vec<Message> = Vec::new();
    for item in items {
        let DecodedItem(role, blocks, extra) = decode_item(item);
        if matches!(role, Role::Assistant | Role::Tool)
            && messages.last().is_some_and(|last| last.role == role)
            && let Some(last) = messages.last_mut()
        {
            last.content.extend(blocks);
            continue;
        }
        messages.push(Message {
            role,
            content: blocks,
            extra,
        });
    }
    messages
}

fn decode_instruction_content(value: Value) -> Vec<ContentBlock> {
    match value {
        Value::String(text) => vec![ContentBlock::text(text)],
        Value::Array(parts) => parts.into_iter().map(decode_content_part).collect(),
        other => vec![ContentBlock::Native {
            protocol: Protocol::Responses,
            json: other,
        }],
    }
}

pub(crate) fn decode_item(value: Value) -> DecodedItem {
    let Value::Object(mut map) = value else {
        return DecodedItem(
            Role::Assistant,
            vec![ContentBlock::Native {
                protocol: Protocol::Responses,
                json: value,
            }],
            None,
        );
    };
    let kind = wire::take_string(&mut map, "type").unwrap_or_else(|| "message".to_owned());
    match kind.as_str() {
        "message" => {
            let role = match wire::take_string(&mut map, "role").as_deref() {
                Some("system") => Role::System,
                Some("developer") => Role::Developer,
                Some("assistant") => Role::Assistant,
                _ => Role::User,
            };
            let content = match map.remove("content") {
                Some(Value::String(text)) => vec![ContentBlock::text(text)],
                Some(Value::Array(parts)) => parts.into_iter().map(decode_content_part).collect(),
                _ => Vec::new(),
            };
            DecodedItem(role, content, wire::extra_fields(map))
        }
        "function_call" | "custom_tool_call" => {
            let call_id = wire::take_string(&mut map, "call_id")
                .or_else(|| wire::take_string(&mut map, "id"))
                .filter(|id| !id.is_empty())
                .unwrap_or_else(|| synthesized_tool_call_id(0));
            let arguments = if kind == "custom_tool_call" {
                ToolArguments::text(wire::take_string(&mut map, "input").unwrap_or_default())
            } else {
                ToolArguments::new(wire::take_string(&mut map, "arguments").unwrap_or_default())
            };
            let mut extra = map;
            DecodedItem(
                Role::Assistant,
                vec![ContentBlock::ToolCall {
                    executor: crate::ToolExecutor::Client,
                    id: ToolCallId::new(call_id),
                    name: wire::take_string(&mut extra, "name").unwrap_or_default(),
                    arguments,
                    seal: None,
                    extra: wire::extra_fields(extra),
                }],
                None,
            )
        }
        "tool_search_call" => {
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
                Role::Assistant,
                vec![ContentBlock::ToolCall {
                    executor: crate::ToolExecutor::Client,
                    id: ToolCallId::new(call_id),
                    name: super::namespace::TOOL_SEARCH.to_owned(),
                    arguments: ToolArguments::new(arguments),
                    seal: None,
                    extra: wire::extra_fields(map),
                }],
                None,
            )
        }
        "tool_search_output" => {
            let call_id = wire::take_string(&mut map, "call_id")
                .filter(|id| !id.is_empty())
                .unwrap_or_else(|| synthesized_tool_call_id(0));
            let text = search_found(map.get("tools"));
            let discovered_tools = match map.remove("tools") {
                Some(Value::Array(tools)) => Some(tools.into_iter().map(decode_tool).collect()),
                Some(other) => {
                    map.insert("tools".to_owned(), other);
                    None
                }
                None => None,
            };
            map.insert("type".to_owned(), Value::String(kind));
            DecodedItem(
                Role::Tool,
                vec![ContentBlock::ToolResult {
                    call_id: ToolCallId::new(call_id),
                    name: Some(super::namespace::TOOL_SEARCH.to_owned()),
                    content: vec![ContentBlock::text(text)],
                    discovered_tools,
                    is_error: false,
                    extra: wire::extra_fields(map),
                }],
                None,
            )
        }
        "function_call_output" | "custom_tool_call_output" => {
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
                other => vec![ContentBlock::Native {
                    protocol: Protocol::Responses,
                    json: other,
                }],
            };
            DecodedItem(
                Role::Tool,
                vec![ContentBlock::ToolResult {
                    call_id: ToolCallId::new(call_id),
                    name: wire::take_string(&mut map, "name"),
                    content,
                    is_error: wire::take_bool(&mut map, "is_error").unwrap_or(false),
                    discovered_tools: None,
                    extra: wire::extra_fields(map),
                }],
                None,
            )
        }
        "reasoning" => {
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
                    Role::Assistant,
                    vec![ContentBlock::Reasoning {
                        text: foreign.text,
                        summary: Vec::new(),
                        seal: Some(foreign.seal),
                        redacted: foreign.redacted,
                        extra: None,
                    }],
                    None,
                );
            }
            let seal = encrypted.map(|value| ReasoningSeal::new(Protocol::Responses, value));
            DecodedItem(
                Role::Assistant,
                vec![ContentBlock::Reasoning {
                    text,
                    summary,
                    seal,
                    redacted: false,
                    extra: wire::extra_fields(map),
                }],
                None,
            )
        }
        "web_search_call" => {
            let action = map.remove("action").unwrap_or(Value::Null);
            let query = action
                .get("query")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let results = action
                .get("sources")
                .and_then(Value::as_array)
                .map_or_default(|sources| {
                    sources
                        .iter()
                        .map(|source| SearchResult {
                            title: source
                                .get("title")
                                .and_then(Value::as_str)
                                .map(str::to_owned),
                            url: source.get("url").and_then(Value::as_str).map(str::to_owned),
                            text: None,
                            extra: None,
                        })
                        .collect()
                });
            DecodedItem(
                Role::Assistant,
                vec![ContentBlock::WebSearchResult {
                    query,
                    results,
                    extra: wire::extra_fields(map),
                }],
                None,
            )
        }
        _ => {
            map.insert("type".to_owned(), Value::String(kind));
            DecodedItem(
                Role::Assistant,
                vec![ContentBlock::Native {
                    protocol: Protocol::Responses,
                    json: Value::Object(map),
                }],
                None,
            )
        }
    }
}

pub(crate) fn decode_content_part(value: Value) -> ContentBlock {
    let Value::Object(mut map) = value else {
        return ContentBlock::Native {
            protocol: Protocol::Responses,
            json: value,
        };
    };
    let kind = wire::take_string(&mut map, "type").unwrap_or_default();
    match kind.as_str() {
        "input_text" | "output_text" | "text" => ContentBlock::Text {
            text: wire::take_string(&mut map, "text").unwrap_or_default(),
            extra: wire::extra_fields(map),
        },
        "refusal" => ContentBlock::Refusal {
            text: wire::take_string(&mut map, "refusal")
                .or_else(|| wire::take_string(&mut map, "text"))
                .unwrap_or_default(),
            extra: wire::extra_fields(map),
        },
        "input_image" | "image" => {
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
                Some(Value::String(detail)) => {
                    let parsed = crate::ImageDetail::parse(&detail);
                    if parsed.is_none() {
                        map.insert("detail".to_owned(), Value::String(detail));
                    }
                    parsed
                }
                Some(other) => {
                    map.insert("detail".to_owned(), other);
                    None
                }
                None => None,
            };
            ContentBlock::Image {
                source,
                detail,
                extra: wire::extra_fields(map),
            }
        }
        "input_file" | "file" => {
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
                extra: wire::extra_fields(map),
            }
        }
        "input_audio" | "audio" => {
            let data = wire::take_string(&mut map, "data").unwrap_or_default();
            let format = wire::take_string(&mut map, "format").unwrap_or_else(|| "wav".to_owned());
            ContentBlock::Audio {
                source: MediaSource::Base64 {
                    media_type: format!("audio/{format}"),
                    data: data.into(),
                },
                extra: wire::extra_fields(map),
            }
        }
        _ => {
            map.insert("type".to_owned(), Value::String(kind));
            ContentBlock::Native {
                protocol: Protocol::Responses,
                json: Value::Object(map),
            }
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

fn encode_input(messages: &[Message], cx: &AdapterContext) -> Result<Vec<Value>> {
    let mut input = Vec::new();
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
    Ok(input)
}

fn encode_message_items_with_scores(
    message: &Message,
    cx: &AdapterContext,
    target: ItemTarget,
    scores: Option<&std::collections::BTreeMap<usize, Vec<crate::TokenLogprob>>>,
) -> Result<Vec<Value>> {
    let mut items = Vec::new();
    let mut ordinary = Vec::new();
    let assistant = message.role == Role::Assistant;
    let flush =
        |items: &mut Vec<Value>, ordinary: &mut Vec<Value>, cx: &AdapterContext| -> Result<()> {
            if !ordinary.is_empty() {
                let role = match message.role {
                    Role::Assistant => "assistant",
                    Role::System => "system",
                    Role::Developer => "developer",
                    Role::User | Role::Tool => "user",
                };
                let mut value =
                    json!({"type":"message","role":role,"content":std::mem::take(ordinary)});
                if let Some(extra) = &message.extra {
                    value = with_extra(value, Some(extra), cx, "input.message")?;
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
                if let Some(item) = encode_standalone_item(block, cx, target)? {
                    items.push(item);
                }
            }
            ContentBlock::ToolResult {
                call_id,
                content,
                discovered_tools,
                extra,
                ..
            } => {
                flush(&mut items, &mut ordinary, cx)?;
                // Responses has no error flag on tool outputs; the output
                // text is what tells the model a call failed.
                let kind = Extra::field_for(extra.as_ref(), Protocol::Responses, "type")
                    .and_then(Value::as_str);
                let value = if kind == Some("tool_search_output") || discovered_tools.is_some() {
                    let mut value = json!({"type":"tool_search_output","call_id":call_id.as_str()});
                    if let Some(tools) = discovered_tools {
                        let mut encoded = Vec::with_capacity(tools.len());
                        for tool in tools {
                            if let Some(tool) = encode_tool(tool, cx)? {
                                encoded.push(tool);
                            }
                        }
                        value["tools"] = Value::Array(encoded);
                    }
                    value
                } else {
                    let output = if let [ContentBlock::Text { text, .. }] = content.as_slice() {
                        Value::String(text.clone())
                    } else {
                        Value::Array(encode_content_parts(content, cx)?)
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
                    extra.as_ref(),
                    cx,
                    "input.function_call_output",
                )?);
            }
            _ => {
                if let Some(mut part) = encode_content_part(block, cx, assistant)? {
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

fn encode_content_parts(blocks: &[ContentBlock], cx: &AdapterContext) -> Result<Vec<Value>> {
    let mut output = Vec::new();
    for block in blocks {
        if let Some(part) = encode_content_part(block, cx, false)? {
            output.push(part);
        }
    }
    Ok(output)
}

fn encode_content_part(
    block: &ContentBlock,
    cx: &AdapterContext,
    assistant: bool,
) -> Result<Option<Value>> {
    match block {
        ContentBlock::Json { value, extra } => encode_content_part(
            &ContentBlock::Text {
                text: value.to_string(),
                extra: extra.clone(),
            },
            cx,
            assistant,
        ),
        ContentBlock::Text { text, extra } => {
            let mut part = with_extra(
                if assistant {
                    json!({"type":"output_text","text":text})
                } else {
                    json!({"type":"input_text","text":text})
                },
                extra.as_ref(),
                cx,
                "content.text",
            )?;
            drop_offsetless_citations(&mut part, cx)?;
            Ok(Some(part))
        }
        ContentBlock::Refusal { text, extra } => Ok(Some(with_extra(
            json!({"type":"refusal","refusal":text}),
            extra.as_ref(),
            cx,
            "content.refusal",
        )?)),
        ContentBlock::Image {
            source,
            detail,
            extra,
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
            }
            // Strict Responses servers require `detail`; `auto` is the default.
            if let Some(detail) = detail {
                value["detail"] = json!(detail.as_str());
            } else if Extra::field_for(extra.as_ref(), Protocol::Responses, "detail").is_none() {
                value["detail"] = json!(crate::ImageDetail::Auto.as_str());
            }
            Ok(Some(with_extra(
                value,
                extra.as_ref(),
                cx,
                "content.image",
            )?))
        }
        ContentBlock::File {
            source,
            filename,
            extra,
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
            }
            if let Some(filename) = filename {
                value["filename"] = Value::String(filename.clone());
            }
            Ok(Some(with_extra(value, extra.as_ref(), cx, "content.file")?))
        }
        ContentBlock::Audio { source, extra } => {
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
                extra.as_ref(),
                cx,
                "content.audio",
            )?))
        }
        ContentBlock::Native { protocol, json } if *protocol == Protocol::Responses => {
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
pub(crate) fn call_kind(arguments: &ToolArguments, extra: Option<&Extra>) -> &'static str {
    if arguments.is_text() {
        return "custom_tool_call";
    }
    match Extra::field_for(extra, Protocol::Responses, "type").and_then(Value::as_str) {
        Some("tool_search_call") => "tool_search_call",
        _ => "function_call",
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
    extra: Option<&Extra>,
    cx: &AdapterContext,
) -> Result<Option<Value>> {
    let value = tool_call_item(
        call_kind(arguments, extra),
        id.as_str(),
        name,
        Some(arguments.as_str()),
    );
    Ok(Some(with_extra(value, extra, cx, "output.function_call")?))
}

/// Builds a tool item with completed arguments, or empty arguments at stream start.
pub(crate) fn tool_call_item(
    kind: &str,
    call_id: &str,
    name: &str,
    arguments: Option<&str>,
) -> Value {
    match kind {
        "custom_tool_call" => {
            json!({"type":kind,"call_id":call_id,"name":name,"input":arguments.unwrap_or_default()})
        }
        "tool_search_call" => {
            json!({"type":kind,"call_id":call_id,"execution":"client","arguments":arguments.map_or_else(|| json!({}), search_arguments)})
        }
        _ => {
            json!({"type":"function_call","call_id":call_id,"name":name,"arguments":arguments.map_or("", whole_arguments)})
        }
    }
}

fn summary_parts(summary: &[String]) -> Vec<Value> {
    summary
        .iter()
        .map(|text| json!({"type":"summary_text","text":text}))
        .collect()
}

fn encode_reasoning_item(
    block: &ContentBlock,
    cx: &AdapterContext,
    target: ItemTarget,
) -> Result<Option<Value>> {
    let ContentBlock::Reasoning {
        text,
        summary,
        seal,
        redacted,
        extra,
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
    let native = extra
        .as_ref()
        .is_some_and(|extra| extra.protocol == Protocol::Responses)
        || own_seal.is_some();
    if target == ItemTarget::Request {
        // A Responses API reads back only its own sealed reasoning: text it
        // did not seal, or another provider's seal, would be refused.
        let has_id = extra.as_ref().is_some_and(|extra| {
            extra.protocol == Protocol::Responses && extra.fields.contains_key("id")
        });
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
        let mut value = json!({"type":"reasoning","summary":summary_parts(summary)});
        if let Some(seal) = own_seal {
            value["encrypted_content"] = Value::String(seal.value.clone());
        }
        let mut extra = extra.clone();
        if let Some(extra) = &mut extra {
            extra.fields.remove("content");
        }
        return Ok(Some(with_extra(
            value,
            extra.as_ref(),
            cx,
            "input.reasoning",
        )?));
    }
    let mut value = if native {
        let mut value = json!({"type":"reasoning","summary":summary_parts(summary)});
        if !text.is_empty() {
            value["content"] = json!([{"type":"reasoning_text","text":text}]);
        }
        value
    } else {
        // Another provider's thinking is shown as the item's summary, which
        // is what a Responses client displays.
        let shown = if text.is_empty() {
            summary.clone()
        } else {
            vec![text.clone()]
        };
        json!({"type":"reasoning","summary":summary_parts(&shown)})
    };
    if let Some(seal) = own_seal {
        value["encrypted_content"] = Value::String(seal.value.clone());
    } else if let Some(seal) = foreign_seal {
        value["encrypted_content"] = Value::String(wrap_foreign_seal(seal, text, *redacted));
    }
    Ok(Some(with_extra(
        value,
        extra.as_ref(),
        cx,
        "output.reasoning",
    )?))
}

pub(crate) fn encode_standalone_item(
    block: &ContentBlock,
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
            extra,
            ..
        } => encode_tool_call(id, name, arguments, extra.as_ref(), cx),
        ContentBlock::Reasoning { .. } => encode_reasoning_item(block, cx, target),
        ContentBlock::WebSearchResult {
            query,
            results,
            extra,
        } => {
            let sources = results
                .iter()
                .map(|result| json!({"type":"url","title":result.title,"url":result.url}))
                .collect::<Vec<_>>();
            let queries = query.iter().collect::<Vec<_>>();
            Ok(Some(with_extra(
                json!({"type":"web_search_call","status":"completed","action":{"type":"search","query":query,"queries":queries,"sources":sources}}),
                extra.as_ref(),
                cx,
                "output.web_search_call",
            )?))
        }
        ContentBlock::Native { protocol, json } if *protocol == Protocol::Responses => {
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
fn search_found(tools: Option<&Value>) -> String {
    let mut names = Vec::new();
    for tool in tools.and_then(Value::as_array).into_iter().flatten() {
        let name = tool.get("name").and_then(Value::as_str);
        match tool.get("type").and_then(Value::as_str) {
            Some("function" | "custom") => names.extend(name.map(str::to_owned)),
            Some("namespace") => {
                for member in tool
                    .get("tools")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    if let (Some(namespace), Some(member)) =
                        (name, member.get("name").and_then(Value::as_str))
                    {
                        names.push(if namespace == "functions" {
                            member.to_owned()
                        } else {
                            format!("{namespace}__{member}")
                        });
                    }
                }
            }
            _ => {}
        }
    }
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
                extra: wire::extra_fields(map),
            }
        }
        Some("custom") => {
            map.remove("type");
            Tool::Custom {
                name: wire::take_string(&mut map, "name").unwrap_or_default(),
                description: wire::take_string(&mut map, "description"),
                format: map.remove("format"),
                extra: wire::extra_fields(map),
            }
        }
        _ => Tool::Hosted {
            protocol: Protocol::Responses,
            json: Value::Object(map),
        },
    }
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
            Ok(Some(with_extra(
                value,
                extra.as_ref(),
                cx,
                "tools.function",
            )?))
        }
        Tool::Custom {
            name,
            description,
            format,
            extra,
        } => {
            let mut value = json!({"type":"custom","name":name});
            if let Some(description) = description {
                value["description"] = Value::String(description.clone());
            }
            if let Some(format) = format {
                value["format"] = format.clone();
            }
            Ok(Some(with_extra(value, extra.as_ref(), cx, "tools.custom")?))
        }
        Tool::Hosted { protocol, json } if *protocol == Protocol::Responses => {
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

fn decode_tool_choice(value: Value) -> ToolChoice {
    if value.get("namespace").is_some() {
        return ToolChoice::Native {
            protocol: Protocol::Responses,
            json: value,
        };
    }
    match value {
        Value::String(choice) => match choice.as_str() {
            "none" => ToolChoice::None,
            "required" => ToolChoice::Required,
            _ => ToolChoice::Auto,
        },
        Value::Object(map) => {
            if let Some(name) = map.get("name").and_then(Value::as_str) {
                ToolChoice::Named(name.to_owned())
            } else {
                ToolChoice::Native {
                    protocol: Protocol::Responses,
                    json: Value::Object(map),
                }
            }
        }
        other => ToolChoice::Native {
            protocol: Protocol::Responses,
            json: other,
        },
    }
}

fn encode_tool_choice(choice: &ToolChoice, cx: &AdapterContext) -> Result<Value> {
    match choice {
        ToolChoice::Auto => Ok(Value::String("auto".to_owned())),
        ToolChoice::None => Ok(Value::String("none".to_owned())),
        ToolChoice::Required => Ok(Value::String("required".to_owned())),
        ToolChoice::Named(name) => Ok(json!({"type":"function","name":name})),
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
        effort: wire::take_string(&mut map, "effort"),
        budget_tokens: None,
        summary: wire::take_string(&mut map, "summary"),
        extra: wire::extra_fields(map),
    })
}

/// Encodes `reasoning`.
///
/// A Responses client's own values pass through unchanged. Otherwise the
/// effort is normalized to a level `OpenAI` accepts, or derived from a
/// thinking budget, which Responses has no field for.
fn encode_reasoning(
    reasoning: &ReasoningParams,
    native: bool,
    cx: &AdapterContext,
) -> Result<Value> {
    let mut map = match reasoning.extra.as_ref() {
        Some(extra) if extra.protocol == Protocol::Responses => extra.fields.clone(),
        Some(extra) if !extra.fields.is_empty() => {
            cx.diagnose(
                DiagnosticKind::Dropped,
                Protocol::Responses,
                "reasoning",
                "reasoning extension belongs to another protocol",
            )?;
            Map::new()
        }
        _ => Map::new(),
    };
    if !native
        && let Some(label) = reasoning.effort.as_deref()
        && normalize_effort(label).is_none()
    {
        cx.diagnose(
            DiagnosticKind::Dropped,
            Protocol::Responses,
            "reasoning.effort",
            format!("unknown effort `{label}` was omitted"),
        )?;
    }
    let effort = wire_effort(reasoning, native);
    if let Some(effort) = effort {
        map.insert("effort".to_owned(), Value::String(effort.to_owned()));
    }
    if let Some(summary) = &reasoning.summary {
        // Responses has no hidden mode: hiding is leaving the summary out.
        let summary = match (native, summary_visible(summary)) {
            (true, _) | (false, None) => Some(summary.as_str()),
            (false, Some(false)) => None,
            (false, Some(true)) if matches!(summary.as_str(), "auto" | "concise" | "detailed") => {
                Some(summary.as_str())
            }
            (false, Some(true)) => Some("auto"),
        };
        if let Some(summary) = summary {
            map.insert("summary".to_owned(), Value::String(summary.to_owned()));
        }
    }
    if let Some(budget) = reasoning.budget_tokens {
        let explicit = reasoning
            .effort
            .as_deref()
            .and_then(normalize_effort)
            .is_some();
        let message = match effort {
            Some(_) if explicit => {
                "fixed reasoning budgets are not supported; the requested effort was used"
                    .to_owned()
            }
            Some(effort) => format!(
                "fixed reasoning budget {budget} is not supported; effort `{effort}` was derived from it"
            ),
            None => "fixed reasoning budgets are not supported and were omitted".to_owned(),
        };
        cx.diagnose(
            DiagnosticKind::Approximated,
            Protocol::Responses,
            "reasoning.budget_tokens",
            message,
        )?;
    }
    Ok(Value::Object(map))
}

fn wire_effort(reasoning: &ReasoningParams, native: bool) -> Option<&str> {
    if native
        || reasoning
            .extra
            .as_ref()
            .is_some_and(|extra| extra.nested.contains_key(RETRY_EFFORT))
    {
        return reasoning.effort.as_deref();
    }
    match requested_effort(reasoning) {
        Some("max") => Some("xhigh"),
        effort => effort,
    }
}

const EFFORTS: [&str; 7] = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];

#[derive(Debug, Clone, Copy)]
struct SupportedEfforts([bool; EFFORTS.len()]);

impl SupportedEfforts {
    fn replacement(self, effort: &str) -> Option<&'static str> {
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
        if rejects_cache_breakpoint(error) && remove_cache_breakpoint(request) {
            if let Some(upstream) = upstream {
                let key = (upstream.clone(), request.body().model.clone());
                self.rejected_cache_breakpoints
                    .insert(key, (), Instant::now());
            }
            return true;
        }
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

fn request_wire_effort(request: &http::Request<ModelRequest>) -> Option<&str> {
    wire_effort(
        request.body().reasoning.as_ref()?,
        responses_source(request),
    )
}

fn responses_source(request: &http::Request<ModelRequest>) -> bool {
    request
        .context()
        .and_then(crate::RequestContext::endpoint)
        .is_some_and(|endpoint| endpoint.protocol() == Protocol::Responses)
}

fn rejects_cache_breakpoint(error: &ApiError) -> bool {
    if error.kind != ApiErrorKind::InvalidRequest {
        return false;
    }
    let names_field = |text: &str| text.contains(CACHE_BREAKPOINT) || text.contains(CACHE_OPTIONS);
    if error.param.as_deref().is_some_and(names_field) {
        return true;
    }
    let message = error.message.to_ascii_lowercase();
    names_field(&message)
        && [
            "unknown",
            "unrecognized",
            "unsupported",
            "not supported",
            "unexpected",
            "extra fields",
        ]
        .iter()
        .any(|phrase| message.contains(phrase))
}

fn remove_cache_breakpoint(request: &mut http::Request<ModelRequest>) -> bool {
    if !request
        .context()
        .and_then(crate::RequestContext::endpoint)
        .is_some_and(|endpoint| endpoint.protocol() == Protocol::Messages)
        || !supports_cache_breakpoints(&request.body().model)
        || !request.body().instructions.iter().all(is_instruction_text)
        || system_cache_breakpoint(&request.body().instructions).is_none()
    {
        return false;
    }
    for block in &mut request.body_mut().instructions {
        if let ContentBlock::Text {
            extra: Some(extra), ..
        } = block
            && extra.protocol == Protocol::Messages
        {
            extra.fields.remove(CACHE_CONTROL);
        }
    }
    request.context_mut().diagnostics().push(
        Diagnostic::builder()
            .kind(DiagnosticKind::Dropped)
            .protocol(Protocol::Responses)
            .path(CACHE_BREAKPOINT)
            .message("omitted an explicit cache breakpoint unsupported by the upstream")
            .build(),
    );
    true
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
    let Some(reasoning) = request.body_mut().reasoning.as_mut() else {
        return false;
    };
    let Some(rejected) = wire_effort(reasoning, native) else {
        return false;
    };
    let Some(replacement) = allowed.replacement(rejected) else {
        return false;
    };
    let message = match source {
        RepairSource::Cache => format!(
            "upstream previously reported effort `{rejected}` as unsupported, using `{replacement}`"
        ),
        RepairSource::Rejection => {
            format!("upstream rejected effort `{rejected}`; retrying at `{replacement}`")
        }
    };
    if !native && rejected == "none" && reasoning.summary.is_none() {
        // Preserve the client's original visibility on the repaired turn.
        reasoning.summary = Some("none".to_owned());
    }
    reasoning.effort = Some(replacement.to_owned());
    if replacement == "max" && !native {
        // The provider explicitly advertised max, so send it verbatim.
        let protocol = reasoning
            .extra
            .as_ref()
            .map_or(Protocol::Responses, |extra| extra.protocol);
        Extra::mark(&mut reasoning.extra, protocol, RETRY_EFFORT);
    }
    request.context_mut().diagnostics().push(
        Diagnostic::builder()
            .kind(DiagnosticKind::Approximated)
            .protocol(Protocol::Responses)
            .path("reasoning.effort")
            .message(message)
            .build(),
    );
    true
}

fn supported_efforts(error: &ApiError, rejected: &str) -> Option<SupportedEfforts> {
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
        if refusal.split(['\'', '"', '`']).nth(1) != Some(rejected) {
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
            allowed[EFFORTS.iter().position(|effort| *effort == word)?] = true;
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
        .and_then(|value| crate::tool::decode_flat_output_format(value, Protocol::Responses));
    (format, map)
}

fn encode_output_format(format: &OutputFormat) -> Value {
    let mut map = Extra::owned_fields(format.extra.as_ref(), Protocol::Responses);
    map.insert(
        "type".to_owned(),
        Value::String(
            match format.kind {
                OutputFormatKind::Text => "text",
                OutputFormatKind::JsonObject => "json_object",
                OutputFormatKind::JsonSchema => "json_schema",
            }
            .to_owned(),
        ),
    );
    if let Some(schema) = &format.schema {
        map.insert("schema".to_owned(), schema.clone());
    }
    if let Some(name) = &format.name {
        map.insert("name".to_owned(), Value::String(name.clone()));
    }
    if let Some(strict) = format.strict {
        map.insert("strict".to_owned(), Value::Bool(strict));
    }
    Value::Object(map)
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
        extra: wire::extra_fields(extra),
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
    let mut map = Extra::owned_fields(usage.extra.as_ref(), Protocol::Responses);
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
        role: Role::Assistant,
        content: response.content.clone(),
        extra: None,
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

pub(crate) fn stop_reason(incomplete: bool, details: Option<&Value>) -> StopReason {
    if !incomplete {
        return StopReason::EndTurn;
    }
    match details
        .and_then(|details| details.get("reason"))
        .and_then(Value::as_str)
    {
        Some("max_output_tokens") => StopReason::MaxTokens,
        Some("content_filter") => StopReason::ContentFilter,
        _ => StopReason::Incomplete,
    }
}

pub(crate) const fn is_incomplete(reason: &StopReason) -> bool {
    matches!(
        reason,
        StopReason::Incomplete | StopReason::MaxTokens | StopReason::ContentFilter
    )
}

pub(crate) fn apply_incomplete_details(reason: &StopReason, object: &mut Map<String, Value>) {
    let reason = match reason {
        StopReason::MaxTokens => "max_output_tokens",
        StopReason::ContentFilter => "content_filter",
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
    for (key, value) in extra_map(response.extra.as_ref(), cx, "response.extra")? {
        object.insert(key, value);
    }
    if let Some(tier) = &response.service_tier {
        object.insert("service_tier".to_owned(), Value::String(tier.clone()));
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
    object.insert(
        "status".to_owned(),
        Value::String(
            if is_incomplete(&response.stop_reason) {
                "incomplete"
            } else {
                "completed"
            }
            .to_owned(),
        ),
    );
    object.insert("model".to_owned(), Value::String(response.model.clone()));
    Ok(object)
}

pub(crate) fn extra_map(
    extra: Option<&Extra>,
    cx: &AdapterContext,
    path: &str,
) -> Result<Map<String, Value>> {
    let mut fields = Extra::fields_for(extra, Protocol::Responses, cx, path)?;
    fields.retain(|key, _| !key.starts_with(INTERNAL));
    Ok(fields)
}

pub(crate) fn with_extra(
    value: Value,
    extra: Option<&Extra>,
    cx: &AdapterContext,
    path: &str,
) -> Result<Value> {
    if let Some(extra) =
        extra.filter(|extra| extra.fields.keys().any(|key| key.starts_with(INTERNAL)))
    {
        let mut extra = extra.clone();
        extra.fields.retain(|key, _| !key.starts_with(INTERNAL));
        return Extra::merge_into(value, Some(&extra), Protocol::Responses, cx, path);
    }
    Extra::merge_into(value, extra, Protocol::Responses, cx, path)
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

/// Prefix of extension fields this adapter keeps for itself.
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

pub(crate) const PHASE_COMMENTARY: &str = "commentary";
pub(crate) const PHASE_FINAL: &str = "final_answer";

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
            item["phase"] = json!(PHASE_COMMENTARY);
        } else if Some(index) == last && completed {
            item["phase"] = json!(PHASE_FINAL);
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

/// Whether an instruction block reads as `instructions` text.
const fn is_instruction_text(block: &ContentBlock) -> bool {
    matches!(
        block,
        ContentBlock::Text { .. } | ContentBlock::Refusal { .. } | ContentBlock::Reasoning { .. }
    )
}

type FoldedTurns<'a> = (
    std::borrow::Cow<'a, [ContentBlock]>,
    std::borrow::Cow<'a, [Message]>,
);

/// Folds a translated request's system and developer messages into instructions.
///
/// The `ChatGPT` backend takes user, assistant, and developer input items only,
/// and another protocol's system message is its harness's prompt, not a
/// Responses instruction item. Leading ones join the request's instructions. Later ones
/// keep their place as a user message holding a system reminder.
fn fold_system_turns<'a>(req: &'a ModelRequest, cx: &AdapterContext) -> Result<FoldedTurns<'a>> {
    use std::borrow::Cow;
    if !req
        .messages
        .iter()
        .any(|message| message.role.is_instruction())
    {
        return Ok((
            Cow::Borrowed(req.instructions.as_slice()),
            Cow::Borrowed(req.messages.as_slice()),
        ));
    }
    let mut instructions = req.instructions.clone();
    let mut messages = Vec::with_capacity(req.messages.len());
    let (prefix, _) = Message::split_instruction_prefix(&req.messages);
    for (index, message) in req.messages.iter().enumerate() {
        if !message.role.is_instruction() {
            messages.push(message.clone());
            continue;
        }
        let leading = index < prefix.len();
        let path = format!("input[{index}].role");
        if leading && message.content.iter().all(is_instruction_text) {
            cx.diagnose(
                DiagnosticKind::Approximated,
                Protocol::Responses,
                path,
                "a leading system message joined the instructions",
            )?;
            instructions.extend(message.content.iter().cloned());
        } else if leading {
            messages.push(Message {
                role: Role::Developer,
                ..message.clone()
            });
        } else {
            cx.diagnose(
                DiagnosticKind::Approximated,
                Protocol::Responses,
                path,
                "a system message after the conversation began was sent as a user reminder",
            )?;
            let (text, rest): (Vec<_>, Vec<_>) = message
                .content
                .iter()
                .cloned()
                .partition(is_instruction_text);
            let mut content = vec![ContentBlock::text(format!(
                "<system-reminder>\n{}\n</system-reminder>",
                blocks_text(&text)
            ))];
            content.extend(rest);
            messages.push(Message {
                role: Role::User,
                content,
                extra: None,
            });
        }
    }
    Ok((Cow::Owned(instructions), Cow::Owned(messages)))
}

fn blocks_text(blocks: &[ContentBlock]) -> String {
    let mut output = String::new();
    for (index, block) in blocks.iter().enumerate() {
        if index != 0 {
            output.push('\n');
        }
        match block {
            ContentBlock::Text { text, .. }
            | ContentBlock::Refusal { text, .. }
            | ContentBlock::Reasoning { text, .. } => output.push_str(text),
            other => write!(output, "[{} content]", other.kind()).expect("writing to String"),
        }
    }
    output
}

// GPT-5.6 introduced explicit cache breakpoints on input content blocks.
pub(crate) fn supports_cache_breakpoints(model: &str) -> bool {
    let model = model.rsplit('/').next().unwrap_or(model);
    let Some((family, version)) = model.split_once('-') else {
        return false;
    };
    if !family.eq_ignore_ascii_case("gpt") {
        return false;
    }
    let version = version.split('-').next().unwrap_or_default();
    let (major, minor) = version.split_once('.').unwrap_or((version, "0"));
    match (major.parse::<u32>(), minor.parse::<u32>()) {
        (Ok(major), Ok(minor)) => (major, minor) >= (5, 6),
        _ => false,
    }
}

pub(crate) fn cache_write_hint(body: &Map<String, Value>) -> crate::CacheWriteHint {
    use crate::{CacheWriteHint, json::array};

    let options = match body.get(CACHE_OPTIONS) {
        None | Some(Value::Null) => None,
        Some(Value::Object(options)) => Some(options),
        _ => return CacheWriteHint::Unknown,
    };
    let default = cache_ttl(options.and_then(|value| value.get("ttl")), Some(1800));
    let implicit = match options.and_then(|value| value.get("mode")) {
        None => Some(default),
        Some(mode) if mode == "implicit" => Some(default),
        Some(mode) if mode == "explicit" => None,
        _ => return CacheWriteHint::Unknown,
    };
    let breakpoints = array(body.get("input"))
        .iter()
        .flat_map(|item| std::iter::once(item).chain(array(item.get("content"))))
        .filter_map(|item| item.get(CACHE_BREAKPOINT))
        .map(|breakpoint| cache_ttl(breakpoint.as_object()?.get("ttl"), default));
    CacheWriteHint::from_lifetimes(implicit.into_iter().chain(breakpoints))
}

fn cache_ttl(value: Option<&Value>, default: Option<u64>) -> Option<u64> {
    match value {
        None => default,
        Some(Value::String(ttl)) => match ttl.as_str() {
            "30m" => Some(1800),
            "12h" => Some(43200),
            _ => None,
        },
        _ => None,
    }
}

fn system_cache_breakpoint(blocks: &[ContentBlock]) -> Option<usize> {
    blocks.iter().rposition(|block| {
        let ContentBlock::Text { extra, .. } = block else {
            return false;
        };
        Extra::field_for(extra.as_ref(), Protocol::Messages, CACHE_CONTROL)
            .and_then(|control| control.get("type"))
            .and_then(Value::as_str)
            == Some("ephemeral")
    })
}

fn encode_instructions(
    req: &ModelRequest,
    client: Option<&ClientContext>,
    instructions: &[ContentBlock],
    body: &mut Map<String, Value>,
    cx: &AdapterContext,
) -> Result<Vec<Value>> {
    if instructions.is_empty() {
        return Ok(Vec::new());
    }
    if !instructions.iter().all(is_instruction_text) {
        cx.diagnose(
            DiagnosticKind::Approximated,
            Protocol::Responses,
            "instructions",
            "instructions with non-text content were sent as a developer message",
        )?;
        return encode_message_items(
            &Message {
                role: Role::Developer,
                content: instructions.to_vec(),
                extra: None,
            },
            cx,
            ItemTarget::Request,
        );
    }
    let source = client.map(|client| client.endpoint().protocol());
    if !supports_cache_breakpoints(&req.model) || source == Some(Protocol::Responses) {
        body.insert(
            "instructions".to_owned(),
            Value::String(blocks_text(instructions)),
        );
        return Ok(Vec::new());
    }
    let breakpoint = (source == Some(Protocol::Messages))
        .then(|| system_cache_breakpoint(&req.instructions))
        .flatten();
    if breakpoint.is_some() {
        body.insert(CACHE_OPTIONS.to_owned(), json!({"mode":"implicit"}));
    }
    Ok(vec![developer_instructions(instructions, breakpoint)])
}

fn developer_instructions(blocks: &[ContentBlock], breakpoint: Option<usize>) -> Value {
    let content = if let Some(index) = breakpoint {
        let (prefix, tail) = blocks.split_at(index + 1);
        let mut marked = json!({"type":"input_text", "text":blocks_text(prefix)});
        marked[CACHE_BREAKPOINT] = json!({"mode":"explicit"});
        let mut content = vec![marked];
        if !tail.is_empty() {
            content.push(json!({"type":"input_text", "text":format!("\n{}", blocks_text(tail))}));
        }
        content
    } else {
        vec![json!({"type":"input_text", "text":blocks_text(blocks)})]
    };
    json!({"type":"message", "role":"developer", "content":content})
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

pub(crate) fn decode_openai_error(status: StatusCode, body: &[u8]) -> ApiError {
    let value: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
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
            .or_insert_with(|| Value::String("auto".to_owned()));
    }
    if req.continuation.is_none() {
        object.entry("store").or_insert(Value::Bool(false));
    }
    let reasoning = req
        .reasoning
        .as_ref()
        .is_some_and(|reasoning| requested_effort(reasoning) != Some("none"))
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
