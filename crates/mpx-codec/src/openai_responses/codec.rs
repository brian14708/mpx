use crate::error::ApiErrorDetails as _;
use crate::extensions::WireFields as _;
use serde::Deserialize;
use serde_with::{DeserializeFromStr, SerializeDisplay};
use strum::{AsRefStr, Display, EnumString};

use http::StatusCode;
use serde_json::value::RawValue;
use serde_json::{Map, Value, json};

use crate::json::{insert_option, take_array, take_object, take_str};
use crate::{
    ClientContext, Codec, CodecContext, Endpoint, Error, Result, StreamDecoder, StreamEncoder,
    openai_responses::{
        ResponseEcho, additional_tools,
        stream::{ResponsesStreamDecoder, ResponsesStreamEncoder},
        wire::{
            self, IncompleteReason, MessagePhase, ResponseStatus, ResponsesRequest, ResponsesUsage,
            ToolCallKind,
        },
    },
    provider::{encode_effort, encode_summary},
    response::{has_tool_calls, normalize_tool_stop_reason},
    session::{session_id_field, take_session_id},
    transcoder::unix_now,
};
use mpx_model::{
    ApiError, ApiErrorKind, Block, CacheWrite, DiagnosticKind, Extensions, MediaSource, Message,
    ModelRequest, ModelResponse, OutputFormat, Protocol, ReasoningParams, ReasoningSeal,
    RefusalCause, Role, SamplingParams, SearchResult, StopReason, Tool, ToolArguments, ToolCallId,
    ToolChoice, Usage,
};

const COMPACTION_OBJECT: &str = "response.compaction";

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

/// Sans-IO codec for `OpenAI` Responses.
#[derive(Debug)]
pub(crate) struct ResponsesCodec;

impl Codec for ResponsesCodec {
    fn decode_request(
        &self,
        endpoint: &Endpoint,
        body: &RawValue,
        cx: &CodecContext,
    ) -> Result<ModelRequest> {
        let mut wire: ResponsesRequest = crate::json::from_raw(Protocol::Responses, body)?;
        let compact = endpoint.is_compaction();
        if compact && wire.stream == Some(true) {
            return Err(Error::invalid_request(
                Protocol::Responses,
                "Responses compaction does not support streaming",
            ));
        }
        if wire.extra.contains_key("user") {
            return Err(Error::InvalidRequest {
                protocol: Some(Protocol::Responses),
                message: "Responses uses safety_identifier for end-user identification".to_owned(),
            });
        }
        let reasoning = wire
            .reasoning
            .and_then(|value| decode_reasoning(value, &mut wire.extra));
        let (output_format, text_extra) = wire.text.map_or_else(|| (None, Map::new()), decode_text);
        let mut extra = wire.extra;
        let service_tier = crate::openai_shared::take_service_tier(&mut extra);
        if !compact {
            insert_option(&mut extra, "store", wire.store.map(Value::Bool));
        }
        if !compact && !text_extra.is_empty() {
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
            Value::String(text) => vec![
                Message::builder()
                    .protocol(Protocol::Responses)
                    .role(Role::User)
                    .content(vec![Block::text(text)])
                    .build(),
            ],
            Value::Array(mut items) => {
                additional_tools::lift(&mut items, &mut tools, &mut extensions);
                decode_input_items(items, !compact)
            }
            Value::Null => Vec::new(),
            value => vec![
                Message::builder()
                    .protocol(Protocol::Responses)
                    .role(Role::User)
                    .content(vec![Block::native(Protocol::Responses, value, vec![])])
                    .build(),
            ],
        };
        crate::tool::resolve_history_ids(&mut messages, Protocol::Responses, cx)?;
        if let Some(value) = wire.instructions {
            let content = decode_instruction_content(value);
            if !content.is_empty() {
                let instruction = Message::request_instruction(content);
                if instructions_follow_input(wire.model.as_deref()) {
                    messages.push(instruction);
                } else {
                    messages.insert(0, instruction);
                }
            }
        }
        Ok(ModelRequest::builder()
            .protocol(Protocol::Responses)
            .model(wire.model.unwrap_or_default())
            .maybe_session_id(session_id)
            .messages(messages)
            .tools(tools)
            .maybe_tool_choice(tool_choice)
            .sampling(
                SamplingParams::builder()
                    .maybe_max_output_tokens(wire.max_output_tokens)
                    .maybe_temperature(wire.temperature)
                    .maybe_top_p(wire.top_p)
                    .build(),
            )
            .maybe_reasoning(reasoning)
            .maybe_output_format(output_format)
            .maybe_parallel_tool_calls(wire.parallel_tool_calls)
            .stream(wire.stream.unwrap_or(false))
            .metadata(metadata)
            .maybe_previous_response_id(wire.previous_response_id)
            .extensions(extensions)
            .maybe_service_tier(service_tier)
            .build())
    }

    fn encode_request(
        &self,
        endpoint: &Endpoint,
        req: &ModelRequest,
        cx: &CodecContext,
    ) -> Result<http::Request<Box<RawValue>>> {
        let body = encode_responses_request(endpoint, req, cx)?;
        let path = match endpoint {
            Endpoint::CountTokens { .. } => "/v1/responses/input_tokens",
            Endpoint::ResponsesCompaction => "/v1/responses/compact",
            _ => "/v1/responses",
        };
        crate::transcoder::json_request(
            path,
            endpoint.stream(),
            crate::json::to_raw(Protocol::Responses, &body)?,
        )
    }

    fn decode_response(&self, body: &RawValue, cx: &CodecContext) -> Result<ModelResponse> {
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
            .map_err(|error| wire::json_error(&error))?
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
        let service_tier = take_str(&mut map, "service_tier").map(mpx_model::EnumToken::parse_text);
        let output = take_array(&mut map, "output");
        let mut content: Vec<Block> =
            if map.get("object").and_then(Value::as_str) == Some(COMPACTION_OBJECT) {
                // The output is a replayable input window. Preserve each item, including its role.
                output
                    .into_iter()
                    .map(|item| Block::native(Protocol::Responses, item, vec![]))
                    .collect()
            } else {
                output
                    .into_iter()
                    .zip(0_u32..)
                    .flat_map(|(item, index)| decode_output_item(index, item))
                    .collect()
            };
        let usage = map
            .remove("usage")
            .filter(|value| !value.is_null())
            .map(|value| {
                serde_json::from_value::<ResponsesUsage>(value)
                    .map_err(|error| wire::json_error(&error))
            })
            .transpose()?
            .map(decode_usage)
            .unwrap_or_default();
        for block in &mut content {
            crate::tool::resolve_reply_id(block, Protocol::Responses, cx)?;
        }
        let has_tool_calls = has_tool_calls(&content);
        let stop_reason = match status {
            None => crate::response::inferred_stop_reason(has_tool_calls),
            Some(ResponseStatus::Completed) => {
                mpx_model::EnumToken::with_text(StopReason::EndTurn, "completed")
            }
            Some(ResponseStatus::Incomplete) => stop_reason(true, map.get("incomplete_details")),
            Some(status) => {
                map.insert("status".to_owned(), json!(status));
                mpx_model::EnumToken::unknown(status.to_string())
            }
        };
        let stop_reason = normalize_tool_stop_reason(stop_reason, has_tool_calls);
        Ok(ModelResponse::builder()
            .protocol(Protocol::Responses)
            .id(id)
            .model(model)
            .maybe_service_tier(service_tier)
            .content(content)
            .stop_reason(stop_reason)
            .usage(usage)
            .extensions(wire::extra_fields(map))
            .build())
    }

    fn decode_error(&self, status: StatusCode, body: &RawValue) -> ApiError {
        decode_openai_error(status, body)
    }

    fn encode_response(
        &self,
        response: &ModelResponse,
        client: &ClientContext,
        cx: &CodecContext,
    ) -> Result<Box<RawValue>> {
        let object = if client.endpoint().is_compaction() {
            compaction_object(response, cx)?
        } else {
            response_object(response, client, cx)?
        };
        crate::json::to_raw(Protocol::Responses, &object)
    }

    fn encode_error(&self, error: &ApiError) -> Box<RawValue> {
        let (kind, code) = error_type_code(error);
        let param = error.param.as_deref().or_else(|| {
            (code.as_deref() == Some("previous_response_not_found"))
                .then_some("previous_response_id")
        });
        let mut body =
            json!({"error":{"message":error.message,"type":kind,"param":param,"code":code}});
        if let Some(millis) = crate::error::retry_after_millis(error) {
            body["retry_after_ms"] = json!(millis);
        }
        serde_json::value::to_raw_value(&body).expect("JSON value")
    }

    fn stream_decoder(&self) -> Box<dyn StreamDecoder> {
        Box::new(ResponsesStreamDecoder::new())
    }
    fn stream_encoder(&self, client: &ClientContext) -> Box<dyn StreamEncoder> {
        Box::new(ResponsesStreamEncoder::new(client))
    }
}

#[derive(Debug)]
pub(crate) struct DecodedItem(
    pub(crate) mpx_model::EnumToken<Role>,
    pub(crate) Vec<Block>,
    pub(crate) Extensions,
);

#[expect(
    clippy::too_many_lines,
    reason = "request encoding keeps Responses fields and translation together"
)]
fn encode_responses_request(
    endpoint: &Endpoint,
    req: &ModelRequest,
    cx: &CodecContext,
) -> Result<Map<String, Value>> {
    let compact = endpoint.is_compaction();
    let mut object = crate::openai_shared::wire_fields_for_openai(
        &req.extensions,
        Protocol::Responses,
        cx,
        "request.extra",
    )?;
    object.remove("previous_response_id");
    object.remove("instructions");
    let model = if compact && req.model.is_empty() {
        Value::Null
    } else {
        Value::String(req.model.clone())
    };
    object.insert("model".to_owned(), model);
    if !endpoint.is_count_tokens() {
        crate::openai_shared::put_service_tier(req, Protocol::Responses, &mut object, cx)?;
    }
    let source = cx.source_protocol();
    let translated = source.is_some_and(|protocol| protocol != Protocol::Responses);
    let mut input = encode_request_input(req, source, &mut object, cx)?;
    let (tools, additional_tools) = additional_tools::encode(req, cx)?;
    if !compact && let Some(choice) = &req.tool_choice {
        let declared = tools
            .iter()
            .flatten()
            .chain(
                additional_tools
                    .iter()
                    .flat_map(|item| crate::json::array(item.get("tools"))),
            )
            .filter(|tool| tool.is_object());
        let named_kind = match choice.value() {
            Some(ToolChoice::Named(_) | ToolChoice::AllowedFunctions { .. }) => Some("function"),
            Some(ToolChoice::NamedCustom(_)) => Some("custom"),
            _ => None,
        };
        endpoint.validate_callable(
            choice.value(),
            declared
                .clone()
                .filter(|tool| named_kind.is_none_or(|kind| tool["type"] == kind))
                .map(|tool| tool["name"].as_str()),
        )?;
        object.insert(
            "tool_choice".to_owned(),
            match choice.value() {
                Some(choice) => encode_tool_choice(choice, declared, cx)?,
                None => json!(choice.text()),
            },
        );
    }
    if let Some(item) = additional_tools {
        input.insert(0, item);
    }
    if !compact || !input.is_empty() {
        object.insert("input".to_owned(), Value::Array(input));
    }
    if let Some(tools) = tools {
        object.insert("tools".to_owned(), Value::Array(tools));
    }
    if let Some(id) = &req.previous_response_id {
        object.insert("previous_response_id".to_owned(), json!(id));
    } else if translated && !compact && !endpoint.is_count_tokens() {
        object.entry("store").or_insert(Value::Bool(false));
    }
    if let Some(reasoning) = &req.reasoning {
        object.insert("reasoning".to_owned(), encode_reasoning(reasoning, cx)?);
    }
    if compact {
        return Ok(object);
    }
    insert_option(
        &mut object,
        "parallel_tool_calls",
        req.parallel_tool_calls.map(Value::Bool),
    );
    if let Some(format) = &req.output_format {
        let mut text = take_object(&mut object, "text");
        text.insert("format".to_owned(), encode_output_format(format, cx)?);
        object.insert("text".to_owned(), Value::Object(text));
    }
    if endpoint.is_count_tokens() {
        object.retain(|key, _| {
            matches!(
                key.as_str(),
                "access_programs"
                    | "conversation"
                    | "input"
                    | "instructions"
                    | "model"
                    | "parallel_tool_calls"
                    | "personality"
                    | "previous_response_id"
                    | "reasoning"
                    | "text"
                    | "tool_choice"
                    | "tools"
                    | "truncation"
            )
        });
    } else {
        object.insert("stream".to_owned(), Value::Bool(req.stream));
        diagnose_unsupported_sampling(req, cx)?;
        insert_option(
            &mut object,
            "max_output_tokens",
            req.sampling.max_output_tokens.map(Value::from),
        );
        let controls =
            crate::provider::SamplingControls::for_target(&req.sampling, Protocol::Responses, cx)?;
        insert_option(
            &mut object,
            "temperature",
            controls.temperature.map(Value::from),
        );
        insert_option(&mut object, "top_p", controls.top_p.map(Value::from));
        insert_option(
            &mut object,
            "metadata",
            crate::openai_shared::metadata(req).map(Value::Object),
        );
    }
    Ok(object)
}

fn decode_input_items(items: Vec<Value>, merge_adjacent: bool) -> Vec<Message> {
    // Keep system items as messages so Responses can restore their position in input.
    let mut messages: Vec<Message> = Vec::with_capacity(items.len());
    for item in items {
        let message = item.get("type").is_none_or(|kind| kind == "message");
        let DecodedItem(role, blocks, extensions) = decode_item(item);
        if merge_adjacent
            && !message
            && matches!(role.value(), Some(Role::Assistant | Role::Tool))
            && let Some(last) = messages.last_mut()
            && last.role.value() == role.value()
        {
            last.content.extend(blocks);
            last.extensions.extend_from(extensions);
            continue;
        }
        messages.push(
            Message::builder()
                .protocol(Protocol::Responses)
                .role(role)
                .content(blocks)
                .extensions(extensions)
                .build(),
        );
    }
    messages
}

// A response is a flat sequence of editable blocks. Keep the enclosing
// message's fields on its first part and a group key on each subsequent
// part so edits and conversion to request history preserve item boundaries.
pub(super) const MESSAGE_PART: &str = "mpx.responses.message";

#[derive(Clone, Copy)]
pub(super) struct MessagePart<'a> {
    pub output: u32,
    pub index: u32,
    pub fields: Option<&'a Map<String, Value>>,
    pub count: Option<usize>,
}

impl<'a> MessagePart<'a> {
    pub(super) fn read(extensions: &'a Extensions) -> Option<Self> {
        let part = extensions.namespace(MESSAGE_PART)?;
        Some(Self {
            output: u32::try_from(part.get("output")?.as_u64()?).ok()?,
            index: u32::try_from(part.get("index")?.as_u64()?).ok()?,
            fields: part.get("fields").and_then(Value::as_object),
            count: part
                .get("count")
                .and_then(Value::as_u64)
                .and_then(|n| usize::try_from(n).ok()),
        })
    }
}

pub(super) fn message_part(
    output: u32,
    index: u32,
    fields: Option<&Map<String, Value>>,
    count: Option<usize>,
) -> Map<String, Value> {
    let mut part = Map::from_iter([
        ("output".to_owned(), Value::from(output)),
        ("index".to_owned(), Value::from(index)),
    ]);
    if index == 0 {
        if let Some(fields) = fields.filter(|fields| !fields.is_empty()) {
            part.insert("fields".to_owned(), Value::Object(fields.clone()));
        }
        insert_option(&mut part, "count", count.map(Value::from));
    }
    part
}

fn decode_output_item(output: u32, item: Value) -> Vec<Block> {
    let message = item.get("type").is_none_or(|kind| kind == "message");
    let DecodedItem(_, mut blocks, extensions) = decode_item(item);
    if message {
        let fields = extensions.wire(Protocol::Responses);
        let count = blocks.len();
        for (index, block) in (0_u32..).zip(&mut blocks) {
            if let Some(extensions) = block.extensions_mut() {
                extensions.insert_namespace(
                    MESSAGE_PART,
                    message_part(output, index, fields, Some(count)),
                );
            }
        }
    }
    blocks
}

fn decode_instruction_content(value: Value) -> Vec<Block> {
    match value {
        Value::String(text) => vec![Block::text(text)],
        Value::Array(parts) => parts.into_iter().map(decode_content_part).collect(),
        other => vec![Block::native(Protocol::Responses, other, vec![])],
    }
}

// GPT-6.2 and later apply request-only instructions after the conversation input.
fn instructions_follow_input(model: Option<&str>) -> bool {
    let Some(version) = model
        .and_then(|model| model.rsplit('/').next())
        .and_then(|model| model.strip_prefix("gpt-"))
    else {
        return false;
    };
    let mut parts = version.split(['.', '-']);
    let major = parts.next().and_then(|part| part.parse::<u16>().ok());
    let minor = parts.next().and_then(|part| part.parse::<u16>().ok());
    major.is_some_and(|major| major > 6 || (major == 6 && minor.is_some_and(|minor| minor >= 2)))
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

pub(super) fn is_empty_reasoning_text_item(item: &Value) -> bool {
    item.get("type").and_then(Value::as_str) == Some("reasoning_text")
        && item
            .get("text")
            .and_then(Value::as_str)
            .is_none_or(str::is_empty)
}

#[expect(
    clippy::too_many_lines,
    reason = "item decoding is a single exhaustive Responses match"
)]
pub(crate) fn decode_item(value: Value) -> DecodedItem {
    let Value::Object(mut map) = value else {
        return DecodedItem(
            Role::Assistant.into(),
            vec![Block::native(Protocol::Responses, value, vec![])],
            Extensions::new(),
        );
    };
    let kind = wire::take_string(&mut map, "type").unwrap_or_else(|| "message".to_owned());
    // `reasoning_text` is a content-part type. Some Responses relays also
    // emit an empty standalone item between reasoning deltas and the
    // completed reasoning item. It has no output-block meaning on its own;
    // nonempty standalone items remain opaque so no content is lost.
    if kind == "reasoning_text"
        && map
            .get("text")
            .and_then(Value::as_str)
            .is_none_or(str::is_empty)
    {
        return DecodedItem(Role::Assistant.into(), Vec::new(), Extensions::new());
    }
    match kind.parse::<ResponseItemKind>().ok() {
        Some(ResponseItemKind::Message) => {
            let role = match take_str(&mut map, "role") {
                Some(role) if role == "developer" => {
                    mpx_model::EnumToken::with_text(Role::System, "developer")
                }
                Some(role) => role.into(),
                None => Role::User.into(),
            };
            // An empty item still owns its ID and phase, but has no text
            // block to carry them through a flat response or into history.
            if map
                .get("content")
                .and_then(Value::as_array)
                .is_some_and(Vec::is_empty)
            {
                map.insert("type".into(), json!("message"));
                map.insert("role".into(), json!(role.text()));
                return DecodedItem(
                    role,
                    vec![Block::native(
                        Protocol::Responses,
                        Value::Object(map),
                        vec![],
                    )],
                    Extensions::new(),
                );
            }
            let content = match map.remove("content") {
                Some(Value::String(text)) => vec![Block::text(text)],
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
                        .map(Block::text)
                        .collect()
                })
                .unwrap_or_default();
            DecodedItem(
                Role::User.into(),
                vec![Block::native(Protocol::Responses, json, fallback)],
                Extensions::new(),
            )
        }
        Some(ResponseItemKind::FunctionCall | ResponseItemKind::CustomToolCall) => {
            let call_id = wire::take_string(&mut map, "call_id")
                .filter(|id| !id.is_empty())
                .or_else(|| wire::take_string(&mut map, "id"))
                .unwrap_or_default();
            let arguments = if kind == "custom_tool_call" {
                ToolArguments::text(wire::take_string(&mut map, "input").unwrap_or_default())
            } else {
                ToolArguments::json(wire::take_string(&mut map, "arguments").unwrap_or_default())
            };
            let name = wire::take_string(&mut map, "name").unwrap_or_default();
            DecodedItem(
                Role::Assistant.into(),
                vec![Block::ToolCall(mpx_model::ToolCallBlock {
                    executor: mpx_model::ToolExecutor::Client,
                    id: ToolCallId::new(call_id),
                    name: mpx_model::ToolName {
                        local: name,
                        namespace: take_str(&mut map, "namespace").map(String::into_boxed_str),
                    },
                    arguments,
                    seal: None,
                    extensions: wire::extra_fields(map),
                })],
                Extensions::new(),
            )
        }
        // Server searches and their outputs are already executed. Keep the pair
        // as native items, including nullable call IDs, for Responses replay.
        Some(ResponseItemKind::ToolSearchCall)
            if map.get("execution").is_some_and(|v| v == "client") =>
        {
            let call_id = wire::take_string(&mut map, "call_id")
                .filter(|id| !id.is_empty())
                .or_else(|| wire::take_string(&mut map, "id"))
                .unwrap_or_default();
            let arguments = match map.remove("arguments") {
                Some(Value::String(text)) => text,
                Some(Value::Null) | None => "{}".to_owned(),
                Some(value) => value.to_string(),
            };
            map.insert("type".to_owned(), Value::String(kind));
            DecodedItem(
                Role::Assistant.into(),
                vec![Block::ToolCall(mpx_model::ToolCallBlock {
                    executor: mpx_model::ToolExecutor::Client,
                    id: ToolCallId::new(call_id),
                    name: mpx_model::ToolName::new(super::namespace::TOOL_SEARCH.to_owned()),
                    arguments: ToolArguments::json(arguments),
                    seal: None,
                    extensions: wire::extra_fields(map),
                })],
                Extensions::new(),
            )
        }
        Some(ResponseItemKind::ToolSearchOutput)
            if map.get("execution").is_some_and(|v| v == "client")
                || (!map.contains_key("execution")
                    && map.get("call_id").is_some_and(Value::is_string)) =>
        {
            let call_id = wire::take_string(&mut map, "call_id")
                .filter(|id| !id.is_empty())
                .unwrap_or_default();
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

            DecodedItem(
                Role::Tool.into(),
                vec![Block::ToolResult(mpx_model::ToolResultBlock {
                    call_id: ToolCallId::new(call_id),
                    name: Some(super::namespace::TOOL_SEARCH.to_owned()),
                    output: mpx_model::ToolOutput::Discovery(discovered_tools.unwrap_or_default()),
                    status: mpx_model::ToolResultStatus::Unknown,
                    extensions,
                })],
                Extensions::new(),
            )
        }
        Some(ResponseItemKind::FunctionCallOutput | ResponseItemKind::CustomToolCallOutput) => {
            let call_id = wire::take_string(&mut map, "call_id")
                .filter(|id| !id.is_empty())
                .unwrap_or_default();
            if kind == "custom_tool_call_output" {
                map.insert("type".to_owned(), Value::String(kind));
            }
            let output = map.remove("output").unwrap_or(Value::Null);
            let content = match output {
                Value::String(text) => vec![Block::text(text)],
                Value::Array(parts) => parts.into_iter().map(decode_content_part).collect(),
                other => vec![Block::native(Protocol::Responses, other, vec![])],
            };
            DecodedItem(
                Role::Tool.into(),
                vec![Block::ToolResult(mpx_model::ToolResultBlock {
                    call_id: ToolCallId::new(call_id),
                    name: wire::take_string(&mut map, "name"),
                    output: mpx_model::ToolOutput::content(content)
                        .expect("Responses content parts cannot contain tool exchanges"),
                    status: wire::take_bool(&mut map, "is_error").into(),
                    extensions: wire::extra_fields(map),
                })],
                Extensions::new(),
            )
        }
        Some(ResponseItemKind::Reasoning) => {
            let mut summary = Vec::new();
            for part in take_array(&mut map, "summary") {
                if let Value::Object(mut fields) = part
                    && let Some(text) = wire::take_string(&mut fields, "text")
                {
                    fields.remove("type");
                    summary.push(mpx_model::ReasoningSummary {
                        text,
                        extensions: wire::extra_fields(fields),
                    });
                }
            }
            let text = take_array(&mut map, "content")
                .into_iter()
                .filter_map(|value| value.get("text").and_then(Value::as_str).map(str::to_owned))
                .collect::<String>();
            let encrypted = take_str(&mut map, "encrypted_content");
            if let Some(foreign) = encrypted.as_deref().and_then(open_foreign_seal) {
                // A seal this codec carried for another protocol: the block
                // goes back as that provider wrote it.
                return DecodedItem(
                    Role::Assistant.into(),
                    vec![Block::Reasoning(foreign)],
                    Extensions::new(),
                );
            }
            let seal = encrypted.map(|value| {
                let mut seal = ReasoningSeal::new(Protocol::Responses, value);
                seal.item_id = map.get("id").and_then(Value::as_str).map(str::to_owned);
                Box::new(seal)
            });
            let extensions = wire::extra_fields(map);
            let mut reasoning = mpx_model::ReasoningBlock::new(text, summary);
            reasoning
                .set_seal(seal)
                .expect("Responses creates only encrypted-content seals");
            DecodedItem(
                Role::Assistant.into(),
                vec![Block::Reasoning(reasoning.with_extensions(extensions))],
                Extensions::new(),
            )
        }
        Some(ResponseItemKind::WebSearchCall) => {
            // Keep the action variant, additional queries and per-source fields.
            // Only the modeled values move out of the wire fields.
            let mut query = None;
            let mut results = Vec::new();
            if let Some(Value::Object(action)) = map.get_mut("action") {
                query = take_str(action, "query");
                if let Some(Value::Array(sources)) = action.get_mut("sources")
                    && sources.iter().all(Value::is_object)
                {
                    for value in std::mem::take(sources) {
                        let Value::Object(mut fields) = value else {
                            unreachable!()
                        };
                        results.push(
                            SearchResult::builder()
                                .maybe_title(take_str(&mut fields, "title"))
                                .maybe_url(take_str(&mut fields, "url"))
                                .maybe_text(take_str(&mut fields, "text"))
                                .extensions(wire::extra_fields(fields))
                                .build(),
                        );
                    }
                }
            }
            DecodedItem(
                Role::Assistant.into(),
                vec![Block::WebSearchResult(mpx_model::WebSearchResultBlock {
                    call_id: None,
                    query,
                    results,
                    extensions: wire::extra_fields(map),
                })],
                Extensions::new(),
            )
        }
        _ => {
            map.insert("type".to_owned(), Value::String(kind));
            let json = Value::Object(map);
            let role = match json["role"].as_str() {
                Some("developer") => mpx_model::EnumToken::with_text(Role::System, "developer"),
                Some(role) => role.into(),
                None => Role::Assistant.into(),
            };
            DecodedItem(
                role,
                vec![Block::native(Protocol::Responses, json, vec![])],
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

pub(super) fn decode_content_part(value: Value) -> Block {
    decode_part(value, None)
}

pub(super) fn decode_stream_part(value: Value) -> (Block, Vec<mpx_model::TextAnnotation>) {
    let mut pending = Vec::new();
    let block = decode_part(value, Some(&mut pending));
    (block, pending)
}

fn decode_part(value: Value, pending: Option<&mut Vec<mpx_model::TextAnnotation>>) -> Block {
    let Value::Object(mut map) = value else {
        return Block::native(Protocol::Responses, value, vec![]);
    };
    let kind = wire::take_string(&mut map, "type").unwrap_or_default();
    match kind.parse::<ContentPartKind>().ok() {
        Some(ContentPartKind::InputText | ContentPartKind::OutputText | ContentPartKind::Text) => {
            Block::Text(crate::annotation_wire::decode_text(
                wire::take_string(&mut map, "text").unwrap_or_default(),
                wire::extra_fields(map),
                Protocol::Responses,
                pending,
            ))
        }
        Some(ContentPartKind::Refusal) => Block::Refusal(mpx_model::RefusalBlock {
            text: wire::take_string(&mut map, "refusal")
                .or_else(|| wire::take_string(&mut map, "text"))
                .unwrap_or_default(),
            extensions: wire::extra_fields(map),
        }),
        Some(ContentPartKind::InputImage | ContentPartKind::Image) => {
            let source = take_str(&mut map, "file_id").map_or_else(
                || {
                    let url = wire::take_string(&mut map, "image_url")
                        .or_else(|| wire::take_string(&mut map, "url"))
                        .unwrap_or_default();
                    decode_url_source(url)
                },
                |id| MediaSource::File {
                    file_id: id,
                    media_type: None,
                    owner: Some(Protocol::Responses.file_store()),
                },
            );
            let detail = take_label(&mut map, "detail", |text| text.parse().ok());
            let extensions = wire::extra_fields(map);
            Block::Image(mpx_model::ImageBlock {
                source,
                detail,
                extensions,
            })
        }
        Some(ContentPartKind::InputFile | ContentPartKind::File) => {
            let filename = wire::take_string(&mut map, "filename");
            let named = filename
                .as_deref()
                .and_then(crate::media::media_type_of_filename);
            let source = decode_file_source(&mut map, named);
            Block::File(mpx_model::FileBlock {
                source,
                filename,
                extensions: wire::extra_fields(map),
            })
        }
        Some(ContentPartKind::InputAudio | ContentPartKind::Audio) => {
            let data = wire::take_string(&mut map, "data").unwrap_or_default();
            let format = take_str(&mut map, "format");
            Block::Audio(mpx_model::AudioBlock {
                source: MediaSource::Base64 {
                    media_type: format!("audio/{}", format.as_deref().unwrap_or("wav")),
                    data: data.into(),
                },
                format: format.map(mpx_model::EnumToken::parse_text),
                extensions: wire::extra_fields(map),
            })
        }
        _ => {
            map.insert("type".to_owned(), Value::String(kind));
            Block::native(Protocol::Responses, Value::Object(map), vec![])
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

fn decode_file_source(map: &mut Map<String, Value>, named: Option<&str>) -> MediaSource {
    if let Some(id) = take_str(map, "file_id") {
        return MediaSource::File {
            file_id: id,
            media_type: named.map(str::to_owned),
            owner: Some(Protocol::Responses.file_store()),
        };
    }
    if let Some(data) = wire::take_string(map, "file_data") {
        let (given, data) = match crate::media::decode_data_url(&data) {
            Some((given, payload)) => (given.map(str::to_owned), payload.to_owned()),
            None => (None, data),
        };
        return MediaSource::Base64 {
            media_type: given
                .or_else(|| named.map(str::to_owned))
                .or_else(|| crate::media::sniff_base64(&data).map(str::to_owned))
                .unwrap_or_else(|| "application/octet-stream".to_owned()),
            data: data.into(),
        };
    }
    if let Some(url) = wire::take_string(map, "file_url") {
        let named = named.or_else(|| crate::media::media_type_of_url(&url));
        return crate::media::url_source(url, named.map(str::to_owned));
    }
    MediaSource::Base64 {
        media_type: "application/octet-stream".to_owned(),
        data: "".into(),
    }
}

/// Whether items are encoded for an upstream request or a client response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ItemTarget {
    /// Input items sent to a Responses API.
    Request,
    /// Output items returned to a Responses client.
    Response,
}

fn encode_input<'a>(
    messages: impl IntoIterator<Item = &'a Message>,
    translated: bool,
    cx: &CodecContext,
) -> Result<Vec<Value>> {
    let mut input = Vec::new();
    let mut custom_calls = std::collections::HashSet::new();
    for message in messages {
        let developer =
            message.role.is_instruction() && (translated || message.is_request_instruction());
        for mut item in encode_message_items_with_role(
            message,
            cx,
            ItemTarget::Request,
            developer.then_some("developer"),
        )? {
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

pub(crate) fn encode_message_items(
    message: &Message,
    cx: &CodecContext,
    target: ItemTarget,
) -> Result<Vec<Value>> {
    encode_message_items_with_role(message, cx, target, None)
}

#[expect(
    clippy::too_many_lines,
    reason = "message item encoding keeps role grouping and translation together"
)]
fn encode_message_items_with_role(
    message: &Message,
    cx: &CodecContext,
    target: ItemTarget,
    role_override: Option<&str>,
) -> Result<Vec<Value>> {
    let mut items = Vec::new();
    let mut ordinary = Vec::new();
    let mut parent: Option<MessagePart<'_>> = None;
    let assistant = message.role.is(Role::Assistant);
    let flush = |items: &mut Vec<Value>,
                 ordinary: &mut Vec<Value>,
                 parent: Option<MessagePart<'_>>|
     -> Result<()> {
        if !ordinary.is_empty() {
            let role = role_override.unwrap_or_else(|| match message.role.value() {
                Some(Role::System) if message.role.text() == "developer" => "developer",
                Some(role) => role.as_str(),
                None => message.role.text(),
            });
            let mut value = json!({"type":"message","role":role});
            value["content"] = Value::Array(std::mem::take(ordinary));
            if !message.extensions.is_empty() {
                value = with_extra(value, &message.extensions, cx, "input.message")?;
            }
            if let Some(fields) = parent.and_then(|part| part.fields)
                && let Value::Object(object) = &mut value
            {
                crate::json::merge_missing(object, fields.clone());
            }
            items.push(value);
        }
        Ok(())
    };
    for block in &message.content {
        let part = block.extensions().and_then(MessagePart::read);
        if !ordinary.is_empty()
            && (part.map(|p| p.output) != parent.map(|p| p.output)
                || part.is_some_and(|p| p.index == 0))
        {
            flush(&mut items, &mut ordinary, parent)?;
        }
        if ordinary.is_empty() {
            parent = part;
        }
        match block {
            Block::ToolCall(_)
            | Block::Reasoning(_)
            | Block::WebSearchResult(_)
            | Block::Native(_) => {
                flush(&mut items, &mut ordinary, parent)?;
                if let Some(item) = encode_standalone_item(block, message.protocol, cx, target)? {
                    items.push(item);
                }
            }
            Block::ToolResult(mpx_model::ToolResultBlock {
                call_id,
                output,
                status,
                extensions,
                ..
            }) => {
                flush(&mut items, &mut ordinary, parent)?;
                if status.is_error() {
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
                let value = if let mpx_model::ToolOutput::Discovery(tools) = output {
                    let mut value = json!({"type":"tool_search_output","call_id":call_id.as_str()});
                    {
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
                    let content = output.blocks();
                    let output = if let [Block::Text(part)] = content
                        && part.is_plain()
                    {
                        Value::String(part.text().to_owned())
                    } else {
                        Value::Array(encode_content_parts(content, message.protocol, cx)?)
                    };
                    let kind = if kind == Some("custom_tool_call_output") {
                        "custom_tool_call_output"
                    } else {
                        "function_call_output"
                    };
                    let mut item = json!({"type":kind,"call_id":call_id.as_str()});
                    item["output"] = output;
                    item
                };
                items.push(with_extra(
                    value,
                    extensions,
                    cx,
                    "input.function_call_output",
                )?);
            }
            _ => {
                if let Some(part) = encode_content_part(block, message.protocol, cx, assistant)? {
                    ordinary.push(part);
                }
            }
        }
    }
    flush(&mut items, &mut ordinary, parent)?;
    Ok(items)
}

fn encode_content_parts(
    blocks: &[Block],
    source: Option<Protocol>,
    cx: &CodecContext,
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
    cx: &CodecContext,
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

#[expect(
    clippy::too_many_lines,
    reason = "content part encoding is a single exhaustive block match"
)]
fn encode_content_part(
    block: &Block,
    source_protocol: Option<Protocol>,
    cx: &CodecContext,
    assistant: bool,
) -> Result<Option<Value>> {
    match block {
        Block::Json(mpx_model::JsonBlock { value, extensions }) => {
            encode_text_part(&value.to_string(), extensions, cx, assistant).map(Some)
        }
        Block::Text(block) => {
            let mut part = encode_text_part(block.text(), &block.extensions, cx, assistant)?;
            let annotations = crate::annotation_wire::encode_all(block, Protocol::Responses);
            if !annotations.is_empty() {
                part["annotations"] = Value::Array(annotations);
                drop_offsetless_citations(&mut part, cx)?;
            }
            Ok(Some(part))
        }
        Block::Refusal(mpx_model::RefusalBlock {
            text, extensions, ..
        }) => Ok(Some(with_extra(
            json!({"type":"refusal","refusal":text}),
            extensions,
            cx,
            "content.refusal",
        )?)),
        Block::Image(mpx_model::ImageBlock {
            source,
            detail,
            extensions,
        }) => {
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
                    value["detail"] = json!(mpx_model::ImageDetail::Auto.as_str());
                }
            } else if extensions
                .wire_field(Protocol::Responses, "detail")
                .is_none()
            {
                value["detail"] = json!(mpx_model::ImageDetail::Auto.as_str());
            }
            Ok(Some(with_extra(value, extensions, cx, "content.image")?))
        }
        Block::File(mpx_model::FileBlock {
            source,
            filename,
            extensions,
        }) => {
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
        Block::Audio(mpx_model::AudioBlock {
            source, extensions, ..
        }) => {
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
        Block::Native(mpx_model::NativeBlock { protocol, json, .. })
            if *protocol == Protocol::Responses =>
        {
            Ok(Some(json.clone()))
        }
        Block::Native(_) => {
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
    name: &mpx_model::ToolName,
    arguments: &ToolArguments,
    extensions: &Extensions,
    cx: &CodecContext,
) -> Result<Option<Value>> {
    let mut value = tool_call_item(
        call_kind(arguments, extensions),
        id.as_str(),
        &name.local,
        Some(arguments.as_str()),
    );
    if let Some(ns) = &name.namespace {
        value["namespace"] = json!(ns);
    }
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

pub(super) fn summary_part(part: &mpx_model::ReasoningSummary) -> Value {
    let mut fields = part
        .extensions
        .wire(Protocol::Responses)
        .cloned()
        .unwrap_or_default();
    fields.insert("type".into(), json!("summary_text"));
    fields.insert("text".into(), json!(part.text));
    Value::Object(fields)
}

fn summary_parts(summary: &[mpx_model::ReasoningSummary]) -> Vec<Value> {
    summary.iter().map(summary_part).collect()
}

pub(super) fn reasoning_output_item(
    summary: &[mpx_model::ReasoningSummary],
    text: &str,
    native: bool,
    seal: Option<&ReasoningSeal>,
    redacted: bool,
) -> Value {
    let mut value = json!({"type":"reasoning"});
    value["summary"] = Value::Array(summary_parts(summary));
    if native && !text.is_empty() {
        value["content"] = json!([{"type":"reasoning_text","text":text}]);
    }
    if let Some(seal) = seal {
        value["encrypted_content"] = Value::String(if seal.protocol == Protocol::Responses {
            seal.value.clone()
        } else {
            let original =
                if !native && !text.is_empty() && summary.last().is_some_and(|s| s.text == text) {
                    &summary[..summary.len() - 1]
                } else {
                    summary
                };
            wrap_foreign_seal(seal, text, redacted, original)
        });
    }
    value
}

fn encode_reasoning_item(
    block: &Block,
    source: Option<Protocol>,
    cx: &CodecContext,
    target: ItemTarget,
) -> Result<Option<Value>> {
    let Block::Reasoning(part) = block else {
        return Ok(None);
    };
    let (text, summary) = part.content().parts();
    let extensions = &part.extensions;
    let seal = part.seal();
    let own_seal = seal.filter(|seal| seal.protocol == Protocol::Responses);
    let foreign_seal = seal.filter(|seal| seal.protocol != Protocol::Responses);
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
            summary_parts(&[text.into()])
        } else {
            summary_parts(summary)
        };
        let mut value = json!({"type":"reasoning"});
        value["summary"] = Value::Array(summary);

        if let Some(seal) = own_seal {
            value["encrypted_content"] = Value::String(seal.value.clone());
            if !has_id && let Some(id) = &seal.item_id {
                value["id"] = Value::String(id.clone());
            }
        }
        let mut extra = extra_map(extensions, cx, "input.reasoning")?;
        extra.remove("content");
        if let Value::Object(mut map) = value {
            crate::json::merge_missing(&mut map, extra);
            return Ok(Some(Value::Object(map)));
        }
        return Ok(Some(value));
    }
    // Another provider's thinking is shown as the item's summary, which
    // is what a Responses client displays.
    let mut shown;
    let summary = if native || text.is_empty() {
        summary
    } else {
        shown = summary.to_vec();
        shown.push(text.into());
        &shown
    };
    let value = reasoning_output_item(summary, text, native, seal, part.content().is_redacted());

    Ok(Some(with_extra(value, extensions, cx, "output.reasoning")?))
}

pub(crate) fn encode_standalone_item(
    block: &Block,
    source: Option<Protocol>,
    cx: &CodecContext,
    target: ItemTarget,
) -> Result<Option<Value>> {
    match block {
        Block::ToolCall(call) if call.executor == mpx_model::ToolExecutor::Provider => Ok(None),
        Block::ToolCall(mpx_model::ToolCallBlock {
            id,
            name,
            arguments,
            seal,
            extensions,
            ..
        }) => {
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
        Block::Reasoning(_) => encode_reasoning_item(block, source, cx, target),
        Block::WebSearchResult(mpx_model::WebSearchResultBlock {
            query,
            results,
            extensions,
            ..
        }) => {
            let mut fields = extra_map(extensions, cx, "output.web_search_call")?;
            fields.insert("type".to_owned(), json!("web_search_call"));
            let native = source == Some(Protocol::Responses);
            if !native {
                fields.entry("status").or_insert_with(|| json!("completed"));
                fields.entry("action").or_insert_with(|| {
                    json!({
                        "type":"search","queries":query.iter().collect::<Vec<_>>(),"sources":[],
                    })
                });
            }
            if query.is_some() || !results.is_empty() {
                let mut action = take_object(&mut fields, "action");
                insert_option(&mut action, "query", query.clone().map(Value::String));
                if !results.is_empty() {
                    let mut sources = Vec::with_capacity(results.len());
                    for result in results {
                        let mut item = extra_map(
                            &result.extensions,
                            cx,
                            "output.web_search_call.action.sources",
                        )?;
                        if !native {
                            item.entry("type").or_insert_with(|| json!("url"));
                        }
                        insert_option(&mut item, "title", result.title.clone().map(Value::String));
                        insert_option(&mut item, "url", result.url.clone().map(Value::String));
                        insert_option(&mut item, "text", result.text.clone().map(Value::String));
                        sources.push(Value::Object(item));
                    }
                    action.insert("sources".to_owned(), Value::Array(sources));
                }
                fields.insert("action".to_owned(), Value::Object(action));
            }
            Ok(Some(Value::Object(fields)))
        }
        Block::Native(mpx_model::NativeBlock { protocol, json, .. })
            if *protocol == Protocol::Responses =>
        {
            Ok(Some(json.clone()))
        }
        Block::Native(_) => {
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

/// Wraps another protocol's seal, with the text it signs, as opaque
/// `encrypted_content`, which a Responses client such as Codex keeps and
/// sends back even with `store: false`.
pub(crate) fn wrap_foreign_seal(
    seal: &ReasoningSeal,
    text: &str,
    redacted: bool,
    summary: &[mpx_model::ReasoningSummary],
) -> String {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    let mut payload = json!({"seal":seal,"text":text,"redacted":redacted});
    if !summary.is_empty() {
        payload["summary"] = json!(summary);
    }
    format!("{FOREIGN_SEAL}{}", STANDARD.encode(payload.to_string()))
}

/// Opens a seal written by [`wrap_foreign_seal`].
fn open_foreign_seal(encrypted: &str) -> Option<mpx_model::ReasoningBlock> {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    let bytes = STANDARD
        .decode(encrypted.strip_prefix(FOREIGN_SEAL)?)
        .ok()?;
    let mut payload: Map<String, Value> = serde_json::from_slice(&bytes).ok()?;
    let seal = serde_json::from_value(payload.remove("seal")?).ok()?;
    if wire::take_bool(&mut payload, "redacted").unwrap_or(false) {
        return Some(mpx_model::ReasoningBlock::redacted(Some(seal)));
    }
    let text = wire::take_string(&mut payload, "text").unwrap_or_default();
    let summary = payload
        .remove("summary")
        .and_then(|v| serde_json::from_value(v).ok())
        .unwrap_or_default();
    mpx_model::ReasoningBlock::new(text, summary)
        .with_seal(seal)
        .ok()
}

/// Describes the tools a client tool search found, for another protocol.
pub(super) fn search_found(tools: &[Tool]) -> String {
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

pub(super) fn encode_tool(tool: &Tool, cx: &CodecContext) -> Result<Option<Value>> {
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
            // Preserve the client's choice to rely on this model's default.
            // Other Responses targets may assume strict mode when omitted.
            if strict.is_some() || !cx.preserves_native(Protocol::Responses) {
                value["strict"] = Value::Bool(strict.unwrap_or(false));
            }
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

fn decode_tool_choice(value: Value) -> mpx_model::EnumToken<ToolChoice> {
    if let Value::String(text) = value {
        let value = match text.as_str() {
            "auto" => Some(ToolChoice::Auto),
            "none" => Some(ToolChoice::None),
            "required" => Some(ToolChoice::Required),
            _ => None,
        };
        return mpx_model::EnumToken::from_parsed(value, text);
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
        Some(text) => mpx_model::EnumToken::with_text(choice, text),
        None => choice.into(),
    }
}

fn encode_tool_choice<'a>(
    choice: &ToolChoice,
    declared: impl Iterator<Item = &'a Value>,
    cx: &CodecContext,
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

/// Extract only understood labels. Other values stay in the native object,
/// preserving their JSON type and spelling for same-protocol routing.
fn take_label<T>(
    map: &mut Map<String, Value>,
    key: &str,
    parse: impl FnOnce(&str) -> Option<T>,
) -> Option<mpx_model::EnumToken<T>> {
    let level = parse(map.get(key)?.as_str()?)?;
    Some(mpx_model::EnumToken::with_text(level, take_str(map, key)?))
}

fn decode_reasoning(value: Value, extra: &mut Map<String, Value>) -> Option<ReasoningParams> {
    let Value::Object(mut map) = value else {
        extra.insert("reasoning".to_owned(), value);
        return None;
    };
    let dialect = mpx_model::capability::EffortDialect::for_protocol(Protocol::Responses);
    Some(
        ReasoningParams::builder()
            .maybe_effort(take_label(&mut map, "effort", |text| dialect.parse(text)))
            .maybe_summary(take_label(
                &mut map,
                "summary",
                mpx_model::ReasoningDisplay::from_label,
            ))
            .extensions(wire::extra_fields(map))
            .build(),
    )
}

/// A foreign encoder handles effort as a scalar. Consume the source field
/// once per attempt so it cannot also trigger a dropped-extension diagnostic.
pub(crate) fn project_reasoning_extensions(request: &mut ModelRequest) {
    let Some(reasoning) = &mut request.reasoning else {
        return;
    };
    // A typed edit supersedes any earlier shape, including a non-object.
    request
        .extensions
        .remove_wire_field(Protocol::Responses, "reasoning");
    reasoning
        .extensions
        .retain_wire_fields(Protocol::Responses, |key, value| {
            match (key.as_str(), value) {
                ("effort", _) if reasoning.effort.is_some() => false,
                ("effort", Value::String(text)) => {
                    reasoning.effort = Some(mpx_model::EnumToken::unknown(std::mem::take(text)));
                    false
                }
                ("summary", _) if reasoning.summary.is_some() => false,
                _ => true,
            }
        });
}

/// Encodes `reasoning`.
///
/// Uses the selected model's effort policy and the destination's summary format.
fn encode_reasoning(reasoning: &ReasoningParams, cx: &CodecContext) -> Result<Value> {
    let mut map = reasoning
        .extensions
        .wire(Protocol::Responses)
        .cloned()
        .unwrap_or_default();
    let responses_ns = Extensions::wire_namespace(Protocol::Responses);
    let messages_ns = Extensions::wire_namespace(Protocol::Messages);
    let has_foreign = reasoning.extensions.iter().any(|(ns, fields)| {
        ns.starts_with(mpx_model::WIRE_NAMESPACE_PREFIX)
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
    // Unrecognized strings live in the native object until a destination
    // advertises its efforts. Leave non-string extensions and typed edits alone.
    let native_effort = if reasoning.effort.is_none()
        && let Some(Value::String(text)) = map.get_mut("effort")
        && cx
            .model_capabilities(Protocol::Responses)
            .reasoning_efforts
            .is_advertised()
    {
        Some(Protocol::Responses.decode_reasoning_effort(std::mem::take(text)))
    } else {
        None
    };
    if let Some(effort) = reasoning.effort.as_ref().or(native_effort.as_ref()) {
        map.remove("effort");
        if let Some(label) = encode_effort(effort, Protocol::Responses, cx)? {
            map.insert("effort".to_owned(), Value::String(label));
        }
    }
    if let Some(summary) = &reasoning.summary {
        if let Some(summary) = encode_summary(summary, Protocol::Responses, cx)? {
            map.insert("summary".to_owned(), json!(summary));
        } else {
            map.remove("summary");
        }
    }
    Ok(Value::Object(map))
}

fn decode_text(value: Value) -> (Option<OutputFormat>, Map<String, Value>) {
    let Value::Object(mut map) = value else {
        return (None, Map::new());
    };
    let format = map
        .remove("format")
        .and_then(|value| crate::provider::decode_flat_output_format(Protocol::Responses, value));
    (format, map)
}

fn encode_output_format(format: &OutputFormat, cx: &CodecContext) -> Result<Value> {
    let mut map = crate::provider::encode_flat_output_format(
        format,
        Protocol::Responses,
        cx,
        "text.format.extra",
    )?;
    if format.kind.is(mpx_model::OutputFormatKind::JsonSchema) {
        crate::openai_shared::default_schema_name(&mut map, Protocol::Responses, cx);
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
    let written = CacheWrite::total(&cache_writes);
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
    Usage::builder()
        .maybe_input_tokens(usage.input_tokens.map(|count| {
            count
                .saturating_sub(cached.unwrap_or(0))
                .saturating_sub(written)
        }))
        .maybe_output_tokens(usage.output_tokens)
        .maybe_cached_input_tokens(cached)
        .cache_writes(cache_writes)
        .maybe_reasoning_tokens(reasoning)
        .extensions(wire::extra_fields(extra))
        .build()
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
        ("input_tokens", crate::usage::wire_prompt_tokens(usage)),
        ("output_tokens", usage.output_tokens),
        ("total_tokens", crate::usage::wire_total_tokens(usage)),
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
    cx: &CodecContext,
) -> Result<Map<String, Value>> {
    let mut object = response_header(response, client.responses_echo(), cx)?;
    let message = Message::builder()
        .maybe_protocol(response.protocol)
        .role(Role::Assistant)
        .content(response.content.clone())
        .build();
    let mut output = Vec::new();
    let items = encode_message_items(&message, cx, ItemTarget::Response)?;
    for (index, mut item) in items.into_iter().enumerate() {
        if item.get("type").and_then(Value::as_str) == Some("message") {
            if let Some(content) = item.get_mut("content").and_then(Value::as_array_mut) {
                for part in content.iter_mut().filter_map(Value::as_object_mut) {
                    output_text_shape(part);
                }
            }
            if let Some(fields) = item.as_object_mut() {
                fields.entry("status").or_insert_with(|| json!("completed"));
            }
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
                .or_insert_with(|| json!(output_id(response.id.as_str(), prefix, index)));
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

fn compaction_object(response: &ModelResponse, cx: &CodecContext) -> Result<Map<String, Value>> {
    let mut object = extra_map(&response.extensions, cx, "response.extra")?;
    object.insert("id".to_owned(), json!(response.id));
    object.insert("object".to_owned(), json!(COMPACTION_OBJECT));
    if !response.model.is_empty() {
        object.insert("model".to_owned(), json!(response.model));
    }
    if let Some(tier) = &response.service_tier {
        object.insert(
            "service_tier".to_owned(),
            json!(crate::usage::service_tier(tier)),
        );
    }
    let message = Message::builder()
        .maybe_protocol(response.protocol)
        .role(Role::Assistant)
        .content(response.content.clone())
        .build();
    let output = encode_message_items(&message, cx, ItemTarget::Response)?;
    object.insert("output".to_owned(), Value::Array(output));
    object.insert("usage".to_owned(), encode_usage(&response.usage));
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
) -> mpx_model::EnumToken<StopReason> {
    if !incomplete {
        return StopReason::EndTurn.into();
    }
    let text = details
        .and_then(|details| details.get("reason"))
        .and_then(Value::as_str);
    let Some(text) = text else {
        return mpx_model::EnumToken::with_text(StopReason::Incomplete, "incomplete");
    };
    let reason = match text.parse::<IncompleteReason>() {
        Ok(IncompleteReason::MaxOutputTokens) => StopReason::MaxTokens,
        Ok(IncompleteReason::ContentFilter) => StopReason::Refusal(RefusalCause::ContentFilter),
        _ => StopReason::Incomplete,
    };
    mpx_model::EnumToken::with_text(reason, text.to_owned())
}

pub(crate) const fn is_incomplete(reason: &mpx_model::EnumToken<StopReason>) -> bool {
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
    reason: &mpx_model::EnumToken<StopReason>,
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
    cx: &CodecContext,
) -> Result<Map<String, Value>> {
    response_header_parts(
        response.id.as_str(),
        &response.model,
        response.service_tier.as_ref(),
        &response.stop_reason,
        &response.extensions,
        echo,
        cx,
    )
}

pub(crate) fn response_header_parts(
    id: &str,
    model: &str,
    service_tier: Option<&mpx_model::EnumToken<mpx_model::ServiceTier>>,
    stop_reason: &mpx_model::EnumToken<StopReason>,
    extensions: &Extensions,
    echo: Option<&ResponseEcho>,
    cx: &CodecContext,
) -> Result<Map<String, Value>> {
    let mut object = echo.map_or_else(Map::new, ResponseEcho::fields);
    for (key, value) in extra_map(extensions, cx, "response.extra")? {
        object.insert(key, value);
    }
    if let Some(tier) = service_tier {
        object.insert(
            "service_tier".to_owned(),
            json!(crate::usage::service_tier(tier)),
        );
    }
    object.insert("id".to_owned(), Value::String(id.to_owned()));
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
    let status = match (stop_reason, original_status) {
        (reason, Some(status)) if reason.value().is_none() && reason.text() == status => {
            status.parse().unwrap_or(ResponseStatus::Other(status))
        }
        (reason, _) if is_incomplete(reason) => ResponseStatus::Incomplete,
        _ => ResponseStatus::Completed,
    };
    object.insert("status".to_owned(), json!(status));
    object.insert("model".to_owned(), Value::String(model.to_owned()));
    Ok(object)
}

pub(crate) fn extra_map(
    extensions: &Extensions,
    cx: &CodecContext,
    path: &str,
) -> Result<Map<String, Value>> {
    extensions.wire_fields_for(Protocol::Responses, cx, path)
}

pub(crate) fn with_extra(
    value: Value,
    extensions: &Extensions,
    cx: &CodecContext,
    path: &str,
) -> Result<Value> {
    extensions.merge_wire_into(value, Protocol::Responses, cx, path)
}

/// Removes `url_citation` annotations without both character offsets.
///
/// `OpenAI` requires `start_index` and `end_index` and rejects a replayed
/// citation lacking them; some compatible providers omit them.
fn drop_offsetless_citations(part: &mut Value, cx: &CodecContext) -> Result<()> {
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

fn encode_request_input(
    req: &ModelRequest,
    source: Option<Protocol>,
    body: &mut Map<String, Value>,
    cx: &CodecContext,
) -> Result<Vec<Value>> {
    let mut scoped = None;
    let mut instructions = None;
    if let Some((index, message)) = req
        .messages
        .iter()
        .enumerate()
        .find(|(_, message)| message.is_request_instruction())
    {
        instructions = message
            .content
            .iter()
            .map(|block| match block {
                Block::Text(part)
                    if part.annotations().is_empty()
                        && !part.extensions.has_wire_payload_fields() =>
                {
                    Some(part.text())
                }
                _ => None,
            })
            .collect::<Option<Vec<_>>>()
            .map(|parts| parts.join("\n"));
        if instructions.is_some() {
            scoped = Some(index);
        } else {
            cx.note(
                DiagnosticKind::Approximated,
                Protocol::Responses,
                "instructions",
                "instructions that cannot be represented as plain text were sent as a developer message",
            )?;
        }
    }
    if let Some(hint) = crate::openai_shared::json_mode_hint(req, Protocol::Responses, cx)? {
        let text = instructions.get_or_insert_with(String::new);
        if !text.is_empty() {
            text.push('\n');
        }
        text.push_str(hint);
    }
    insert_option(body, "instructions", instructions.map(Value::String));
    let history = req
        .messages
        .iter()
        .enumerate()
        .filter_map(|(index, message)| (Some(index) != scoped).then_some(message));
    encode_input(
        history,
        source.is_some_and(|source| source != Protocol::Responses),
        cx,
    )
}

fn diagnose_unsupported_sampling(req: &ModelRequest, cx: &CodecContext) -> Result<()> {
    let sampling = &req.sampling;
    for (path, supplied) in [
        (
            "sampling.stop_sequences",
            !sampling.stop_sequences.is_empty(),
        ),
        ("sampling.top_k", sampling.top_k.is_some()),
        ("sampling.seed", sampling.seed.is_some()),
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
    let kind = crate::error::classify(&value, crate::error_kind(status));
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
