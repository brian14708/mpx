use serde_json::value::RawValue;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet, VecDeque};

use serde_json::{Map, Value, json};

use crate::json::{merge_missing, nonempty};
use crate::{
    AdapterContext, ApiError, ApiErrorKind, ContentBlock, DiagnosticKind, DiagnosticSeverity,
    Endpoint, EnumToken, Error, Extra, MediaSource, Message, ModelRequest, ModelResponse,
    OutputFormat, OutputFormatKind, Protocol, ReasoningEffort, ReasoningParams, ReasoningSeal,
    ReasoningSummary, RefusalCause, Result, Role, SafetyProbability, SafetyRating, SamplingParams,
    SearchResult, StopReason, Tool, ToolArguments, ToolCallId, ToolChoice, Usage,
    request::take_session_id,
};

use super::compat;
use super::wire::{
    Blob, Candidate, Content, ErrorEnvelope, FileData, FinishReason, FunctionCall,
    FunctionCallingConfig, FunctionCallingMode, FunctionDeclaration, FunctionResponse,
    GenerateContentRequest, GenerateContentResponse, GenerationConfig, Part, PromptFeedback,
    ProviderError, ResponseMimeType, RpcStatus, SafetyRating as WireSafetyRating, ThinkingConfig,
    ThinkingLevel, Tool as WireTool, ToolConfig, UsageMetadata, WireRole,
};

const PROTOCOL: Protocol = Protocol::GenerateContent;
/// Instruction added for `application/json` output without a schema.
const JSON_INSTRUCTION: &str = "Respond with a single JSON value.";
/// Schema name given to Gemini structured output, which has none.
const OUTPUT_FORMAT_NAME: &str = "response";
const THOUGHT_SIGNATURE: &str = "thoughtSignature";
/// Opens a history that would otherwise start with a model turn.
const HISTORY_OPENING: &str = "[Continuing from previous AI thoughts...]";
/// Follows a history that would otherwise end with a model turn.
const HISTORY_CONTINUE: &str = "Continue.";
const EXECUTABLE_CODE: &str = "executableCode";
const CODE_EXECUTION_RESULT: &str = "codeExecutionResult";
pub(crate) const CONTINUATION_TOKEN_FIELD: &str = "continuationToken";
// Wire sub-objects whose unmodeled fields are kept in `Extra::nested`.
const CANDIDATE: &str = "candidate";
// Candidate serde consumes this field before extensions are collected.
const ORIGINAL_FINISH_REASON: &str = "finishReason";
pub(super) const PROMPT_FEEDBACK: &str = "promptFeedback";
const INLINE_DATA: &str = "inlineData";
const FILE_DATA: &str = "fileData";
const FUNCTION_CALL: &str = "functionCall";
const FUNCTION_RESPONSE: &str = "functionResponse";

pub(super) fn take_continuation_token(fields: &mut Map<String, Value>) -> Option<Value> {
    let snake_case = fields.remove("continuation_token");
    fields.remove(CONTINUATION_TOKEN_FIELD).or(snake_case)
}

pub(crate) fn prepare_continuation(request: &mut ModelRequest, response: &ModelResponse) -> bool {
    if !response.stop_reason.is(StopReason::RequiresContinuation) {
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
    extra.fields.remove("continuation_token");
    extra
        .fields
        .insert(CONTINUATION_TOKEN_FIELD.to_owned(), json!(token));
    // A fixed cumulative maximum must increase on every continuation.
    request.sampling.max_output_tokens = None;
    true
}

pub(super) fn decode_request(
    endpoint: &Endpoint,
    body: &RawValue,
    cx: &AdapterContext,
) -> Result<ModelRequest> {
    let wire: GenerateContentRequest = crate::json::from_raw(PROTOCOL, body)?;
    let mut messages = Vec::with_capacity(wire.contents.len());
    for (message_index, content) in wire.contents.into_iter().enumerate() {
        messages.push(decode_message(
            content,
            message_index,
            &format!("contents[{message_index}]"),
            cx,
        )?);
    }
    let messages = normalize_tool_history(messages, cx)?;
    let mut instructions = match wire.system_instruction {
        Some(content) => decode_blocks(
            content.parts,
            "systemInstruction.parts",
            Origin::Request(0),
            cx,
        )?,
        None => Vec::new(),
    };
    let tools = decode_tools(wire.tools)?;
    let tool_choice = match wire.tool_config {
        Some(config) => Some(decode_tool_config(config)?),
        None => None,
    };
    if let Some(config) = &wire.generation_config {
        validate_candidate_count(config)?;
    }
    let model = endpoint
        .model_from_path()
        .map(str::to_owned)
        .or(wire.model)
        .unwrap_or_default();
    let (sampling, reasoning, output_format) = wire
        .generation_config
        .map(|config| decode_generation_config(config, &model, cx))
        .transpose()?
        .unwrap_or_default();
    if output_format
        .as_ref()
        .is_some_and(|format| format.kind.is(OutputFormatKind::JsonObject))
    {
        // Gemini clients do not know OpenAI's rule that a json_object prompt
        // must mention JSON, so the requirement is stated in words as well.
        instructions.push(ContentBlock::text(JSON_INSTRUCTION));
    }
    let mut extra = wire.extra;
    let session_id = extra
        .get_mut("labels")
        .and_then(Value::as_object_mut)
        .and_then(take_session_id);
    if session_id.is_some() && extra["labels"].as_object().is_some_and(Map::is_empty) {
        extra.remove("labels");
    }
    let request = ModelRequest {
        model,
        session_id,
        instructions,
        messages,
        assistant_prefill: None,
        tools,
        tool_choice,
        sampling,
        reasoning,
        output_format,
        logprobs: None,
        parallel_tool_calls: None,
        stream: endpoint.stream(),
        metadata: Map::new(),
        continuation: None,
        extra: make_extra(extra),
        ..ModelRequest::default()
    };
    Ok(request)
}

fn normalize_tool_history(messages: Vec<Message>, cx: &AdapterContext) -> Result<Vec<Message>> {
    let mut split = Vec::with_capacity(messages.len());
    let mut soft_boundaries = HashSet::new();
    for message in messages {
        if message.role.is(Role::Assistant) && message.content.iter().any(is_tool_result) {
            // Some Gemini clients put function responses in model turns. Text in
            // such a turn does not start another exchange unless it includes a call.
            let start = split.len();
            message.split_tool_results(Role::Assistant, &mut split);
            for (offset, fragment) in split[start..].iter().enumerate() {
                if fragment.role.is(Role::Assistant) && !fragment.content.iter().any(is_tool_call) {
                    soft_boundaries.insert(start + offset);
                }
            }
        } else {
            split.push(message);
        }
    }
    link_tool_results(&mut split, &soft_boundaries)?;
    defer_interrupted_model_text(split, &soft_boundaries, cx)
}

const fn is_tool_result(block: &ContentBlock) -> bool {
    matches!(block, ContentBlock::ToolResult { .. })
}

const fn is_tool_call(block: &ContentBlock) -> bool {
    matches!(block, ContentBlock::ToolCall { .. })
}

fn link_tool_results(messages: &mut [Message], soft_boundaries: &HashSet<usize>) -> Result<()> {
    let mut names = HashMap::new();
    let mut explicit_results = HashSet::new();
    // Reserve calls with explicit results before matching the remaining results by name.
    for block in messages.iter().flat_map(|message| &message.content) {
        match block {
            ContentBlock::ToolCall { id, name, .. } => {
                names.insert(id.clone(), name.clone());
            }
            ContentBlock::ToolResult { call_id, .. } if !call_id.as_str().is_empty() => {
                explicit_results.insert(call_id.clone());
            }
            _ => {}
        }
    }
    let mut pending = HashMap::<String, VecDeque<ToolCallId>>::new();
    let mut consecutive_model = false;
    for (index, message) in messages.iter_mut().enumerate() {
        let model = message.role.is(Role::Assistant) && !soft_boundaries.contains(&index);
        if model && !consecutive_model {
            pending.clear();
        }
        consecutive_model = model;
        for block in &mut message.content {
            match block {
                ContentBlock::ToolCall { id, name, .. } if !explicit_results.contains(id) => {
                    pending
                        .entry(name.clone())
                        .or_default()
                        .push_back(id.clone());
                }
                ContentBlock::ToolResult { call_id, name, .. } => {
                    if call_id.as_str().is_empty()
                        && let Some(name) = name.as_ref()
                        && let Some(id) = pending.get_mut(name).and_then(VecDeque::pop_front)
                    {
                        *call_id = id;
                    }
                    if name.as_ref().is_none_or(String::is_empty) {
                        *name = names.get(call_id).cloned().filter(|name| !name.is_empty());
                    }
                    if name.is_none() {
                        return Err(Error::Protocol {
                            protocol: PROTOCOL,
                            message: format!(
                                "Gemini functionResponse `{}` has no recoverable name",
                                call_id.as_str()
                            ),
                        });
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}

/// Keeps a split-off model fragment from closing an exchange that still has
/// results on the way. Leave its position alone if no matching result follows.
fn defer_interrupted_model_text(
    messages: Vec<Message>,
    soft_boundaries: &HashSet<usize>,
    cx: &AdapterContext,
) -> Result<Vec<Message>> {
    if soft_boundaries.is_empty() {
        return Ok(messages);
    }
    let mut output = Vec::with_capacity(messages.len());
    let mut held = Vec::new();
    let mut pending = HashSet::new();
    let mut consecutive_model = false;
    for (index, mut message) in messages.into_iter().enumerate() {
        let soft = soft_boundaries.contains(&index);
        let model = message.role.is(Role::Assistant) && !soft;
        if model {
            output.append(&mut held);
            if !consecutive_model {
                pending.clear();
            }
        }
        consecutive_model = model;
        if soft && !pending.is_empty() {
            held.push(message);
            continue;
        }

        if held.is_empty() {
            for block in &message.content {
                match block {
                    ContentBlock::ToolCall { id, .. } if model => {
                        pending.insert(id.clone());
                    }
                    ContentBlock::ToolResult { call_id, .. } => {
                        pending.remove(call_id);
                    }
                    _ => {}
                }
            }
            output.push(message);
        } else {
            let (results, remainder): (Vec<_>, Vec<_>) = message.content.into_iter().partition(
                |block| matches!(block, ContentBlock::ToolResult { call_id, .. } if pending.remove(call_id)),
            );
            message.content = remainder;
            if !results.is_empty() {
                cx.diagnose(
                    DiagnosticKind::Approximated,
                    PROTOCOL,
                    "contents",
                    "tool results were moved ahead of intervening assistant content",
                )?;
                let extra = if message.content.is_empty() {
                    message.extra.take()
                } else {
                    None
                };
                output.push(Message {
                    role: message.role.clone(),
                    content: results,
                    extra,
                });
            }
            if !message.content.is_empty() || message.extra.is_some() {
                held.push(message);
            }
            if pending.is_empty() {
                output.append(&mut held);
            }
        }
    }
    output.append(&mut held);
    Ok(output)
}

pub(super) fn encode_request(
    req: &ModelRequest,
    source: Option<Protocol>,
    cx: &AdapterContext,
) -> Result<GenerateContentRequest> {
    let translated = source.is_some_and(|source| source != PROTOCOL);
    if req.continuation.is_some() {
        return Err(Error::InvalidRequest {
            protocol: PROTOCOL,
            message: "Gemini generateContent does not support server-side continuation".to_owned(),
        });
    }
    if req.parallel_tool_calls.is_some() {
        cx.diagnose(
            DiagnosticKind::Dropped,
            PROTOCOL,
            "parallel_tool_calls",
            "Gemini has no parallel-function-calling switch",
        )?;
    }
    if !req.metadata.is_empty() {
        cx.diagnose(
            DiagnosticKind::Dropped,
            PROTOCOL,
            "metadata",
            "Gemini has no protocol-independent metadata field",
        )?;
    }

    let (leading, history) = Message::split_instruction_prefix(&req.messages);
    let contents = encode_contents(history, leading.len(), cx)?;
    let mut instructions = req.instructions.as_slice();
    if req
        .output_format
        .as_ref()
        .is_some_and(|format| format.kind.is(OutputFormatKind::JsonObject))
        && let [rest @ .., ContentBlock::Text { text, extra: None }] = instructions
        && text == JSON_INSTRUCTION
    {
        // The JSON instruction decode added is implied by responseMimeType.
        instructions = rest;
    }
    let mut parts = encode_blocks(instructions, "systemInstruction.parts", Target::Request, cx)?;
    for message in leading {
        if message
            .extra
            .as_ref()
            .is_some_and(|extra| !extra.is_empty())
        {
            cx.diagnose(
                DiagnosticKind::Dropped,
                PROTOCOL,
                "systemInstruction",
                "system instructions do not support message metadata",
            )?;
        }
        parts.extend(encode_blocks(
            &message.content,
            "systemInstruction.parts",
            Target::Request,
            cx,
        )?);
    }
    let system_instruction = (!parts.is_empty()).then_some(Content {
        role: None,
        parts,
        extra: Map::new(),
    });
    let generation_config = encode_generation_config(req, translated, cx)?;
    if let Some(config) = &generation_config {
        validate_candidate_count(config)?;
    }
    let mut extra = take_extra(req.extra.as_ref(), cx, "extra")?;
    for field in [
        "contents",
        "systemInstruction",
        "tools",
        "toolConfig",
        "generationConfig",
    ] {
        extra.remove(field);
    }
    if let Some(session_id) = &req.session_id
        && is_label_value(session_id)
        && let Some(labels) = extra
            .entry("labels")
            .or_insert_with(|| Value::Object(Map::new()))
            .as_object_mut()
    {
        labels.insert("session_id".to_owned(), Value::String(session_id.clone()));
    }
    // A model field is not normally present in a Gemini request. Retain one
    // supplied by same-protocol extensions, but use the path as the authority.
    let model = extra.remove("model").and_then(|value| {
        if endpoint_model_is_useful(&value) {
            Some(req.model.clone())
        } else {
            None
        }
    });
    let choice = match req.tool_choice() {
        Some(choice) => Some(choice),
        None if req.tool_choice.is_some() && source == Some(Protocol::Responses) => {
            Some(&ToolChoice::Auto)
        }
        None if req.tool_choice.is_some() => {
            cx.diagnose(
                DiagnosticKind::Dropped,
                PROTOCOL,
                "tool_choice",
                "native tool choice belongs to another protocol",
            )?;
            None
        }
        None => None,
    };
    let tools = encode_tools(
        req.tools.iter().filter(|tool| {
            !matches!(
                choice,
                Some(ToolChoice::AllowedFunctions {
                    required: false,
                    ..
                })
            ) || matches!(tool, Tool::Hosted { .. })
                || choice.is_some_and(|choice| choice.allows_declaration(tool))
        }),
        cx,
    )?;
    let declared = req.tools.iter().filter_map(|tool| match tool {
        Tool::Function { name, .. } if !name.is_empty() => Some(name.as_str()),
        _ => None,
    });
    ToolChoice::validate_callable(choice, declared.clone().map(Some), PROTOCOL, cx)?;
    Ok(GenerateContentRequest {
        contents,
        system_instruction,
        tools,
        tool_config: choice
            .map(|choice| encode_tool_choice(choice, declared, cx))
            .transpose()?,
        generation_config,
        model,
        extra,
    })
}

fn is_label_value(value: &str) -> bool {
    !value.is_empty()
        && value.chars().take(64).count() <= 63
        && value.chars().all(|character| {
            (character.is_alphabetic() && !character.is_uppercase())
                || character.is_numeric()
                || matches!(character, '_' | '-')
        })
}

fn endpoint_model_is_useful(value: &Value) -> bool {
    value.as_str().is_some_and(|model| !model.is_empty())
}

pub(super) fn decode_response(body: &RawValue, cx: &AdapterContext) -> Result<ModelResponse> {
    let mut value: Value = crate::json::from_raw(PROTOCOL, body)?;
    // Code Assist and some Vertex routes wrap the response as `{response}`.
    if let Some(object) = value.as_object_mut()
        && object.len() == 1
        && object.get("response").is_some_and(Value::is_object)
        && let Some(wrapped) = object.remove("response")
    {
        value = wrapped;
    }
    let wire: GenerateContentResponse =
        serde_json::from_value(value).map_err(|error| Error::json(PROTOCOL, error))?;
    response_from_wire(wire, cx)
}

pub(super) fn response_from_wire(
    mut wire: GenerateContentResponse,
    cx: &AdapterContext,
) -> Result<ModelResponse> {
    if wire.candidates.len() > 1 {
        cx.diagnose(
            DiagnosticKind::Dropped,
            PROTOCOL,
            "candidates",
            "only the first Gemini candidate is represented by the model response",
        )?;
    }
    let candidate = if wire.candidates.is_empty() {
        None
    } else {
        Some(wire.candidates.remove(0))
    };
    let mut response_extra = wire.extra;
    let mut candidate_extra = Map::new();
    let mut feedback_extra = Map::new();
    let mut content = Vec::new();
    let mut finish_reason = None;
    let mut safety = Vec::new();
    let mut search = None;
    if let Some(mut candidate) = candidate {
        if let Some(token) = take_continuation_token(&mut candidate.extra) {
            response_extra.insert(CONTINUATION_TOKEN_FIELD.to_owned(), token);
        }
        search = grounding_block(&candidate.extra);
        // Kept on the candidate, `groundingMetadata` included, for Gemini clients.
        candidate_extra = candidate.extra;
        finish_reason = candidate.finish_reason;
        mark_finish_reason(finish_reason.as_ref(), &mut candidate_extra);
        safety = decode_safety(candidate.safety_ratings);
        if let Some(candidate_content) = candidate.content {
            content = decode_blocks(
                candidate_content.parts,
                "candidates[0].content.parts",
                Origin::Response,
                cx,
            )?;
        }
    }
    // Searches precede the answer they ground.
    content.splice(0..0, search);
    let mut blocked = false;
    if let Some(feedback) = wire.prompt_feedback {
        blocked = feedback.is_blocked();
        feedback_extra = prompt_feedback_fields(feedback.block_reason, feedback.extra);
        safety.extend(decode_safety(feedback.safety_ratings));
    }
    let has_tool_call = crate::response::has_tool_calls(&content);
    let stop_reason = normalized_stop_reason(finish_reason.as_ref(), blocked, has_tool_call);
    Ok(ModelResponse {
        logprobs: std::collections::BTreeMap::new(),
        id: wire.response_id.unwrap_or_default(),
        model: wire.model_version.unwrap_or_default(),
        service_tier: None,
        content,
        stop_reason,
        usage: decode_usage(wire.usage_metadata),
        safety,
        extra: response_extras(response_extra, candidate_extra, feedback_extra),
    })
}

/// Keeps candidate and prompt-feedback fields apart from top-level ones.
pub(super) fn response_extras(
    fields: Map<String, Value>,
    candidate: Map<String, Value>,
    feedback: Map<String, Value>,
) -> Option<Extra> {
    let mut extra = Extra::from_fields(PROTOCOL, fields);
    if !candidate.is_empty() {
        extra.insert_sub_object(CANDIDATE, candidate);
    }
    if !feedback.is_empty() {
        extra.insert_sub_object(PROMPT_FEEDBACK, feedback);
    }
    (!extra.is_empty()).then_some(extra)
}

/// Takes the unmodeled fields of the selected candidate.
pub(super) fn take_candidate_extra(extra: &mut Extra) -> Map<String, Value> {
    extra.take_sub_object(CANDIDATE)
}

/// Filters response envelope fields that are written from the normalized response.
pub(super) fn response_fields(mut fields: Map<String, Value>) -> Map<String, Value> {
    fields.retain(|key, _| {
        !matches!(
            key.as_str(),
            "candidates"
                | "promptFeedback"
                | "prompt_feedback"
                | "usageMetadata"
                | "usage_metadata"
                | "modelVersion"
                | "model_version"
                | "responseId"
                | "response_id"
        )
    });
    fields
}

pub(super) const GROUNDING_METADATA: &str = "groundingMetadata";

/// Decodes a candidate's `groundingMetadata` as search-result content other
/// protocols can render: the queries, and the web pages found.
pub(super) fn grounding_block(candidate: &Map<String, Value>) -> Option<ContentBlock> {
    let metadata = candidate
        .get(GROUNDING_METADATA)
        .or_else(|| candidate.get("grounding_metadata"))?;
    let field = |camel: &str, snake: &str| {
        metadata
            .get(camel)
            .or_else(|| metadata.get(snake))
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default()
    };
    let queries: Vec<String> = field("webSearchQueries", "web_search_queries")
        .iter()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect();
    let results: Vec<SearchResult> = field("groundingChunks", "grounding_chunks")
        .iter()
        .filter_map(|chunk| chunk.get("web"))
        .map(|web| SearchResult {
            title: web["title"].as_str().map(str::to_owned),
            url: web["uri"].as_str().map(str::to_owned),
            text: None,
            extra: None,
        })
        .collect();
    if queries.is_empty() && results.is_empty() {
        return None;
    }
    Some(ContentBlock::WebSearchResult {
        query: (!queries.is_empty()).then(|| queries.join("; ")),
        results,
        extra: None,
    })
}

/// Encodes search results as a candidate's `groundingMetadata`, which Gemini
/// clients list as an answer's sources.
pub(super) fn grounding_metadata(blocks: &[ContentBlock]) -> Option<Value> {
    let mut queries: Vec<String> = Vec::new();
    let mut chunks = Vec::new();
    let mut seen = HashSet::new();
    let mut searched = false;
    for block in blocks {
        let ContentBlock::WebSearchResult { query, results, .. } = block else {
            continue;
        };
        searched = true;
        for query in query.iter().flat_map(|query| query.split("; ")) {
            let query = query.trim();
            if !query.is_empty() && !queries.iter().any(|known| known == query) {
                queries.push(query.to_owned());
            }
        }
        for result in results {
            let Some(url) = result.url.as_deref().filter(|url| !url.is_empty()) else {
                continue;
            };
            if seen.insert(url.to_owned()) {
                let title = result.title.as_deref().unwrap_or(url);
                chunks.push(json!({"web": {"uri": url, "title": title}}));
            }
        }
    }
    if !searched {
        return None;
    }
    let mut metadata = json!({"groundingChunks": chunks});
    if !queries.is_empty() {
        metadata["webSearchQueries"] = json!(queries);
    }
    Some(metadata)
}

pub(super) fn normalized_stop_reason(
    finish_reason: Option<&FinishReason>,
    blocked: bool,
    has_tool_call: bool,
) -> EnumToken<StopReason> {
    match finish_reason {
        Some(reason) => {
            crate::response::normalize_tool_stop_reason(reason.into(), !blocked && has_tool_call)
        }
        None if blocked => StopReason::Refusal(RefusalCause::ContentFilter).into(),
        None => crate::response::inferred_stop_reason(has_tool_call),
    }
}

pub(super) fn mark_finish_reason(reason: Option<&FinishReason>, fields: &mut Map<String, Value>) {
    if let Some(reason) = reason
        && FinishReason::from(&EnumToken::from(reason)) != *reason
    {
        fields.insert(ORIGINAL_FINISH_REASON.to_owned(), Value::Bool(true));
    }
}

pub(super) fn encode_finish_reason(
    reason: &EnumToken<StopReason>,
    fields: &mut Map<String, Value>,
) -> FinishReason {
    if fields.remove(ORIGINAL_FINISH_REASON) == Some(Value::Bool(true))
        && let Ok(original) = reason.text().parse::<FinishReason>()
        && EnumToken::from(&original).value() == reason.value()
    {
        return original;
    }
    FinishReason::from(reason)
}

pub(super) fn encode_response(
    response: &ModelResponse,
    cx: &AdapterContext,
) -> Result<GenerateContentResponse> {
    let mut extra = Extra::response_header_for(response.extra.as_ref(), PROTOCOL, cx, "extra")?;
    let mut candidate_extra = take_candidate_extra(&mut extra);
    let stop_reason = encode_finish_reason(&response.stop_reason, &mut candidate_extra);
    let feedback_extra = extra.take_sub_object(PROMPT_FEEDBACK);
    let mut extra = extra.fields;
    if let Some(token) = take_continuation_token(&mut extra) {
        candidate_extra.insert(CONTINUATION_TOKEN_FIELD.to_owned(), token);
    }
    let (searches, content): (Vec<ContentBlock>, Vec<ContentBlock>) = response
        .content
        .iter()
        .cloned()
        .partition(|block| matches!(block, ContentBlock::WebSearchResult { .. }));
    if !candidate_extra.contains_key(GROUNDING_METADATA)
        && let Some(grounding) = grounding_metadata(&searches)
    {
        candidate_extra.insert(GROUNDING_METADATA.to_owned(), grounding);
    }
    Ok(GenerateContentResponse {
        candidates: vec![Candidate {
            content: Some(Content {
                role: Some(WireRole::Model),
                parts: encode_blocks(
                    &content,
                    "candidates[0].content.parts",
                    Target::Response,
                    cx,
                )?,
                extra: Map::new(),
            }),
            finish_reason: Some(stop_reason),
            safety_ratings: encode_safety(&response.safety, cx)?,
            index: Some(0),
            extra: candidate_extra,
        }],
        prompt_feedback: prompt_feedback(feedback_extra),
        usage_metadata: Some(encode_usage(&response.usage, cx)?),
        model_version: nonempty(&response.model),
        response_id: nonempty(&response.id),
        extra: response_fields(extra),
    })
}

fn decode_message(
    content: Content,
    message_index: usize,
    path: &str,
    cx: &AdapterContext,
) -> Result<Message> {
    let role = match content.role {
        Some(WireRole::Model) => EnumToken::with_text(Role::Assistant, "model"),
        Some(WireRole::Function) => EnumToken::with_text(Role::Tool, "function"),
        Some(WireRole::User) | None => Role::User.into(),
        Some(WireRole::Unknown(role)) => EnumToken::unknown(role),
    };
    Ok(Message {
        role,
        content: decode_blocks(
            content.parts,
            &format!("{path}.parts"),
            Origin::Request(message_index),
            cx,
        )?,
        extra: make_extra(content.extra),
    })
}

/// Encodes the conversation as the turns Gemini accepts.
///
/// Gemini wants every response to a model turn's calls in one user turn,
/// in call order, apart from what the user said; consecutive turns of one
/// role merged; one response per call; and a history that neither starts
/// nor ends with a model turn.
fn encode_contents(
    history: &[Message],
    first_turn: usize,
    cx: &AdapterContext,
) -> Result<Vec<Content>> {
    let mut contents: Vec<Content> = Vec::with_capacity(history.len());
    let mut answered = HashSet::new();
    for (offset, message) in history.iter().enumerate() {
        let message_index = first_turn + offset;
        let reminder;
        let message = if message.role.is_instruction() {
            reminder = message.instruction_reminder(
                PROTOCOL,
                format!("messages[{message_index}].role"),
                cx,
            )?;
            &reminder
        } else {
            message
        };
        let message = drop_second_answers(message, message_index, &mut answered, cx)?;
        let content = encode_message(&message, message_index, cx)?;
        push_content(&mut contents, content);
    }
    order_function_responses(&mut contents);
    sign_function_calls(&mut contents);
    if contents
        .first()
        .is_some_and(|content| content.role == Some(WireRole::Model))
    {
        cx.diagnose(
            DiagnosticKind::Synthesized,
            PROTOCOL,
            "contents[0]",
            "a user turn was added before a history that opens with a model turn",
        )?;
        contents.insert(0, user_text_turn(HISTORY_OPENING));
    }
    if contents
        .last()
        .is_some_and(|content| content.role == Some(WireRole::Model))
    {
        cx.diagnose(
            DiagnosticKind::Synthesized,
            PROTOCOL,
            "contents",
            "a user turn was added after a history that ends with a model turn",
        )?;
        contents.push(user_text_turn(HISTORY_CONTINUE));
    }
    Ok(contents)
}

fn user_text_turn(text: &str) -> Content {
    Content {
        role: Some(WireRole::User),
        parts: vec![Part {
            text: Some(text.to_owned()),
            ..Part::default()
        }],
        extra: Map::new(),
    }
}

/// Removes a second result for a call an earlier result already answered.
///
/// Gemini rejects a call turn whose response count differs from its call
/// count. A call made again under the same ID takes a new answer.
fn drop_second_answers<'a>(
    message: &'a Message,
    message_index: usize,
    answered: &mut HashSet<ToolCallId>,
    cx: &AdapterContext,
) -> Result<Cow<'a, Message>> {
    let mut kept: Option<Vec<ContentBlock>> = None;
    for (index, block) in message.content.iter().enumerate() {
        match block {
            ContentBlock::ToolCall { id, .. } => {
                answered.remove(id);
            }
            ContentBlock::ToolResult { call_id, .. } if !call_id.as_str().is_empty() => {
                if !answered.insert(call_id.clone()) {
                    cx.diagnose(
                        DiagnosticKind::Dropped,
                        PROTOCOL,
                        format!("messages[{message_index}].content[{index}]"),
                        format!("a second result for call `{call_id}` was omitted"),
                    )?;
                    kept.get_or_insert_with(|| message.content[..index].to_vec());
                    continue;
                }
            }
            _ => {}
        }
        if let Some(kept) = &mut kept {
            kept.push(block.clone());
        }
    }
    Ok(match kept {
        Some(content) => Cow::Owned(Message {
            role: message.role.clone(),
            content,
            extra: message.extra.clone(),
        }),
        None => Cow::Borrowed(message),
    })
}

fn is_response_turn(parts: &[Part]) -> bool {
    parts.iter().any(|part| part.function_response.is_some())
}

/// Appends a content, splitting function responses from user text and
/// merging it into the previous turn when Gemini would see one turn.
fn push_content(contents: &mut Vec<Content>, content: Content) {
    let Content {
        role,
        parts,
        mut extra,
    } = content;
    let groups = if role == Some(WireRole::User) && is_response_turn(&parts) {
        let (responses, said): (Vec<_>, Vec<_>) = parts
            .into_iter()
            .partition(|part| part.function_response.is_some());
        vec![responses, said]
    } else {
        vec![parts]
    };
    for parts in groups.into_iter().filter(|parts| !parts.is_empty()) {
        if extra.is_empty()
            && let Some(previous) = contents.last_mut()
            && previous.role == role
            && (role != Some(WireRole::User)
                || is_response_turn(&previous.parts) == is_response_turn(&parts))
        {
            previous.parts.extend(parts);
            continue;
        }
        contents.push(Content {
            role: role.clone(),
            parts,
            extra: std::mem::take(&mut extra),
        });
    }
}

/// Orders the responses after a model turn as its calls were made.
fn order_function_responses(contents: &mut [Content]) {
    for index in 1..contents.len() {
        let (before, after) = contents.split_at_mut(index);
        let responses = &mut after[0].parts;
        if !is_response_turn(responses) {
            continue;
        }
        let mut by_id: HashMap<&str, VecDeque<usize>> = HashMap::new();
        let mut by_name: HashMap<&str, VecDeque<usize>> = HashMap::new();
        for (position, call) in before[index - 1]
            .parts
            .iter()
            .filter_map(|part| part.function_call.as_ref())
            .enumerate()
        {
            if let Some(id) = &call.id {
                by_id.entry(id).or_default().push_back(position);
            } else {
                by_name.entry(&call.name).or_default().push_back(position);
            }
        }
        if by_id.is_empty() && by_name.is_empty() {
            continue;
        }
        let mut keyed = Vec::with_capacity(responses.len());
        for part in responses.drain(..) {
            let position = part.function_response.as_ref().and_then(|response| {
                response
                    .id
                    .as_deref()
                    .and_then(|id| by_id.get_mut(id))
                    .and_then(VecDeque::pop_front)
                    .or_else(|| {
                        response
                            .name
                            .as_deref()
                            .and_then(|name| by_name.get_mut(name))
                            .and_then(VecDeque::pop_front)
                    })
            });
            keyed.push((position.unwrap_or(usize::MAX), part));
        }
        keyed.sort_by_key(|(position, _)| *position);
        responses.extend(keyed.into_iter().map(|(_, part)| part));
    }
}

/// Marks function calls Gemini did not sign so Gemini 3 skips validation.
fn sign_function_calls(contents: &mut [Content]) {
    for content in contents
        .iter_mut()
        .filter(|content| content.role == Some(WireRole::Model))
    {
        let mut calls = content
            .parts
            .iter_mut()
            .filter(|part| part.function_call.is_some())
            .peekable();
        if calls.peek().is_none() {
            continue;
        }
        let calls: Vec<&mut Part> = calls.collect();
        if calls.iter().any(|part| part.thought_signature.is_some()) {
            continue;
        }
        for part in calls {
            part.thought_signature = Some(compat::SKIP_THOUGHT_SIGNATURE.to_owned());
        }
    }
}

fn encode_message(message: &Message, message_index: usize, cx: &AdapterContext) -> Result<Content> {
    let role = match message.role.value() {
        Some(Role::Assistant) => WireRole::Model,
        None => WireRole::Unknown(message.role.text().to_owned()),
        _ => WireRole::User,
    };
    Ok(Content {
        role: Some(role),
        parts: encode_blocks(
            &message.content,
            &format!("contents[{message_index}].parts"),
            Target::Request,
            cx,
        )?,
        extra: take_extra(
            message.extra.as_ref(),
            cx,
            &format!("messages[{message_index}].extra"),
        )?,
    })
}

/// Where decoded Gemini parts came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Origin {
    /// Client request history at a `contents` index.
    Request(usize),
    /// Model output from an upstream response or stream.
    Response,
}

pub(super) fn decode_blocks(
    parts: Vec<Part>,
    path: &str,
    origin: Origin,
    cx: &AdapterContext,
) -> Result<Vec<ContentBlock>> {
    let mut blocks = Vec::with_capacity(parts.len());
    for (part_index, part) in parts.into_iter().enumerate() {
        // ModelRequest IDs are unique within the request; response IDs must also
        // be unique across the turns a client replays.
        let position = match origin {
            Origin::Request(message_index) => Some(format!("{message_index}_{part_index}")),
            Origin::Response => None,
        };
        if let Some(block) = decode_part(
            part,
            position.as_deref(),
            &format!("{path}[{part_index}]"),
            cx,
        )? {
            blocks.push(block);
        }
    }
    Ok(blocks)
}

#[allow(clippy::too_many_lines)]
pub(super) fn decode_part(
    part: Part,
    deterministic_position: Option<&str>,
    path: &str,
    cx: &AdapterContext,
) -> Result<Option<ContentBlock>> {
    let primary_count = usize::from(part.text.is_some())
        + usize::from(part.inline_data.is_some())
        + usize::from(part.file_data.is_some())
        + usize::from(part.function_call.is_some())
        + usize::from(part.function_response.is_some());
    if primary_count > 1 {
        return Err(Error::Protocol {
            protocol: PROTOCOL,
            message: format!("{path} contains more than one content variant"),
        });
    }

    let thought_signature = part
        .thought_signature
        .map(|value| ReasoningSeal::new(PROTOCOL, value));
    let part_extra = part.extra;
    let block = if let Some(text) = part.text {
        if part.thought.unwrap_or(false) {
            ContentBlock::Reasoning {
                text,
                summary: Vec::new(),
                seal: thought_signature,
                redacted: false,
                extra: make_extra(part_extra),
            }
        } else {
            // Only `thought: true` parts are reasoning. A signature on
            // visible text stays with the text and returns to Gemini on it.
            let mut part_extra = part_extra;
            if let Some(seal) = thought_signature {
                part_extra.insert(THOUGHT_SIGNATURE.to_owned(), Value::String(seal.value));
            }
            ContentBlock::Text {
                text,
                extra: make_extra(part_extra),
            }
        }
    } else if let Some(blob) = part.inline_data {
        let source = MediaSource::Base64 {
            media_type: blob.mime_type,
            data: blob.data.into(),
        };
        media_block(source, extras_with(part_extra, [(INLINE_DATA, blob.extra)]))
    } else if let Some(file) = part.file_data {
        let uri = file.file_uri;
        let media_type = nonempty(&file.mime_type);
        let source = if (uri.starts_with("http://") || uri.starts_with("https://"))
            && !crate::media::is_gemini_file_uri(&uri)
        {
            MediaSource::Url {
                url: uri,
                media_type,
            }
        } else {
            MediaSource::File {
                file_id: uri,
                media_type,
                owner: Some(PROTOCOL),
            }
        };
        media_block(source, extras_with(part_extra, [(FILE_DATA, file.extra)]))
    } else if let Some(call) = part.function_call {
        let id = match call.id {
            Some(id) if !id.is_empty() => id,
            _ => {
                // Only position-derived IDs are stable enough to name in a diagnostic.
                let (id, message) = match deterministic_position {
                    Some(position) => {
                        let id = crate::tool::synthesized_tool_call_id(position);
                        let message = format!("missing tool-call id was synthesized as `{id}`");
                        (id, message)
                    }
                    None => (
                        crate::tool::unique_tool_call_id(),
                        "missing tool-call id was synthesized".to_owned(),
                    ),
                };
                cx.note(
                    DiagnosticKind::Synthesized,
                    PROTOCOL,
                    format!("{path}.functionCall.id"),
                    message,
                )?;
                id
            }
        };
        // A prepared reply resolves the exact wire name before applying Gemini's fallback.
        let name = if deterministic_position.is_none() && cx.tool_aliases.is_none() {
            compat::restore_function_name(&call.name).into_owned()
        } else {
            call.name
        };
        ContentBlock::ToolCall {
            executor: crate::ToolExecutor::Client,
            id: ToolCallId::new(id),
            name,
            arguments: ToolArguments::new(call.args.to_string()),
            seal: thought_signature,
            extra: extras_with(part_extra, [(FUNCTION_CALL, call.extra)]),
        }
    } else if let Some(response) = part.function_response {
        let call_id = response.id.unwrap_or_default();
        let is_error = response
            .response
            .as_object()
            .is_some_and(|object| object.contains_key("error"));
        let content = decode_function_result(
            response.response,
            response.parts,
            deterministic_position.unwrap_or("result"),
            path,
            cx,
        )?;
        ContentBlock::ToolResult {
            call_id: ToolCallId::new(call_id),
            name: response.name,
            content,
            is_error,
            discovered_tools: None,
            extra: extras_with(part_extra, [(FUNCTION_RESPONSE, response.extra)]),
        }
    } else if thought_signature.is_some() || part.thought.unwrap_or(false) {
        ContentBlock::Reasoning {
            text: String::new(),
            summary: Vec::new(),
            seal: thought_signature,
            redacted: false,
            extra: make_extra(part_extra),
        }
    } else if let Some(text) = code_execution_text(&part_extra) {
        // Code Gemini ran is text to other protocols; the original part
        // returns to Gemini from the extra fields.
        ContentBlock::Text {
            text,
            extra: make_extra(part_extra),
        }
    } else {
        let value = Part {
            extra: part_extra,
            ..Part::default()
        };
        let json = serde_json::to_value(value).map_err(|error| Error::json(PROTOCOL, error))?;
        if json.as_object().is_some_and(Map::is_empty) {
            return Ok(None);
        }
        ContentBlock::native(PROTOCOL, json, vec![])
    };
    Ok(Some(block))
}

/// Renders a Gemini `executableCode` or `codeExecutionResult` part as text:
/// code in a fence named for its language, output in a plain fence, and an
/// outcome other than `OUTCOME_OK` beside it.
fn code_execution_text(fields: &Map<String, Value>) -> Option<String> {
    if let Some(code) = fields
        .get(EXECUTABLE_CODE)
        .or_else(|| fields.get("executable_code"))
    {
        let language = code["language"].as_str().unwrap_or_default();
        let language = if language == "LANGUAGE_UNSPECIFIED" {
            String::new()
        } else {
            language.to_ascii_lowercase()
        };
        let source = code["code"]
            .as_str()
            .unwrap_or_default()
            .trim_end_matches('\n');
        return Some(format!("\n```{language}\n{source}\n```\n"));
    }
    let result = fields
        .get(CODE_EXECUTION_RESULT)
        .or_else(|| fields.get("code_execution_result"))?;
    let mut text = String::new();
    if let Some(outcome) = result["outcome"]
        .as_str()
        .filter(|outcome| *outcome != "OUTCOME_OK")
    {
        text.push('\n');
        text.push_str(outcome);
        text.push(':');
    }
    if let Some(output) = result["output"]
        .as_str()
        .map(|output| output.trim_end_matches('\n'))
        .filter(|output| !output.is_empty())
    {
        text.push_str("\n```\n");
        text.push_str(output);
        text.push_str("\n```\n");
    }
    Some(text)
}

fn media_block(source: MediaSource, extra: Option<Extra>) -> ContentBlock {
    let media_type = crate::media::effective_media_type(&source);
    let media_type = media_type.as_deref();
    if media_type.is_some_and(|value| value.starts_with("image/")) {
        ContentBlock::Image {
            source,
            detail: None,
            extra,
        }
    } else if media_type.is_some_and(|value| value.starts_with("audio/")) {
        ContentBlock::Audio {
            source,
            extra,
            format: None,
        }
    } else {
        ContentBlock::File {
            source,
            filename: None,
            extra,
        }
    }
}

fn decode_function_result(
    response: Value,
    parts: Vec<Part>,
    deterministic_position: &str,
    path: &str,
    cx: &AdapterContext,
) -> Result<Vec<ContentBlock>> {
    let mut content = Vec::with_capacity(parts.len() + 1);
    if !response.is_null() {
        if let Some(text) = response
            .as_object()
            .filter(|fields| fields.len() == 1)
            .and_then(|fields| fields.get("output"))
            .and_then(Value::as_str)
        {
            // Remember that this text was an explicit output string on the wire.
            content.push(ContentBlock::Text {
                text: text.to_owned(),
                extra: Some(Extra::new(PROTOCOL)),
            });
        } else {
            content.push(ContentBlock::Json {
                value: response,
                extra: None,
            });
        }
    }
    for (index, part) in parts.into_iter().enumerate() {
        if let Some(block) = decode_part(
            part,
            Some(&format!("{deterministic_position}_part_{index}")),
            &format!("{path}.functionResponse.parts[{index}]"),
            cx,
        )? {
            content.push(block);
        }
    }
    Ok(content)
}

#[derive(Clone, Copy)]
pub(super) enum Target {
    Request,
    Response,
}

fn encode_blocks(
    blocks: &[ContentBlock],
    path: &str,
    target: Target,
    cx: &AdapterContext,
) -> Result<Vec<Part>> {
    let mut parts = Vec::with_capacity(blocks.len());
    for (index, block) in blocks.iter().enumerate() {
        if let Some(part) = encode_part(block, &format!("{path}[{index}]"), target, cx)? {
            // Gemini relays can treat empty text as an unset data field. Keep
            // signed parts so Gemini's thought signatures survive replay.
            if matches!(target, Target::Request)
                && part.text.as_deref() == Some("")
                && part.thought_signature.as_ref().is_none_or(String::is_empty)
            {
                continue;
            }
            parts.push(part);
        }
    }
    Ok(parts)
}

#[allow(clippy::too_many_lines)]
pub(super) fn encode_part(
    block: &ContentBlock,
    path: &str,
    target: Target,
    cx: &AdapterContext,
) -> Result<Option<Part>> {
    let mut part = Part::default();
    match block {
        ContentBlock::Json { value, extra } => {
            part.text = Some(value.to_string());
            part.extra = take_part_extra(extra.as_ref(), target, cx, &format!("{path}.extra"))?;
        }
        ContentBlock::Text { text, extra } => {
            let mut fields = take_part_extra(extra.as_ref(), target, cx, &format!("{path}.extra"))?;
            part.thought_signature = match fields.remove(THOUGHT_SIGNATURE) {
                Some(Value::String(signature)) => Some(signature),
                _ => None,
            };
            if [EXECUTABLE_CODE, CODE_EXECUTION_RESULT]
                .iter()
                .any(|key| fields.contains_key(*key))
            {
                // The text rendering of code execution is not sent back.
                part.extra = fields;
                return Ok(Some(part));
            }
            part.text = Some(text.clone());
            part.extra = fields;
        }
        ContentBlock::Reasoning {
            text,
            summary,
            seal,
            redacted,
            extra,
        } => {
            if !summary.is_empty() {
                cx.diagnose(
                    DiagnosticKind::Approximated,
                    PROTOCOL,
                    format!("{path}.summary"),
                    "Gemini reasoning summaries were encoded as thought text",
                )?;
            }
            if *redacted {
                cx.diagnose(
                    DiagnosticKind::Approximated,
                    PROTOCOL,
                    format!("{path}.redacted"),
                    "Gemini has no explicit redacted-thought marker",
                )?;
            }
            let mut value = text.clone();
            if !summary.is_empty() {
                if !value.is_empty() {
                    value.push('\n');
                }
                value.push_str(&summary.join("\n"));
            }
            part.text = Some(value);
            part.thought = Some(true);
            part.thought_signature = encode_seal(seal.as_ref(), target, cx, path)?;
            part.extra = take_part_extra(extra.as_ref(), target, cx, &format!("{path}.extra"))?;
        }
        ContentBlock::Image { source, extra, .. }
        | ContentBlock::File { source, extra, .. }
        | ContentBlock::Audio { source, extra, .. } => {
            let effective = crate::media::effective_media_type(source);
            if let Some(media_type) = effective.as_deref().filter(|media_type| {
                media_type.starts_with("image/") && !compat::accepts_image_type(media_type)
            }) {
                cx.diagnose(
                    DiagnosticKind::Fallback,
                    PROTOCOL,
                    path,
                    format!("Gemini does not read {media_type} images; a note replaced it"),
                )?;
                part.text = Some(format!(
                    "[An image of type {media_type} was left out: Gemini reads PNG, JPEG, WebP, HEIC and HEIF.]"
                ));
                return Ok(Some(part));
            }
            encode_media(source, effective, &mut part);
            let mut extra =
                Extra::cloned_for(extra.as_ref(), PROTOCOL, cx, &format!("{path}.extra"))?;
            if let Some(blob) = &mut part.inline_data {
                blob.extra = extra.take_sub_object(INLINE_DATA);
            }
            if let Some(file) = &mut part.file_data {
                file.extra = extra.take_sub_object(FILE_DATA);
            }
            part.extra = extra.fields;
            if matches!(
                block,
                ContentBlock::File {
                    filename: Some(_),
                    ..
                }
            ) {
                cx.diagnose(
                    DiagnosticKind::Dropped,
                    PROTOCOL,
                    format!("{path}.filename"),
                    "Gemini fileData has no filename field",
                )?;
            }
        }
        ContentBlock::ToolCall { .. }
            if block.tool_executor() == Some(crate::ToolExecutor::Provider) =>
        {
            return Ok(None);
        }
        ContentBlock::ToolCall {
            id,
            name,
            arguments,
            seal,
            extra,
            ..
        } => {
            let args =
                arguments
                    .value_or_empty_object()
                    .map_err(|error| Error::InvalidRequest {
                        protocol: PROTOCOL,
                        message: format!("{path}.arguments is not valid JSON: {error}"),
                    })?;
            part.thought_signature = encode_seal(seal.as_ref(), target, cx, path)?;
            let name = crate::openai_responses::flat_call_name(name, extra.as_ref());
            let mut extra =
                Extra::cloned_for(extra.as_ref(), PROTOCOL, cx, &format!("{path}.extra"))?;
            part.function_call = Some(FunctionCall {
                id: nonempty(id.as_str()),
                name: wire_function_name(&name, cx, &format!("{path}.name"))?,
                args,
                extra: extra.take_sub_object(FUNCTION_CALL),
            });
            part.extra = extra.fields;
        }
        ContentBlock::ToolResult {
            call_id,
            name,
            content,
            is_error,
            extra,
            ..
        } => {
            let Some(name) = name.as_ref().filter(|name| !name.is_empty()) else {
                return Err(Error::InvalidRequest {
                    protocol: PROTOCOL,
                    message: format!(
                        "{path}.name is required for Gemini functionResponse `{}`",
                        call_id.as_str()
                    ),
                });
            };
            let (response, parts) = encode_function_result(content, *is_error, path, cx)?;
            let mut extra =
                Extra::cloned_for(extra.as_ref(), PROTOCOL, cx, &format!("{path}.extra"))?;
            part.function_response = Some(FunctionResponse {
                id: nonempty(call_id.as_str()),
                name: Some(wire_function_name(name, cx, &format!("{path}.name"))?),
                response,
                parts,
                extra: extra.take_sub_object(FUNCTION_RESPONSE),
            });
            part.extra = extra.fields;
        }
        ContentBlock::Refusal { text, extra } => {
            cx.diagnose(
                DiagnosticKind::Fallback,
                PROTOCOL,
                path,
                "a refusal block was encoded as visible Gemini text",
            )?;
            part.text = Some(text.clone());
            part.extra = take_extra(extra.as_ref(), cx, &format!("{path}.extra"))?;
        }
        ContentBlock::Native {
            protocol: PROTOCOL,
            json,
            ..
        } => {
            let native: Part = serde_json::from_value(json.clone())
                .map_err(|error| Error::json(PROTOCOL, error))?;
            return Ok(Some(native));
        }
        ContentBlock::Native { .. } | ContentBlock::WebSearchResult { .. } => {
            if cx.options.content_fallbacks {
                cx.diagnose(
                    DiagnosticKind::Fallback,
                    PROTOCOL,
                    path,
                    "unsupported rich content was encoded as JSON text",
                )?;
                part.text = Some(
                    serde_json::to_value(block)
                        .map_err(|error| Error::json(PROTOCOL, error))?
                        .to_string(),
                );
            } else {
                cx.diagnose(
                    DiagnosticKind::Dropped,
                    PROTOCOL,
                    path,
                    "unsupported rich content was omitted",
                )?;
                return Ok(None);
            }
        }
    }
    Ok(Some(part))
}

/// Places a source in a part with its detected media type, since Gemini
/// rejects a part whose `mimeType` is empty or generic.
fn encode_media(source: &MediaSource, media_type: Option<String>, part: &mut Part) {
    let mime_type = media_type.unwrap_or_default();
    match source {
        MediaSource::Base64 { data, .. } => {
            part.inline_data = Some(Blob {
                mime_type,
                data: data.to_string(),
                extra: Map::new(),
            });
        }
        MediaSource::Url { url: uri, .. } | MediaSource::File { file_id: uri, .. } => {
            part.file_data = Some(FileData {
                mime_type,
                file_uri: uri.clone(),
                extra: Map::new(),
            });
        }
    }
}

fn encode_function_result(
    content: &[ContentBlock],
    is_error: bool,
    path: &str,
    cx: &AdapterContext,
) -> Result<(Value, Vec<Part>)> {
    // `response` must be a JSON object, and `parts` may hold only media.
    let mut payload = content.iter().filter(|block| {
        !matches!(
            block,
            ContentBlock::Image { .. } | ContentBlock::File { .. } | ContentBlock::Audio { .. }
        )
    });
    let structured = match (payload.next(), payload.next()) {
        (Some(ContentBlock::Json { value, .. }), None) => Some(if value.is_object() {
            value.clone()
        } else {
            json!({ "output": value })
        }),
        _ => None,
    };
    let (mut value, parts) = if let [ContentBlock::Text { text, extra }] = content {
        // Other protocols can provide a JSON object as their entire text result.
        let object = if extra
            .as_ref()
            .is_some_and(|extra| extra.protocol == PROTOCOL)
        {
            None
        } else {
            serde_json::from_str::<Value>(text)
                .ok()
                .filter(Value::is_object)
        };
        (
            object.unwrap_or_else(|| json!({ "output": text })),
            Vec::new(),
        )
    } else {
        let mut media = Vec::new();
        let mut text = Vec::new();
        for (index, block) in content.iter().enumerate() {
            if structured.is_some() && matches!(block, ContentBlock::Json { extra: None, .. }) {
                continue;
            }
            if let Some(part) = encode_part(
                block,
                &format!("{path}.content[{index}]"),
                Target::Request,
                cx,
            )? {
                if part.inline_data.is_some() || part.file_data.is_some() {
                    media.push(part);
                } else if let Some(value) = part.text {
                    text.push(value);
                }
            }
        }
        (
            structured.unwrap_or_else(|| json!({ "output": text.join("\n") })),
            media,
        )
    };
    if is_error
        && value
            .as_object()
            .is_none_or(|object| !object.contains_key("error"))
    {
        value = json!({ "error": value });
    }
    Ok((value, parts))
}

fn decode_tools(tools: Vec<WireTool>) -> Result<Vec<Tool>> {
    let mut decoded = Vec::new();
    for tool in tools {
        for declaration in tool.function_declarations {
            if declaration.extra.contains_key("parameters") {
                return Err(Error::InvalidRequest {
                    protocol: PROTOCOL,
                    message: "Gemini function declarations use parametersJsonSchema".to_owned(),
                });
            }
            decoded.push(Tool::Function {
                name: declaration.name,
                description: declaration.description,
                parameters: declaration
                    .parameters_json_schema
                    .unwrap_or_else(|| Value::Object(Map::new())),
                strict: None,
                defer_loading: None,
                extra: make_extra(declaration.extra),
            });
        }
        if !tool.extra.is_empty() {
            decoded.push(Tool::Hosted {
                protocol: PROTOCOL,
                json: Value::Object(tool.extra),
                extra: None,
            });
        }
    }
    Ok(decoded)
}

fn encode_tools<'a>(
    tools: impl IntoIterator<Item = &'a Tool>,
    cx: &AdapterContext,
) -> Result<Vec<WireTool>> {
    let mut wire = Vec::new();
    let mut declarations = Vec::new();
    let mut search_added = false;
    let flush = |wire: &mut Vec<WireTool>, declarations: &mut Vec<FunctionDeclaration>| {
        if !declarations.is_empty() {
            wire.push(WireTool {
                function_declarations: std::mem::take(declarations),
                extra: Map::new(),
            });
        }
    };
    for (index, tool) in tools.into_iter().enumerate() {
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
                        format!("tools[{index}]"),
                        "Gemini function declarations do not support strict or deferred loading",
                    )?;
                }
                declarations.push(FunctionDeclaration {
                    name: wire_function_name(name, cx, &format!("tools[{index}].name"))?,
                    description: description.clone(),
                    parameters_json_schema: (!parameters.is_null()
                        && !parameters.as_object().is_some_and(Map::is_empty))
                    .then(|| parameters.clone()),
                    extra: take_extra(extra.as_ref(), cx, &format!("tools[{index}].extra"))?,
                });
            }
            Tool::Hosted {
                protocol: PROTOCOL,
                json,
                ..
            } => {
                flush(&mut wire, &mut declarations);
                let hosted: WireTool = serde_json::from_value(json.clone())
                    .map_err(|error| Error::json(PROTOCOL, error))?;
                wire.push(hosted);
            }
            Tool::Hosted { json, .. } if is_foreign_web_search(json) => {
                flush(&mut wire, &mut declarations);
                if !search_added {
                    search_added = true;
                    let mut extra = Map::new();
                    extra.insert("googleSearch".to_owned(), Value::Object(Map::new()));
                    wire.push(WireTool {
                        function_declarations: Vec::new(),
                        extra,
                    });
                }
                cx.diagnose(
                    DiagnosticKind::Approximated,
                    PROTOCOL,
                    format!("tools[{index}]"),
                    "a hosted web-search tool was translated to Gemini googleSearch",
                )?;
            }
            Tool::Custom { .. } | Tool::Hosted { .. } => {
                flush(&mut wire, &mut declarations);
                cx.diagnose(
                    DiagnosticKind::Dropped,
                    PROTOCOL,
                    format!("tools[{index}]"),
                    "tool declaration is not a Gemini function declaration",
                )?;
            }
        }
    }
    flush(&mut wire, &mut declarations);
    Ok(wire)
}

/// Returns whether a foreign hosted tool is a web search Gemini can run as
/// `googleSearch` (Responses `web_search*`, Messages `web_search_*`,
/// Interactions `google_search`).
fn is_foreign_web_search(json: &Value) -> bool {
    json.get("type")
        .and_then(Value::as_str)
        .is_some_and(|kind| kind.starts_with("web_search") || kind == "google_search")
}

fn wire_function_name(name: &str, cx: &AdapterContext, path: &str) -> Result<String> {
    let (wire, exact) = compat::wire_function_name(name);
    if !exact {
        cx.diagnose(
            DiagnosticKind::Approximated,
            PROTOCOL,
            path,
            format!("function name `{name}` was truncated to Gemini's 64-byte limit"),
        )?;
    }
    Ok(wire.into_owned())
}

fn decode_tool_config(config: ToolConfig) -> Result<EnumToken<ToolChoice>> {
    if !config.extra.is_empty() {
        return native_tool_choice(config);
    }
    let Some(calling) = config.function_calling_config else {
        return Ok(ToolChoice::Auto.into());
    };
    if !calling.extra.is_empty() {
        return native_tool_choice(ToolConfig {
            function_calling_config: Some(calling),
            extra: Map::new(),
        });
    }
    let mode = calling.mode.as_ref().unwrap_or(&FunctionCallingMode::Auto);
    let choice = match (mode, calling.allowed_function_names.as_slice()) {
        (FunctionCallingMode::Auto, []) => ToolChoice::Auto,
        (FunctionCallingMode::None, []) => ToolChoice::None,
        (FunctionCallingMode::Any, []) => ToolChoice::Required,
        (FunctionCallingMode::Any | FunctionCallingMode::Auto, names) => {
            ToolChoice::AllowedFunctions {
                names: names.to_vec(),
                required: *mode == FunctionCallingMode::Any,
            }
        }
        _ => {
            return native_tool_choice(ToolConfig {
                function_calling_config: Some(calling),
                extra: Map::new(),
            });
        }
    };
    Ok(match calling.mode {
        Some(mode) => EnumToken::with_text(choice, mode.to_string()),
        None => choice.into(),
    })
}

fn native_tool_choice(config: ToolConfig) -> Result<EnumToken<ToolChoice>> {
    let text = config
        .function_calling_config
        .as_ref()
        .and_then(|config| config.mode.as_ref())
        .map(ToString::to_string);
    let json = serde_json::to_value(config).map_err(|error| Error::json(PROTOCOL, error))?;
    let choice = ToolChoice::Native {
        protocol: PROTOCOL,
        json,
    };
    Ok(match text {
        Some(text) => EnumToken::with_text(choice, text),
        None => choice.into(),
    })
}

fn encode_tool_choice<'a>(
    choice: &ToolChoice,
    declared: impl Iterator<Item = &'a str>,
    cx: &AdapterContext,
) -> Result<ToolConfig> {
    let (mode, names) = match choice {
        ToolChoice::Auto => ("AUTO", Vec::new()),
        ToolChoice::None => ("NONE", Vec::new()),
        ToolChoice::Required => ("ANY", Vec::new()),
        ToolChoice::Named(name) => ("ANY", vec![wire_function_name(name, cx, "tool_choice")?]),
        ToolChoice::NamedCustom(_) => {
            return Err(Error::InvalidRequest {
                protocol: PROTOCOL,
                message: "this protocol cannot require a free-form custom tool".to_owned(),
            });
        }
        ToolChoice::AllowedFunctions {
            names,
            required: true,
        } => {
            let names = declared
                .filter(|name| names.iter().any(|allowed| allowed == name))
                .map(|name| wire_function_name(name, cx, "tool_choice"))
                .collect::<Result<Vec<_>>>()?;
            ("ANY", names)
        }
        ToolChoice::AllowedFunctions {
            required: false, ..
        } => ("AUTO", Vec::new()),
        ToolChoice::Native {
            protocol: PROTOCOL,
            json,
        } => {
            return serde_json::from_value(json.clone())
                .map_err(|error| Error::json(PROTOCOL, error));
        }
        ToolChoice::Native { .. } => {
            cx.diagnose(
                DiagnosticKind::Dropped,
                PROTOCOL,
                "tool_choice",
                "foreign native tool choice was replaced with AUTO",
            )?;
            ("AUTO", Vec::new())
        }
    };
    Ok(ToolConfig {
        function_calling_config: Some(FunctionCallingConfig {
            mode: Some(match mode {
                "AUTO" => FunctionCallingMode::Auto,
                "ANY" => FunctionCallingMode::Any,
                "NONE" => FunctionCallingMode::None,
                _ => FunctionCallingMode::Unknown(mode.to_owned()),
            }),
            allowed_function_names: names,
            extra: Map::new(),
        }),
        extra: Map::new(),
    })
}

fn validate_candidate_count(config: &GenerationConfig) -> Result<()> {
    if ["candidateCount", "candidate_count"].iter().any(|field| {
        config
            .extra
            .get(*field)
            .and_then(Value::as_u64)
            .is_some_and(|count| count > 1)
    }) {
        return Err(Error::InvalidRequest {
            protocol: PROTOCOL,
            message: "candidateCount exceeds the supported single candidate".to_owned(),
        });
    }
    Ok(())
}

fn decode_generation_config(
    config: GenerationConfig,
    model: &str,
    cx: &AdapterContext,
) -> Result<(
    SamplingParams,
    Option<ReasoningParams>,
    Option<OutputFormat>,
)> {
    let reasoning = config
        .thinking_config
        .map(|thinking| decode_thinking_config(thinking, model, cx))
        .transpose()?;
    if config.extra.contains_key("responseSchema") || config.extra.contains_key("response_schema") {
        return Err(Error::InvalidRequest {
            protocol: PROTOCOL,
            message: "Gemini structured output uses responseJsonSchema".to_owned(),
        });
    }
    let schema_value = config.response_json_schema;
    let schema_name = schema_value
        .is_some()
        .then(|| OUTPUT_FORMAT_NAME.to_owned());
    let mut output_extra = Map::new();
    let output_format = match config.response_mime_type {
        Some(ResponseMimeType::Json) => Some(OutputFormat {
            kind: EnumToken::with_text(
                if schema_value.is_some() {
                    OutputFormatKind::JsonSchema
                } else {
                    OutputFormatKind::JsonObject
                },
                "application/json",
            ),
            schema: schema_value,
            name: schema_name,
            strict: None,
            extra: None,
        }),
        Some(ResponseMimeType::Text) => Some(OutputFormat {
            kind: EnumToken::with_text(OutputFormatKind::Text, "text/plain"),
            schema: schema_value,
            name: schema_name,
            strict: None,
            extra: None,
        }),
        Some(ResponseMimeType::Unknown(mime)) => {
            output_extra.insert("responseMimeType".to_owned(), Value::String(mime));
            if let Some(schema) = schema_value {
                output_extra.insert("responseJsonSchema".to_owned(), schema);
            }
            None
        }
        None => schema_value.map(|schema| OutputFormat {
            kind: OutputFormatKind::JsonSchema.into(),
            schema: Some(schema),
            name: schema_name,
            strict: None,
            extra: None,
        }),
    };
    let mut generation_extra = config.extra;
    merge_missing(&mut generation_extra, output_extra);
    let sampling = SamplingParams {
        max_output_tokens: config.max_output_tokens,
        temperature: config.temperature,
        top_p: config.top_p,
        top_k: config.top_k,
        stop_sequences: config.stop_sequences,
        seed: config.seed,
        presence_penalty: config.presence_penalty,
        frequency_penalty: config.frequency_penalty,
        extra: make_extra(generation_extra),
    };
    Ok((sampling, reasoning, output_format))
}

fn decode_thinking_config(
    thinking: ThinkingConfig,
    model: &str,
    cx: &AdapterContext,
) -> Result<ReasoningParams> {
    let effort = if let Some(budget) = thinking.thinking_budget {
        if compat::generation(&model.to_ascii_lowercase()) != Some(3) {
            return Err(Error::InvalidRequest {
                protocol: PROTOCOL,
                message: "Gemini reasoning uses thinkingLevel instead of thinkingBudget".to_owned(),
            });
        }
        let budget = budget
            .as_i64()
            .and_then(|budget| i32::try_from(budget).ok())
            .ok_or_else(|| Error::InvalidRequest {
                protocol: PROTOCOL,
                message: "thinkingBudget must be an integer".to_owned(),
            })?;
        if thinking.thinking_level.is_some() || budget < -1 {
            return Err(Error::InvalidRequest {
                protocol: PROTOCOL,
                message:
                    "thinkingBudget must be -1 or nonnegative and cannot accompany thinkingLevel"
                        .to_owned(),
            });
        }
        // Use Google's Gemini 3 migration examples to approximate the old token budgets.
        let level = match budget {
            0 => ReasoningEffort::Minimal,
            1..=1024 => ReasoningEffort::Low,
            1025..=8192 => ReasoningEffort::Medium,
            _ => ReasoningEffort::High,
        };
        cx.diagnose(
            DiagnosticKind::Approximated,
            PROTOCOL,
            "generationConfig.thinkingConfig.thinkingBudget",
            format!("thinking budget {budget} was converted to {level} reasoning effort"),
        )?;
        Some(match thinking.thinking_level {
            Some(text) => EnumToken::with_text(level, text),
            None => level.into(),
        })
    } else {
        thinking
            .thinking_level
            .as_deref()
            .map(crate::reasoning::parse_provider_effort)
    };
    Ok(ReasoningParams {
        effort,
        summary: thinking.include_thoughts.map(|include| {
            if include {
                ReasoningSummary::Auto.into()
            } else {
                ReasoningSummary::None.into()
            }
        }),
        extra: make_extra(thinking.extra),
    })
}

fn encode_generation_config(
    req: &ModelRequest,
    translated: bool,
    cx: &AdapterContext,
) -> Result<Option<GenerationConfig>> {
    if req.sampling == SamplingParams::default()
        && req.reasoning.is_none()
        && req.output_format.is_none()
    {
        return Ok(None);
    }
    let sampling = &req.sampling;
    let mut config = GenerationConfig {
        max_output_tokens: sampling.max_output_tokens,
        temperature: sampling.temperature,
        top_p: sampling.top_p,
        top_k: sampling.top_k,
        stop_sequences: sampling.stop_sequences.clone(),
        seed: sampling.seed,
        presence_penalty: sampling.presence_penalty,
        frequency_penalty: sampling.frequency_penalty,
        extra: take_extra(sampling.extra.as_ref(), cx, "sampling.extra")?,
        ..GenerationConfig::default()
    };
    if let Some(reasoning) = &req.reasoning {
        config.thinking_config = Some(encode_thinking_config(
            reasoning, &req.model, translated, cx,
        )?);
    }
    if let Some(output) = &req.output_format {
        // Gemini has no schema name; the name carries no model semantics.
        if output.strict.is_some() {
            cx.diagnose(
                DiagnosticKind::Dropped,
                PROTOCOL,
                "output_format",
                "Gemini structured output has no strict switch",
            )?;
        }
        match output.kind.value() {
            Some(OutputFormatKind::Text) => {
                config.response_mime_type = Some(ResponseMimeType::Text);
            }
            Some(OutputFormatKind::JsonObject | OutputFormatKind::JsonSchema) => {
                config.response_mime_type = Some(ResponseMimeType::Json);
            }
            None => {}
        }
        if output.kind.is(OutputFormatKind::JsonSchema) {
            config.response_json_schema.clone_from(&output.schema);
        }
        merge_missing(
            &mut config.extra,
            take_extra(output.extra.as_ref(), cx, "output_format.extra")?,
        );
    }
    Ok(Some(config))
}

fn encode_thinking_config(
    reasoning: &ReasoningParams,
    model: &str,
    translated: bool,
    cx: &AdapterContext,
) -> Result<ThinkingConfig> {
    let mut extra = take_extra(reasoning.extra.as_ref(), cx, "reasoning.extra")?;
    for field in [
        "thinkingLevel",
        "thinking_level",
        "thinkingBudget",
        "thinking_budget",
    ] {
        extra.remove(field);
    }
    // A translated request asking for reasoning shows it, as the client's
    // own protocol would.
    let include_thoughts = match reasoning.summary.as_ref() {
        Some(summary) => Some(summary.value().is_none_or(ReasoningSummary::is_visible)),
        None if translated && crate::tool::wants_visible_reasoning(reasoning) => Some(true),
        None => None,
    };
    let levels = cx.model_capabilities(PROTOCOL, model).reasoning_levels;
    let thinking_level = reasoning
        .effort
        .as_ref()
        .and_then(|effort| ThinkingLevel::from_effort(effort, translated, levels));
    if translated && reasoning.effort.is_some() && thinking_level.is_none() {
        cx.diagnose(
            DiagnosticKind::Dropped,
            PROTOCOL,
            "reasoning.effort",
            "an unrecognized reasoning effort was omitted",
        )?;
    }
    Ok(ThinkingConfig {
        thinking_level,
        thinking_budget: None,
        include_thoughts,
        extra,
    })
}

pub(super) fn decode_usage(usage: Option<UsageMetadata>) -> Usage {
    usage.map_or_else(Usage::default, |usage| {
        let cached = usage.cached_content_token_count;
        let thoughts = usage.thoughts_token_count;
        // totalTokenCount is derived; tool-use prompt tokens stay in extra.
        Usage {
            input_tokens: usage
                .prompt_token_count
                .map(|count| count.saturating_sub(cached.unwrap_or(0))),
            // Gemini counts thoughts apart from the candidates; the model response's
            // output includes reasoning.
            output_tokens: usage
                .candidates_token_count
                .or_else(|| {
                    let input = usage.prompt_token_count?;
                    let total = usage.total_token_count?;
                    (input.checked_add(thoughts.unwrap_or(0))? == total).then_some(0)
                })
                .map(|count| count.saturating_add(thoughts.unwrap_or(0))),
            cached_input_tokens: cached,
            cache_writes: Vec::new(),
            reasoning_tokens: thoughts,
            extra: make_extra(usage.extra),
        }
    })
}

pub(super) fn encode_usage(usage: &Usage, cx: &AdapterContext) -> Result<UsageMetadata> {
    if usage.cache_creation_input() != 0 {
        cx.diagnose_with_severity(
            DiagnosticSeverity::Info,
            DiagnosticKind::Approximated,
            PROTOCOL,
            "usage.cache_writes",
            "Gemini includes cache-write tokens in promptTokenCount without a separate cache-write count",
        )?;
    }
    let mut extra = take_response_metadata(usage.extra.as_ref(), cx, "usage.extra")?;
    extra.remove("totalTokenCount");
    Ok(UsageMetadata {
        prompt_token_count: usage.wire_prompt_tokens(),
        candidates_token_count: usage.wire_visible_output_tokens(),
        cached_content_token_count: usage.cached_input_tokens,
        thoughts_token_count: usage.reasoning_tokens,
        total_token_count: usage.wire_total_tokens(),
        extra,
    })
}

pub(super) fn decode_safety(ratings: Vec<WireSafetyRating>) -> Vec<SafetyRating> {
    ratings
        .into_iter()
        .map(|rating| SafetyRating {
            category: rating.category.map_or_else(EnumToken::default, |text| {
                let value = text
                    .strip_prefix("HARM_CATEGORY_")
                    .filter(|name| !name.bytes().any(|byte| byte.is_ascii_lowercase()))
                    .and_then(|name| name.to_ascii_lowercase().parse().ok());
                EnumToken::from_parsed(value, text)
            }),
            probability: rating.probability.map(|text| {
                let value = match text.as_str() {
                    "HARM_PROBABILITY_UNSPECIFIED" => Some(SafetyProbability::Unspecified),
                    "NEGLIGIBLE" => Some(SafetyProbability::Negligible),
                    "LOW" => Some(SafetyProbability::Low),
                    "MEDIUM" => Some(SafetyProbability::Medium),
                    "HIGH" => Some(SafetyProbability::High),
                    _ => None,
                };
                EnumToken::from_parsed(value, text)
            }),
            blocked: rating.blocked.unwrap_or(false),
            extra: make_extra(rating.extra),
        })
        .collect()
}

pub(super) fn encode_safety(
    ratings: &[SafetyRating],
    cx: &AdapterContext,
) -> Result<Vec<WireSafetyRating>> {
    ratings
        .iter()
        .enumerate()
        .map(|(index, rating)| {
            Ok(WireSafetyRating {
                category: Some(rating.category.value().map_or_else(
                    || rating.category.text().to_owned(),
                    |category| {
                        format!(
                            "HARM_CATEGORY_{}",
                            <&'static str>::from(category).to_ascii_uppercase()
                        )
                    },
                )),
                probability: rating.probability.as_ref().map(|probability| {
                    match probability.value() {
                        Some(SafetyProbability::Unspecified) => {
                            "HARM_PROBABILITY_UNSPECIFIED".to_owned()
                        }
                        Some(value) => <&'static str>::from(value).to_ascii_uppercase(),
                        None => probability.text().to_owned(),
                    }
                }),
                blocked: Some(rating.blocked),
                extra: take_extra(rating.extra.as_ref(), cx, &format!("safety[{index}].extra"))?,
            })
        })
        .collect()
}

pub(super) fn decode_error_from_value(value: Value) -> Result<crate::StreamEvent> {
    let envelope: ErrorEnvelope =
        serde_json::from_value(value).map_err(|error| Error::json(PROTOCOL, error))?;
    Ok(crate::StreamEvent::Error {
        error: api_error_from_provider(envelope.error, None),
    })
}

pub(super) fn decode_error(parts: &http::response::Parts, body: &RawValue) -> ApiError {
    match serde_json::from_str::<ErrorEnvelope>(body.get()) {
        Ok(envelope) => api_error_from_provider(envelope.error, Some(parts.status)),
        Err(_) => ApiError::new(
            ApiErrorKind::from_status(parts.status),
            crate::json::raw_error_text(body).into_owned(),
        ),
    }
}

fn api_error_from_provider(
    provider: ProviderError,
    http_status: Option<http::StatusCode>,
) -> ApiError {
    let value = serde_json::to_value(&provider).unwrap_or(Value::Null);
    let fallback = http_status.map_or(ApiErrorKind::Upstream, ApiErrorKind::from_status);
    let code = provider.code;
    ApiError::new(ApiErrorKind::classify(&value, fallback), provider.message)
        .with_code(
            provider
                .status
                .map(|status| status.to_string())
                .or_else(|| code.map(|code| code.to_string())),
        )
        .with_details(&value)
}

pub(super) fn encode_error_value(error: &ApiError) -> ErrorEnvelope {
    ErrorEnvelope {
        error: ProviderError {
            code: Some(error.status().as_u16()),
            message: error.message.clone(),
            // A foreign provider code (e.g. `invalid_request_error`) is not a
            // google.rpc status, which Gemini clients switch on.
            status: Some(
                error
                    .code
                    .as_deref()
                    .and_then(|code| code.parse::<RpcStatus>().ok())
                    .filter(|status| !matches!(status, RpcStatus::Other(_)))
                    .unwrap_or_else(|| error_status(error.kind)),
            ),
            extra: error.retry_after.map_or_else(Map::new, |delay| {
                let detail = serde_json::json!({
                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                    "retryDelay": crate::error::protobuf_duration(delay),
                });
                Map::from_iter([("details".to_owned(), Value::Array(vec![detail]))])
            }),
        },
    }
}

const fn error_status(kind: ApiErrorKind) -> RpcStatus {
    match kind {
        ApiErrorKind::InvalidRequest
        | ApiErrorKind::Unsupported
        | ApiErrorKind::ContextLengthExceeded => RpcStatus::InvalidArgument,
        ApiErrorKind::Authentication => RpcStatus::Unauthenticated,
        ApiErrorKind::Permission => RpcStatus::PermissionDenied,
        ApiErrorKind::NotFound => RpcStatus::NotFound,
        ApiErrorKind::RateLimit | ApiErrorKind::BodyTooLarge => RpcStatus::ResourceExhausted,
        ApiErrorKind::Overloaded => RpcStatus::Unavailable,
        ApiErrorKind::Timeout => RpcStatus::DeadlineExceeded,
        ApiErrorKind::BadResponse
        | ApiErrorKind::Interrupted
        | ApiErrorKind::Upstream
        | ApiErrorKind::Internal => RpcStatus::Internal,
    }
}

pub(super) fn make_extra(fields: Map<String, Value>) -> Option<Extra> {
    Extra::from_unknown(PROTOCOL, fields)
}

pub(super) fn take_extra(
    extra: Option<&Extra>,
    cx: &AdapterContext,
    path: &str,
) -> Result<Map<String, Value>> {
    Extra::fields_for(extra, PROTOCOL, cx, path)
}

fn take_part_extra(
    extra: Option<&Extra>,
    target: Target,
    cx: &AdapterContext,
    path: &str,
) -> Result<Map<String, Value>> {
    match target {
        Target::Request => take_extra(extra, cx, path),
        Target::Response => take_response_metadata(extra, cx, path),
    }
}

pub(super) fn take_response_metadata(
    extra: Option<&Extra>,
    cx: &AdapterContext,
    path: &str,
) -> Result<Map<String, Value>> {
    if let Some(extra) = extra.filter(|extra| extra.protocol == Protocol::Responses) {
        if extra.is_empty() {
            return Ok(Map::new());
        }
        if extra
            .fields
            .get("annotations")
            .is_some_and(|value| !value.as_array().is_some_and(Vec::is_empty))
        {
            cx.diagnose(
                DiagnosticKind::Dropped,
                PROTOCOL,
                format!("{path}.annotations"),
                "text annotations cannot be represented by Gemini",
            )?;
            return Ok(Map::new());
        }
        let only_bookkeeping = extra.nested.values().all(Map::is_empty)
            && extra.fields.iter().all(|(key, value)| match key.as_str() {
                "annotations" | "logprobs" => value.as_array().is_some_and(Vec::is_empty),
                "id" => value.is_string(), // Responses item ID; not part of the answer.
                "total_tokens" if path == "usage.extra" => value.is_u64(),
                _ => false,
            });
        if !only_bookkeeping {
            return take_extra(Some(extra), cx, path);
        }
        cx.diagnose_with_severity(
            DiagnosticSeverity::Info,
            DiagnosticKind::Dropped,
            PROTOCOL,
            path,
            "Responses-specific metadata was omitted from the Gemini response",
        )?;
        return Ok(Map::new());
    }
    take_extra(extra, cx, path)
}

/// Wraps an object's unmodeled fields with those of its sub-objects.
fn extras_with<const N: usize>(
    fields: Map<String, Value>,
    sub_objects: [(&str, Map<String, Value>); N],
) -> Option<Extra> {
    let mut extra = Extra::from_fields(PROTOCOL, fields);
    for (key, fields) in sub_objects {
        if !fields.is_empty() {
            extra.insert_sub_object(key, fields);
        }
    }
    (!extra.is_empty()).then_some(extra)
}

pub(super) fn prompt_feedback_fields(
    reason: Option<super::wire::BlockReason>,
    mut fields: Map<String, Value>,
) -> Map<String, Value> {
    if let Some(reason) = reason {
        fields.insert("blockReason".to_owned(), json!(reason));
    }
    fields
}

/// A `promptFeedback` carrying its retained fields, when there are any.
pub(super) fn prompt_feedback(mut extra: Map<String, Value>) -> Option<PromptFeedback> {
    let block_reason = crate::json::take_str(&mut extra, "blockReason")
        .and_then(|value| value.parse::<super::wire::BlockReason>().ok());
    (block_reason.is_some() || !extra.is_empty()).then_some(PromptFeedback {
        block_reason,
        extra,
        ..PromptFeedback::default()
    })
}

pub(super) fn encode_seal(
    seal: Option<&ReasoningSeal>,
    target: Target,
    cx: &AdapterContext,
    path: &str,
) -> Result<Option<String>> {
    match seal {
        // Interactions signatures are Gemini thought signatures too.
        Some(seal) if matches!(seal.protocol, PROTOCOL | Protocol::Interactions) => {
            Ok(Some(seal.value.clone()))
        }
        Some(seal) => {
            let (severity, message) = match (target, seal.protocol) {
                (Target::Response, Protocol::Responses) => (
                    DiagnosticSeverity::Info,
                    "Responses encrypted reasoning was omitted from the Gemini response",
                ),
                _ => (
                    DiagnosticSeverity::Warning,
                    "a reasoning seal from another protocol was omitted",
                ),
            };
            cx.diagnose_with_severity(
                severity,
                DiagnosticKind::Dropped,
                PROTOCOL,
                format!("{path}.seal"),
                message,
            )?;
            Ok(None)
        }
        None => Ok(None),
    }
}

pub(super) fn response_chunk(
    parts: Vec<Part>,
    finish_reason: Option<FinishReason>,
    usage: Option<UsageMetadata>,
    model: Option<String>,
    id: Option<String>,
    extra: Map<String, Value>,
) -> GenerateContentResponse {
    GenerateContentResponse {
        candidates: vec![Candidate {
            content: if parts.is_empty() {
                None
            } else {
                Some(Content {
                    role: Some(WireRole::Model),
                    parts,
                    extra: Map::new(),
                })
            },
            finish_reason,
            safety_ratings: Vec::new(),
            index: Some(0),
            extra: Map::new(),
        }],
        prompt_feedback: None,
        usage_metadata: usage,
        model_version: model,
        response_id: id,
        extra,
    }
}
