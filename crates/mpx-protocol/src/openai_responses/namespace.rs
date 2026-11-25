use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use serde_json::{Map, Value, json};

use crate::{
    BlockDelta, ContentBlock, Error, EventStream, Extra, Message, ModelRequest, Protocol, Result,
    StreamEvent, Tool, ToolArguments, ToolChoice,
};

/// Name a client-executed Responses tool search is offered under.
pub(crate) const TOOL_SEARCH: &str = "tool_search";

/// Namespace Codex reads as no namespace at all.
const PLAIN_NAMESPACE: &str = "functions";

/// Responses-only tool shapes translated for another protocol's upstream.
///
/// Namespaced tools are offered flat, custom tools as functions taking one
/// `input` string, and a client tool search as a function. [`Self::restore`]
/// gives the upstream's calls their Responses shape back.
#[derive(Debug, Clone, Default)]
pub(crate) struct Namespaces {
    aliases: HashMap<String, (String, String)>,
    custom: HashSet<String>,
    tool_search: bool,
}

impl Namespaces {
    pub(crate) fn translate(request: &mut ModelRequest, protocol: Protocol) -> Result<Self> {
        let mut namespaces = Self::default();
        let mut names = HashSet::new();
        let found = lift_item_tools(&mut request.messages);
        let sent = request.tools.len();
        let mut tools = Vec::with_capacity(sent + found.len());
        let declared = std::mem::take(&mut request.tools).into_iter().chain(found);
        for (position, tool) in declared.enumerate() {
            let searched = position >= sent;
            match tool {
                Tool::Hosted {
                    protocol: Protocol::Responses,
                    json,
                } if json.get("type").and_then(Value::as_str) == Some("namespace") => {
                    let namespace = json
                        .get("name")
                        .and_then(Value::as_str)
                        .ok_or_else(|| invalid(protocol, "a tool namespace requires a name"))?;
                    let members = json.get("tools").and_then(Value::as_array).ok_or_else(|| {
                        invalid(protocol, "a tool namespace requires an array of tools")
                    })?;
                    for member in members {
                        let mut tool = super::adapter::decode_tool(member.clone());
                        let (Tool::Function { name, .. } | Tool::Custom { name, .. }) = &mut tool
                        else {
                            return Err(invalid(
                                protocol,
                                "only functions and custom tools can be translated from a namespace",
                            ));
                        };
                        let alias = alias(namespace, name, protocol)?;
                        if names.contains(&alias) && searched {
                            continue;
                        }
                        if !names.insert(alias.clone()) {
                            return Err(invalid(protocol, "translated tool names collide"));
                        }
                        if namespace != PLAIN_NAMESPACE {
                            namespaces.aliases.insert(
                                alias.clone(),
                                (namespace.to_owned(), std::mem::replace(name, alias)),
                            );
                        }
                        tools.push(namespaces.offer(tool));
                    }
                }
                Tool::Hosted {
                    protocol: Protocol::Responses,
                    json,
                } if json.get("type").and_then(Value::as_str) == Some(TOOL_SEARCH)
                    && json.get("execution").and_then(Value::as_str) == Some("client") =>
                {
                    if !names.insert(TOOL_SEARCH.to_owned()) {
                        continue;
                    }
                    namespaces.tool_search = true;
                    tools.push(Tool::Function {
                        name: TOOL_SEARCH.to_owned(),
                        description: json
                            .get("description")
                            .and_then(Value::as_str)
                            .map(str::to_owned),
                        parameters: json
                            .get("parameters")
                            .cloned()
                            .unwrap_or_else(|| json!({"type":"object","properties":{}})),
                        strict: None,
                        defer_loading: None,
                        extra: None,
                    });
                }
                Tool::Function { ref name, .. } | Tool::Custom { ref name, .. } => {
                    if !names.insert(name.clone()) {
                        if searched {
                            continue;
                        }
                        return Err(invalid(protocol, "translated tool names collide"));
                    }
                    tools.push(namespaces.offer(tool));
                }
                tool => tools.push(tool),
            }
        }
        request.tools = tools;
        for block in request
            .messages
            .iter_mut()
            .flat_map(|message| &mut message.content)
        {
            match block {
                ContentBlock::ToolCall {
                    name,
                    arguments,
                    extra,
                    ..
                } => {
                    if let Some(extra) = extra
                        .as_mut()
                        .filter(|extra| extra.protocol == Protocol::Responses)
                    {
                        if let Some(namespace) = extra.fields.remove("namespace")
                            && let Some(namespace) = namespace.as_str()
                        {
                            *name = alias(namespace, name, protocol)?;
                        }
                        if extra.fields.remove("type").as_ref().and_then(Value::as_str)
                            == Some("tool_search_call")
                        {
                            TOOL_SEARCH.clone_into(name);
                        }
                        for field in ["id", "status", "execution", "encrypted_function_args"] {
                            extra.fields.remove(field);
                        }
                    }
                    if arguments.is_text() {
                        *arguments =
                            ToolArguments::new(json!({"input": arguments.as_str()}).to_string());
                    }
                }
                ContentBlock::ToolResult {
                    extra: Some(extra), ..
                } if extra.protocol == Protocol::Responses
                    && extra
                        .fields
                        .get("type")
                        .and_then(Value::as_str)
                        .is_some_and(|kind| {
                            matches!(kind, "custom_tool_call_output" | "tool_search_output")
                        }) =>
                {
                    for field in ["type", "tools", "status", "execution", "id"] {
                        extra.fields.remove(field);
                    }
                }
                _ => {}
            }
        }
        match request.tool_choice.take() {
            Some(ToolChoice::Native {
                protocol: Protocol::Responses,
                json,
            }) => {
                request.tool_choice = Some(translate_choice(json, &mut request.tools, protocol)?);
            }
            other => request.tool_choice = other,
        }
        Ok(namespaces)
    }

    /// Offers a tool to a model that knows only functions.
    fn offer(&mut self, tool: Tool) -> Tool {
        match tool {
            Tool::Custom {
                name,
                description,
                format,
                ..
            } => {
                self.custom.insert(name.clone());
                Tool::Function {
                    name,
                    description: Some(custom_description(description.as_deref(), format.as_ref())),
                    parameters: json!({
                        "type":"object",
                        "properties":{"input":{"type":"string","description":"The tool's free-form input, the whole of it, exactly as it is to be run."}},
                        "required":["input"],
                        "additionalProperties":false
                    }),
                    strict: None,
                    defer_loading: None,
                    extra: None,
                }
            }
            tool => tool,
        }
    }

    pub(crate) fn restore(&self, block: &mut ContentBlock) {
        self.restore_call(block, None);
    }

    pub(crate) fn restore_stream(self: &Arc<Self>, stream: EventStream) -> EventStream {
        let namespaces = Arc::clone(self);
        let mut inputs = HashMap::<u32, CustomInput>::new();
        EventStream::from_stream(async_stream::try_stream! {
            use futures_util::StreamExt as _;

            let mut stream = stream;
            while let Some(event) = stream.next().await {
                let mut event = event?;
                match &mut event {
                    StreamEvent::BlockStart { index, block } => {
                        let mut input = CustomInput::default();
                        if namespaces.restore_call(block, Some(&mut input)) {
                            inputs.insert(*index, input);
                        }
                    }
                    StreamEvent::BlockDelta { index, delta: BlockDelta::ToolArguments(delta) } => {
                        if let Some(input) = inputs.get_mut(index) {
                            *delta = input.feed(delta);
                            if delta.is_empty() {
                                continue;
                            }
                        }
                    }
                    StreamEvent::BlockStop { index } => {
                        if let Some(input) = inputs.remove(index) {
                            let text = input.finish();
                            if !text.is_empty() {
                                yield StreamEvent::BlockDelta {
                                    index: *index,
                                    delta: BlockDelta::ToolArguments(text),
                                };
                            }
                        }
                    }
                    _ => {}
                }
                yield event;
            }
        })
    }

    fn restore_call(&self, block: &mut ContentBlock, input: Option<&mut CustomInput>) -> bool {
        let ContentBlock::ToolCall {
            name,
            arguments,
            extra,
            ..
        } = block
        else {
            return false;
        };
        let mut fields = Map::new();
        let custom = self.custom.contains(name.as_str());
        let search = self.tool_search && name == TOOL_SEARCH;
        if let Some((namespace, original)) = self.aliases.get(name.as_str()) {
            fields.insert("namespace".to_owned(), json!(namespace));
            if !custom {
                // Codex reads a namespaced call without this list as sealed.
                fields.insert("encrypted_function_args".to_owned(), json!([]));
            }
            name.clone_from(original);
        }
        if custom {
            let text = if let Some(input) = input {
                if arguments.is_trivial() {
                    String::new()
                } else {
                    input.feed(arguments.as_str())
                }
            } else {
                whole_input(arguments.as_str()).unwrap_or_else(|| arguments.as_str().to_owned())
            };
            *arguments = ToolArguments::text(text);
        } else if search {
            fields.insert("type".to_owned(), json!("tool_search_call"));
            fields.insert("execution".to_owned(), json!("client"));
        }
        if !fields.is_empty() {
            *extra = Some(Extra::with_fields(Protocol::Responses, fields));
        }
        custom
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.aliases.is_empty() && self.custom.is_empty() && !self.tool_search
    }
}

/// Moves tools carried by input items into the declared tools.
///
/// Codex's Responses Lite sends its tools as an `additional_tools` item and
/// a client tool search returns its tools in `tool_search_output`; only
/// `OpenAI` reads either, so a translated request declares them instead.
fn lift_item_tools(messages: &mut Vec<Message>) -> Vec<Tool> {
    let mut found = Vec::new();
    for message in messages.iter_mut() {
        message.content.retain(|block| match block {
            ContentBlock::Native {
                protocol: Protocol::Responses,
                json,
            } if json.get("type").and_then(Value::as_str) == Some("additional_tools") => {
                found.extend(
                    json.get("tools")
                        .and_then(Value::as_array)
                        .into_iter()
                        .flatten()
                        .cloned()
                        .map(super::adapter::decode_tool),
                );
                false
            }
            ContentBlock::ToolResult {
                discovered_tools: Some(tools),
                ..
            } => {
                found.extend(tools.iter().cloned());
                true
            }
            _ => true,
        });
    }
    messages.retain(|message| !message.content.is_empty());
    found
}

fn translate_choice(json: Value, tools: &mut Vec<Tool>, protocol: Protocol) -> Result<ToolChoice> {
    match json.get("type").and_then(Value::as_str) {
        Some("allowed_tools") => {
            let required = match json.get("mode").and_then(Value::as_str) {
                Some("required") => true,
                Some("auto") | None => false,
                Some(_) => return Err(invalid(protocol, "invalid allowed_tools mode")),
            };
            let mut allowed = HashSet::new();
            let mut hosted = HashSet::new();
            for tool in json
                .get("tools")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                let kind = tool.get("type").and_then(Value::as_str).unwrap_or_default();
                match (
                    tool.get("name").and_then(Value::as_str),
                    tool.get("namespace").and_then(Value::as_str),
                ) {
                    (Some(name), Some(namespace)) => {
                        allowed.insert(alias(namespace, name, protocol)?);
                    }
                    (Some(name), None) => {
                        allowed.insert(name.to_owned());
                    }
                    _ => {
                        hosted.insert(kind.to_owned());
                    }
                }
            }
            tools.retain(|tool| match tool {
                Tool::Function { name, .. } | Tool::Custom { name, .. } => allowed.contains(name),
                Tool::Hosted { json, .. } => json
                    .get("type")
                    .and_then(Value::as_str)
                    .is_some_and(|kind| hosted.contains(kind)),
            });
            Ok(if required {
                ToolChoice::Required
            } else {
                ToolChoice::Auto
            })
        }
        _ => match (
            json.get("namespace").and_then(Value::as_str),
            json.get("name").and_then(Value::as_str),
        ) {
            (Some(namespace), Some(name)) => {
                Ok(ToolChoice::Named(alias(namespace, name, protocol)?))
            }
            _ => Ok(ToolChoice::Native {
                protocol: Protocol::Responses,
                json,
            }),
        },
    }
}

/// Returns a custom tool's description as a function's.
fn custom_description(description: Option<&str>, format: Option<&Value>) -> String {
    let mut text = description.unwrap_or_default().trim().to_owned();
    if !text.is_empty() {
        text.push_str("\n\n");
    }
    text.push_str(
        "Put the tool's whole free-form input, as it is to be run, in the `input` string; it is passed on as written, so it is not itself JSON.",
    );
    if let Some(format) = format
        && format.get("type").and_then(Value::as_str) == Some("grammar")
        && let Some(definition) = format
            .get("definition")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|definition| !definition.is_empty())
    {
        let syntax = format
            .get("syntax")
            .and_then(Value::as_str)
            .unwrap_or("the");
        text.push_str("\n\nThe input follows this ");
        text.push_str(syntax);
        text.push_str(" grammar:\n");
        text.push_str(definition);
    }
    text
}

/// Returns a custom call's input from complete translated arguments.
fn whole_input(arguments: &str) -> Option<String> {
    match serde_json::from_str::<Value>(arguments).ok()? {
        Value::Object(mut map) => match map.remove("input") {
            Some(Value::String(input)) => Some(input),
            _ => None,
        },
        Value::String(input) => Some(input),
        _ => None,
    }
}

fn invalid(protocol: Protocol, message: &str) -> Error {
    Error::InvalidRequest {
        protocol,
        message: message.to_owned(),
    }
}

fn alias(namespace: &str, name: &str, protocol: Protocol) -> Result<String> {
    if namespace == PLAIN_NAMESPACE {
        return Ok(name.to_owned());
    }
    let alias = format!("{namespace}__{name}");
    if !namespace.is_empty()
        && !name.is_empty()
        && alias.len() <= 64
        && alias
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    {
        Ok(alias)
    } else {
        Err(invalid(
            protocol,
            "namespaced tool name exceeds the target's name constraints",
        ))
    }
}

/// Reads a custom tool's free-form input out of translated `{"input": …}`
/// arguments as they stream, so the client sees the input as it is written.
#[derive(Debug, Default)]
struct CustomInput {
    buffer: String,
    /// Byte offset in `buffer` of the next undecoded input character.
    position: usize,
    state: InputState,
    sent: String,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum InputState {
    /// Before the opening quote of the `input` string.
    #[default]
    Seek,
    /// Inside the `input` string.
    Input,
    /// Past the string, or arguments of another shape: nothing to stream.
    Over,
}

impl CustomInput {
    fn finish(self) -> String {
        let complete = whole_input(&self.buffer).unwrap_or(self.buffer);
        complete
            .strip_prefix(&self.sent)
            .unwrap_or_default()
            .to_owned()
    }

    /// Takes the next arguments delta and returns newly decoded input.
    fn feed(&mut self, delta: &str) -> String {
        self.buffer.push_str(delta);
        if self.state == InputState::Seek {
            match seek_input(&self.buffer) {
                Seek::Found(position) => {
                    self.position = position;
                    self.state = InputState::Input;
                }
                Seek::Partial => return String::new(),
                Seek::Mismatch => {
                    self.state = InputState::Over;
                    return String::new();
                }
            }
        }
        if self.state != InputState::Input {
            return String::new();
        }
        let (decoded, consumed, ended) = decode_partial_string(&self.buffer[self.position..]);
        self.position += consumed;
        if ended {
            self.state = InputState::Over;
        }
        self.sent.push_str(&decoded);
        decoded
    }
}

/// How far streamed arguments match the start of `{"input":"`.
enum Seek {
    /// Matched; the input string starts at this offset.
    Found(usize),
    /// The text may still become the start.
    Partial,
    /// Arguments of another shape.
    Mismatch,
}

fn seek_input(text: &str) -> Seek {
    const SHAPE: [&str; 4] = ["{", "\"input\"", ":", "\""];
    let mut rest = text;
    for token in SHAPE {
        rest = rest.trim_start();
        if rest.len() < token.len() {
            return if token.starts_with(rest) {
                Seek::Partial
            } else {
                Seek::Mismatch
            };
        }
        let Some(after) = rest.strip_prefix(token) else {
            return Seek::Mismatch;
        };
        rest = after;
    }
    Seek::Found(text.len() - rest.len())
}

/// Decodes a JSON string body up to its last complete character.
///
/// Returns the decoded text, the bytes consumed, and whether the closing
/// quote was reached.
fn decode_partial_string(text: &str) -> (String, usize, bool) {
    let mut decoded = String::new();
    let bytes = text.as_bytes();
    let mut position = 0;
    while position < bytes.len() {
        match bytes[position] {
            b'"' => return (decoded, position + 1, true),
            b'\\' => {
                let Some(&escape) = bytes.get(position + 1) else {
                    break;
                };
                let simple = match escape {
                    b'"' => Some('"'),
                    b'\\' => Some('\\'),
                    b'/' => Some('/'),
                    b'b' => Some('\u{8}'),
                    b'f' => Some('\u{c}'),
                    b'n' => Some('\n'),
                    b'r' => Some('\r'),
                    b't' => Some('\t'),
                    _ => None,
                };
                if let Some(character) = simple {
                    decoded.push(character);
                    position += 2;
                    continue;
                }
                let Some((character, length)) = decode_unicode_escape(&text[position..]) else {
                    break;
                };
                decoded.push(character);
                position += length;
            }
            _ => {
                let Some(character) = text[position..].chars().next() else {
                    break;
                };
                decoded.push(character);
                position += character.len_utf8();
            }
        }
    }
    (decoded, position, false)
}

/// Decodes a `\uXXXX` escape, with its low surrogate when it needs one.
fn decode_unicode_escape(text: &str) -> Option<(char, usize)> {
    let unit = |offset: usize| {
        text.get(offset..offset + 6)
            .filter(|escape| escape.starts_with("\\u"))
            .and_then(|escape| u32::from_str_radix(&escape[2..], 16).ok())
    };
    let high = unit(0)?;
    if (0xD800..0xDC00).contains(&high) {
        let low = unit(6).filter(|low| (0xDC00..0xE000).contains(low))?;
        let code = 0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00);
        return char::from_u32(code).map(|character| (character, 12));
    }
    Some((char::from_u32(high).unwrap_or('\u{fffd}'), 6))
}
