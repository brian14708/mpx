use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    sync::Arc,
};

use serde_json::{Map, Value, json};

#[cfg(test)]
use crate::EventStream;

use crate::json::array;
use crate::{Error, Result};
use mpx_model::{
    Block, BlockDelta, Extensions, Message, ModelRequest, Protocol, StreamEvent, Tool,
    ToolArguments, ToolChoice,
};

use super::additional_tools::{self, ADDITIONAL_TOOLS, GROUPING};

/// Name a client-executed Responses tool search is offered under.
pub(crate) const TOOL_SEARCH: &str = "tool_search";

/// Namespace Codex reads as no namespace at all.
const PLAIN_NAMESPACE: &str = "functions";

pub(crate) fn qualify_name<'a>(namespace: Option<&str>, name: &'a str) -> Cow<'a, str> {
    match namespace {
        Some(namespace) if namespace != PLAIN_NAMESPACE => {
            Cow::Owned(format!("{namespace}__{name}"))
        }
        _ => Cow::Borrowed(name),
    }
}

/// Tools translated to function names on a particular upstream request.
#[derive(Debug)]
pub(crate) struct ToolAliases {
    protocol: Protocol,
    by_wire_name: HashMap<String, OfferedTool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ToolKind {
    Function,
    Custom,
    Search,
}

#[derive(Debug, PartialEq, Eq)]
struct OfferedTool {
    name: String,
    namespace: Option<String>,
    kind: ToolKind,
}

fn allowed_tools(json: &Value) -> Option<(bool, &[Value])> {
    let required = match json.get("mode") {
        None => false,
        Some(mode) => match mode.as_str()? {
            "auto" => false,
            "required" => true,
            _ => return None,
        },
    };
    Some((required, json.get("tools")?.as_array()?))
}

impl ToolAliases {
    /// Selections kept as objects because their names or types depend on the
    /// declared tools (namespaced selections, allowlists, and required hosted tools).
    pub(crate) fn recognizes_choice(json: &Value, tools: &[Tool]) -> bool {
        match json["type"].as_str() {
            Some("allowed_tools") => allowed_tools(json).is_some(),
            Some("function" | "custom") => {
                json["name"].is_string() && json.get("namespace").is_none_or(Value::is_string)
            }
            Some(kind) => Self::matches_hosted_tool(kind, json, tools),
            None => false,
        }
    }

    /// Whether `json` is a required hosted-tool selection that references a
    /// declared hosted tool.
    pub(crate) fn is_required_hosted_choice(json: &Value, tools: &[Tool]) -> bool {
        let Some(kind) = json["type"].as_str() else {
            return false;
        };
        !matches!(kind, "allowed_tools" | "function" | "custom")
            && Self::matches_hosted_tool(kind, json, tools)
    }

    fn matches_hosted_tool(kind: &str, json: &Value, tools: &[Tool]) -> bool {
        let wanted_server = json.get("server_label").and_then(Value::as_str);
        tools.iter().any(|tool| {
            let Tool::Hosted {
                protocol: Protocol::Responses,
                json: declared,
                ..
            } = tool
            else {
                return false;
            };
            if declared.get("type").and_then(Value::as_str) != Some(kind) {
                return false;
            }
            wanted_server.is_none_or(|label| {
                declared.get("server_label").and_then(Value::as_str) == Some(label)
            })
        })
    }

    pub(crate) fn has_responses_tools(request: &ModelRequest) -> bool {
        matches!(
            request.tool_choice(),
            Some(ToolChoice::Native {
                protocol: Protocol::Responses,
                ..
            })
        ) || request.extensions.namespace(GROUPING).is_some()
            || request.tools.iter().any(|tool| {
                tool.namespace().is_some()
                    || matches!(tool, Tool::Hosted { protocol: Protocol::Responses, json, .. }
                            if json["type"] == "namespace" || json["type"] == TOOL_SEARCH)
            })
            || request
                .messages
                .iter()
                .flat_map(|message| &message.content)
                .any(|block| match block {
                    Block::ToolCall(call) => call.name.namespace.is_some(),
                    Block::ToolResult(mpx_model::ToolResultBlock {
                        output: mpx_model::ToolOutput::Discovery(_),
                        ..
                    }) => true,
                    Block::Native(mpx_model::NativeBlock {
                        protocol: Protocol::Responses,
                        json,
                        ..
                    }) => json["type"] == ADDITIONAL_TOOLS,
                    _ => false,
                })
    }

    /// Plain Gemini declarations need the same exact-name lookup and collision
    /// checks as namespaced tools, even when the request needs no other edits.
    pub(crate) fn gemini_functions(request: &ModelRequest) -> Result<Self> {
        let mut aliases = Self {
            protocol: Protocol::GenerateContent,
            by_wire_name: HashMap::new(),
        };
        for tool in &request.tools {
            if let Tool::Function { name, .. } = tool {
                aliases.register(
                    name,
                    OfferedTool {
                        name: name.clone(),
                        namespace: None,
                        kind: ToolKind::Function,
                    },
                    false,
                )?;
            }
        }
        // A historical call can refer to a function no longer declared.
        // Its wire spelling must not resolve to a different current tool.
        if !aliases.is_empty() {
            for block in request.messages.iter().flat_map(|msg| &msg.content) {
                match block {
                    Block::ToolCall(call) if call.executor == mpx_model::ToolExecutor::Client => {
                        let _ = aliases.reference(None, &call.name.local)?;
                    }
                    Block::ToolResult(mpx_model::ToolResultBlock {
                        name: Some(name), ..
                    }) => {
                        let _ = aliases.reference(None, name)?;
                    }
                    _ => {}
                }
            }
        }
        Ok(aliases)
    }

    pub(crate) fn translate(request: &mut ModelRequest, protocol: Protocol) -> Result<Self> {
        let mut aliases = Self {
            protocol,
            by_wire_name: HashMap::new(),
        };
        request.extensions.remove_namespace(GROUPING);
        let history_tools = lift_item_tools(&mut request.messages);
        let declared_count = request.tools.len();
        let mut tools = Vec::with_capacity(declared_count + history_tools.len());
        let declared = std::mem::take(&mut request.tools)
            .into_iter()
            .chain(history_tools);
        for (position, mut tool) in declared.enumerate() {
            let (namespace, from_input) = additional_tools::take_tool_namespace(&mut tool);
            let repeated = position >= declared_count || from_input;
            match tool {
                tool if namespace.is_some()
                    || matches!(tool, Tool::Function { .. } | Tool::Custom { .. }) =>
                {
                    tools.extend(aliases.offer_named(tool, namespace, repeated)?);
                }
                Tool::Hosted {
                    protocol: Protocol::Responses,
                    json,
                    ..
                } if json.get("type").and_then(Value::as_str) == Some("namespace") => {
                    let namespace = json
                        .get("name")
                        .and_then(Value::as_str)
                        .ok_or_else(|| invalid(protocol, "a tool namespace requires a name"))?;
                    let members = json.get("tools").and_then(Value::as_array).ok_or_else(|| {
                        invalid(protocol, "a tool namespace requires an array of tools")
                    })?;
                    for member in members {
                        let tool = super::codec::decode_tool(member.clone());
                        tools.extend(aliases.offer_named(
                            tool,
                            Some(namespace.to_owned()),
                            repeated,
                        )?);
                    }
                }
                Tool::Hosted {
                    protocol: Protocol::Responses,
                    json,
                    ..
                } if json.get("type").and_then(Value::as_str) == Some(TOOL_SEARCH)
                    && json.get("execution").and_then(Value::as_str) == Some("client") =>
                {
                    tools.extend(aliases.offer_search(&json)?);
                }
                tool => tools.push(tool),
            }
        }
        request.tools = tools.into();
        for message in &mut request.messages {
            aliases.translate_history(&mut message.content)?;
        }
        if let Some(choice) = &mut request.tool_choice {
            choice
                .edit_value(|choice| aliases.translate_selection(choice, &mut request.tools))
                .transpose()?;
        }
        // Gemini can rewrite even a plain name. Other codecs can return it as is.
        if protocol != Protocol::GenerateContent {
            aliases
                .by_wire_name
                .retain(|_, tool| tool.namespace.is_some() || tool.kind != ToolKind::Function);
        }
        Ok(aliases)
    }

    fn translate_selection(&self, choice: &mut ToolChoice, tools: &mut Vec<Tool>) -> Result<()> {
        let rename = |name: &mut String| -> Result<()> {
            if let Cow::Owned(alias) = self.reference(None, name)? {
                *name = alias;
            }
            Ok(())
        };
        match choice {
            ToolChoice::Native {
                protocol: Protocol::Responses,
                json,
            } => {
                *choice = self.translate_choice(json.take(), tools)?;
            }
            ToolChoice::Named(name) => rename(name)?,
            ToolChoice::NamedCustom(name) => {
                rename(name)?;
                *choice = self.named_custom_choice(std::mem::take(name));
            }
            ToolChoice::AllowedFunctions { names, .. } => {
                names.iter_mut().try_for_each(rename)?;
            }
            _ => {}
        }
        Ok(())
    }

    fn translate_history(&self, content: &mut [Block]) -> Result<()> {
        for block in content {
            let client_call = block.as_tool_call().map(|call| call.executor)
                == Some(mpx_model::ToolExecutor::Client);
            match block {
                Block::ToolCall(mpx_model::ToolCallBlock {
                    name:
                        mpx_model::ToolName {
                            local: name,
                            namespace,
                        },
                    arguments,
                    extensions,
                    ..
                }) => {
                    if client_call
                        && let Cow::Owned(flat) =
                            self.reference(namespace.take().as_deref(), name)?
                    {
                        *name = flat;
                    }
                    if extensions.wire(Protocol::Responses).is_some() {
                        if extensions
                            .remove_wire_field(Protocol::Responses, "type")
                            .as_ref()
                            .and_then(Value::as_str)
                            == Some("tool_search_call")
                        {
                            TOOL_SEARCH.clone_into(name);
                        }
                        for field in [
                            "namespace",
                            "id",
                            "status",
                            "execution",
                            "encrypted_function_args",
                        ] {
                            extensions.remove_wire_field(Protocol::Responses, field);
                        }
                    }
                    if arguments.is_text() {
                        *arguments =
                            ToolArguments::json(json!({"input": arguments.as_str()}).to_string());
                    }
                }
                Block::ToolResult(mpx_model::ToolResultBlock { extensions, .. })
                    if extensions
                        .wire_field(Protocol::Responses, "type")
                        .and_then(Value::as_str)
                        .is_some_and(|kind| {
                            matches!(kind, "custom_tool_call_output" | "tool_search_output")
                        }) =>
                {
                    for field in ["type", "tools", "status", "execution", "id"] {
                        extensions.remove_wire_field(Protocol::Responses, field);
                    }
                    extensions.remove_namespace(GROUPING);
                }
                Block::Native(mpx_model::NativeBlock {
                    protocol, fallback, ..
                }) if *protocol != self.protocol => {
                    self.translate_history(fallback)?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn offer_named(
        &mut self,
        mut tool: Tool,
        namespace: Option<String>,
        repeated: bool,
    ) -> Result<Option<Tool>> {
        let (name, kind) = match &mut tool {
            Tool::Function { name, .. } => (name, ToolKind::Function),
            Tool::Custom { name, .. } => (name, ToolKind::Custom),
            Tool::Hosted { .. } => {
                return Err(invalid(
                    self.protocol,
                    "only functions and custom tools can be translated from a namespace",
                ));
            }
        };
        let flat = alias(namespace.as_deref(), name, self.protocol)?.into_owned();
        let offered = OfferedTool {
            name: std::mem::replace(name, flat),
            namespace,
            kind,
        };
        if !self.register(name, offered, repeated)? {
            return Ok(None);
        }
        Ok(Some(tool.custom_as_function().unwrap_or(tool)))
    }

    fn offer_search(&mut self, json: &Value) -> Result<Option<Tool>> {
        if !self.register(
            TOOL_SEARCH,
            OfferedTool {
                name: TOOL_SEARCH.to_owned(),
                namespace: None,
                kind: ToolKind::Search,
            },
            true,
        )? {
            return Ok(None);
        }
        Ok(Some(Tool::Function {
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
            metadata: None,
            extensions: Extensions::new(),
        }))
    }

    fn register(&mut self, flat: &str, tool: OfferedTool, repeated: bool) -> Result<bool> {
        use std::collections::hash_map::Entry;

        match self
            .by_wire_name
            .entry(wire_alias(flat, self.protocol).into_owned())
        {
            Entry::Vacant(entry) => {
                entry.insert(tool);
                Ok(true)
            }
            Entry::Occupied(entry) if repeated && entry.get() == &tool => Ok(false),
            Entry::Occupied(_) => Err(invalid(self.protocol, "translated tool names collide")),
        }
    }

    fn reference<'a>(&self, namespace: Option<&str>, name: &'a str) -> Result<Cow<'a, str>> {
        let flat = alias(namespace, name, self.protocol)?;
        if let Some(offered) = self
            .by_wire_name
            .get(wire_alias(&flat, self.protocol).as_ref())
            && (offered.name != name
                || offered.namespace.as_deref().unwrap_or(PLAIN_NAMESPACE)
                    != namespace.unwrap_or(PLAIN_NAMESPACE))
        {
            return Err(invalid(self.protocol, "translated tool names collide"));
        }
        Ok(flat)
    }

    fn translate_choice(&self, json: Value, tools: &mut Vec<Tool>) -> Result<ToolChoice> {
        match json.get("type").and_then(Value::as_str) {
            Some("allowed_tools") => {
                let (required, allowed) = allowed_tools(&json)
                    .ok_or_else(|| invalid(self.protocol, "invalid allowed_tools mode or tools"))?;
                let mut functions = HashSet::new();
                let mut custom = HashSet::new();
                let mut hosted = HashSet::new();
                for tool in allowed {
                    let kind = tool.get("type").and_then(Value::as_str).unwrap_or_default();
                    match (
                        kind,
                        tool.get("name").and_then(Value::as_str),
                        tool.get("namespace").and_then(Value::as_str),
                    ) {
                        ("function" | "custom", Some(name), namespace) => {
                            let names = if kind == "function" {
                                &mut functions
                            } else {
                                &mut custom
                            };
                            names.insert(self.reference(namespace, name)?);
                        }
                        _ => {
                            hosted.insert(kind);
                        }
                    }
                }
                tools.retain(|tool| match tool {
                    Tool::Function { name, .. } | Tool::Custom { name, .. } => {
                        match self
                            .by_wire_name
                            .get(wire_alias(name, self.protocol).as_ref())
                        {
                            Some(tool) if tool.kind == ToolKind::Custom => {
                                custom.contains(name.as_str())
                            }
                            Some(tool) if tool.kind == ToolKind::Search => {
                                functions.contains(name.as_str()) || hosted.contains(TOOL_SEARCH)
                            }
                            _ => functions.contains(name.as_str()),
                        }
                    }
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
            kind => {
                if matches!(kind, Some("function" | "custom"))
                    && let (Some(namespace), Some(name)) = (
                        json.get("namespace").and_then(Value::as_str),
                        json.get("name").and_then(Value::as_str),
                    )
                {
                    let name = self.reference(Some(namespace), name)?.into_owned();
                    return Ok(if kind == Some("custom") {
                        self.named_custom_choice(name)
                    } else {
                        ToolChoice::Named(name)
                    });
                }
                Ok(ToolChoice::Native {
                    protocol: Protocol::Responses,
                    json,
                })
            }
        }
    }

    fn named_custom_choice(&self, name: String) -> ToolChoice {
        if self
            .by_wire_name
            .get(wire_alias(&name, self.protocol).as_ref())
            .is_some_and(|tool| tool.kind == ToolKind::Custom)
        {
            // The declared custom tool was wrapped as a function.
            ToolChoice::Named(name)
        } else {
            ToolChoice::NamedCustom(name)
        }
    }

    pub(crate) fn restore(&self, mut block: mpx_model::BlockMut<'_>) {
        self.restore_call(&mut block, None);
    }

    #[cfg(test)]
    pub(crate) fn restore_stream(self: &Arc<Self>, stream: EventStream) -> EventStream {
        let mut restore = ToolCallRestorer::new(Arc::clone(self));
        EventStream::from_stream(async_stream::try_stream! {
            use futures_util::StreamExt as _;

            let mut stream = stream;
            while let Some(event) = stream.next().await {
                let mut events = Vec::new();
                restore.push(event?, &mut |event| events.push(event));
                for event in events {
                    yield event;
                }
            }
        })
    }

    fn restore_call(
        &self,
        block: &mut mpx_model::BlockMut<'_>,
        input: Option<&mut CustomInput>,
    ) -> bool {
        let mpx_model::BlockMut::ToolCall(call) = block else {
            return false;
        };
        let mpx_model::ToolCallBlock {
            executor: mpx_model::ToolExecutor::Client,
            name:
                mpx_model::ToolName {
                    local: name,
                    namespace,
                },
            arguments,
            extensions,
            ..
        } = &mut **call
        else {
            return false;
        };
        let offered = self.by_wire_name.get(name.as_str()).or_else(|| {
            (self.protocol == Protocol::GenerateContent)
                .then(|| crate::gemini::bare_function_name(name))
                .and_then(|name| self.by_wire_name.get(name))
        });
        let Some(tool) = offered else {
            if self.protocol == Protocol::GenerateContent {
                let restored = crate::gemini::restore_function_name(name);
                if restored != *name {
                    *name = restored.into_owned();
                }
            }
            return false;
        };
        name.clone_from(&tool.name);
        let mut fields = Map::new();
        let custom = tool.kind == ToolKind::Custom;
        *namespace = tool.namespace.as_deref().map(Into::into);
        if namespace.is_some() && !custom {
            // Codex reads a namespaced call without this list as sealed.
            fields.insert("encrypted_function_args".to_owned(), json!([]));
        }
        if custom {
            let text = input.map_or_else(
                || whole_input(arguments.as_str()).unwrap_or_else(|| arguments.as_str().to_owned()),
                |input| {
                    if arguments.is_trivial() {
                        String::new()
                    } else {
                        input.feed(arguments.as_str())
                    }
                },
            );
            *arguments = ToolArguments::text(text);
        } else if tool.kind == ToolKind::Search {
            fields.insert("type".to_owned(), json!("tool_search_call"));
            fields.insert("execution".to_owned(), json!("client"));
        }
        if !fields.is_empty() {
            extensions.extend_from(Extensions::from_wire(Protocol::Responses, fields));
        }
        custom
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.by_wire_name.is_empty()
    }
}

#[derive(Debug)]
pub(crate) struct ToolCallRestorer {
    aliases: Arc<ToolAliases>,
    inputs: HashMap<u32, CustomInput>,
}

impl ToolCallRestorer {
    pub(crate) fn new(aliases: Arc<ToolAliases>) -> Self {
        Self {
            aliases,
            inputs: HashMap::new(),
        }
    }

    pub(crate) fn push(&mut self, mut event: StreamEvent, observe: &mut impl FnMut(StreamEvent)) {
        match &mut event {
            StreamEvent::BlockStart { index, block } => {
                let mut input = CustomInput::default();
                let mut borrowed = block.into();
                if self.aliases.restore_call(&mut borrowed, Some(&mut input)) {
                    self.inputs.insert(*index, input);
                }
            }
            StreamEvent::BlockDelta {
                index,
                delta: BlockDelta::ToolArguments(delta),
            } => {
                if let Some(input) = self.inputs.get_mut(index) {
                    *delta = input.feed(delta);
                    if delta.is_empty() {
                        return;
                    }
                }
            }
            StreamEvent::BlockStop { index } => {
                if let Some(input) = self.inputs.remove(index) {
                    let text = input.finish();
                    if !text.is_empty() {
                        observe(StreamEvent::BlockDelta {
                            index: *index,
                            delta: BlockDelta::ToolArguments(text),
                        });
                    }
                }
            }
            StreamEvent::MessageStop { .. } => {
                let mut indices: Vec<u32> = self.inputs.keys().copied().collect();
                indices.sort_unstable();
                for index in indices {
                    if let Some(input) = self.inputs.remove(&index) {
                        let text = input.finish();
                        if !text.is_empty() {
                            observe(StreamEvent::BlockDelta {
                                index,
                                delta: BlockDelta::ToolArguments(text),
                            });
                        }
                    }
                }
            }
            _ => {}
        }
        observe(event);
    }
}

/// Moves tools carried by input items into the declared tools.
///
/// A translated request declares tools from later `additional_tools` items and
/// from client tool search results, since other protocols do not read them.
fn lift_item_tools(messages: &mut Vec<Message>) -> Vec<Tool> {
    let mut found = Vec::new();
    for message in messages.iter_mut() {
        message.content.retain_mut(|block| match block {
            Block::Native(mpx_model::NativeBlock {
                protocol: Protocol::Responses,
                json,
                ..
            }) if json.get("type").and_then(Value::as_str) == Some(ADDITIONAL_TOOLS) => {
                found.extend(
                    additional_tools::decode_declarations(
                        array(json.get("tools")).to_vec(),
                        ADDITIONAL_TOOLS,
                    )
                    .0,
                );
                false
            }
            Block::ToolResult(result) => {
                if let mpx_model::ToolOutput::Discovery(tools) = &mut result.output {
                    let text = super::codec::search_found(tools);
                    found.append(tools);
                    result.output = mpx_model::ToolOutput::text(text);
                }
                true
            }
            _ => true,
        });
    }
    messages.retain(|message| !message.content.is_empty());
    found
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
        protocol: Some(protocol),
        message: message.to_owned(),
    }
}

fn alias<'a>(namespace: Option<&str>, name: &'a str, protocol: Protocol) -> Result<Cow<'a, str>> {
    let flat = qualify_name(namespace, name);
    if namespace.is_some_and(|namespace| namespace != PLAIN_NAMESPACE)
        && (namespace == Some("")
            || name.is_empty()
            || flat.len() > 64
            || !flat
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-')))
    {
        return Err(invalid(
            protocol,
            "namespaced tool name exceeds the target's name constraints",
        ));
    }
    Ok(flat)
}

fn wire_alias(name: &str, protocol: Protocol) -> Cow<'_, str> {
    if protocol == Protocol::GenerateContent {
        crate::gemini::wire_function_name(name).0
    } else {
        Cow::Borrowed(name)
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
