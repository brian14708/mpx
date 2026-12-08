use std::collections::HashMap;

use serde_json::{Map, Value, json};

use crate::{
    AdapterContext, Extra, ModelRequest, Protocol, Result, Tool,
    json::{array, merge_missing, take_array},
};

use super::{
    adapter::{decode_tool, encode_tool},
    namespace::remove_legacy_prefix,
};

pub(super) const ADDITIONAL_TOOLS: &str = "additional_tools";
pub(super) const TOOL_NAMESPACES: &str = "tool_namespaces";

/// Moves a leading `additional_tools` item into the normalized tools and saves
/// the item and namespace headers needed to reconstruct it.
pub(super) fn lift(input: &mut Vec<Value>, tools: &mut Vec<Tool>, extra: &mut Option<Extra>) {
    let Some(item) = input
        .first_mut()
        .and_then(Value::as_object_mut)
        .filter(|item| {
            item.get("type")
                .is_some_and(|kind| kind == ADDITIONAL_TOOLS)
                && item.get("tools").is_some_and(Value::is_array)
        })
    else {
        return;
    };
    let declarations = take_array(item, "tools");
    let item = Value::Object(std::mem::take(item));
    input.remove(0);

    let (declarations, groups) = decode_declarations(declarations, ADDITIONAL_TOOLS);
    tools.extend(declarations);
    if let Some(extra) = Extra::get_or_insert_for(extra, Protocol::Responses) {
        extra.insert_sub_object(
            ADDITIONAL_TOOLS,
            Map::from_iter([
                ("item".to_owned(), item),
                ("groups".to_owned(), Value::Array(groups)),
            ]),
        );
    }
}

pub(super) fn decode_tools(declarations: Vec<Value>, extra: &mut Option<Extra>) -> Vec<Tool> {
    let (tools, groups) = decode_declarations(declarations, TOOL_NAMESPACES);
    if !groups.is_empty()
        && let Some(extra) = Extra::get_or_insert_for(extra, Protocol::Responses)
    {
        extra.insert_sub_object(
            TOOL_NAMESPACES,
            Map::from_iter([("groups".to_owned(), Value::Array(groups))]),
        );
    }
    tools
}

pub(super) fn decode_declarations(declarations: Vec<Value>, key: &str) -> (Vec<Tool>, Vec<Value>) {
    let mut tools = Vec::with_capacity(declarations.len());
    let mut groups = Vec::new();
    for mut declaration in declarations {
        if let Some(group) = declaration.as_object_mut().filter(|group| {
            (group.get("type").is_some_and(|kind| kind == "namespace")
                || (key == ADDITIONAL_TOOLS && !group.contains_key("type")))
                && group.get("name").is_some_and(Value::is_string)
                && !array(group.get("tools")).is_empty()
        }) {
            let members = take_array(group, "tools");
            let label = Map::from_iter([
                ("group".to_owned(), json!(groups.len())),
                ("namespace".to_owned(), group["name"].clone()),
            ]);
            groups.push(declaration);
            tools.extend(
                members
                    .into_iter()
                    .map(|member| decode_labeled_tool(member, key, label.clone())),
            );
        } else if key == ADDITIONAL_TOOLS {
            tools.push(decode_labeled_tool(declaration, key, Map::new()));
        } else {
            tools.push(decode_tool(declaration));
        }
    }
    (tools, groups)
}

fn decode_labeled_tool(value: Value, key: &str, mut label: Map<String, Value>) -> Tool {
    let mut tool = decode_declaration(value, &mut label);
    if let Some(extra) = Extra::get_or_insert_for(tool.extra_slot_mut(), Protocol::Responses) {
        extra.insert_sub_object(key, label);
    }
    tool
}

fn decode_declaration(mut value: Value, label: &mut Map<String, Value>) -> Tool {
    let Some(fields) = value.as_object_mut() else {
        return decode_tool(value);
    };
    let function = match fields.get("type").and_then(Value::as_str) {
        Some("function") => true,
        Some("custom") => false,
        _ => return decode_tool(value),
    };
    if !fields.get("name").is_some_and(Value::is_string) {
        return Tool::Hosted {
            protocol: Protocol::Responses,
            json: value,
            extra: None,
        };
    }
    if function && !fields.contains_key("parameters") {
        label.insert("parameters_omitted".to_owned(), Value::Bool(true));
    }
    // Keep explicit nulls and other values that the typed fields cannot represent.
    let mut wire_fields = Map::new();
    fields.retain(|key, value| {
        let modeled = match key.as_str() {
            "description" => value.is_string(),
            "strict" | "defer_loading" if function => value.is_boolean(),
            "format" if !function => !value.is_null(),
            _ => true,
        };
        if !modeled {
            wire_fields.insert(key.clone(), std::mem::take(value));
        }
        modeled
    });
    if !wire_fields.is_empty() {
        label.insert("wire_fields".to_owned(), Value::Object(wire_fields));
    }
    decode_tool(value)
}

fn restore_wire_fields(tool: &Tool, label: &Map<String, Value>, wire: &mut Value) {
    let Some(wire) = wire.as_object_mut() else {
        return;
    };
    if let Tool::Function {
        strict, parameters, ..
    } = tool
    {
        // Top-level tools get a strict default. Input items keep the wire's presence.
        if strict.is_none() {
            wire.remove("strict");
        }
        if label.get("parameters_omitted") == Some(&Value::Bool(true))
            && parameters.as_object().is_some_and(Map::is_empty)
        {
            wire.remove("parameters");
        }
    }
    if let Some(fields) = label.get("wire_fields").and_then(Value::as_object) {
        merge_missing(wire, fields.clone());
    }
}

pub(super) fn encode(
    req: &ModelRequest,
    cx: &AdapterContext,
) -> Result<(Option<Vec<Value>>, Option<Value>)> {
    let extra = req.extra.as_ref();
    let source = label(extra, ADDITIONAL_TOOLS);
    let is_additional =
        |tool: &&Tool| source.is_some() && label(tool.extra(), ADDITIONAL_TOOLS).is_some();
    let mut regular = req
        .tools
        .iter()
        .filter(|tool| !is_additional(tool))
        .peekable();
    let regular = if regular.peek().is_some() {
        Some(encode_declarations(regular, extra, TOOL_NAMESPACES, cx)?)
    } else {
        None
    };
    let item = if let Some(source) = source {
        let mut item = source
            .get("item")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        let tools = encode_declarations(
            req.tools.iter().filter(is_additional),
            extra,
            ADDITIONAL_TOOLS,
            cx,
        )?;
        item.insert("tools".to_owned(), Value::Array(tools));
        Some(Value::Object(item))
    } else {
        None
    };
    Ok((regular, item))
}

pub(super) fn encode_declarations<'a>(
    tools: impl IntoIterator<Item = &'a Tool>,
    extra: Option<&Extra>,
    key: &str,
    cx: &AdapterContext,
) -> Result<Vec<Value>> {
    let groups = array(label(extra, key).and_then(|source| source.get("groups")));
    let mut encoded = Vec::new();
    let mut positions = HashMap::new();
    for tool in tools {
        let Some(mut wire) = encode_tool(tool, cx)? else {
            continue;
        };
        let Some(label) = label(tool.extra(), key) else {
            encoded.push(wire);
            continue;
        };
        let group = label
            .get("group")
            .and_then(Value::as_u64)
            .and_then(|index| usize::try_from(index).ok())
            .and_then(|index| Some((index, groups.get(index)?.as_object()?)));
        if group.is_some() || key == ADDITIONAL_TOOLS {
            restore_wire_fields(tool, label, &mut wire);
        }
        if let Some((group, header)) = group {
            let position = *positions.entry(group).or_insert_with(|| {
                let mut header = header.clone();
                header.insert("tools".to_owned(), Value::Array(Vec::new()));
                encoded.push(Value::Object(header));
                encoded.len() - 1
            });
            encoded[position]["tools"]
                .as_array_mut()
                .expect("created namespace tools array")
                .push(wire);
        } else {
            encoded.push(wire);
        }
    }
    Ok(encoded)
}

fn label<'a>(extra: Option<&'a Extra>, key: &str) -> Option<&'a Map<String, Value>> {
    extra
        .filter(|extra| extra.protocol == Protocol::Responses)?
        .sub_object(key)
}

fn label_namespace(label: &Map<String, Value>) -> Option<&str> {
    label.get("namespace")?.as_str()
}

pub(crate) fn declaration_namespace(extra: Option<&Extra>) -> Option<&str> {
    label(extra, ADDITIONAL_TOOLS)
        .or_else(|| label(extra, TOOL_NAMESPACES))
        .and_then(label_namespace)
}

pub(crate) fn upgrade_tool_name(tool: &mut Tool) {
    let (Tool::Function { name, extra, .. } | Tool::Custom { name, extra, .. }) = tool else {
        return;
    };
    if let Some(extra) = extra
        .as_mut()
        .filter(|extra| extra.protocol == Protocol::Responses)
    {
        let key = if extra.nested.contains_key(ADDITIONAL_TOOLS) {
            ADDITIONAL_TOOLS
        } else {
            TOOL_NAMESPACES
        };
        if let Some(label) = extra.nested.get_mut(key)
            && label.remove("flat_name") == Some(Value::Bool(true))
            && let Some(namespace) = label_namespace(label)
        {
            remove_legacy_prefix(namespace, name);
        }
    }
}

pub(crate) fn legacy_namespace_members(json: &Value) -> impl Iterator<Item = Tool> {
    let group = json
        .as_object()
        .filter(|group| group.get("type").and_then(Value::as_str) == Some("namespace"))
        .and_then(|group| {
            group
                .get("name")
                .and_then(Value::as_str)
                .zip(group.get("tools").and_then(Value::as_array))
        });
    group.into_iter().flat_map(|(namespace, members)| {
        let label = Map::from_iter([("namespace".to_owned(), json!(namespace))]);
        members
            .iter()
            .cloned()
            .map(move |member| decode_labeled_tool(member, TOOL_NAMESPACES, label.clone()))
    })
}

/// Removes a declaration's Responses grouping metadata for translation.
pub(super) fn take_tool_namespace(tool: &mut Tool) -> (Option<String>, bool) {
    let additional = take_label(tool.extra_slot_mut(), ADDITIONAL_TOOLS);
    let from_input = additional.is_some();
    let label = additional.or_else(|| take_label(tool.extra_slot_mut(), TOOL_NAMESPACES));
    (
        label.as_ref().and_then(label_namespace).map(str::to_owned),
        from_input,
    )
}

pub(super) fn take_label(extra: &mut Option<Extra>, key: &str) -> Option<Map<String, Value>> {
    let source = extra
        .as_mut()
        .filter(|extra| extra.protocol == Protocol::Responses)?;
    let label = source.nested.remove(key)?;
    if source.fields.is_empty() && source.nested.is_empty() {
        *extra = None;
    }
    Some(label)
}
