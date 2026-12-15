use std::collections::HashMap;

use serde_json::{Map, Value, json};

use crate::{
    CodecContext, Result,
    json::{array, merge_missing, take_array},
};
use mpx_model::{Extensions, ModelRequest, Protocol, Tool};

use super::codec::{decode_tool, encode_tool};

// Reconstruction data must never shadow an identically named provider field.
pub(super) const GROUPING: &str = "mpx.responses.tools";
pub(super) const ADDITIONAL_TOOLS: &str = "additional_tools";
pub(super) const TOOL_NAMESPACES: &str = "tool_namespaces";

/// Moves a leading `additional_tools` item into the normalized tools and saves
/// the item and namespace headers needed to reconstruct it.
pub(super) fn lift(input: &mut Vec<Value>, tools: &mut Vec<Tool>, extensions: &mut Extensions) {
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
    extensions.namespace_mut(GROUPING).insert(
        ADDITIONAL_TOOLS.to_owned(),
        Value::Object(Map::from_iter([
            ("item".to_owned(), item),
            ("groups".to_owned(), Value::Array(groups)),
        ])),
    );
}

pub(super) fn decode_tools(declarations: Vec<Value>, extensions: &mut Extensions) -> Vec<Tool> {
    let (tools, groups) = decode_declarations(declarations, TOOL_NAMESPACES);
    if !groups.is_empty() {
        extensions.namespace_mut(GROUPING).insert(
            TOOL_NAMESPACES.to_owned(),
            Value::Object(Map::from_iter([(
                "groups".to_owned(),
                Value::Array(groups),
            )])),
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
    tool.extensions_mut()
        .namespace_mut(GROUPING)
        .insert(key.to_owned(), Value::Object(label));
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
            extensions: Extensions::new(),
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
    cx: &CodecContext,
) -> Result<(Option<Vec<Value>>, Option<Value>)> {
    let extensions = &req.extensions;
    let source = label(extensions, ADDITIONAL_TOOLS);
    let is_additional =
        |tool: &&Tool| source.is_some() && label(tool.extensions(), ADDITIONAL_TOOLS).is_some();
    let mut regular = req
        .tools
        .iter()
        .filter(|tool| !is_additional(tool))
        .peekable();
    let regular = if regular.peek().is_some() {
        Some(encode_declarations(
            regular,
            extensions,
            TOOL_NAMESPACES,
            cx,
        )?)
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
            extensions,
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
    extensions: &Extensions,
    key: &str,
    cx: &CodecContext,
) -> Result<Vec<Value>> {
    let groups = array(label(extensions, key).and_then(|source| source.get("groups")));
    let mut encoded = Vec::new();
    let mut positions = HashMap::new();
    for tool in tools {
        let Some(mut wire) = encode_tool(tool, cx)? else {
            continue;
        };
        let Some(label) = label(tool.extensions(), key) else {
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

fn label<'a>(extensions: &'a Extensions, key: &str) -> Option<&'a Map<String, Value>> {
    extensions.namespace(GROUPING)?.get(key)?.as_object()
}

/// Removes a declaration's Responses grouping metadata for translation.
pub(super) fn take_tool_namespace(tool: &mut Tool) -> (Option<String>, bool) {
    let namespace = tool.namespace().map(str::to_owned);
    let from_input = tool
        .extensions_mut()
        .remove_namespace(GROUPING)
        .is_some_and(|fields| fields.contains_key(ADDITIONAL_TOOLS));
    (namespace, from_input)
}
