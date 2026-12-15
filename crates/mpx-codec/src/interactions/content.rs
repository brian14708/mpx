use crate::extensions::WireFields as _;
use serde_json::{Map, Value, json};
use serde_with::{DeserializeFromStr, SerializeDisplay};
use strum::{AsRefStr, Display, EnumString};

use crate::{CodecContext, Error, Result, json::insert_option};
use mpx_model::{
    Block, DiagnosticKind, Extensions, MediaSource, Protocol, ReasoningSeal, ToolArguments,
};

use super::{PROTOCOL, invalid};

pub(super) fn items(value: Value) -> Vec<Value> {
    match value {
        Value::Null => Vec::new(),
        Value::Array(items) => items,
        other => vec![other],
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
enum ContentKind {
    Text,
    Image,
    Audio,
    Document,
    Video,
}

pub(super) fn decode_content(value: Value) -> Result<Block> {
    let mut fields = match value {
        Value::String(text) => return Ok(Block::text(text)),
        Value::Object(fields) => fields,
        _ => return Err(invalid("expected a content object or string")),
    };
    let kind = string(&mut fields, "type").unwrap_or_default();
    let block = match kind.parse::<ContentKind>().ok() {
        Some(ContentKind::Text) => Block::Text(
            mpx_model::TextBlock::new(required_string(&mut fields, "text")?)
                .with_extensions(extra(fields)),
        ),
        Some(
            ContentKind::Image | ContentKind::Audio | ContentKind::Document | ContentKind::Video,
        ) => {
            let mime_type = string(&mut fields, "mime_type");
            if kind == "video" && mime_type.is_none() {
                fields.insert("type".to_owned(), json!("video"));
            }
            let source = if let Some(data) = string(&mut fields, "data") {
                let media_type = mime_type.unwrap_or_else(|| default_mime(&kind).to_owned());
                MediaSource::Base64 {
                    media_type,
                    data: data.into(),
                }
            } else {
                crate::media::url_source(required_string(&mut fields, "uri")?, mime_type)
            };
            match kind.as_str() {
                "image" => Block::Image(mpx_model::ImageBlock {
                    detail: None,
                    source,
                    extensions: extra(fields),
                }),
                "audio" => Block::Audio(mpx_model::AudioBlock {
                    source,
                    format: None,
                    extensions: extra(fields),
                }),
                _ => Block::File(mpx_model::FileBlock {
                    source,
                    filename: None,
                    extensions: extra(fields),
                }),
            }
        }
        _ => return Ok(native(kind, fields)),
    };
    Ok(block)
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
enum StepKind {
    FunctionCall,
    FunctionResult,
    Thought,
}

pub(super) fn decode_step(value: Value) -> Result<Vec<Block>> {
    let Value::Object(mut fields) = value else {
        return Err(invalid("expected an interaction step object"));
    };
    let kind = required_string(&mut fields, "type")?;
    if matches!(kind.as_str(), "model_output" | "user_input") {
        return items(fields.remove("content").unwrap_or_default())
            .into_iter()
            .map(decode_content)
            .collect();
    }
    let block = match kind.parse::<StepKind>().ok() {
        Some(StepKind::FunctionCall) => {
            let id = required_string(&mut fields, "id")?.into();
            let name = required_string(&mut fields, "name")?;
            let arguments = fields
                .remove("arguments")
                .map_or_else(ToolArguments::default, |args| {
                    ToolArguments::json(args.to_string())
                });
            let seal = string(&mut fields, "signature")
                .map(|value| Box::new(ReasoningSeal::new(PROTOCOL, value)));
            Block::ToolCall(mpx_model::ToolCallBlock {
                executor: mpx_model::ToolExecutor::Client,
                id,
                name: mpx_model::ToolName::new(name),
                arguments,
                seal,
                extensions: extra(fields),
            })
        }
        Some(StepKind::FunctionResult) => {
            let call_id = required_string(&mut fields, "call_id")?.into();
            let name = string(&mut fields, "name");
            let is_error = crate::json::take_bool(&mut fields, "is_error");
            let content = match fields.remove("result").unwrap_or_default() {
                Value::Object(map)
                    if !map.get("type").and_then(Value::as_str).is_some_and(|kind| {
                        matches!(kind, "text" | "image" | "audio" | "document" | "video")
                    }) =>
                {
                    vec![Block::text(Value::Object(map).to_string())]
                }
                result => items(result)
                    .into_iter()
                    .map(decode_content)
                    .collect::<Result<_>>()?,
            };
            Block::ToolResult(mpx_model::ToolResultBlock {
                call_id,
                name,
                output: crate::tool::decode_output(content, Protocol::Interactions)?,
                status: is_error.into(),
                extensions: extra(fields),
            })
        }
        Some(StepKind::Thought) => {
            let seal = string(&mut fields, "signature")
                .map(|value| Box::new(ReasoningSeal::new(PROTOCOL, value)));
            let mut summary = Vec::new();
            let mut other = Vec::new();
            for mut item in items(fields.remove("summary").unwrap_or_default()) {
                if item["type"] == "text"
                    && let Some(fields) = item.as_object_mut()
                    && let Some(text) = string(fields, "text")
                {
                    fields.remove("type");
                    summary.push(mpx_model::ReasoningSummary {
                        text,
                        extensions: extra(std::mem::take(fields)),
                    });
                } else {
                    other.push(item);
                }
            }
            if !other.is_empty() {
                fields.insert("summary".to_owned(), Value::Array(other));
            }
            let mut reasoning = mpx_model::ReasoningBlock::summarized(summary);
            reasoning.set_seal(seal).map_err(|err| Error::Protocol {
                protocol: PROTOCOL,
                message: err.to_string(),
            })?;
            Block::Reasoning(reasoning.with_extensions(extra(fields)))
        }
        _ => native(kind, fields),
    };
    Ok(vec![block])
}

#[expect(
    clippy::too_many_lines,
    reason = "content encoding is a single exhaustive block match"
)]
pub(super) fn encode_content(block: &Block, cx: &CodecContext) -> Result<Option<Value>> {
    let (kind, source, extension) = match block {
        Block::Json(mpx_model::JsonBlock { value, extensions }) => {
            cx.diagnose(
                DiagnosticKind::Approximated,
                PROTOCOL,
                "content.json",
                "structured JSON content was encoded as text",
            )?;
            return merge(
                json!({"type": "text", "text": value.to_string()}),
                extensions,
                cx,
                "content",
            )
            .map(Some);
        }
        Block::Text(part_text) => {
            let text = part_text.text();
            let extensions = &part_text.extensions;
            return merge(
                json!({"type": "text", "text": text}),
                extensions,
                cx,
                "content",
            )
            .map(Some);
        }
        Block::Refusal(mpx_model::RefusalBlock {
            text, extensions, ..
        }) => {
            cx.diagnose(
                DiagnosticKind::Approximated,
                PROTOCOL,
                "content.refusal",
                "a refusal was encoded as visible text",
            )?;
            return merge(
                json!({"type": "text", "text": text}),
                extensions,
                cx,
                "content",
            )
            .map(Some);
        }
        Block::Image(mpx_model::ImageBlock {
            source,
            detail,
            extensions,
        }) => {
            if detail.is_some() {
                cx.diagnose(
                    DiagnosticKind::Dropped,
                    PROTOCOL,
                    "content.image.detail",
                    "Interactions image content has no detail control",
                )?;
            }
            ("image", source, extensions)
        }
        Block::Audio(mpx_model::AudioBlock {
            source, extensions, ..
        }) => ("audio", source, extensions),
        Block::File(mpx_model::FileBlock {
            source,
            filename,
            extensions,
        }) => {
            if filename.is_some() {
                cx.diagnose(
                    DiagnosticKind::Dropped,
                    PROTOCOL,
                    "content.file.filename",
                    "Interactions file content has no filename field",
                )?;
            }
            (
                if block.is_video() {
                    "video"
                } else {
                    "document"
                },
                source,
                extensions,
            )
        }
        Block::Native(mpx_model::NativeBlock {
            protocol: PROTOCOL,
            json,
            ..
        }) => return Ok(Some(json.clone())),
        _ => {
            cx.diagnose(
                DiagnosticKind::Dropped,
                PROTOCOL,
                "content",
                format!("unsupported {} content", block.kind()),
            )?;
            return Ok(None);
        }
    };
    let mut value = json!({"type": kind});
    match source {
        MediaSource::Base64 { media_type, data } => {
            value["mime_type"] = json!(media_type);
            value["data"] = json!(data);
        }
        MediaSource::Url { url, media_type }
        | MediaSource::File {
            file_id: url,
            media_type,
            ..
        } => {
            value["uri"] = json!(url);
            if let Some(mime) = media_type {
                value["mime_type"] = json!(mime);
            }
        }
        MediaSource::Blob(blob) => {
            let uri = blob
                .uri
                .as_deref()
                .or(blob.digest.as_deref())
                .unwrap_or_default();
            value["uri"] = json!(uri);
            value["mime_type"] = json!(blob.media_type);
        }
    }
    merge(value, extension, cx, "content").map(Some)
}

#[expect(
    clippy::too_many_lines,
    reason = "step encoding is a single exhaustive block match"
)]
pub(super) fn encode_step(block: &Block, cx: &CodecContext) -> Result<Option<Value>> {
    let (mut value, extension, seal) = match block {
        Block::ToolCall(call) if call.executor == mpx_model::ToolExecutor::Provider => {
            return Ok(None);
        }
        Block::ToolCall(mpx_model::ToolCallBlock {
            id,
            name,
            arguments,
            seal,
            extensions,
            ..
        }) => {
            let arguments = arguments
                .value_or_empty_object()
                .map_err(|error| crate::error::json(PROTOCOL, &error))?;
            if !arguments.is_object() {
                return Err(invalid("function call arguments must be a JSON object"));
            }
            let name =
                crate::openai_responses::qualify_name(name.namespace.as_deref(), &name.local);
            (
                json!({"type": "function_call", "id": id, "name": name, "arguments": arguments}),
                extensions,
                seal.as_deref(),
            )
        }
        Block::ToolResult(mpx_model::ToolResultBlock {
            call_id,
            name,
            output: mpx_model::ToolOutput::Content(content),
            status,
            extensions,
            ..
        }) => {
            let result = encode_contents(content, cx)?;
            let mut value =
                json!({"type": "function_result", "call_id": call_id, "result": result});
            if let Some(name) = name {
                value["name"] = json!(name);
            }
            if let Some(failed) = status.error_flag() {
                value["is_error"] = Value::Bool(failed);
            }
            (value, extensions, None)
        }
        Block::Reasoning(reasoning_block) => {
            let payload = reasoning_block.content();
            let seal = reasoning_block.seal();
            let extensions = &reasoning_block.extensions;
            let (text, summary) = payload.parts();
            let redacted = payload.is_redacted();
            if redacted {
                cx.diagnose(
                    DiagnosticKind::Approximated,
                    PROTOCOL,
                    "step.thought.redacted",
                    "Interactions has no explicit redacted-thought marker",
                )?;
            }
            let mut content: Vec<_> = summary
                .iter()
                .map(|part| {
                    merge(
                        json!({"type":"text","text":part.text}),
                        &part.extensions,
                        cx,
                        "step.thought.summary",
                    )
                })
                .collect::<Result<_>>()?;
            if !text.is_empty() {
                content.push(json!({"type": "text", "text": text}));
            }
            if let Some(other) = extensions
                .wire_field(PROTOCOL, "summary")
                .and_then(Value::as_array)
            {
                content.extend(other.iter().cloned());
            }
            let mut value = json!({"type": "thought"});
            if !content.is_empty() {
                value["summary"] = json!(content);
            }
            (value, extensions, seal)
        }
        Block::Native(mpx_model::NativeBlock {
            protocol: PROTOCOL,
            json,
            ..
        }) => return Ok(Some(json.clone())),
        _ => return Ok(None),
    };
    if let Some(seal) = seal {
        // A generateContent thoughtSignature is the same Gemini signature.
        if matches!(seal.protocol, PROTOCOL | Protocol::GenerateContent) {
            value["signature"] = json!(seal.value);
        } else {
            cx.diagnose(
                DiagnosticKind::Dropped,
                PROTOCOL,
                "step.signature",
                "reasoning signature belongs to another protocol",
            )?;
        }
    }
    merge(value, extension, cx, "step").map(Some)
}

pub(super) fn is_step(block: &Block) -> bool {
    match block {
        Block::ToolCall(_) | Block::ToolResult(_) | Block::Reasoning(_) => true,
        Block::Native(mpx_model::NativeBlock {
            protocol: PROTOCOL,
            json,
            ..
        }) => json["type"].as_str().is_some_and(|kind| {
            kind.ends_with("_call")
                || kind.ends_with("_result")
                || kind.ends_with("_output")
                || kind == "user_input"
        }),
        _ => false,
    }
}

pub(super) fn encode_contents(blocks: &[Block], cx: &CodecContext) -> Result<Vec<Value>> {
    blocks
        .iter()
        .filter_map(|block| encode_content(block, cx).transpose())
        .collect()
}

pub(super) fn extra(fields: Map<String, Value>) -> Extensions {
    Extensions::from_wire(PROTOCOL, fields)
}

pub(super) fn fields(
    extensions: &Extensions,
    cx: &CodecContext,
    path: &str,
) -> Result<Map<String, Value>> {
    extensions.wire_fields_for(PROTOCOL, cx, path)
}

pub(super) fn merge(
    value: Value,
    extensions: &Extensions,
    cx: &CodecContext,
    path: &str,
) -> Result<Value> {
    extensions.merge_wire_into(value, PROTOCOL, cx, path)
}

pub(super) use crate::json::take_str as string;

fn required_string(fields: &mut Map<String, Value>, key: &str) -> Result<String> {
    string(fields, key).ok_or_else(|| invalid(format!("expected string field `{key}`")))
}

fn native(kind: String, mut fields: Map<String, Value>) -> Block {
    insert_option(&mut fields, "type", Some(Value::String(kind)));
    Block::native(PROTOCOL, Value::Object(fields), vec![])
}

const fn default_mime(kind: &str) -> &'static str {
    match kind.as_bytes() {
        b"image" => "image/png",
        b"audio" => "audio/wav",
        b"video" => "video/mp4",
        _ => "application/pdf",
    }
}
