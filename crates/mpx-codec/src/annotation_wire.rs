//! Conversion between provider citation fields and normalized annotations.

use mpx_model::{AnnotationSource, Extensions, Protocol, TextAnnotation, TextBlock, TextSpan};
use serde_json::{Map, Value, json};

/// Extract modeled citation fields and preserve all other provider data.
#[must_use]
pub(crate) fn decode(
    protocol: Protocol,
    index: Option<usize>,
    mut fields: Map<String, Value>,
) -> TextAnnotation {
    let source = if fields.get("url").is_some_and(Value::is_string)
        && let Some(Value::String(url)) = fields.remove("url")
    {
        AnnotationSource::Url(url)
    } else if fields.get("file_id").is_some_and(Value::is_string)
        && let Some(Value::String(id)) = fields.remove("file_id")
    {
        AnnotationSource::File(id)
    } else if let Some(i) = fields.get("document_index").and_then(Value::as_u64) {
        fields.remove("document_index");
        AnnotationSource::Document(i)
    } else {
        AnnotationSource::Native
    };
    let offset = |key: &str| usize::try_from(fields.get(key)?.as_u64()?).ok();
    let span = offset("start_index")
        .zip(offset("end_index"))
        .filter(|(start, end)| start <= end && protocol == Protocol::Responses)
        .map(|(start, end)| TextSpan { start, end });
    if span.is_some() {
        fields.remove("start_index");
        fields.remove("end_index");
    }
    let mut annotation = TextAnnotation::new(protocol, source);
    annotation.index = index;
    annotation.span = span;
    annotation.fields = fields;
    annotation
}

pub(crate) fn encode(annotation: &TextAnnotation) -> Value {
    let mut value = Value::Object(annotation.fields.clone());
    match &annotation.source {
        AnnotationSource::Url(url) => value["url"] = json!(url),
        AnnotationSource::File(id) => value["file_id"] = json!(id),
        AnnotationSource::Document(i) => value["document_index"] = json!(i),
        AnnotationSource::Native => {}
    }
    if let Some(span) = annotation.span {
        value["start_index"] = json!(span.start);
        value["end_index"] = json!(span.end);
    }
    value
}

pub(crate) fn decode_text(
    text: String,
    mut extensions: Extensions,
    protocol: Protocol,
    pending: Option<&mut Vec<TextAnnotation>>,
) -> TextBlock {
    let key = if protocol == Protocol::Messages {
        "citations"
    } else {
        "annotations"
    };
    let mut annotations = Vec::new();
    if extensions
        .wire_field(protocol, key)
        .and_then(Value::as_array)
        .is_some_and(|parts| !parts.is_empty() && parts.iter().all(Value::is_object))
        && let Some(Value::Array(items)) = extensions.remove_wire_field(protocol, key)
    {
        for (index, item) in items.into_iter().enumerate() {
            if let Value::Object(fields) = item {
                annotations.push(decode(protocol, Some(index), fields));
            }
        }
    }
    let mut block = TextBlock::new(text).with_extensions(extensions);
    let Some(pending) = pending else {
        return block.with_annotations_clearing_invalid_spans(annotations);
    };
    // Streamed citations may precede their text. Keep them in deltas
    // until the accumulator can check them against the complete block.
    if block.take_annotations(&mut annotations).is_err() {
        *pending = annotations;
    }
    block
}

pub(crate) fn encode_all(block: &TextBlock, target: Protocol) -> Vec<Value> {
    block
        .annotations()
        .iter()
        .filter(|a| a.protocol == target)
        .map(encode)
        .collect()
}
