mod echo;
mod namespace;
pub(crate) use echo::ResponseEcho;
pub(crate) use namespace::{ToolAliases, ToolCallRestorer, call_namespace, flat_call_name};
mod additional_tools;
mod codec;
mod stream;
mod wire;

pub(crate) use additional_tools::declaration_namespace;
pub(crate) use codec::{ResponsesCodec, body_session_ids, count_tokens_request};
pub(crate) use stream::strip_block_bookkeeping;

pub(crate) fn decode_text_annotation(event: &serde_json::Value) -> Option<crate::TextAnnotation> {
    let fields = event.get("annotation")?.as_object()?.clone();
    let index = event
        .get("annotation_index")
        .and_then(serde_json::Value::as_u64)
        .and_then(|index| usize::try_from(index).ok());
    Some(crate::TextAnnotation::new(
        crate::Protocol::Responses,
        index,
        fields,
    ))
}

#[cfg(test)]
mod tests;
