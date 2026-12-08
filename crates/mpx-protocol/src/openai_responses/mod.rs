mod echo;
mod namespace;
pub(crate) use echo::ResponseEcho;
mod socket;
pub(crate) use namespace::{
    ToolAliases, ToolCallRestorer, call_namespace, flat_call_name, upgrade_call_name,
    upgrade_tool_choice,
};
pub use socket::SocketTurn;
mod adapter;
mod additional_tools;
mod stream;
mod wire;

pub(crate) use adapter::{ResponsesAdapter, body_session_ids};
pub(crate) use additional_tools::{
    declaration_namespace, legacy_namespace_members, upgrade_tool_name,
};
pub(crate) use stream::strip_block_bookkeeping;

pub(crate) const ANNOTATION_ADDED: &str = "response.output_text.annotation.added";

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
