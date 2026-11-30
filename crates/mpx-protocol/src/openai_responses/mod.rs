mod echo;
mod namespace;
pub(crate) use echo::ResponseEcho;
mod socket;
pub(crate) use namespace::Namespaces;
pub use socket::ResponsesSocket;
pub(crate) use socket::SocketTurn;
mod adapter;
mod stream;
mod wire;

pub(crate) use adapter::{
    ResponsesAdapter, body_session_ids, cache_write_hint, supports_cache_breakpoints,
};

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
