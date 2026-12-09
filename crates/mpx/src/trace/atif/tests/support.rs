use mpx_graph::{CallOutcome, CallRecord, Error, MessageGraph, Result, ThreadMetadata};
use mpx_protocol::{ContentBlock, Continuation, Message, ModelRequest, ModelResponse};
use serde_json::Value;

pub(super) fn atif_branches(snapshot: &MessageGraph) -> Result<Vec<Value>> {
    let mut documents = Vec::new();
    crate::trace::atif::visit(snapshot, None, |document| {
        documents.push(document);
        Ok::<_, Error>(())
    })?;
    Ok(documents)
}

pub(super) fn atif_session(snapshot: &MessageGraph) -> Result<Value> {
    let mut document = None;
    crate::trace::atif::visit_session(snapshot, None, |value| {
        if document.replace(value).is_some() {
            return Err(Error::Invalid("session emitted multiple ATIF documents"));
        }
        Ok(())
    })?;
    document.ok_or(Error::Invalid("session emitted no ATIF document"))
}

pub(super) fn request(messages: Vec<Message>, previous: Option<&str>) -> ModelRequest {
    let mut request = ModelRequest::builder()
        .model("model")
        .messages(messages)
        .build();
    request.continuation = previous.map(|id| {
        Continuation::builder()
            .previous_response_id(id.into())
            .build()
    });
    request
}

pub(super) fn response(id: &str, text: &str) -> ModelResponse {
    ModelResponse::builder()
        .id(id)
        .model("model")
        .content(vec![ContentBlock::text(text)])
        .build()
}

pub(super) fn record(
    id: &str,
    sequence: u64,
    request: ModelRequest,
    outcome: CallOutcome,
) -> CallRecord {
    CallRecord::builder()
        .id(id)
        .sequence(sequence)
        .request(request)
        .outcome(outcome)
        .build()
}

pub(super) fn trajectory_replies(trajectory: &Value) -> impl Iterator<Item = &Value> {
    trajectory["steps"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|step| step["llm_call_count"] == 1)
}

pub(super) fn trajectory_reply_texts(trajectory: &Value) -> Vec<&str> {
    trajectory_replies(trajectory)
        .map(|step| step["message"].as_str().unwrap())
        .collect()
}

pub(super) fn codex_observation(thread: &str, parent: Option<&str>) -> ThreadMetadata {
    ThreadMetadata {
        parent_thread_id: parent.map(|id| format!("codex:{id}")),
        user_thread_matches_session: parent.is_none().then_some(thread == "conversation"),
        ..ThreadMetadata::new(format!("codex:{thread}"))
    }
}

pub(super) fn with_thread(mut call: CallRecord, thread: ThreadMetadata) -> CallRecord {
    call.thread = Some(thread);
    call
}
