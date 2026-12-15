use super::*;
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use blobs::Hash;
use mpx_graph::{CallLinks, CallOutcome, ThreadMetadata};
use mpx_model::{Extensions, ModelRequest, ToolCatalog};
use serde::{Deserialize, Serialize};

pub(super) fn path(s: &str) -> Result<Hash> {
    let bytes = URL_SAFE_NO_PAD
        .decode(s)
        .map_err(|_| Error::Invalid("invalid message digest"))?;
    blobs::array(&bytes)
}
pub(super) fn path_key(bytes: &[u8]) -> String {
    URL_SAFE_NO_PAD.encode(bytes)
}

pub(super) fn validate_time(e: &RequestCompletion) -> Result<()> {
    for n in [
        Some(e.started_at),
        Some(e.observed_at),
        Some(e.duration_ns),
        e.time_to_first_token_ns,
        e.time_per_output_token_ns,
    ]
    .into_iter()
    .flatten()
    {
        number(n)?;
    }
    Ok(())
}

// The SQLite document excludes the separately stored links, output, message
// path and tools. Decode each payload directly into its final type.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Document {
    pub(super) id: String,
    pub(super) sequence: u64,
    pub(super) kind: CallKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) agent: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thread: Option<ThreadMetadata>,
    pub(super) request: ModelRequest,
    #[serde(skip_serializing_if = "Option::is_none")]
    user_agent: Option<String>,
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    extensions: Extensions,
}

pub(super) fn split(call: CallRecord) -> (Document, CallLinks, CallOutcome, ToolCatalog) {
    let mut request = call.request;
    let tools = std::mem::take(&mut request.tools);
    let document = Document {
        id: call.id,
        sequence: call.sequence,
        kind: call.kind,
        agent: call.agent,
        thread: call.thread,
        request,
        user_agent: call.user_agent,
        extensions: call.extensions,
    };
    (document, call.links, call.outcome, tools)
}

// Keep the object ordering used for JSONB equality on idempotent restores.
pub(super) fn encode(value: &impl Serialize) -> Result<String> {
    Ok(serde_json::to_string(&serde_json::to_value(value)?)?)
}

pub(super) fn join(row: &SqliteRow, cache: &mut blobs::Cache) -> Result<CallRecord> {
    let mut doc: Document = serde_json::from_str(row.try_get("document")?)?;
    if !doc.request.messages.is_empty() || !doc.request.tools.is_empty() {
        return Err(Error::Invalid("duplicate inputs"));
    }
    if doc.id != row.try_get::<&str, _>("external_id")?
        || number(doc.sequence)? != row.try_get::<i64, _>("sequence")?
        || doc.agent.as_deref() != row.try_get::<Option<&str>, _>("agent")?
        || doc.request.model != row.try_get::<&str, _>("model")?
        || doc.kind.as_str() != row.try_get::<&str, _>("kind")?
    {
        return Err(Error::Invalid("call identity mismatch"));
    }
    if let Some(id) = row.try_get::<Option<i64>, _>("tools_blob_id")? {
        doc.request.tools = cache.tools(id)?;
    }
    let outcome: CallOutcome = cache.json(row.try_get("output_blob_id")?)?;
    let mut call = CallRecord::new(doc.id, doc.sequence, doc.request, outcome);
    call.links = serde_json::from_str(row.try_get("correlation")?)?;
    call.kind = doc.kind;
    call.agent = doc.agent;
    call.thread = doc.thread;
    call.user_agent = doc.user_agent;
    call.extensions = doc.extensions;
    Ok(call)
}
