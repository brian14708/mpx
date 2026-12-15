use super::*;
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use blobs::Hash;
use serde_json::Value;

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

pub(super) fn split(call: &CallRecord) -> Result<(String, String)> {
    let mut value = serde_json::to_value(call)?;
    let fields = value
        .as_object_mut()
        .ok_or(Error::Invalid("invalid call"))?;
    fields.remove("outcome");
    fields.remove("links");
    let req = fields
        .get_mut("request")
        .and_then(Value::as_object_mut)
        .ok_or(Error::Invalid("invalid call request"))?;
    req.remove("messages");
    req.remove("tools");
    let mut links = serde_json::to_value(&call.links)?;
    if let Some(t) = call.links.trace {
        let v = &mut links["trace"];
        v["trace_id"] = format!("{:032x}", u128::from_be_bytes(t.trace_id)).into();
        for (name, id) in [("span_id", t.span_id), ("parent_span_id", t.parent_span_id)] {
            if let Some(id) = id {
                v[name] = format!("{:016x}", u64::from_be_bytes(id)).into();
            }
        }
    }
    Ok((
        serde_json::to_string(&value)?,
        serde_json::to_string(&links)?,
    ))
}

pub(super) fn join(row: &SqliteRow, cache: &blobs::Cache) -> Result<CallRecord> {
    let mut value: Value = serde_json::from_str(row.try_get("document")?)?;
    let mut links: Value = serde_json::from_str(row.try_get("correlation")?)?;
    if let Some(trace) = links.get_mut("trace").filter(|v| v.is_object()) {
        for (key, len) in [("trace_id", 32), ("span_id", 16), ("parent_span_id", 16)] {
            if let Some(s) = trace[key].as_str() {
                if s.len() != len || !s.is_ascii() {
                    return Err(Error::Invalid("trace ID length"));
                }
                let bytes = (0..len)
                    .step_by(2)
                    .map(|i| {
                        u8::from_str_radix(&s[i..i + 2], 16)
                            .map_err(|_| Error::Invalid("invalid trace hex"))
                    })
                    .collect::<Result<Vec<_>>>()?;
                trace[key] = serde_json::to_value(bytes)?;
            }
        }
    }
    let obj = value
        .as_object_mut()
        .ok_or(Error::Invalid("call metadata"))?;
    obj.insert("links".into(), links);
    obj.insert(
        "outcome".into(),
        cache.json(row.try_get("output_blob_id")?)?,
    );
    let mut call: CallRecord = serde_json::from_value(value)?;
    if !call.request.messages.is_empty() || !call.request.tools.is_empty() {
        return Err(Error::Invalid("duplicate inputs"));
    }
    if let Some(id) = row.try_get::<Option<i64>, _>("tools_blob_id")? {
        call.request.tools = cache.json(id)?;
    }
    if call.id != row.try_get::<&str, _>("external_id")?
        || number(call.sequence)? != row.try_get::<i64, _>("sequence")?
        || call.agent.as_deref() != row.try_get::<Option<&str>, _>("agent")?
        || call.request.model != row.try_get::<&str, _>("model")?
        || call.kind.as_str() != row.try_get::<&str, _>("kind")?
    {
        return Err(Error::Invalid("call identity mismatch"));
    }
    Ok(call)
}
