//! Pair each runtime event with its sanitized OTLP source for replay.
use mpx_graph::{Event, Signal, TraceContext};
use mpx_store::OtlpArchive;
use opentelemetry_proto::tonic::{
    collector::{logs::v1::ExportLogsServiceRequest, trace::v1::ExportTraceServiceRequest},
    common::v1::{KeyValue, any_value::Value as Any},
    logs::v1::{LogRecord, ResourceLogs, ScopeLogs},
    trace::v1::{ResourceSpans, ScopeSpans, Span},
};
use prost::Message;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

static REDACT: std::sync::LazyLock<mpx_redact::Rules> =
    std::sync::LazyLock::new(mpx_redact::Rules::builtin);

pub(super) struct Record {
    pub event: Event,
    pub session: Option<String>,
    pub source: Source,
}

pub(super) enum Source {
    Log(LogRecord),
    Span(Span),
}

pub(super) type Batch = Vec<Record>;

impl Record {
    fn new(
        agent: &str,
        trace: Option<TraceContext>,
        attributes: BTreeMap<String, Value>,
        source: Source,
    ) -> Self {
        let (signal, name, timestamp_ns, duration_ns) = match &source {
            Source::Log(log) => (Signal::Instant, &log.event_name, log.time_unix_nano, None),
            Source::Span(span) => (
                Signal::Interval,
                &span.name,
                span.start_time_unix_nano,
                span.end_time_unix_nano
                    .checked_sub(span.start_time_unix_nano),
            ),
        };
        let session = extract_session(&attributes);
        let mut event = Event {
            id: String::new(),
            timestamp_ns,
            duration_ns,
            trace,
            annotation: None,
            source: Some(agent.into()),
            name: Some(name.clone()),
            signal: Some(signal),
            attributes,
        };
        // Hash the normalized event before setting its ID.
        let hash = Sha256::digest(serde_json::to_vec(&event).expect("serializable runtime event"));
        event.id = format!(
            "{:032x}",
            u128::from_be_bytes(hash[..16].try_into().unwrap())
        );
        Self {
            event,
            session,
            source,
        }
    }
}

#[derive(Default)]
pub(super) struct ArchiveBuilder {
    logs: Vec<LogRecord>,
    spans: Vec<Span>,
}

impl ArchiveBuilder {
    pub(super) fn push(&mut self, source: Source) {
        match source {
            Source::Log(log) => self.logs.push(log),
            Source::Span(span) => self.spans.push(span),
        }
    }

    pub(super) fn finish(self, agent: &str, archives: &mut Vec<OtlpArchive>) {
        let mut add = |signal: &str, payload: Vec<u8>| {
            archives.push(OtlpArchive {
                id: format!("otel.{signal}.{}", hex_digest(&payload)),
                agent: agent.into(),
                signal: signal.into(),
                payload,
            });
        };
        if !self.logs.is_empty() {
            add(
                "logs",
                ExportLogsServiceRequest {
                    resource_logs: vec![ResourceLogs {
                        scope_logs: vec![ScopeLogs {
                            log_records: self.logs,
                            ..Default::default()
                        }],
                        ..Default::default()
                    }],
                }
                .encode_to_vec(),
            );
        }
        if !self.spans.is_empty() {
            add(
                "traces",
                ExportTraceServiceRequest {
                    resource_spans: vec![ResourceSpans {
                        scope_spans: vec![ScopeSpans {
                            spans: self.spans,
                            ..Default::default()
                        }],
                        ..Default::default()
                    }],
                }
                .encode_to_vec(),
            );
        }
    }
}

fn safe_string(value: &str) -> bool {
    !value.starts_with("sk-") && REDACT.find(value).is_ok_and(|matches| matches.is_empty())
}

fn scalar(k: &KeyValue) -> Option<Value> {
    match k.value.as_ref()?.value.as_ref()? {
        Any::StringValue(v) if v.len() <= 512 && safe_string(v) => Some(v.clone().into()),
        Any::BoolValue(b) => Some((*b).into()),
        Any::IntValue(n) => Some((*n).into()),
        Any::DoubleValue(n) if n.is_finite() => Some((*n).into()),
        _ => None,
    }
}

fn is_sensitive_key(key: &str) -> bool {
    matches!(
        key,
        "prompt"
            | "output"
            | "input"
            | "body"
            | "tool.output"
            | "tool.arguments"
            | "gen_ai.prompt"
            | "gen_ai.completion"
    )
}

fn sanitize(name: &str, attrs: &mut Vec<KeyValue>) -> Option<(String, BTreeMap<String, Value>)> {
    let resolved = attrs
        .iter()
        .find(|kv| kv.key == "event.name")
        .and_then(|kv| match kv.value.as_ref()?.value.as_ref()? {
            Any::StringValue(v) => Some(v.as_str()),
            _ => None,
        })
        .unwrap_or(name)
        .trim();
    if resolved.is_empty() || resolved.len() > 256 || !safe_string(resolved) {
        return None;
    }
    let name = resolved.to_owned();
    let mut fields = BTreeMap::new();
    attrs.retain(|kv| {
        if !is_sensitive_key(&kv.key)
            && let Some(value) = scalar(kv)
        {
            fields.insert(kv.key.clone(), value);
            true
        } else {
            false
        }
    });
    Some((name, fields))
}

fn extract_session(attrs: &BTreeMap<String, Value>) -> Option<String> {
    ["session.id", "conversation.id", "gen_ai.conversation.id"]
        .into_iter()
        .find_map(|key| attrs.get(key)?.as_str().filter(|s| !s.is_empty()))
        .map(str::to_owned)
}

fn context(trace: &[u8], id: &[u8], parent: &[u8], flags: u32) -> Option<TraceContext> {
    let trace_id = trace.try_into().ok()?;
    if trace_id == [0; 16] {
        return None;
    }
    let span = |v: &[u8]| v.try_into().ok().filter(|a| *a != [0; 8]);
    Some(TraceContext {
        trace_id,
        span_id: span(id),
        parent_span_id: span(parent),
        flags: flags.to_le_bytes()[0],
    })
}

fn hex_digest(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

pub(super) fn decode(agent: &str, traces: bool, data: &[u8]) -> Result<Batch, prost::DecodeError> {
    if traces {
        decode_spans(agent, data)
    } else {
        decode_logs(agent, data)
    }
}

fn decode_logs(agent: &str, data: &[u8]) -> Result<Batch, prost::DecodeError> {
    let mut batch = Vec::new();
    for resource in ExportLogsServiceRequest::decode(data)?.resource_logs {
        for mut log in resource
            .scope_logs
            .into_iter()
            .flat_map(|scope| scope.log_records)
        {
            let Some((name, attributes)) = sanitize(&log.event_name, &mut log.attributes) else {
                continue;
            };
            if matches!(name.as_str(), "codex.sse_event" | "codex.websocket_event")
                && !attributes.contains_key("output_tokens")
                && !attributes.contains_key("response_id")
            {
                continue;
            }
            let timestamp_ns = if log.time_unix_nano == 0 {
                log.observed_time_unix_nano
            } else {
                log.time_unix_nano
            };
            let trace = context(&log.trace_id, &log.span_id, &[], log.flags);
            let source = Source::Log(LogRecord {
                time_unix_nano: timestamp_ns,
                event_name: name,
                trace_id: trace.map_or_else(Vec::new, |t| t.trace_id.to_vec()),
                span_id: trace
                    .and_then(|t| t.span_id)
                    .map_or_else(Vec::new, |s| s.to_vec()),
                flags: log.flags,
                attributes: log.attributes,
                ..Default::default()
            });
            batch.push(Record::new(agent, trace, attributes, source));
        }
    }
    Ok(batch)
}

fn decode_spans(agent: &str, data: &[u8]) -> Result<Batch, prost::DecodeError> {
    let mut batch = Vec::new();
    for resource in ExportTraceServiceRequest::decode(data)?.resource_spans {
        for mut span in resource
            .scope_spans
            .into_iter()
            .flat_map(|scope| scope.spans)
        {
            let Some((name, mut attributes)) = sanitize(&span.name, &mut span.attributes) else {
                continue;
            };
            let trace = context(
                &span.trace_id,
                &span.span_id,
                &span.parent_span_id,
                span.flags,
            );
            if trace.is_none_or(|t| t.span_id.is_none()) {
                continue;
            }
            match span.status.as_ref().map(|status| status.code) {
                Some(2) => {
                    attributes.insert("success".into(), false.into());
                }
                Some(1) => {
                    attributes
                        .entry("success".into())
                        .or_insert(Value::Bool(true));
                }
                _ => {}
            }
            let source = Source::Span(Span {
                name,
                trace_id: span.trace_id,
                span_id: span.span_id,
                parent_span_id: trace
                    .and_then(|t| t.parent_span_id)
                    .map_or_else(Vec::new, |span| span.to_vec()),
                flags: span.flags,
                start_time_unix_nano: span.start_time_unix_nano,
                end_time_unix_nano: span.end_time_unix_nano,
                attributes: span.attributes,
                status: span.status.map(|mut v| {
                    v.message.clear();
                    v
                }),
                ..Default::default()
            });
            batch.push(Record::new(agent, trace, attributes, source));
        }
    }
    Ok(batch)
}
