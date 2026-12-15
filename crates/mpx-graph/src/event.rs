use crate::{ApprovalInfo, CallMetrics, Error, Locator, Result, Timing};
use bon::Builder;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use serde_with::{As, PickFirst, Same, hex::Hex};
use std::collections::BTreeMap;

// Write fixed-width hex. Previously persisted call metadata can contain byte arrays.
type HexId = PickFirst<(Hex, Same)>;

/// Trace context attached by the host or extracted at ingress.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceContext {
    /// Trace identifier, serialized as 32 lowercase hex digits.
    #[serde(with = "As::<HexId>")]
    pub trace_id: [u8; 16],
    /// Span identifier for this event, when available.
    #[serde(default, with = "As::<Option<HexId>>")]
    pub span_id: Option<[u8; 8]>,
    /// Caller or parent span, distinct from this record.
    #[serde(default, with = "As::<Option<HexId>>")]
    pub parent_span_id: Option<[u8; 8]>,
    /// W3C trace flags.
    pub flags: u8,
}

impl TraceContext {
    /// Parse a W3C version 00 header, preserving its span as the caller.
    #[must_use]
    pub fn from_traceparent(value: &str) -> Option<Self> {
        fn decode<const N: usize>(value: &str) -> Option<[u8; N]> {
            if value.len() != N * 2
                || !value
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
            {
                return None;
            }
            let mut output = [0; N];
            for (index, byte) in output.iter_mut().enumerate() {
                *byte = u8::from_str_radix(&value[index * 2..index * 2 + 2], 16).ok()?;
            }
            Some(output)
        }

        let mut fields = value.split('-');
        if fields.next()? != "00" {
            return None;
        }
        let trace_id = decode(fields.next()?)?;
        let parent: [u8; 8] = decode(fields.next()?)?;
        let [flags] = decode(fields.next()?)?;
        if fields.next().is_some() || trace_id == [0; 16] || parent == [0; 8] {
            return None;
        }
        Some(Self {
            trace_id,
            // The header's span ID belongs to the caller.
            span_id: None,
            parent_span_id: Some(parent),
            flags,
        })
    }
}

/// Distinguishes an interval from a point observation when duration alone is ambiguous.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Signal {
    /// Observation covering a time interval.
    #[serde(alias = "span")]
    Interval,
    /// Observation at a single instant.
    #[serde(alias = "log")]
    Instant,
}

/// Typed annotations for applications that already know a captured target.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fact {
    /// One interaction containing this model call.
    TurnMembership(String),
    /// Observed inference or tool execution interval.
    Timing(Timing),
    /// Completion status of the tool.
    Success(bool),
    /// Decision for the addressed action.
    Approval(ApprovalInfo),
    /// Missing protocol usage fields.
    Usage(Box<mpx_protocol::Usage>),
    /// Gateway/transport call measurements (timing, latency, cost, retries).
    Metrics(Box<CallMetrics>),
    /// Additional application-defined evidence.
    Extension(mpx_protocol::Extensions),
}

/// A fact whose target is known by the event producer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Annotation {
    /// Captured call or reply block.
    pub target: Locator,
    /// Information supplied about the target.
    pub fact: Fact,
}

/// An observation and its attributes, scoped by its owning [`crate::MessageGraph`].
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Builder)]
pub struct Event {
    /// Stable identity for idempotent delivery.
    #[builder(into)]
    pub id: String,
    /// Unix nanoseconds when the event occurred or its interval began.
    pub timestamp_ns: u64,
    /// Elapsed time in nanoseconds, when known.
    #[serde(default)]
    pub duration_ns: Option<u64>,
    /// Distributed trace context.
    #[serde(default)]
    pub trace: Option<TraceContext>,
    /// Producer namespace, when supplied.
    #[builder(into)]
    pub source: Option<String>,
    /// Source-defined event name.
    #[builder(into)]
    pub name: Option<String>,
    /// Distinguishes a point observation from an interval with unknown duration.
    pub signal: Option<Signal>,
    /// Source-defined attributes retained without interpretation.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub attributes: BTreeMap<String, Value>,
    /// Optional fact addressed directly to captured evidence.
    pub annotation: Option<Annotation>,
}

impl Event {
    pub(crate) fn is_interval(&self) -> bool {
        self.signal
            .map_or_else(|| self.duration_ns.is_some(), |s| s == Signal::Interval)
    }

    /// Validate event identity.
    ///
    /// # Errors
    /// Returns an error for missing or oversized identifiers.
    pub const fn validate(&self) -> Result<()> {
        if self.id.is_empty() || self.id.len() > 512 {
            return Err(Error::Invalid("runtime event identity"));
        }
        Ok(())
    }

    /// Record a direct typed annotation. Address an inference by call or a tool
    /// by reply block.
    ///
    /// # Errors
    /// Returns an error if `id` is empty or oversized.
    pub fn annotation(
        id: impl Into<String>,
        timestamp_ns: u64,
        target: Locator,
        fact: Fact,
    ) -> Result<Self> {
        let event = Self::builder()
            .id(id)
            .timestamp_ns(timestamp_ns)
            .annotation(Annotation { target, fact })
            .build();
        event.validate()?;
        Ok(event)
    }
}
