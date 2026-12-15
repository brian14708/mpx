use std::collections::BTreeMap;

use mpx_graph::{Annotation, Event, Signal};
use serde::Serialize;
use serde_json::{Value, json};

pub(crate) const NAMESPACE: &str = "mpx.events";

#[serde_with::skip_serializing_none]
#[derive(Serialize)]
struct ExportEvent<'a> {
    id: &'a str,
    timestamp: String,
    duration_ms: Option<serde_json::Number>,
    trace: Option<Value>,
    source: Option<&'a str>,
    name: Option<&'a str>,
    kind: Option<Signal>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    attributes: &'a BTreeMap<String, Value>,
    annotation: Option<&'a Annotation>,
}

impl<'a> From<&'a Event> for ExportEvent<'a> {
    fn from(event: &'a Event) -> Self {
        Self {
            id: &event.id,
            timestamp: crate::v2::format_timestamp_ns(event.timestamp_ns)
                .expect("unsigned Unix nanoseconds fit within RFC 3339's year range"),
            duration_ms: event.duration_ns.map(|ns| {
                if ns.is_multiple_of(1_000_000) {
                    (ns / 1_000_000).into()
                } else {
                    #[expect(
                        clippy::cast_precision_loss,
                        reason = "sub-millisecond durations are intentionally serialized as floating-point milliseconds"
                    )]
                    serde_json::Number::from_f64(ns as f64 / 1_000_000.0).expect("finite duration")
                }
            }),
            trace: event.trace.map(|trace| {
                let mut value = json!(trace);
                if trace.flags == 0
                    && let Value::Object(fields) = &mut value
                {
                    fields.remove("flags");
                }
                value
            }),
            source: event.source.as_deref(),
            name: event.name.as_deref(),
            kind: event.signal,
            attributes: &event.attributes,
            annotation: event.annotation.as_ref(),
        }
    }
}

pub(crate) fn payload<'a>(events: impl ExactSizeIterator<Item = &'a Event>) -> Option<Vec<Value>> {
    if events.len() == 0 {
        return None;
    }
    Some(
        events
            .map(|event| json!(ExportEvent::from(event)))
            .collect(),
    )
}

// Protocol extensions group fields in objects. Only ATIF step and action JSON
// use a bare array for the reserved mpx.events namespace.
pub(crate) mod extensions {
    use mpx_model::Extensions;
    use serde::{
        Deserialize, Deserializer, Serializer,
        ser::{Error as _, SerializeMap},
    };
    use serde_json::{Map, Value};

    pub(crate) fn insert(extensions: &mut Extensions, events: Vec<Value>) {
        extensions.insert_namespace(
            super::NAMESPACE,
            Map::from_iter([("events".into(), Value::Array(events))]),
        );
    }

    pub(crate) fn serialize<S: Serializer>(
        extensions: &Extensions,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(extensions.len()))?;
        for (name, fields) in extensions.iter() {
            if name == super::NAMESPACE {
                let events = fields
                    .get("events")
                    .and_then(Value::as_array)
                    .filter(|_| fields.len() == 1)
                    .ok_or_else(|| S::Error::custom("mpx.events requires an event array"))?;
                map.serialize_entry(name, events)?;
            } else {
                map.serialize_entry(name, fields)?;
            }
        }
        map.end()
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Extensions, D::Error> {
        #[derive(Deserialize)]
        struct Wire {
            #[serde(rename = "mpx.events")]
            events: Option<Vec<Value>>,
            #[serde(flatten)]
            other: Extensions,
        }
        let Wire { events, mut other } = Wire::deserialize(deserializer)?;
        if let Some(events) = events {
            insert(&mut other, events);
        }
        Ok(other)
    }
}
