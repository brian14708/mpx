use std::collections::BTreeMap;

use bon::Builder;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::{AdapterContext, DiagnosticKind, Protocol, Result, json};

/// Unmodeled fields retained for a lossless return to their origin protocol.
///
/// [`Extra::fields`] belong to the original wire object.
/// Unmodeled fields of wire sub-objects that the model types flatten (a Chat
/// choice, a Gemini candidate, a part's `inlineData`) are kept apart in
/// [`Extra::nested`], keyed by the sub-object's wire name, so each returns to
/// the object it came from. An adapter may also record an empty sub-object as a
/// marker that a particular wire shape was used.
///
/// Encoders emit these fields only when the target protocol matches
/// [`Extra::protocol`]. Cross-protocol encoders report their removal instead.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct Extra {
    /// Protocol whose wire object owns these fields.
    pub protocol: Protocol,
    /// Original fields outside the model types.
    #[builder(default)]
    #[serde(default)]
    pub fields: Map<String, Value>,
    /// Original unmodeled fields of wire sub-objects, keyed by wire name.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub nested: BTreeMap<String, Map<String, Value>>,
}

impl Extra {
    /// Sub-object holding a response's message-level fields.
    ///
    /// [`crate::ModelResponse::to_message`] keeps only this sub-object; the other
    /// fields of a response's extension bag describe the response itself.
    pub const MESSAGE: &'static str = "message";

    /// Creates an extension bag for `protocol`.
    #[must_use]
    pub fn new(protocol: Protocol) -> Self {
        Self::with_fields(protocol, Map::new())
    }

    /// Creates an extension bag from original wire fields.
    #[must_use]
    pub const fn with_fields(protocol: Protocol, fields: Map<String, Value>) -> Self {
        Self {
            protocol,
            fields,
            nested: BTreeMap::new(),
        }
    }

    /// Returns whether no unmodeled fields are present.
    ///
    /// Empty sub-objects carry no fields and do not count.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.fields.is_empty() && self.nested.values().all(Map::is_empty)
    }

    /// Iterates over the values of every retained field, nested ones included.
    pub fn values_mut(&mut self) -> impl Iterator<Item = &mut Value> {
        self.fields
            .values_mut()
            .chain(self.nested.values_mut().flat_map(Map::values_mut))
    }

    /// Returns the retained fields of the wire sub-object `key`.
    #[must_use]
    pub fn sub_object(&self, key: &str) -> Option<&Map<String, Value>> {
        self.nested.get(key)
    }

    /// Records the unmodeled fields of the wire sub-object `key`.
    ///
    /// An empty `fields` still records that the sub-object was present.
    pub fn insert_sub_object(&mut self, key: impl Into<String>, fields: Map<String, Value>) {
        self.nested.insert(key.into(), fields);
    }

    /// Removes and returns the retained fields of the wire sub-object `key`.
    pub fn take_sub_object(&mut self, key: &str) -> Map<String, Value> {
        self.nested.remove(key).unwrap_or_default()
    }

    /// Whether `protocol` owns `extra` and recorded the wire-shape `marker`.
    pub(crate) fn has_marker(extra: Option<&Self>, protocol: Protocol, marker: &str) -> bool {
        extra.is_some_and(|extra| extra.protocol == protocol && extra.nested.contains_key(marker))
    }

    /// Records that the wire object used the shape `marker` names.
    ///
    /// Markers are empty sub-objects, so they never reach the wire, do not make
    /// a bag non-empty, and are ignored by other protocols.
    pub(crate) fn mark(extra: &mut Option<Self>, protocol: Protocol, marker: &str) {
        Self::get_or_insert_for(extra, protocol)
            .nested
            .entry(marker.to_owned())
            .or_default();
    }

    /// Merges `other` into this bag; `other`'s fields win.
    pub fn extend(&mut self, other: Self) {
        self.fields.extend(other.fields);
        for (key, fields) in other.nested {
            self.nested.entry(key).or_default().extend(fields);
        }
    }

    /// Wraps unmodeled wire fields, or returns `None` when there are none.
    pub(crate) fn from_unknown(protocol: Protocol, fields: Map<String, Value>) -> Option<Self> {
        (!fields.is_empty()).then(|| Self::with_fields(protocol, fields))
    }

    pub(crate) fn get_or_insert_for(extra: &mut Option<Self>, protocol: Protocol) -> &mut Self {
        if extra
            .as_ref()
            .is_some_and(|extra| extra.protocol != protocol)
        {
            return extra.insert(Self::new(protocol));
        }
        extra.get_or_insert_with(|| Self::new(protocol))
    }

    /// Returns `key` from `extra` when `protocol` owns the bag.
    pub(crate) fn field_for<'a>(
        extra: Option<&'a Self>,
        protocol: Protocol,
        key: &str,
    ) -> Option<&'a Value> {
        extra
            .filter(|extra| extra.protocol == protocol)
            .and_then(|extra| extra.fields.get(key))
    }

    /// Returns a copy of `extra`'s fields when `protocol` owns the bag, or an
    /// empty map otherwise.
    pub(crate) fn owned_fields(extra: Option<&Self>, protocol: Protocol) -> Map<String, Value> {
        extra
            .filter(|extra| extra.protocol == protocol)
            .map_or_else(Map::new, |extra| extra.fields.clone())
    }

    /// Returns a copy of what `extra` may emit into `target`'s wire objects.
    ///
    /// A non-empty bag owned by another protocol is dropped with a diagnostic
    /// and an empty bag is returned.
    pub(crate) fn cloned_for(
        extra: Option<&Self>,
        target: Protocol,
        cx: &AdapterContext,
        path: &str,
    ) -> Result<Self> {
        match extra {
            Some(extra) if extra.protocol == target => Ok(extra.clone()),
            Some(extra) if !extra.is_empty() => {
                let source = extra.protocol;
                let fields = extra.fields.keys().map(|key| format!("{key:?}"));
                let nested = extra.nested.iter().flat_map(|(object, fields)| {
                    fields.keys().map(move |key| format!("{object:?}[{key:?}]"))
                });
                let names = fields.chain(nested).collect::<Vec<_>>().join(", ");
                cx.diagnose(
                    DiagnosticKind::Dropped,
                    target,
                    path,
                    format!(
                        "Omitted extension fields ({names}) from {source} while encoding {target}"
                    ),
                )?;
                Ok(Self::new(target))
            }
            _ => Ok(Self::new(target)),
        }
    }

    /// Copies response header extensions and diagnoses any cross-protocol omission.
    pub(crate) fn response_header_for(
        extra: Option<&Self>,
        target: Protocol,
        cx: &AdapterContext,
        path: &str,
    ) -> Result<Self> {
        if extra.is_some_and(|extra| {
            extra.protocol == Protocol::Responses
                && target != extra.protocol
                && !extra.fields.is_empty()
                && extra.nested.values().all(Map::is_empty)
                && extra.fields.iter().all(|(key, value)| {
                    crate::openai_responses::ResponseEcho::is_metadata_field(key, value)
                })
        }) {
            cx.note(
                DiagnosticKind::Dropped,
                target,
                path,
                "Responses request echo and envelope metadata were omitted",
            )?;
            return Ok(Self::new(target));
        }
        Self::cloned_for(extra, target, cx, path)
    }

    /// Returns the top-level fields `extra` may emit into `target`'s wire
    /// object.
    ///
    /// Non-empty fields owned by another protocol are dropped with a
    /// diagnostic.
    pub(crate) fn fields_for(
        extra: Option<&Self>,
        target: Protocol,
        cx: &AdapterContext,
        path: &str,
    ) -> Result<Map<String, Value>> {
        match extra {
            Some(extra) if extra.protocol == target => Ok(extra.fields.clone()),
            _ => Self::cloned_for(extra, target, cx, path).map(|extra| extra.fields),
        }
    }

    /// Merges the fields `extra` may emit into `target` into a wire object,
    /// without overwriting modeled fields.
    pub(crate) fn merge_into(
        value: Value,
        extra: Option<&Self>,
        target: Protocol,
        cx: &AdapterContext,
        path: &str,
    ) -> Result<Value> {
        let Value::Object(mut map) = value else {
            return Ok(value);
        };
        json::merge_missing(&mut map, Self::fields_for(extra, target, cx, path)?);
        Ok(Value::Object(map))
    }
}

/// A reasoning signature or encrypted reasoning payload.
///
/// The value is opaque. Its origin protocol controls whether it can be emitted
/// directly or needs to be carried in another protocol's opaque fields.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct ReasoningSeal {
    /// Protocol that created the opaque value.
    pub protocol: Protocol,
    /// Signature, `thoughtSignature`, or encrypted reasoning text.
    #[builder(into)]
    pub value: String,
    /// ID of the Responses reasoning item, when available for replay.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub item_id: Option<String>,
}

impl ReasoningSeal {
    /// Creates an opaque seal for `protocol`.
    pub fn new(protocol: Protocol, value: impl Into<String>) -> Self {
        Self {
            protocol,
            value: value.into(),
            item_id: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dropped_nested_extensions_list_field_names_and_skip_markers() {
        let mut extra = Extra::new(Protocol::ChatCompletions);
        extra.insert_sub_object(
            "choice",
            std::iter::once(("vendor".to_owned(), Value::String("value".to_owned()))).collect(),
        );
        extra.insert_sub_object("marker", Map::new());
        let cx = AdapterContext::default();
        let encoded = Extra::cloned_for(Some(&extra), Protocol::Messages, &cx, "extra").unwrap();
        assert!(encoded.is_empty());
        let entries = cx.diagnostics.entries();
        assert_eq!(entries.len(), 1);
        assert_eq!(
            entries[0].message,
            r#"Omitted extension fields ("choice"["vendor"]) from chat_completions while encoding messages"#
        );
    }
}
