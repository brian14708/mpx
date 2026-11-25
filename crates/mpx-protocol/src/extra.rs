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
#[serde(from = "ExtraRepr")]
pub struct Extra {
    /// Protocol whose wire object owns these fields.
    pub protocol: Protocol,
    /// Original fields outside the model types.
    #[builder(default)]
    pub fields: Map<String, Value>,
    /// Original unmodeled fields of wire sub-objects, keyed by wire name.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub nested: BTreeMap<String, Map<String, Value>>,
}

impl Extra {
    pub(crate) fn take_legacy_response_id(&mut self) -> Option<String> {
        if self.protocol == Protocol::Interactions
            && let Some(Value::String(id)) = self.fields.remove("id")
            && !id.is_empty()
        {
            Some(id)
        } else {
            None
        }
    }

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
                cx.diagnose(
                    DiagnosticKind::Dropped,
                    target,
                    path,
                    format!("extension fields belong to {}", extra.protocol),
                )?;
                Ok(Self::new(target))
            }
            _ => Ok(Self::new(target)),
        }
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

/// Serialized form of [`Extra`], accepting earlier shapes.
#[derive(Deserialize)]
struct ExtraRepr {
    protocol: Protocol,
    #[serde(default)]
    fields: Map<String, Value>,
    #[serde(default)]
    nested: BTreeMap<String, Map<String, Value>>,
    /// Chat response sub-objects, before [`Extra::nested`].
    #[serde(default)]
    chat_response: Option<LegacyChatResponse>,
    /// Gemini legacy-schema marker, before [`Extra::nested`].
    #[serde(default)]
    gemini_legacy_schema: bool,
}

#[derive(Deserialize)]
struct LegacyChatResponse {
    #[serde(default)]
    message: Map<String, Value>,
    #[serde(default)]
    choice: Map<String, Value>,
}

impl From<ExtraRepr> for Extra {
    fn from(repr: ExtraRepr) -> Self {
        let mut extra = Self {
            protocol: repr.protocol,
            fields: repr.fields,
            nested: repr.nested,
        };
        if let Some(chat) = repr.chat_response {
            crate::openai_chat::insert_response_sub_objects(&mut extra, chat.message, chat.choice);
        }
        if repr.gemini_legacy_schema {
            crate::gemini::mark_legacy_schema(&mut extra);
        }
        extra
    }
}

/// A reasoning signature or encrypted reasoning payload.
///
/// The value is opaque. Its origin protocol controls whether it can be emitted
/// directly or must be sealed into a tool-call identifier.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct ReasoningSeal {
    /// Protocol that created the opaque value.
    pub protocol: Protocol,
    /// Signature, `thoughtSignature`, or encrypted reasoning text.
    #[builder(into)]
    pub value: String,
}

impl ReasoningSeal {
    /// Creates an opaque seal for `protocol`.
    pub fn new(protocol: Protocol, value: impl Into<String>) -> Self {
        Self {
            protocol,
            value: value.into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::Extra;

    #[test]
    fn earlier_gemini_schema_marker_deserializes_as_a_sub_object() {
        let extra: Extra = serde_json::from_value(json!({
            "protocol":"generate_content","fields":{},"gemini_legacy_schema":true
        }))
        .unwrap();
        let mut expected = Extra::new(crate::Protocol::GenerateContent);
        crate::gemini::mark_legacy_schema(&mut expected);
        assert_eq!(extra, expected);
        assert!(extra.is_empty());
        let value = serde_json::to_value(&extra).unwrap();
        assert_eq!(serde_json::from_value::<Extra>(value).unwrap(), extra);
    }
}
