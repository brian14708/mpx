use std::{
    collections::BTreeMap,
    sync::{Arc, LazyLock},
};

use bon::Builder;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::{AdapterContext, DiagnosticKind, Protocol, Result, json};

/// Unknown wire fields retained for a lossless return to their origin protocol.
///
/// The contained fields belong to the original wire object. The owning
/// protocol is fixed at construction, so callers cannot accidentally attach a
/// field to the wrong wire format.
/// Unknown fields of wire sub-objects that the model types flatten (a Chat
/// choice, a Gemini candidate, a part's `inlineData`) are kept apart in
/// the nested map, keyed by the sub-object's wire name, so each returns to
/// the object it came from.
///
/// Encoders emit these fields only when the target protocol matches
/// [`Extra::protocol`]. Cross-protocol encoders report their removal instead.
///
/// # Example
///
/// ```
/// use mpx_protocol::{Extra, Protocol};
/// use serde_json::json;
///
/// let extra = Extra::from_fields(
///     Protocol::Responses,
///     [("vendor", json!({"trace": true}))],
/// )
/// .with_field("envelope", json!("opaque"))
/// .with_sub_object("message", [("id", json!("msg_1"))]);
///
/// assert_eq!(extra.field("vendor"), Some(&json!({"trace": true})));
/// assert_eq!(extra.sub_object("message").unwrap()["id"], "msg_1");
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(from = "ExtraWire")]
pub struct Extra {
    /// Protocol whose wire object owns these fields.
    pub(crate) protocol: Protocol,
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    data: Option<Arc<ExtraFields>>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
struct ExtraFields {
    /// Original fields outside the model types.
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    fields: Map<String, Value>,
    /// Original unknown fields of wire sub-objects, keyed by wire name.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    nested: BTreeMap<String, Map<String, Value>>,
}

#[derive(Deserialize)]
struct ExtraWire {
    protocol: Protocol,
    #[serde(flatten)]
    data: ExtraFields,
}

impl From<ExtraWire> for Extra {
    fn from(wire: ExtraWire) -> Self {
        Self::from_data(wire.protocol, wire.data)
    }
}

impl PartialEq for Extra {
    fn eq(&self, other: &Self) -> bool {
        self.protocol == other.protocol && self.data() == other.data()
    }
}

impl Eq for Extra {}

/// Two unknown-field sets with different wire owners were merged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("cannot merge {found} unknown fields into {expected} unknown fields")]
pub struct ExtraProtocolMismatch {
    /// Protocol that owns the destination bag.
    pub expected: Protocol,
    /// Protocol that owns the bag being merged.
    pub found: Protocol,
}

impl Extra {
    /// Sub-object holding a response's message-level fields.
    ///
    /// [`crate::ModelResponse::to_message`] keeps only this sub-object; the other
    /// fields of a response's unknown-field set describe the response itself.
    pub const MESSAGE: &'static str = "message";

    /// Creates an empty unknown-field set for `protocol`.
    #[must_use]
    pub const fn new(protocol: Protocol) -> Self {
        Self {
            protocol,
            data: None,
        }
    }

    /// Creates an unknown-field set from original wire fields.
    #[must_use]
    pub fn from_fields<I, K, V>(protocol: Protocol, fields: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<Value>,
    {
        Self::from_data(
            protocol,
            ExtraFields {
                fields: fields
                    .into_iter()
                    .map(|(key, value)| (key.into(), value.into()))
                    .collect(),
                nested: BTreeMap::new(),
            },
        )
    }

    fn from_data(protocol: Protocol, data: ExtraFields) -> Self {
        let data = (!data.fields.is_empty() || !data.nested.is_empty()).then(|| Arc::new(data));
        Self { protocol, data }
    }

    fn data(&self) -> &ExtraFields {
        static EMPTY: LazyLock<ExtraFields> = LazyLock::new(ExtraFields::default);
        self.data.as_deref().unwrap_or_else(|| &EMPTY)
    }

    fn data_mut(&mut self) -> &mut ExtraFields {
        Arc::make_mut(self.data.get_or_insert_with(Arc::default))
    }

    pub(crate) fn fields_mut(&mut self) -> &mut Map<String, Value> {
        &mut self.data_mut().fields
    }

    pub(crate) fn into_fields(self) -> Map<String, Value> {
        self.data
            .map_or_else(Map::new, |data| Arc::unwrap_or_clone(data).fields)
    }

    pub(crate) fn nested(&self) -> &BTreeMap<String, Map<String, Value>> {
        &self.data().nested
    }

    /// Removes the retained sub-object, keeping the distinction between missing and empty.
    pub(crate) fn remove_sub_object(&mut self, key: &str) -> Option<Map<String, Value>> {
        Arc::make_mut(self.data.as_mut()?).nested.remove(key)
    }

    /// Adds top-level fields, replacing any with the same keys.
    #[must_use]
    pub fn with_fields<I, K, V>(mut self, fields: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<Value>,
    {
        self.extend(fields);
        self
    }

    /// Adds one top-level field, replacing an existing value.
    #[must_use]
    pub fn with_field(mut self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.insert(key, value);
        self
    }

    /// Adds fields for a flattened wire sub-object.
    #[must_use]
    pub fn with_sub_object<I, K, V>(mut self, key: impl Into<String>, fields: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<Value>,
    {
        self.insert_sub_object(key, fields);
        self
    }

    /// Returns the protocol that owns these fields.
    #[must_use]
    pub const fn protocol(&self) -> Protocol {
        self.protocol
    }

    /// Returns the original top-level fields.
    #[must_use]
    pub fn fields(&self) -> &Map<String, Value> {
        &self.data().fields
    }

    /// Iterates over the original top-level fields.
    pub fn iter(&self) -> impl Iterator<Item = (&String, &Value)> {
        self.fields().iter()
    }

    /// Iterates mutably over the original top-level fields.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (&String, &mut Value)> {
        self.data
            .iter_mut()
            .flat_map(|data| Arc::make_mut(data).fields.iter_mut())
    }

    /// Returns one original top-level field.
    #[must_use]
    pub fn field(&self, key: &str) -> Option<&Value> {
        self.fields().get(key)
    }

    /// Returns mutable access to one original top-level field.
    pub fn field_mut(&mut self, key: &str) -> Option<&mut Value> {
        Arc::make_mut(self.data.as_mut()?).fields.get_mut(key)
    }

    /// Inserts an original top-level field, replacing an existing value.
    pub fn insert(&mut self, key: impl Into<String>, value: impl Into<Value>) -> Option<Value> {
        self.fields_mut().insert(key.into(), value.into())
    }

    /// Removes and returns an original top-level field.
    pub fn remove(&mut self, key: &str) -> Option<Value> {
        Arc::make_mut(self.data.as_mut()?).fields.remove(key)
    }

    /// Returns whether no unknown fields are present.
    ///
    /// Empty sub-objects carry no fields and do not count.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.fields().is_empty() && self.nested().values().all(Map::is_empty)
    }

    /// Iterates over the values of every retained field, nested ones included.
    pub fn values_mut(&mut self) -> impl Iterator<Item = &mut Value> {
        self.data.iter_mut().flat_map(|data| {
            let data = Arc::make_mut(data);
            data.fields
                .values_mut()
                .chain(data.nested.values_mut().flat_map(Map::values_mut))
        })
    }

    /// Returns the unknown fields retained for the wire sub-object `key`.
    #[must_use]
    pub fn sub_object(&self, key: &str) -> Option<&Map<String, Value>> {
        self.nested().get(key)
    }

    /// Returns mutable access to the unknown fields of wire sub-object `key`.
    pub fn sub_object_mut(&mut self, key: &str) -> Option<&mut Map<String, Value>> {
        Arc::make_mut(self.data.as_mut()?).nested.get_mut(key)
    }

    /// Returns the wire sub-object's fields, inserting an empty map if absent.
    pub fn sub_object_or_insert(&mut self, key: impl Into<String>) -> &mut Map<String, Value> {
        self.data_mut().nested.entry(key.into()).or_default()
    }

    /// Records the unknown fields of the wire sub-object `key`.
    ///
    /// An empty `fields` still records that the sub-object was present.
    pub fn insert_sub_object<I, K, V>(&mut self, key: impl Into<String>, fields: I)
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<Value>,
    {
        self.data_mut().nested.insert(
            key.into(),
            fields
                .into_iter()
                .map(|(key, value)| (key.into(), value.into()))
                .collect(),
        );
    }

    /// Removes and returns the retained fields of the wire sub-object `key`.
    pub fn take_sub_object(&mut self, key: &str) -> Map<String, Value> {
        self.remove_sub_object(key).unwrap_or_default()
    }

    /// Merges fields from the same protocol into this bag; `other`'s fields win.
    ///
    /// # Errors
    /// Returns [`ExtraProtocolMismatch`] without changing either bag when
    /// `other` belongs to another protocol.
    pub fn merge(&mut self, other: Self) -> std::result::Result<(), ExtraProtocolMismatch> {
        if self.protocol != other.protocol {
            return Err(ExtraProtocolMismatch {
                expected: self.protocol,
                found: other.protocol,
            });
        }
        self.extend_same_protocol(other);
        Ok(())
    }

    /// Merges a bag whose protocol the caller has already verified.
    pub(crate) fn extend_same_protocol(&mut self, other: Self) {
        let Some(other) = other.data else {
            return;
        };
        if self.data.is_none() {
            self.data = Some(other);
            return;
        }
        let ExtraFields { fields, nested } = Arc::unwrap_or_clone(other);
        let data = self.data_mut();
        data.fields.extend(fields);
        for (key, fields) in nested {
            data.nested.entry(key).or_default().extend(fields);
        }
    }

    /// Wraps unknown wire fields, or returns `None` when there are none.
    pub(crate) fn from_unknown(protocol: Protocol, fields: Map<String, Value>) -> Option<Self> {
        (!fields.is_empty()).then(|| {
            Self::from_data(
                protocol,
                ExtraFields {
                    fields,
                    nested: BTreeMap::new(),
                },
            )
        })
    }

    /// Returns the bag for `protocol`, creating one only when the slot is empty.
    ///
    /// A bag owned by another protocol is left intact and yields `None`.
    pub(crate) fn get_or_insert_for(
        extra: &mut Option<Self>,
        protocol: Protocol,
    ) -> Option<&mut Self> {
        match extra {
            Some(extra) if extra.protocol != protocol => None,
            Some(extra) => Some(extra),
            None => Some(extra.insert(Self::new(protocol))),
        }
    }

    /// Returns `key` from `extra` when `protocol` owns the bag.
    pub(crate) fn field_for<'a>(
        extra: Option<&'a Self>,
        protocol: Protocol,
        key: &str,
    ) -> Option<&'a Value> {
        extra
            .filter(|extra| extra.protocol == protocol)
            .and_then(|extra| extra.field(key))
    }

    /// Returns a copy of `extra`'s fields when `protocol` owns the bag, or an
    /// empty map otherwise.
    pub(crate) fn owned_fields(extra: Option<&Self>, protocol: Protocol) -> Map<String, Value> {
        extra
            .filter(|extra| extra.protocol == protocol)
            .map_or_else(Map::new, |extra| extra.fields().clone())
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
                let fields = extra.fields().keys().map(|key| format!("{key:?}"));
                let nested = extra.nested().iter().flat_map(|(object, fields)| {
                    fields.keys().map(move |key| format!("{object:?}[{key:?}]"))
                });
                let names = fields.chain(nested).collect::<Vec<_>>().join(", ");
                cx.diagnose(
                    DiagnosticKind::Dropped,
                    target,
                    path,
                    format!(
                        "Omitted unknown fields ({names}) from {source} while encoding {target}"
                    ),
                )?;
                Ok(Self::new(target))
            }
            _ => Ok(Self::new(target)),
        }
    }

    /// Copies response header fields and diagnoses any cross-protocol omission.
    pub(crate) fn response_header_for(
        extra: Option<&Self>,
        target: Protocol,
        cx: &AdapterContext,
        path: &str,
    ) -> Result<Self> {
        if extra.is_some_and(|extra| {
            extra.protocol == Protocol::Responses
                && target != extra.protocol
                && !extra.fields().is_empty()
                && extra.nested().values().all(Map::is_empty)
                && extra.iter().all(|(key, value)| {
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
            Some(extra) if extra.protocol == target => Ok(extra.fields().clone()),
            _ => Self::cloned_for(extra, target, cx, path).map(Self::into_fields),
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

impl<K, V> Extend<(K, V)> for Extra
where
    K: Into<String>,
    V: Into<Value>,
{
    fn extend<I: IntoIterator<Item = (K, V)>>(&mut self, fields: I) {
        let mut fields = fields.into_iter();
        if let Some((key, value)) = fields.next() {
            self.insert(key, value);
            self.fields_mut()
                .extend(fields.map(|(key, value)| (key.into(), value.into())));
        }
    }
}

/// A reasoning signature or encrypted reasoning payload.
///
/// The value is opaque. Its origin protocol controls whether it can be emitted
/// directly or needs to be carried in another protocol's opaque fields.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct ReasoningSeal {
    /// Protocol that created the opaque value.
    pub protocol: Protocol,
    /// Signature, `thoughtSignature`, or encrypted reasoning text.
    #[builder(into)]
    pub value: String,
    /// ID of the Responses reasoning item, when available for replay.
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
    fn empty_storage_is_lazy_and_clones_detach_when_edited() {
        let mut extra = Extra::new(Protocol::Messages);
        assert!(extra.data.is_none());
        assert_eq!(extra.remove("missing"), None);
        assert!(extra.data.is_none());
        extra.insert("vendor", 1);
        let mut edited = extra.clone();
        assert!(Arc::ptr_eq(
            extra.data.as_ref().unwrap(),
            edited.data.as_ref().unwrap()
        ));
        edited.insert("vendor", 2);
        assert_eq!(
            serde_json::to_value(&extra).unwrap(),
            serde_json::json!({
                "protocol": "messages", "fields": {"vendor": 1}
            })
        );
        assert_eq!(edited.field("vendor"), Some(&Value::from(2)));
        assert_eq!(
            serde_json::from_value::<Extra>(serde_json::to_value(&extra).unwrap()).unwrap(),
            extra
        );
    }

    #[test]
    fn dropped_nested_fields_list_names_and_skip_markers() {
        let mut extra = Extra::new(Protocol::ChatCompletions);
        extra.insert_sub_object(
            "choice",
            std::iter::once(("vendor".to_owned(), Value::String("value".to_owned()))),
        );
        extra.insert_sub_object("marker", Map::new());
        let cx = AdapterContext::default();
        let encoded = Extra::cloned_for(Some(&extra), Protocol::Messages, &cx, "extra").unwrap();
        assert!(encoded.is_empty());
        let entries = cx.diagnostics.entries();
        assert_eq!(entries.len(), 1);
        assert_eq!(
            entries[0].message,
            r#"Omitted unknown fields ("choice"["vendor"]) from chat_completions while encoding messages"#
        );
    }

    #[test]
    fn merging_different_protocols_preserves_both_sets() {
        let mut chat = Extra::from_fields(
            Protocol::ChatCompletions,
            [("chat_vendor", Value::Bool(true))],
        );
        let messages =
            Extra::from_fields(Protocol::Messages, [("messages_vendor", Value::Bool(true))]);
        assert_eq!(
            chat.merge(messages),
            Err(ExtraProtocolMismatch {
                expected: Protocol::ChatCompletions,
                found: Protocol::Messages,
            })
        );
        assert_eq!(chat.fields().len(), 1);
        assert!(chat.field("chat_vendor").is_some());
    }

    #[test]
    fn a_different_protocol_does_not_replace_the_existing_slot() {
        let mut fields = Some(Extra::from_fields(
            Protocol::ChatCompletions,
            [("vendor", Value::Bool(true))],
        ));
        assert!(Extra::get_or_insert_for(&mut fields, Protocol::Messages).is_none());
        assert_eq!(fields.unwrap().protocol(), Protocol::ChatCompletions);
    }

    #[test]
    fn serialized_fields_round_trip_exactly() {
        let mut extra = Extra::from_fields(Protocol::Responses, [("vendor", Value::Bool(true))]);
        extra.insert_sub_object(
            Extra::MESSAGE,
            [("id", Value::String("message".to_owned()))],
        );
        let value = serde_json::to_value(&extra).unwrap();
        assert_eq!(serde_json::from_value::<Extra>(value).unwrap(), extra);
    }

    #[test]
    fn fields_and_sub_objects_can_be_declared_inline() {
        let mut extra = Extra::from_fields(
            Protocol::Responses,
            [
                ("vendor", serde_json::json!(true)),
                ("phase", serde_json::json!("draft")),
            ],
        )
        .with_field("envelope", "opaque")
        .with_sub_object(Extra::MESSAGE, [("id", serde_json::json!("message"))]);
        extra.extend([("sequence", serde_json::json!(2))]);
        *extra.field_mut("phase").unwrap() = serde_json::json!("final");
        extra
            .sub_object_or_insert(Extra::MESSAGE)
            .insert("status".to_owned(), serde_json::json!("done"));

        assert_eq!(extra.field("vendor"), Some(&serde_json::json!(true)));
        assert_eq!(extra.field("envelope"), Some(&serde_json::json!("opaque")));
        assert_eq!(extra.field("sequence"), Some(&serde_json::json!(2)));
        assert_eq!(extra.sub_object(Extra::MESSAGE).unwrap()["status"], "done");
    }
}
