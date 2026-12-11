//! Reverse-DNS/URI-namespaced extensions, including `mpx.wire.<protocol>`
//! wire-fidelity bags.

use std::{collections::BTreeMap, sync::Arc};

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};

use crate::{AdapterContext, DiagnosticKind, Protocol, Result as ProtocolResult, json};

static EMPTY_EXTENSIONS: BTreeMap<String, Map<String, Value>> = BTreeMap::new();

/// Namespace prefix for protocol-owned wire-fidelity fields stored inside [`Extensions`].
pub const WIRE_NAMESPACE_PREFIX: &str = "mpx.wire.";

/// Reverse-DNS or RFC 3986 URI-namespaced extension map.
///
/// Unifies provider wire-fidelity fields (stored under `"mpx.wire.<protocol>"`,
/// for example `"mpx.wire.responses"` or `"mpx.wire.messages"`) and domain- or
/// host-owned metadata (for example `"io.opentelemetry"`, `"io.mpx.eval"`, or
/// `"com.anthropic.claude-code"`).
///
/// Encoders emit fields from `"mpx.wire.<target>"` verbatim, diagnose dropped
/// fields from other `"mpx.wire.*"` namespaces, and leave non-wire namespaces
/// untouched without diagnostics.
///
/// Wraps an `Option<Arc<...>>` so an empty `Extensions` is pointer-sized,
/// zero-allocation on [`Default`], and O(1) to clone with copy-on-write edits.
#[derive(Debug, Clone, Default)]
pub struct Extensions(Option<Arc<BTreeMap<String, Map<String, Value>>>>);

impl Serialize for Extensions {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.as_map().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Extensions {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        BTreeMap::<String, Map<String, Value>>::deserialize(deserializer).map(Self::from)
    }
}

impl PartialEq for Extensions {
    fn eq(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b) || a == b,
            _ => self.is_empty() && other.is_empty(),
        }
    }
}

impl Eq for Extensions {}

impl From<BTreeMap<String, Map<String, Value>>> for Extensions {
    fn from(mut map: BTreeMap<String, Map<String, Value>>) -> Self {
        map.retain(|_, fields| !fields.is_empty());
        if map.is_empty() {
            Self(None)
        } else {
            Self(Some(Arc::new(map)))
        }
    }
}

impl Extensions {
    /// Sub-object holding a response's message-level wire fields.
    ///
    /// [`crate::ModelResponse::to_message`] keeps only this sub-object from
    /// each `mpx.wire.*` namespace; the remaining wire fields describe the
    /// response envelope itself.
    pub(crate) const MESSAGE: &'static str = "message";

    /// Returns the canonical `"mpx.wire.<protocol>"` namespace for `protocol`.
    #[must_use]
    pub const fn wire_namespace(protocol: Protocol) -> &'static str {
        match protocol {
            Protocol::ChatCompletions => "mpx.wire.chat_completions",
            Protocol::Responses => "mpx.wire.responses",
            Protocol::Messages => "mpx.wire.messages",
            Protocol::GenerateContent => "mpx.wire.generate_content",
            Protocol::Interactions => "mpx.wire.interactions",
        }
    }

    /// Creates an empty namespaced extension map without allocating.
    #[must_use]
    pub const fn new() -> Self {
        Self(None)
    }

    /// Creates extensions populated with wire-fidelity fields for `protocol`.
    /// Returns an empty [`Extensions`] when `fields` is empty.
    #[must_use]
    pub fn from_wire(protocol: Protocol, fields: Map<String, Value>) -> Self {
        if fields.is_empty() {
            return Self::new();
        }
        let mut ext = Self::new();
        ext.insert_namespace(Self::wire_namespace(protocol), fields);
        ext
    }

    /// Creates extensions populated with wire-fidelity fields from an iterator.
    #[must_use]
    pub fn from_wire_fields<I, K, V>(protocol: Protocol, fields: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<Value>,
    {
        let map: Map<String, Value> = fields
            .into_iter()
            .map(|(key, value)| (key.into(), value.into()))
            .collect();
        Self::from_wire(protocol, map)
    }

    /// Returns whether no namespaces are present.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.as_ref().is_none_or(|map| map.is_empty())
    }

    /// Returns the number of populated namespaces.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.as_ref().map_or(0, |map| map.len())
    }

    /// Returns the underlying namespace map.
    #[must_use]
    pub fn as_map(&self) -> &BTreeMap<String, Map<String, Value>> {
        self.0.as_deref().unwrap_or(&EMPTY_EXTENSIONS)
    }

    /// Consumes this container and returns the underlying namespace map.
    #[must_use]
    pub fn into_map(self) -> BTreeMap<String, Map<String, Value>> {
        self.0.map_or_else(BTreeMap::new, Arc::unwrap_or_clone)
    }

    /// Iterates over `(namespace, data)` entries in sorted namespace order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Map<String, Value>)> {
        self.as_map()
            .iter()
            .map(|(namespace, data)| (namespace.as_str(), data))
    }

    /// Iterates mutably over every top-level value in every namespace.
    pub fn values_mut(&mut self) -> impl Iterator<Item = &mut Value> {
        self.0
            .as_mut()
            .into_iter()
            .flat_map(|arc| Arc::make_mut(arc).values_mut())
            .flat_map(Map::values_mut)
    }

    fn as_map_mut(&mut self) -> &mut BTreeMap<String, Map<String, Value>> {
        let arc = self.0.get_or_insert_with(|| Arc::new(BTreeMap::new()));
        Arc::make_mut(arc)
    }

    fn prune_empty_namespace(&mut self, namespace: &str) {
        if let Some(arc) = self.0.as_mut() {
            let map = Arc::make_mut(arc);
            if map.get(namespace).is_some_and(Map::is_empty) {
                map.remove(namespace);
            }
            if map.is_empty() {
                self.0 = None;
            }
        }
    }

    /// Inserts or replaces a whole namespace payload. Empty maps remove the namespace.
    pub fn insert_namespace(
        &mut self,
        namespace: impl Into<String>,
        data: Map<String, Value>,
    ) -> Option<Map<String, Value>> {
        let namespace = namespace.into();
        if data.is_empty() {
            return self.remove_namespace(&namespace);
        }
        self.as_map_mut().insert(namespace, data)
    }

    /// Builder-style helper to insert or replace a whole namespace payload.
    #[must_use]
    pub fn with_namespace(
        mut self,
        namespace: impl Into<String>,
        data: Map<String, Value>,
    ) -> Self {
        self.insert_namespace(namespace, data);
        self
    }

    /// Removes and returns a namespace payload.
    pub fn remove_namespace(&mut self, namespace: &str) -> Option<Map<String, Value>> {
        let map = self.0.as_mut().map(Arc::make_mut)?;
        let removed = map.remove(namespace);
        if map.is_empty() {
            self.0 = None;
        }
        removed
    }

    /// Returns the payload object for `namespace`, if present.
    #[must_use]
    pub fn namespace(&self, namespace: &str) -> Option<&Map<String, Value>> {
        self.as_map().get(namespace)
    }

    /// Returns the wire-fidelity field map for `protocol`, if present.
    #[must_use]
    pub fn wire(&self, protocol: Protocol) -> Option<&Map<String, Value>> {
        self.namespace(Self::wire_namespace(protocol))
    }

    /// Returns mutable access to the wire-fidelity field map for `protocol`.
    pub fn wire_mut(&mut self, protocol: Protocol) -> &mut Map<String, Value> {
        self.as_map_mut()
            .entry(Self::wire_namespace(protocol).to_owned())
            .or_default()
    }

    /// Returns a single wire field for `protocol`, if present.
    #[must_use]
    pub fn wire_field(&self, protocol: Protocol, key: &str) -> Option<&Value> {
        self.wire(protocol)?.get(key)
    }

    /// Inserts a single wire field for `protocol`.
    pub fn insert_wire_field(
        &mut self,
        protocol: Protocol,
        key: impl Into<String>,
        value: impl Into<Value>,
    ) -> Option<Value> {
        self.wire_mut(protocol).insert(key.into(), value.into())
    }

    /// Builder-style helper to insert a single wire field for `protocol`.
    #[must_use]
    pub fn with_wire_field(
        mut self,
        protocol: Protocol,
        key: impl Into<String>,
        value: impl Into<Value>,
    ) -> Self {
        self.insert_wire_field(protocol, key, value);
        self
    }

    /// Removes a single wire field for `protocol`, pruning the namespace if empty.
    pub fn remove_wire_field(&mut self, protocol: Protocol, key: &str) -> Option<Value> {
        let ns = Self::wire_namespace(protocol);
        let removed = self
            .0
            .as_mut()
            .and_then(|arc| Arc::make_mut(arc).get_mut(ns))
            .and_then(|map| map.remove(key));
        if removed.is_some() {
            self.prune_empty_namespace(ns);
        }
        removed
    }

    /// Retains only wire fields matching `predicate` in `protocol`'s wire namespace.
    pub(crate) fn retain_wire_fields(
        &mut self,
        protocol: Protocol,
        predicate: impl FnMut(&String, &mut Value) -> bool,
    ) {
        let ns = Self::wire_namespace(protocol);
        if let Some(map) = self
            .0
            .as_mut()
            .and_then(|arc| Arc::make_mut(arc).get_mut(ns))
        {
            map.retain(predicate);
            self.prune_empty_namespace(ns);
        }
    }

    /// Returns the nested JSON object at `key` inside `protocol`'s wire namespace.
    #[must_use]
    pub(crate) fn wire_object(&self, protocol: Protocol, key: &str) -> Option<&Map<String, Value>> {
        self.wire(protocol)?.get(key).and_then(Value::as_object)
    }

    /// Returns mutable access to a nested JSON object at `key` inside `protocol`'s wire namespace.
    pub(crate) fn wire_object_or_insert(
        &mut self,
        protocol: Protocol,
        key: impl Into<String>,
    ) -> &mut Map<String, Value> {
        let entry = self
            .wire_mut(protocol)
            .entry(key.into())
            .or_insert_with(|| Value::Object(Map::new()));
        if !entry.is_object() {
            *entry = Value::Object(Map::new());
        }
        entry.as_object_mut().expect("entry is an object")
    }

    /// Records a nested JSON object at `key` inside `protocol`'s wire namespace.
    pub(crate) fn insert_wire_object<I, K, V>(
        &mut self,
        protocol: Protocol,
        key: impl Into<String>,
        fields: I,
    ) where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<Value>,
    {
        let map = fields
            .into_iter()
            .map(|(k, v)| (k.into(), v.into()))
            .collect();
        self.wire_mut(protocol)
            .insert(key.into(), Value::Object(map));
    }

    /// Removes and returns the nested JSON object at `key` inside `protocol`'s wire namespace.
    pub(crate) fn remove_wire_object(
        &mut self,
        protocol: Protocol,
        key: &str,
    ) -> Option<Map<String, Value>> {
        if !self.wire_field(protocol, key).is_some_and(Value::is_object) {
            return None;
        }
        match self.remove_wire_field(protocol, key) {
            Some(Value::Object(object)) => Some(object),
            _ => None,
        }
    }

    /// Removes a key from the first `mpx.wire.*` namespace that contains it.
    pub(crate) fn take_any_wire_field(&mut self, key: &str) -> Option<Value> {
        let ns = self
            .as_map()
            .iter()
            .find(|(ns, fields)| ns.starts_with(WIRE_NAMESPACE_PREFIX) && fields.contains_key(key))
            .map(|(ns, _)| ns.clone())?;
        let removed = self
            .0
            .as_mut()
            .and_then(|arc| Arc::make_mut(arc).get_mut(&ns))
            .and_then(|map| map.remove(key));
        self.prune_empty_namespace(&ns);
        removed
    }

    /// Merges `other` into `self` using per-namespace top-level replacement.
    pub fn merge_from(&mut self, other: &Self) {
        if other.is_empty() {
            return;
        }
        if self.is_empty() {
            *self = other.clone();
            return;
        }
        let target = self.as_map_mut();
        for (namespace, data) in other.as_map() {
            target.insert(namespace.clone(), data.clone());
        }
    }

    /// Extends `self` with `other`, merging fields (and one level of nested objects)
    /// inside `mpx.wire.*` namespaces and replacing non-wire namespaces.
    pub(crate) fn extend_from(&mut self, other: Self) {
        if other.is_empty() {
            return;
        }
        if self.is_empty() {
            *self = other;
            return;
        }
        let target = self.as_map_mut();
        for (namespace, incoming_map) in other.into_map() {
            if namespace.starts_with(WIRE_NAMESPACE_PREFIX)
                && let Some(existing_map) = target.get_mut(&namespace)
            {
                for (key, value) in incoming_map {
                    match (existing_map.get_mut(&key), value) {
                        (Some(Value::Object(existing)), Value::Object(incoming)) => {
                            existing.extend(incoming);
                        }
                        (_, value) => {
                            existing_map.insert(key, value);
                        }
                    }
                }
            } else {
                target.insert(namespace, incoming_map);
            }
        }
    }

    /// Extracts message-level wire fields (`Self::MESSAGE` sub-object) from each
    /// `mpx.wire.*` namespace, discarding response-envelope wire fields.
    #[must_use]
    pub(crate) fn extract_wire_message(&self) -> Self {
        let mut out = BTreeMap::new();
        for (namespace, fields) in self.as_map() {
            if namespace.starts_with(WIRE_NAMESPACE_PREFIX)
                && let Some(Value::Object(message_fields)) = fields.get(Self::MESSAGE)
                && !message_fields.is_empty()
            {
                out.insert(namespace.clone(), message_fields.clone());
            }
        }
        Self::from(out)
    }

    /// Returns whether any `mpx.wire.*` namespace has non-empty payload fields.
    #[must_use]
    pub(crate) fn has_wire_payload_fields(&self) -> bool {
        self.as_map().iter().any(|(ns, fields)| {
            ns.starts_with(WIRE_NAMESPACE_PREFIX) && has_payload_fields(fields)
        })
    }

    /// Returns wire fields to emit for `target`, diagnosing any non-empty fields
    /// stored under other `mpx.wire.*` namespaces. Non-wire namespaces are ignored.
    pub(crate) fn wire_fields_for(
        &self,
        target: Protocol,
        cx: &AdapterContext,
        path: &str,
    ) -> ProtocolResult<Map<String, Value>> {
        let target_ns = Self::wire_namespace(target);
        let mut matched = Map::new();
        for (namespace, fields) in self.as_map() {
            let Some(origin) = namespace.strip_prefix(WIRE_NAMESPACE_PREFIX) else {
                continue;
            };
            if namespace == target_ns {
                matched.clone_from(fields);
            } else if has_payload_fields(fields) {
                let names = fields
                    .iter()
                    .filter(|(_, value)| !is_empty_object_marker(value))
                    .map(|(key, _)| format!("{key:?}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                let origin_label = if origin == "unknown" {
                    "unknown protocol"
                } else {
                    origin
                };
                cx.diagnose(
                    DiagnosticKind::Dropped,
                    target,
                    path,
                    format!(
                        "Omitted unknown fields ({names}) from {origin_label} while encoding {target}"
                    ),
                )?;
            }
        }
        Ok(matched)
    }

    /// Copies response header wire fields and diagnoses any cross-protocol omission.
    pub(crate) fn response_header_wire_for(
        &self,
        target: Protocol,
        cx: &AdapterContext,
        path: &str,
    ) -> ProtocolResult<Map<String, Value>> {
        let responses_ns = Self::wire_namespace(Protocol::Responses);
        if target != Protocol::Responses
            && self.as_map().iter().all(|(ns, _)| {
                !ns.starts_with(WIRE_NAMESPACE_PREFIX) || ns == responses_ns
            })
            && let Some(fields) = self.namespace(responses_ns)
            && has_payload_fields(fields)
            && fields.iter().all(|(key, value)| {
                is_empty_object_marker(value)
                    || crate::openai_responses::ResponseEcho::is_metadata_field(key, value)
            })
        {
            cx.note(
                DiagnosticKind::Dropped,
                target,
                path,
                "Responses request echo and envelope metadata were omitted",
            )?;
            return Ok(Map::new());
        }
        self.wire_fields_for(target, cx, path)
    }

    /// Merges the wire fields for `target` into `value` without overwriting modeled fields.
    pub(crate) fn merge_wire_into(
        &self,
        value: Value,
        target: Protocol,
        cx: &AdapterContext,
        path: &str,
    ) -> ProtocolResult<Value> {
        let Value::Object(mut map) = value else {
            return Ok(value);
        };
        json::merge_missing(&mut map, self.wire_fields_for(target, cx, path)?);
        Ok(Value::Object(map))
    }

    /// Returns whether `namespace` looks like a valid reverse-DNS domain or URI.
    #[must_use]
    pub fn is_valid_namespace(namespace: &str) -> bool {
        let trimmed = namespace.trim();
        if trimmed.is_empty() || trimmed != namespace || trimmed.chars().any(char::is_whitespace) {
            return false;
        }
        // Accept either an RFC 3986 scheme URI (`scheme:...`) or a reverse-DNS
        // identifier containing at least two non-empty dot-separated segments.
        if let Some((scheme, rest)) = trimmed.split_once(':') {
            return !scheme.is_empty()
                && scheme.bytes().enumerate().all(|(idx, b)| {
                    b.is_ascii_alphabetic()
                        || (idx > 0 && (b.is_ascii_digit() || matches!(b, b'+' | b'-' | b'.')))
                })
                && !rest.is_empty();
        }
        let mut segments = trimmed.split('.');
        let first = segments.next().unwrap_or_default();
        let second = segments.next().unwrap_or_default();
        !first.is_empty()
            && !second.is_empty()
            && trimmed.split('.').all(|seg| {
                !seg.is_empty()
                    && seg
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
            })
    }
}

fn is_empty_object_marker(value: &Value) -> bool {
    value.as_object().is_some_and(Map::is_empty)
}

fn has_payload_fields(fields: &Map<String, Value>) -> bool {
    fields.values().any(|value| !is_empty_object_marker(value))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn extensions_is_pointer_sized_and_replaces_top_level_namespaces() {
        assert_eq!(size_of::<Extensions>(), size_of::<usize>());
        assert!(Extensions::default().is_empty());
        let mut base = Extensions::new().with_namespace(
            "io.mpx.eval",
            Map::from_iter([
                ("score".to_owned(), json!(0.5)),
                ("keep".to_owned(), json!(1)),
            ]),
        );
        let patch = Extensions::new()
            .with_namespace(
                "io.mpx.eval",
                Map::from_iter([("score".to_owned(), json!(1.0))]),
            )
            .with_namespace(
                "io.opentelemetry",
                Map::from_iter([("trace_id".to_owned(), json!("abc"))]),
            );
        base.merge_from(&patch);
        assert_eq!(
            base.namespace("io.mpx.eval"),
            Some(&Map::from_iter([("score".to_owned(), json!(1.0))]))
        );
        assert_eq!(
            base.namespace("io.opentelemetry"),
            Some(&Map::from_iter([("trace_id".to_owned(), json!("abc"))]))
        );
        base.remove_namespace("io.mpx.eval");
        base.remove_namespace("io.opentelemetry");
        assert!(base.is_empty());
        assert_eq!(base, Extensions::default());
    }

    #[test]
    fn wire_fields_for_diagnoses_foreign_wire_and_ignores_domain_extensions() {
        let mut ext = Extensions::new()
            .with_namespace(
                "io.opentelemetry",
                Map::from_iter([("trace_id".to_owned(), json!("abc"))]),
            )
            .with_wire_field(
                Protocol::ChatCompletions,
                "choice",
                json!({"vendor": "value"}),
            );
        ext.insert_wire_object(Protocol::ChatCompletions, "marker", Map::new());
        let cx = AdapterContext::default();
        let encoded = ext
            .wire_fields_for(Protocol::Messages, &cx, "extensions")
            .unwrap();
        assert!(encoded.is_empty());
        let entries = cx.diagnostics.entries();
        assert_eq!(entries.len(), 1);
        assert_eq!(
            entries[0].message,
            r#"Omitted unknown fields ("choice") from chat_completions while encoding messages"#
        );
    }

    #[test]
    fn namespace_validation_accepts_reverse_dns_and_uris() {
        assert!(Extensions::is_valid_namespace("mpx.wire.responses"));
        assert!(Extensions::is_valid_namespace("com.anthropic.claude-code"));
        assert!(Extensions::is_valid_namespace("io.mpx.eval"));
        assert!(Extensions::is_valid_namespace("https://example.com/ns/v1"));
        assert!(Extensions::is_valid_namespace("urn:mpx:eval"));
        assert!(!Extensions::is_valid_namespace(""));
        assert!(!Extensions::is_valid_namespace("flatkey"));
        assert!(!Extensions::is_valid_namespace("io.mpx .bad"));
        assert!(!Extensions::is_valid_namespace(".leading.dot"));
    }
}
