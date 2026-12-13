//! Reverse-DNS/URI-namespaced extensions, including `mpx.wire.<protocol>`
//! wire-fidelity bags.

use std::{borrow::Cow, collections::BTreeMap, sync::Arc};

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};

use crate::{CodecContext, DiagnosticKind, Protocol, Result as ProtocolResult, json};

type Entry = (Cow<'static, str>, Map<String, Value>);

/// Namespace prefix for protocol-owned wire-fidelity fields stored inside [`Extensions`].
pub const WIRE_NAMESPACE_PREFIX: &str = "mpx.wire.";

/// Reverse-DNS or RFC 3986 URI-namespaced extension map.
///
/// Unifies provider wire-fidelity fields (stored under `"mpx.wire.<protocol>"`,
/// for example `"mpx.wire.responses"` or `"mpx.wire.messages"`) and domain- or
/// host-owned metadata (for example `"io.opentelemetry"`, `"mpx.eval"`, or
/// `"com.anthropic.claude-code"`).
///
/// Encoders emit fields from `"mpx.wire.<target>"` verbatim, diagnose dropped
/// fields from other `"mpx.wire.*"` namespaces, and leave non-wire namespaces
/// untouched without diagnostics.
///
/// Wraps an `Option<Arc<[(Cow<'static, str>, Map<String, Value>)]>>` kept sorted
/// by namespace so empty extensions collapse to `None` (same size as `Arc<[_]>`
/// via niche optimization), [`Default`] allocates nothing, clones are O(1), and
/// populated extensions live in a single contiguous heap allocation.
#[derive(Debug, Clone, Default)]
pub struct Extensions(Option<Arc<[Entry]>>);

impl Serialize for Extensions {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_map(self.iter())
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
    fn from(map: BTreeMap<String, Map<String, Value>>) -> Self {
        let entries: Vec<Entry> = map
            .into_iter()
            .filter(|(_, fields)| !fields.is_empty())
            .map(|(ns, fields)| (intern_namespace(ns), fields))
            .collect();
        Self::from_entries(entries)
    }
}

fn intern_namespace(ns: String) -> Cow<'static, str> {
    match ns.as_str() {
        "mpx.wire.chat_completions" => Cow::Borrowed("mpx.wire.chat_completions"),
        "mpx.wire.responses" => Cow::Borrowed("mpx.wire.responses"),
        "mpx.wire.messages" => Cow::Borrowed("mpx.wire.messages"),
        "mpx.wire.generate_content" => Cow::Borrowed("mpx.wire.generate_content"),
        "mpx.wire.interactions" => Cow::Borrowed("mpx.wire.interactions"),
        _ => Cow::Owned(ns),
    }
}

fn find_index(entries: &[Entry], namespace: &str) -> Result<usize, usize> {
    entries.binary_search_by(|(ns, _)| ns.as_ref().cmp(namespace))
}

fn make_slice_mut(arc: &mut Arc<[Entry]>) -> &mut [Entry] {
    if Arc::get_mut(arc).is_none() {
        *arc = Arc::from(arc.to_vec());
    }
    Arc::get_mut(arc).expect("unique Arc after clone")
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

    fn from_entries(entries: Vec<Entry>) -> Self {
        if entries.is_empty() {
            Self(None)
        } else {
            Self(Some(Arc::from(entries)))
        }
    }

    fn take_entries(&mut self) -> Vec<Entry> {
        let Some(mut arc) = self.0.take() else {
            return Vec::new();
        };
        if let Some(slice) = Arc::get_mut(&mut arc) {
            slice
                .iter_mut()
                .map(|(ns, map)| (std::mem::take(ns), std::mem::take(map)))
                .collect()
        } else {
            arc.to_vec()
        }
    }

    /// Creates extensions populated with wire-fidelity fields for `protocol`.
    /// Returns an empty [`Extensions`] when `fields` is empty.
    #[must_use]
    pub fn from_wire(protocol: Protocol, fields: Map<String, Value>) -> Self {
        if fields.is_empty() {
            return Self::new();
        }
        Self(Some(Arc::from([(
            Cow::Borrowed(Self::wire_namespace(protocol)),
            fields,
        )])))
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
        self.0.as_ref().is_none_or(|entries| entries.is_empty())
    }

    /// Returns the number of populated namespaces.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.as_ref().map_or(0, |entries| entries.len())
    }

    fn as_slice(&self) -> &[Entry] {
        self.0.as_deref().unwrap_or(&[])
    }

    /// Iterates over `(namespace, data)` entries in sorted namespace order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Map<String, Value>)> {
        self.as_slice()
            .iter()
            .map(|(namespace, data)| (namespace.as_ref(), data))
    }

    /// Iterates mutably over every top-level value in every namespace.
    pub fn values_mut(&mut self) -> impl Iterator<Item = &mut Value> {
        self.0
            .as_mut()
            .into_iter()
            .flat_map(|arc| make_slice_mut(arc).iter_mut())
            .flat_map(|(_, map)| map.values_mut())
    }

    fn entry_or_insert(&mut self, namespace: Cow<'static, str>) -> &mut Map<String, Value> {
        if let Some(arc) = self.0.as_mut()
            && let Ok(idx) = find_index(arc, &namespace)
        {
            return &mut make_slice_mut(arc)[idx].1;
        }
        let idx = if self.0.is_none() {
            self.0 = Some(Arc::from([(namespace, Map::new())]));
            0
        } else {
            let mut entries = self.take_entries();
            let idx = match find_index(&entries, &namespace) {
                Ok(idx) => idx,
                Err(idx) => {
                    entries.insert(idx, (namespace, Map::new()));
                    idx
                }
            };
            self.0 = Some(Arc::from(entries));
            idx
        };
        let arc = self.0.as_mut().expect("just inserted");
        &mut Arc::get_mut(arc).expect("unique after insert")[idx].1
    }

    fn remove_at(&mut self, idx: usize) -> Map<String, Value> {
        let mut entries = self.take_entries();
        let (_, removed) = entries.remove(idx);
        *self = Self::from_entries(entries);
        removed
    }

    /// Inserts or replaces a whole namespace payload. Empty maps remove the namespace.
    pub fn insert_namespace(
        &mut self,
        namespace: impl Into<Cow<'static, str>>,
        data: Map<String, Value>,
    ) -> Option<Map<String, Value>> {
        let namespace = namespace.into();
        if data.is_empty() {
            return self.remove_namespace(&namespace);
        }
        if let Some(arc) = self.0.as_mut()
            && let Ok(idx) = find_index(arc, &namespace)
        {
            return Some(std::mem::replace(&mut make_slice_mut(arc)[idx].1, data));
        }
        if self.0.is_none() {
            self.0 = Some(Arc::from([(namespace, data)]));
            return None;
        }
        let mut entries = self.take_entries();
        let replaced = match find_index(&entries, &namespace) {
            Ok(idx) => Some(std::mem::replace(&mut entries[idx].1, data)),
            Err(idx) => {
                entries.insert(idx, (namespace, data));
                None
            }
        };
        *self = Self::from_entries(entries);
        replaced
    }

    /// Builder-style helper to insert or replace a whole namespace payload.
    #[must_use]
    pub fn with_namespace(
        mut self,
        namespace: impl Into<Cow<'static, str>>,
        data: Map<String, Value>,
    ) -> Self {
        self.insert_namespace(namespace, data);
        self
    }

    /// Removes and returns a namespace payload.
    pub fn remove_namespace(&mut self, namespace: &str) -> Option<Map<String, Value>> {
        let idx = find_index(self.as_slice(), namespace).ok()?;
        Some(self.remove_at(idx))
    }

    /// Returns the payload object for `namespace`, if present.
    #[must_use]
    pub fn namespace(&self, namespace: &str) -> Option<&Map<String, Value>> {
        let entries = self.as_slice();
        let idx = find_index(entries, namespace).ok()?;
        Some(&entries[idx].1)
    }

    /// Returns the wire-fidelity field map for `protocol`, if present.
    #[must_use]
    pub fn wire(&self, protocol: Protocol) -> Option<&Map<String, Value>> {
        self.namespace(Self::wire_namespace(protocol))
    }

    /// Returns mutable access to the wire-fidelity field map for `protocol`.
    pub fn wire_mut(&mut self, protocol: Protocol) -> &mut Map<String, Value> {
        self.entry_or_insert(Cow::Borrowed(Self::wire_namespace(protocol)))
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
        let idx = find_index(self.as_slice(), ns).ok()?;
        let (removed, empty) = {
            let slice = make_slice_mut(self.0.as_mut()?);
            let removed = slice[idx].1.remove(key)?;
            (removed, slice[idx].1.is_empty())
        };
        if empty {
            self.remove_at(idx);
        }
        Some(removed)
    }

    /// Retains only wire fields matching `predicate` in `protocol`'s wire namespace.
    pub(crate) fn retain_wire_fields(
        &mut self,
        protocol: Protocol,
        predicate: impl FnMut(&String, &mut Value) -> bool,
    ) {
        let ns = Self::wire_namespace(protocol);
        let Ok(idx) = find_index(self.as_slice(), ns) else {
            return;
        };
        let empty = {
            let Some(arc) = self.0.as_mut() else {
                return;
            };
            let slice = make_slice_mut(arc);
            slice[idx].1.retain(predicate);
            slice[idx].1.is_empty()
        };
        if empty {
            self.remove_at(idx);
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
        let idx = self.as_slice().iter().position(|(ns, fields)| {
            ns.starts_with(WIRE_NAMESPACE_PREFIX) && fields.contains_key(key)
        })?;
        let (removed, empty) = {
            let slice = make_slice_mut(self.0.as_mut()?);
            let removed = slice[idx].1.remove(key)?;
            (removed, slice[idx].1.is_empty())
        };
        if empty {
            self.remove_at(idx);
        }
        Some(removed)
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
        let mut entries = self.take_entries();
        for (namespace, data) in other.as_slice() {
            match find_index(&entries, namespace) {
                Ok(idx) => entries[idx].1.clone_from(data),
                Err(idx) => entries.insert(idx, (namespace.clone(), data.clone())),
            }
        }
        *self = Self::from_entries(entries);
    }

    /// Extends `self` with `other`, merging fields (and one level of nested objects)
    /// inside `mpx.wire.*` namespaces and replacing non-wire namespaces.
    pub(crate) fn extend_from(&mut self, mut other: Self) {
        if other.is_empty() {
            return;
        }
        if self.is_empty() {
            *self = other;
            return;
        }
        let mut entries = self.take_entries();
        for (namespace, incoming_map) in other.take_entries() {
            match find_index(&entries, &namespace) {
                Ok(idx) if namespace.starts_with(WIRE_NAMESPACE_PREFIX) => {
                    let existing_map = &mut entries[idx].1;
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
                }
                Ok(idx) => {
                    entries[idx].1 = incoming_map;
                }
                Err(idx) => {
                    entries.insert(idx, (namespace, incoming_map));
                }
            }
        }
        *self = Self::from_entries(entries);
    }

    /// Extracts message-level wire fields (`Self::MESSAGE` sub-object) from each
    /// `mpx.wire.*` namespace, discarding response-envelope wire fields.
    #[must_use]
    pub(crate) fn extract_wire_message(&self) -> Self {
        let entries: Vec<Entry> = self
            .as_slice()
            .iter()
            .filter_map(|(namespace, fields)| {
                if namespace.starts_with(WIRE_NAMESPACE_PREFIX)
                    && let Some(Value::Object(message_fields)) = fields.get(Self::MESSAGE)
                    && !message_fields.is_empty()
                {
                    Some((namespace.clone(), message_fields.clone()))
                } else {
                    None
                }
            })
            .collect();
        Self::from_entries(entries)
    }

    /// Returns whether any `mpx.wire.*` namespace has non-empty payload fields.
    #[must_use]
    pub(crate) fn has_wire_payload_fields(&self) -> bool {
        self.as_slice()
            .iter()
            .any(|(ns, fields)| ns.starts_with(WIRE_NAMESPACE_PREFIX) && has_payload_fields(fields))
    }

    /// Returns wire fields to emit for `target`, diagnosing any non-empty fields
    /// stored under other `mpx.wire.*` namespaces. Non-wire namespaces are ignored.
    pub(crate) fn wire_fields_for(
        &self,
        target: Protocol,
        cx: &CodecContext,
        path: &str,
    ) -> ProtocolResult<Map<String, Value>> {
        let target_ns = Self::wire_namespace(target);
        let mut matched = Map::new();
        for (namespace, fields) in self.as_slice() {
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
        cx: &CodecContext,
        path: &str,
    ) -> ProtocolResult<Map<String, Value>> {
        let responses_ns = Self::wire_namespace(Protocol::Responses);
        if target != Protocol::Responses
            && self
                .as_slice()
                .iter()
                .all(|(ns, _)| !ns.starts_with(WIRE_NAMESPACE_PREFIX) || ns == responses_ns)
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
        cx: &CodecContext,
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
    fn extensions_collapses_empty_slice_niche_and_replaces_top_level_namespaces() {
        assert_eq!(size_of::<Extensions>(), size_of::<Arc<[Entry]>>());
        assert!(Extensions::default().is_empty());
        let mut base = Extensions::new().with_namespace(
            "mpx.eval",
            Map::from_iter([
                ("score".to_owned(), json!(0.5)),
                ("keep".to_owned(), json!(1)),
            ]),
        );
        let patch = Extensions::new()
            .with_namespace(
                "mpx.eval",
                Map::from_iter([("score".to_owned(), json!(1.0))]),
            )
            .with_namespace(
                "io.opentelemetry",
                Map::from_iter([("trace_id".to_owned(), json!("abc"))]),
            );
        base.merge_from(&patch);
        assert_eq!(
            base.namespace("mpx.eval"),
            Some(&Map::from_iter([("score".to_owned(), json!(1.0))]))
        );
        assert_eq!(
            base.namespace("io.opentelemetry"),
            Some(&Map::from_iter([("trace_id".to_owned(), json!("abc"))]))
        );
        base.remove_namespace("mpx.eval");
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
        let cx = CodecContext::default();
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
        assert!(Extensions::is_valid_namespace("mpx.eval"));
        assert!(Extensions::is_valid_namespace("https://example.com/ns/v1"));
        assert!(Extensions::is_valid_namespace("urn:mpx:eval"));
        assert!(!Extensions::is_valid_namespace(""));
        assert!(!Extensions::is_valid_namespace("flatkey"));
        assert!(!Extensions::is_valid_namespace("mpx .bad"));
        assert!(!Extensions::is_valid_namespace(".leading.dot"));
    }
}
