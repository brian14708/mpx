//! Provider fields used during HTTP translation.
use crate::Result as CodecResult;
use crate::{CodecContext, json};
use mpx_model::{DiagnosticKind, Extensions, Protocol, WIRE_NAMESPACE_PREFIX};
use serde_json::{Map, Value};

/// Emit only the target namespace and report information lost in translation.
pub(crate) trait WireFields {
    fn has_wire_payload_fields(&self) -> bool;
    fn wire_fields_for(
        &self,
        target: Protocol,
        cx: &CodecContext,
        path: &str,
    ) -> CodecResult<Map<String, Value>>;
    fn response_header_wire_for(
        &self,
        target: Protocol,
        cx: &CodecContext,
        path: &str,
    ) -> CodecResult<Map<String, Value>>;
    fn merge_wire_into(
        &self,
        value: Value,
        target: Protocol,
        cx: &CodecContext,
        path: &str,
    ) -> CodecResult<Value>;
}

impl WireFields for Extensions {
    /// Returns whether any `mpx.wire.*` namespace has non-empty payload fields.
    fn has_wire_payload_fields(&self) -> bool {
        self.iter()
            .any(|(ns, fields)| ns.starts_with(WIRE_NAMESPACE_PREFIX) && !fields.is_empty())
    }

    /// Returns wire fields to emit for `target`, diagnosing any non-empty fields
    /// stored under other `mpx.wire.*` namespaces. Non-wire namespaces are ignored.
    fn wire_fields_for(
        &self,
        target: Protocol,
        cx: &CodecContext,
        path: &str,
    ) -> CodecResult<Map<String, Value>> {
        let target_ns = Self::wire_namespace(target);
        let mut matched = Map::new();
        for (namespace, fields) in self.iter() {
            let Some(origin) = namespace.strip_prefix(WIRE_NAMESPACE_PREFIX) else {
                continue;
            };
            if namespace == target_ns {
                matched.clone_from(fields);
            } else if !fields.is_empty() {
                let names = fields
                    .keys()
                    .map(|key| format!("{key:?}"))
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
    fn response_header_wire_for(
        &self,
        target: Protocol,
        cx: &CodecContext,
        path: &str,
    ) -> CodecResult<Map<String, Value>> {
        let responses_ns = Self::wire_namespace(Protocol::Responses);
        if target != Protocol::Responses
            && self
                .iter()
                .all(|(ns, _)| !ns.starts_with(WIRE_NAMESPACE_PREFIX) || ns == responses_ns)
            && let Some(fields) = self.namespace(responses_ns)
            && !fields.is_empty()
            && fields.iter().all(|(key, value)| {
                crate::openai_responses::ResponseEcho::is_metadata_field(key, value)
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
    fn merge_wire_into(
        &self,
        value: Value,
        target: Protocol,
        cx: &CodecContext,
        path: &str,
    ) -> CodecResult<Value> {
        let Value::Object(mut map) = value else {
            return Ok(value);
        };
        json::merge_missing(&mut map, self.wire_fields_for(target, cx, path)?);
        Ok(Value::Object(map))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn empty_objects_are_wire_data_even_when_the_name_matches_an_internal_marker() {
        for (source, key) in [
            (Protocol::Messages, "system"),
            (Protocol::Responses, "instructions"),
            (Protocol::GenerateContent, "output"),
            (Protocol::Responses, "future_option"),
        ] {
            let fields = Extensions::new().with_wire_field(source, key, json!({}));
            assert!(fields.has_wire_payload_fields());
            let cx = CodecContext::default();
            let native = fields.wire_fields_for(source, &cx, "extra").unwrap();
            assert_eq!(native.get(key), Some(&json!({})));
            assert!(cx.diagnostics.is_empty());
            let foreign = fields
                .wire_fields_for(Protocol::ChatCompletions, &cx, "extra")
                .unwrap();
            assert!(foreign.is_empty());
            let entries = cx.diagnostics.entries();
            assert_eq!(entries.len(), 1);
            assert!(entries[0].message.contains(key));
        }
    }

    #[test]
    fn wire_fields_for_diagnoses_foreign_wire_and_ignores_domain_extensions() {
        let ext = Extensions::new()
            .with_namespace(
                "io.opentelemetry",
                Map::from_iter([("trace_id".to_owned(), json!("abc"))]),
            )
            .with_wire_field(
                Protocol::ChatCompletions,
                "choice",
                json!({"vendor": "value"}),
            );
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
}
