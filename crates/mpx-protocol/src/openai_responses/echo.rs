use std::{
    fmt,
    sync::{Arc, LazyLock},
};

use serde_json::{Map, Value, value::RawValue};

type Fields = Map<String, Value>;
type ParseEcho = LazyLock<Fields, Box<dyn FnOnce() -> Fields + Send + Sync>>;

#[derive(Clone)]
enum Source {
    Request(Arc<ParseEcho>),
    Fields(Arc<Fields>),
}

#[derive(Clone)]
pub(crate) struct ResponseEcho(Source);

impl fmt::Debug for ResponseEcho {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ResponseEcho")
            .finish_non_exhaustive()
    }
}

impl ResponseEcho {
    pub(crate) fn from_fields(mut fields: Fields) -> Self {
        fields.retain(|key, _| ECHOED.contains(&key.as_str()));
        Self(Source::Fields(Arc::new(fields)))
    }

    pub(crate) fn from_request(body: Arc<Box<RawValue>>) -> Self {
        Self(Source::Request(Arc::new(LazyLock::new(Box::new(
            move || {
                serde_json::from_str::<EchoedFields>(body.get())
                    .map(|echoed| echoed.0)
                    .unwrap_or_default()
            },
        )))))
    }

    /// Whether this response field is request echo or envelope metadata.
    pub(crate) fn is_metadata_field(key: &str, value: &Value) -> bool {
        ECHOED.contains(&key)
            || match key {
                "object" => value == "response",
                "created_at" | "completed_at" => value.is_number() || value.is_null(),
                "error" | "incomplete_details" => value.is_null(),
                "background"
                | "frequency_penalty"
                | "presence_penalty"
                | "max_tool_calls"
                | "prompt_cache_key"
                | "prompt_cache_retention"
                | "top_logprobs" => true,
                _ => false,
            }
    }

    pub(crate) fn fields(&self) -> Fields {
        match &self.0 {
            Source::Request(request) => LazyLock::force(request).clone(),
            Source::Fields(fields) => fields.as_ref().clone(),
        }
    }
}

/// Model request fields a Responses object echoes.
const ECHOED: [&str; 14] = [
    "model",
    "instructions",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "reasoning",
    "text",
    "temperature",
    "top_p",
    "max_output_tokens",
    "previous_response_id",
    "store",
    "metadata",
    "truncation",
];

/// The [`ECHOED`] fields of a JSON object, parsed without materializing the rest.
struct EchoedFields(Map<String, Value>);

impl<'de> serde::Deserialize<'de> for EchoedFields {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;

        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = EchoedFields;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON object")
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut access: A,
            ) -> Result<Self::Value, A::Error> {
                let mut fields = Map::new();
                while let Some(key) = access.next_key::<String>()? {
                    if ECHOED.contains(&key.as_str()) {
                        fields.insert(key, access.next_value()?);
                    } else {
                        access.next_value::<serde::de::IgnoredAny>()?;
                    }
                }
                Ok(EchoedFields(fields))
            }
        }

        deserializer.deserialize_map(Visitor)
    }
}
