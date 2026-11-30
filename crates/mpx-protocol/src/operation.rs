use bytes::Bytes;
use http::{Method, StatusCode, request::Parts};
use percent_encoding::percent_decode_str;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{
    Body, Endpoint, NativeRoute, Protocol, ResponseScope, ResponsesStore,
    translator::{bytes_body, json_response},
};

/// Model entries authorized for the caller of a model discovery request.
///
/// Attach this extension after filtering the catalog to the caller's access.
/// Each entry uses the `OpenAI` model object's wire format.
#[derive(Clone, Debug, Default)]
pub struct ModelCatalog(pub Vec<Value>);

/// Operation carried by a detected or explicitly configured endpoint.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Operation {
    /// Generate a model response.
    Generate,
    /// Count input tokens.
    CountTokens,
    /// Compact a Responses conversation at the native Responses endpoint.
    Compact,
    /// List models visible to the caller.
    ListModels,
    /// Fetch a model visible to the caller.
    GetModel {
        /// Model identifier.
        id: String,
    },
    /// Fetch a retained response.
    GetResponse {
        /// Response identifier.
        id: String,
    },
    /// Delete a retained response.
    DeleteResponse {
        /// Response identifier.
        id: String,
    },
    /// Forward the HTTP payload using the original or overridden route.
    Passthrough {
        /// Explicit method and path override.
        target: Option<NativeRoute>,
    },
}

impl Operation {
    pub(crate) const fn for_protocol(protocol: Protocol) -> Self {
        match protocol {
            Protocol::Passthrough => Self::Passthrough { target: None },
            _ => Self::Generate,
        }
    }

    /// Stable machine-readable operation name.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Generate => "generate",
            Self::CountTokens => "count_tokens",
            Self::Compact => "compact",
            Self::ListModels => "list_models",
            Self::GetModel { .. } => "get_model",
            Self::GetResponse { .. } => "get_response",
            Self::DeleteResponse { .. } => "delete_response",
            Self::Passthrough { .. } => "passthrough",
        }
    }

    /// Whether the gateway serves this operation directly.
    #[must_use]
    pub const fn is_local(&self) -> bool {
        matches!(
            self,
            Self::ListModels
                | Self::GetModel { .. }
                | Self::GetResponse { .. }
                | Self::DeleteResponse { .. }
        )
    }

    /// Whether the gateway forwards this operation as native HTTP, including compaction.
    #[must_use]
    pub const fn is_native(&self) -> bool {
        matches!(self, Self::Passthrough { .. } | Self::Compact)
    }

    /// Whether the operation counts input tokens.
    #[must_use]
    pub const fn is_count_tokens(&self) -> bool {
        matches!(self, Self::CountTokens)
    }

    pub(crate) fn detect_endpoint(parts: &Parts) -> crate::Result<Option<Endpoint>> {
        if let Some(endpoint) = crate::interactions::detect_resource(parts)? {
            return Ok(Some(endpoint));
        }
        Ok(Self::detect_standard_endpoint(parts))
    }

    fn detect_standard_endpoint(parts: &Parts) -> Option<Endpoint> {
        let path = parts.uri.path();
        let models_protocol = if is_anthropic_client(parts) {
            Protocol::Messages
        } else {
            Protocol::ChatCompletions
        };
        let (operation, protocol) = match (&parts.method, path) {
            (&Method::POST, "/v1/messages/count_tokens" | "/messages/count_tokens") => {
                (Self::CountTokens, Protocol::Messages)
            }
            (&Method::POST, path) if path.ends_with(":countTokens") => {
                let model = crate::gemini::model_from_path(path, ":countTokens")?;
                return Endpoint::from(Protocol::GenerateContent)
                    .with_model_from_path(model)
                    .with_operation(Self::CountTokens)
                    .ok();
            }
            (&Method::POST, "/v1/responses/compact" | "/responses/compact") => {
                (Self::Compact, Protocol::Responses)
            }
            (&Method::GET, "/v1beta/models" | "/v1beta/models/") => {
                (Self::ListModels, Protocol::GenerateContent)
            }
            (&Method::GET, path) if path.starts_with("/v1beta/models/") => (
                Self::GetModel {
                    id: decode_id(path.strip_prefix("/v1beta/models/")?)?,
                },
                Protocol::GenerateContent,
            ),
            (&Method::GET, "/v1/models" | "/models") => (Self::ListModels, models_protocol),
            (&Method::GET, path) if path.starts_with("/v1/models/") => (
                Self::GetModel {
                    id: decode_id(path.strip_prefix("/v1/models/")?)?,
                },
                models_protocol,
            ),
            (&Method::GET | &Method::DELETE, path) if path.starts_with("/v1/responses/") => {
                let id = decode_id(path.strip_prefix("/v1/responses/")?)?;
                let operation = if parts.method == Method::DELETE {
                    Self::DeleteResponse { id }
                } else {
                    Self::GetResponse { id }
                };
                (operation, Protocol::Responses)
            }
            _ => return None,
        };
        Endpoint::from(protocol).with_operation(operation).ok()
    }
}

impl Endpoint {
    /// Handles model discovery and retained Responses resource operations.
    ///
    /// Returns `None` if the operation should be dispatched upstream.
    #[must_use]
    pub fn local_response(
        &self,
        parts: &Parts,
        store: Option<&ResponsesStore>,
        translator: &crate::Translator,
    ) -> Option<crate::Result<http::Response<Body>>> {
        let protocol = self.protocol();
        let response = match self.operation() {
            Operation::ListModels => {
                let catalog = parts
                    .extensions
                    .get::<ModelCatalog>()
                    .map_or(&[][..], |catalog| catalog.0.as_slice());
                Ok(json_bytes(&model_list(protocol, catalog)))
            }
            Operation::GetModel { id } => {
                let id = if protocol == Protocol::GenerateContent {
                    id.strip_prefix("models/").unwrap_or(id)
                } else {
                    id
                };
                parts
                    .extensions
                    .get::<ModelCatalog>()
                    .and_then(|catalog| catalog.0.iter().find(|model| model["id"] == id))
                    .map(|model| json_bytes(&model_entry(protocol, model)))
                    .ok_or_else(|| not_found(parts))
            }
            Operation::GetResponse { id } => store
                .zip(parts.extensions.get::<ResponseScope>())
                .and_then(|(store, scope)| store.get(scope, id))
                .map_or_else(
                    || Err(not_found(parts)),
                    |turn| translator.responses_resource(&turn.response),
                ),
            Operation::DeleteResponse { id } => store
                .zip(parts.extensions.get::<ResponseScope>())
                .is_some_and(|(store, scope)| store.delete(scope, id))
                .then(|| json_bytes(&json!({"id":id,"object":"response","deleted":true})))
                .ok_or_else(|| not_found(parts)),
            _ => return None,
        };
        Some(response.map(|body| json_response(StatusCode::OK, bytes_body(body))))
    }
}

fn json_bytes(value: &Value) -> Bytes {
    Bytes::from(value.to_string())
}

fn not_found(parts: &Parts) -> crate::Error {
    crate::Error::NotFound {
        path: parts.uri.path().to_owned(),
    }
}

/// Returns whether a request comes from an Anthropic client.
fn is_anthropic_client(parts: &Parts) -> bool {
    parts.headers.contains_key("anthropic-version") || parts.headers.contains_key("x-api-key")
}

/// Encodes the model catalog as the client protocol's model list.
fn model_list(protocol: Protocol, catalog: &[Value]) -> Value {
    let data = catalog
        .iter()
        .map(|model| model_entry(protocol, model))
        .collect::<Vec<_>>();
    match protocol {
        Protocol::Messages => {
            let first_id = data
                .first()
                .map_or(Value::Null, |model| model["id"].clone());
            let last_id = data.last().map_or(Value::Null, |model| model["id"].clone());
            json!({"data":data,"has_more":false,"first_id":first_id,"last_id":last_id})
        }
        Protocol::GenerateContent => json!({"models":data}),
        _ => json!({"object":"list","data":data}),
    }
}

/// Encodes one `OpenAI`-shaped catalog entry in the client protocol's shape.
fn model_entry(protocol: Protocol, model: &Value) -> Value {
    let id = model["id"].as_str().unwrap_or_default();
    let display_name = model
        .get("display_name")
        .or_else(|| model.get("displayName"))
        .and_then(Value::as_str)
        .unwrap_or(id);
    match protocol {
        Protocol::Messages => {
            let created_at = model["created"]
                .as_u64()
                .map_or_else(|| "1970-01-01T00:00:00Z".to_owned(), rfc3339);
            json!({"type":"model","id":id,"display_name":display_name,"created_at":created_at})
        }
        Protocol::GenerateContent => json!({
            "name": format!("models/{id}"),
            "baseModelId": id,
            "displayName": display_name,
            "supportedGenerationMethods": ["generateContent","streamGenerateContent","countTokens"],
        }),
        _ => model.clone(),
    }
}

/// Formats Unix seconds as an RFC 3339 UTC timestamp.
fn rfc3339(seconds: u64) -> String {
    let days = seconds / 86_400;
    let rem = seconds % 86_400;
    // Civil-from-days (Howard Hinnant), valid for all dates after 1970.
    let z = days + 719_468;
    let era = z / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + u64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        rem % 3600 / 60,
        rem % 60
    )
}

pub(crate) fn decode_id(id: &str) -> Option<String> {
    (!id.is_empty()).then_some(())?;
    percent_decode_str(id)
        .decode_utf8()
        .ok()
        .map(std::borrow::Cow::into_owned)
}
