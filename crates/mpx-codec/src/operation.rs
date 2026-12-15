use http::{Method, StatusCode, request::Parts};
use mpx_model::Protocol;
use percent_encoding::percent_decode_str;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json, value::RawValue};

use crate::{Endpoint, transcoder::json_response};

/// Model entries authorized for the caller of a model discovery request.
///
/// Attach this extension after filtering the catalog to the caller's access.
/// Each entry uses the `OpenAI` model object's wire format.
#[derive(Clone, Debug, Default)]
pub struct ModelCatalog(pub Vec<Value>);

/// The kind of operation recorded for an [`Endpoint`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Operation {
    /// Generate a response, including a compacted context.
    Generate,
    /// Count input tokens.
    CountTokens,
    /// List models visible to the caller.
    ListModels,
    /// Fetch a model visible to the caller.
    GetModel,
    /// Forward opaque HTTP.
    Passthrough,
}

impl Operation {
    /// Stable machine-readable operation name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Generate => "generate",
            Self::CountTokens => "count_tokens",
            Self::ListModels => "list_models",
            Self::GetModel => "get_model",
            Self::Passthrough => "passthrough",
        }
    }

    /// Whether the gateway serves this operation directly.
    #[must_use]
    pub const fn is_local(self) -> bool {
        matches!(self, Self::ListModels | Self::GetModel)
    }
}

impl Endpoint {
    pub(crate) fn detect(parts: &Parts) -> Option<Self> {
        let path = parts.uri.path();
        let models_protocol = || {
            if is_anthropic_client(parts) {
                Protocol::Messages
            } else {
                Protocol::ChatCompletions
            }
        };
        match (&parts.method, path) {
            (&Method::POST, path) if path.ends_with("/responses/input_tokens") => {
                Some(Self::count_tokens(Protocol::Responses))
            }
            (&Method::POST, "/v1/messages/count_tokens" | "/messages/count_tokens") => {
                Some(Self::count_tokens(Protocol::Messages))
            }
            (&Method::POST, path) if path.ends_with(":countTokens") => Some(Self::CountTokens {
                protocol: Protocol::GenerateContent,
                model_from_path: Some(crate::gemini::model_from_path(path, ":countTokens")?),
            }),
            (&Method::POST, path) => generation_path(path),
            (&Method::GET, "/v1beta/models" | "/v1beta/models/") => Some(Self::ListModels {
                protocol: Protocol::GenerateContent,
            }),
            (&Method::GET, path) if path.starts_with("/v1beta/models/") => Some(Self::GetModel {
                protocol: Protocol::GenerateContent,
                id: decode_id(path.strip_prefix("/v1beta/models/")?)?,
            }),
            (&Method::GET, "/v1/models" | "/models") => Some(Self::ListModels {
                protocol: models_protocol(),
            }),
            (&Method::GET, path) if path.starts_with("/v1/models/") => Some(Self::GetModel {
                protocol: models_protocol(),
                id: decode_id(path.strip_prefix("/v1/models/")?)?,
            }),
            _ => None,
        }
    }

    /// Handles local discovery using the authorized [`ModelCatalog`] in the request.
    /// Returns `None` if the operation should be dispatched upstream.
    #[must_use]
    pub fn local_response(
        &self,
        parts: &Parts,
    ) -> Option<crate::Result<http::Response<Box<RawValue>>>> {
        let catalog = parts
            .extensions
            .get::<ModelCatalog>()
            .map_or(&[][..], |catalog| catalog.0.as_slice());
        let response = match self {
            Self::ListModels { protocol } => Ok(raw_json(&model_list(*protocol, catalog))),
            Self::GetModel { protocol, id } => {
                let id = if *protocol == Protocol::GenerateContent {
                    id.strip_prefix("models/").unwrap_or(id)
                } else {
                    id
                };
                catalog
                    .iter()
                    .find(|model| model["id"] == id)
                    .map(|model| raw_json(&model_entry(*protocol, model)))
                    .ok_or_else(|| crate::Error::NotFound {
                        path: parts.uri.path().to_owned(),
                    })
            }
            _ => return None,
        };
        Some(response.map(|body| json_response(StatusCode::OK, body)))
    }
}

fn generation_path(path: &str) -> Option<Endpoint> {
    if path.ends_with("/interactions") {
        Some(Protocol::Interactions.into())
    } else if path.ends_with("/messages") {
        Some(Protocol::Messages.into())
    } else if path.ends_with("/responses/compact") {
        Some(Endpoint::ResponsesCompaction)
    } else if path.ends_with("/responses") {
        Some(Protocol::Responses.into())
    } else {
        crate::openai_chat::detect(path).or_else(|| crate::gemini::detect(path))
    }
}

/// Classifies a known path without claiming it as a translated operation.
pub(crate) fn hint(parts: &Parts) -> Option<Protocol> {
    let path = parts.uri.path();
    if path.contains("/interactions/") {
        return Some(Protocol::Interactions);
    }
    if path.starts_with("/v1/responses/") {
        return Some(Protocol::Responses);
    }
    if path.starts_with("/v1beta/models/") || path == "/v1beta/models" {
        return Some(Protocol::GenerateContent);
    }
    if path.ends_with("/messages/count_tokens") {
        return Some(Protocol::Messages);
    }
    generation_path(path).map(|endpoint| endpoint.protocol())
}

fn raw_json(value: &Value) -> Box<RawValue> {
    serde_json::value::to_raw_value(value).expect("JSON value")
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
