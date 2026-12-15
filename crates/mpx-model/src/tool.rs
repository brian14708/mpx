//! Tool declarations and selection policies.

use std::{
    ops::{Deref, DerefMut},
    sync::Arc,
};

use bon::Builder;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use strum::IntoStaticStr;

use crate::{Extensions, Protocol, ToolExecutor};

/// An ordered collection of tool declarations, serialized as a JSON array.
///
/// Requests in a conversation often repeat large schemas. Cloning a catalog
/// shares those schemas until one of the copies is edited.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ToolCatalog(Arc<Vec<Tool>>);

impl From<Vec<Tool>> for ToolCatalog {
    fn from(tools: Vec<Tool>) -> Self {
        Self(Arc::new(tools))
    }
}

impl<const N: usize> From<[Tool; N]> for ToolCatalog {
    fn from(tools: [Tool; N]) -> Self {
        Vec::from(tools).into()
    }
}

impl FromIterator<Tool> for ToolCatalog {
    fn from_iter<I: IntoIterator<Item = Tool>>(iter: I) -> Self {
        Vec::from_iter(iter).into()
    }
}

impl Deref for ToolCatalog {
    type Target = Vec<Tool>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for ToolCatalog {
    fn deref_mut(&mut self) -> &mut Self::Target {
        Arc::make_mut(&mut self.0)
    }
}

impl IntoIterator for ToolCatalog {
    type Item = Tool;
    type IntoIter = std::vec::IntoIter<Tool>;

    fn into_iter(self) -> Self::IntoIter {
        Arc::unwrap_or_clone(self.0).into_iter()
    }
}

impl<'a> IntoIterator for &'a ToolCatalog {
    type Item = &'a Tool;
    type IntoIter = std::slice::Iter<'a, Tool>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a> IntoIterator for &'a mut ToolCatalog {
    type Item = &'a mut Tool;
    type IntoIter = std::slice::IterMut<'a, Tool>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

/// Optional MCP-aligned metadata for a tool declaration.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct ToolMetadata {
    /// Human-readable display title (MCP `Tool.title`).
    #[builder(into)]
    pub title: Option<String>,
    /// Optional JSON Schema describing structured tool output (MCP `Tool.outputSchema`).
    pub output_schema: Option<Value>,
    /// MCP tool behavior hints (such as `read_only_hint`, `destructive_hint`, `idempotent_hint`).
    pub annotations: Option<Value>,
    /// Default execution plane for calls to this tool.
    pub executor: Option<ToolExecutor>,
    /// Originating MCP server name when exposed through MCP.
    #[builder(into)]
    pub mcp_server: Option<String>,
    /// Optional canonical resource identifier (for example an ARD URN `"urn:air:..."`).
    #[builder(into)]
    pub identifier: Option<String>,
}

/// A client- or provider-hosted tool declaration.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Tool {
    /// A JSON-schema function tool.
    Function {
        /// Function name within its namespace, when present.
        name: String,
        /// Human- and model-readable purpose.
        description: Option<String>,
        /// JSON Schema for the arguments.
        parameters: Value,
        /// Whether strict schema adherence was requested.
        strict: Option<bool>,
        /// Whether a tool-search provider may defer loading this definition.
        defer_loading: Option<bool>,
        /// Optional MCP-aligned metadata, default executor, and extensions.
        metadata: Option<Box<ToolMetadata>>,
        /// Namespaced tool extensions (including `mpx.wire.<protocol>`).
        #[serde(default, skip_serializing_if = "Extensions::is_empty")]
        extensions: Extensions,
    },
    /// A free-form custom tool.
    Custom {
        /// Tool name within its namespace, when present.
        name: String,
        /// Human- and model-readable purpose.
        description: Option<String>,
        /// Origin-specific input format declaration.
        format: Option<Value>,
        /// Namespaced tool extensions (including `mpx.wire.<protocol>`).
        #[serde(default, skip_serializing_if = "Extensions::is_empty")]
        extensions: Extensions,
    },
    /// A provider-hosted tool preserved as opaque wire data.
    Hosted {
        /// Protocol that understands this tool.
        protocol: Protocol,
        /// Complete original tool declaration.
        json: Value,
        /// Namespaced tool extensions (including `mpx.wire.<protocol>`).
        #[serde(default, skip_serializing_if = "Extensions::is_empty")]
        extensions: Extensions,
    },
}

impl Tool {
    /// Returns the stored name of a function or custom tool.
    #[must_use]
    pub fn name(&self) -> Option<&str> {
        match self {
            Self::Function { name, .. } | Self::Custom { name, .. } => Some(name),
            Self::Hosted { .. } => None,
        }
    }

    /// Returns the stored description of a function or custom tool, when present.
    #[must_use]
    pub fn description(&self) -> Option<&str> {
        match self {
            Self::Function { description, .. } | Self::Custom { description, .. } => {
                description.as_deref()
            }
            Self::Hosted { .. } => None,
        }
    }

    /// Returns the namespace of a function or custom tool, when present.
    #[must_use]
    pub fn namespace(&self) -> Option<&str> {
        match self {
            Self::Function { extensions, .. } | Self::Custom { extensions, .. } => {
                let groups = extensions.namespace("mpx.responses.tools")?;
                let label = groups
                    .get("additional_tools")
                    .or_else(|| groups.get("tool_namespaces"))?;
                label.get("namespace")?.as_str()
            }
            Self::Hosted { .. } => None,
        }
    }

    /// Borrow the extension fields of any declaration, including hosted tools.
    #[must_use]
    pub const fn extensions(&self) -> &Extensions {
        match self {
            Self::Function { extensions, .. }
            | Self::Custom { extensions, .. }
            | Self::Hosted { extensions, .. } => extensions,
        }
    }

    /// Edit the extension fields of any declaration.
    pub const fn extensions_mut(&mut self) -> &mut Extensions {
        match self {
            Self::Function { extensions, .. }
            | Self::Custom { extensions, .. }
            | Self::Hosted { extensions, .. } => extensions,
        }
    }

    /// Creates a function declaration with no optional fields.
    pub fn function(
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: Value,
    ) -> Self {
        Self::Function {
            name: name.into(),
            description: Some(description.into()),
            parameters,
            strict: None,
            defer_loading: None,
            metadata: None,
            extensions: Extensions::new(),
        }
    }

    /// Returns optional MCP-aligned metadata attached to a function tool.
    #[must_use]
    pub fn metadata(&self) -> Option<&ToolMetadata> {
        match self {
            Self::Function { metadata, .. } => metadata.as_deref(),
            Self::Custom { .. } | Self::Hosted { .. } => None,
        }
    }

    /// Wraps a custom tool as a function with the same name and one string input.
    #[must_use]
    pub fn custom_as_function(&self) -> Option<Self> {
        let Self::Custom {
            name,
            description,
            format,
            ..
        } = self
        else {
            return None;
        };
        Some(Self::function(
            name.clone(),
            custom_description(description.as_deref(), format.as_ref()),
            serde_json::json!({
                "type": "object",
                "properties": {
                    "input": {
                        "type": "string",
                        "description": "The tool's free-form input, the whole of it, exactly as it is to be run."
                    }
                },
                "required": ["input"],
                "additionalProperties": false
            }),
        ))
    }
}

fn custom_description(description: Option<&str>, format: Option<&Value>) -> String {
    let mut text = description.unwrap_or_default().trim().to_owned();
    if !text.is_empty() {
        text.push_str("\n\n");
    }
    text.push_str(
        "Put the tool's whole free-form input, as it is to be run, in the `input` string; it is passed on as written, so it is not itself JSON.",
    );
    if let Some(format) = format
        && format.get("type").and_then(Value::as_str) == Some("grammar")
        && let Some(definition) = format
            .get("definition")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|definition| !definition.is_empty())
    {
        let syntax = format
            .get("syntax")
            .and_then(Value::as_str)
            .unwrap_or("the");
        text.push_str("\n\nThe input follows this ");
        text.push_str(syntax);
        text.push_str(" grammar:\n");
        text.push_str(definition);
    }
    text
}

/// Canonical tool-selection policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, IntoStaticStr)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
pub enum ToolChoice {
    /// The model may call any offered tool or answer directly.
    Auto,
    /// Tool calls are disabled.
    None,
    /// At least one tool call is required.
    Required,
    /// One named function must be called.
    Named(String),
    /// One named free-form tool must be called.
    NamedCustom(String),
    /// Only these functions may be called, optionally requiring a call.
    AllowedFunctions {
        /// Function names eligible for selection.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        names: Vec<String>,
        /// Whether the model must call one of the functions.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        required: bool,
    },
    /// An origin-specific selection policy.
    Native {
        /// Protocol that understands this value.
        protocol: Protocol,
        /// Complete original value.
        json: Value,
    },
}

impl ToolChoice {
    /// Returns the stored name of a selection for a single tool.
    #[must_use]
    pub fn name(&self) -> Option<&str> {
        match self {
            Self::Named(name) | Self::NamedCustom(name) => Some(name),
            Self::AllowedFunctions {
                names,
                required: true,
            } => match names.as_slice() {
                [name] => Some(name),
                _ => None,
            },
            Self::Native {
                protocol: Protocol::Responses,
                json,
            } if json["type"] != "allowed_tools" => json.get("name")?.as_str(),
            _ => None,
        }
    }
}

impl ToolChoice {
    /// Whether to declare a tool on a wire that expresses an allowlist by
    /// limiting its declarations.
    #[must_use]
    pub fn allows_declaration(&self, tool: &Tool) -> bool {
        match self {
            Self::AllowedFunctions { names, .. } => {
                matches!(tool, Tool::Function { name, .. } if names.contains(name))
            }
            _ => true,
        }
    }
}
