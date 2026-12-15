//! Flat storage shapes for payloads whose Rust representation contains a union.
//! Explicit optional fields distinguish missing from null and catch duplicate keys.

use crate::{
    Extensions, ReasoningBlock, ReasoningContent, ReasoningSeal, ReasoningSummary, Tool,
    ToolCallId, ToolOutput, ToolResultBlock, ToolResultContent, ToolResultStatus,
};
use serde::{
    Deserialize, Deserializer, Serialize, Serializer, de::Error as _, ser::SerializeMap as _,
};

fn present<'de, D: Deserializer<'de>, T: Deserialize<'de>>(d: D) -> Result<Option<T>, D::Error> {
    T::deserialize(d).map(Some)
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Visibility {
    Visible,
    Omitted,
    Redacted,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReasoningFields {
    visibility: Visibility,
    #[serde(default, deserialize_with = "present")]
    text: Option<String>,
    #[serde(default, deserialize_with = "present")]
    summary: Option<Vec<ReasoningSummary>>,
    #[serde(default, deserialize_with = "present")]
    seal: Option<Box<ReasoningSeal>>,
    #[serde(default)]
    extensions: Extensions,
}

impl<'de> Deserialize<'de> for ReasoningBlock {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let fields = ReasoningFields::deserialize(d)?;
        let mut block = match fields.visibility {
            Visibility::Visible => {
                let block = Self::new(
                    fields.text.unwrap_or_default(),
                    fields.summary.unwrap_or_default(),
                );
                if matches!(block.content, ReasoningContent::Omitted) {
                    return Err(D::Error::custom(crate::InvalidReasoning::Empty));
                }
                block
            }
            _ if fields.text.is_some() || fields.summary.is_some() => {
                return Err(D::Error::custom(
                    "only visible reasoning accepts text or summary",
                ));
            }
            Visibility::Redacted => Self::redacted(None),
            Visibility::Omitted => Self::omitted(),
        };
        block.set_seal(fields.seal).map_err(D::Error::custom)?;
        block.extensions = fields.extensions;
        Ok(block)
    }
}

impl Serialize for ReasoningBlock {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(None)?;
        match &self.content {
            ReasoningContent::Visible { text, summary } => {
                map.serialize_entry("visibility", "visible")?;
                if !text.is_empty() {
                    map.serialize_entry("text", text)?;
                }
                if !summary.is_empty() {
                    map.serialize_entry("summary", summary)?;
                }
            }
            ReasoningContent::Omitted => map.serialize_entry("visibility", "omitted")?,
            ReasoningContent::Redacted => map.serialize_entry("visibility", "redacted")?,
        }
        if let Some(seal) = &self.seal {
            map.serialize_entry("seal", seal)?;
        }
        if !self.extensions.is_empty() {
            map.serialize_entry("extensions", &self.extensions)?;
        }
        map.end()
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ResultFields {
    call_id: ToolCallId,
    #[serde(default, deserialize_with = "present")]
    name: Option<String>,
    #[serde(default)]
    status: ToolResultStatus,
    #[serde(default, deserialize_with = "present")]
    content: Option<ToolResultContent>,
    #[serde(default, deserialize_with = "present")]
    discovery: Option<Vec<Tool>>,
    #[serde(default)]
    extensions: Extensions,
}

impl<'de> Deserialize<'de> for ToolResultBlock {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let fields = ResultFields::deserialize(d)?;
        let output = match (fields.content, fields.discovery) {
            (Some(parts), None) => ToolOutput::Content(parts),
            (None, Some(tools)) => ToolOutput::Discovery(tools),
            _ => {
                return Err(D::Error::custom(
                    "tool result requires exactly one of content or discovery",
                ));
            }
        };
        Ok(Self {
            call_id: fields.call_id,
            name: fields.name,
            status: fields.status,
            output,
            extensions: fields.extensions,
        })
    }
}

impl Serialize for ToolResultBlock {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(None)?;
        map.serialize_entry("call_id", &self.call_id)?;
        if let Some(name) = &self.name {
            map.serialize_entry("name", name)?;
        }
        if self.status != ToolResultStatus::Unknown {
            map.serialize_entry("status", &self.status)?;
        }
        match &self.output {
            ToolOutput::Content(parts) => map.serialize_entry("content", parts)?,
            ToolOutput::Discovery(tools) => map.serialize_entry("discovery", tools)?,
        }
        if !self.extensions.is_empty() {
            map.serialize_entry("extensions", &self.extensions)?;
        }
        map.end()
    }
}
