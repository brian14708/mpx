use std::collections::BTreeMap;

use serde_json::{Value, value::RawValue};

use crate::Protocol;

use super::wire;

/// One wire-level prompt section, in fingerprint order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WirePromptSection {
    /// Tool definitions.
    Tools,
    /// Remaining provider-specific request settings.
    Settings,
    /// System instructions.
    Instructions,
    /// Submitted messages or input items.
    Messages,
}

impl WirePromptSection {
    /// Remove cache annotations at known wire sites while preserving schemas and payload data.
    pub fn strip_cache_annotations(self, protocol: Protocol, block: &mut Value) {
        wire::strip_inspection_markers(protocol, self, block);
    }
}

/// The provider-specific pieces of a generation request used for prompt comparison.
#[derive(Debug)]
pub struct WirePrompt<'a> {
    /// Model or agent name explicitly supplied in the body.
    pub model: Option<String>,
    /// Provider cache partition key.
    pub cache_key: Option<String>,
    tools: Option<&'a RawValue>,
    settings: Option<Box<RawValue>>,
    instructions: Option<&'a RawValue>,
    messages: Option<&'a RawValue>,
}

impl<'a> WirePrompt<'a> {
    /// Read the prompt-bearing fields from the original provider JSON.
    #[must_use]
    pub fn parse(protocol: Protocol, body: &'a [u8]) -> Option<Self> {
        let (instruction_fields, message_field): (&[&str], &str) = match protocol {
            Protocol::Messages => (&["system"], "messages"),
            Protocol::ChatCompletions => (&[], "messages"),
            Protocol::Responses => (&["instructions"], "input"),
            Protocol::GenerateContent => (&["systemInstruction", "system_instruction"], "contents"),
            Protocol::Interactions => (&["system_instruction"], "input"),
            _ => return None,
        };
        let mut fields: BTreeMap<String, &RawValue> = serde_json::from_slice(body).ok()?;
        let key = fields
            .remove("prompt_cache_key")
            .map(|value| serde_json::from_str::<Option<String>>(value.get()))
            .transpose()
            .ok()?
            .flatten();
        let model = fields
            .get("model")
            .or_else(|| fields.get("agent"))
            .and_then(|value| serde_json::from_str::<String>(value.get()).ok());
        let tools = fields.remove("tools");
        let instructions = instruction_fields
            .iter()
            .find_map(|name| fields.remove(*name));
        let messages = fields.remove(message_field);
        // Keep provider-specific prompt settings and omit request metadata and transport controls.
        for name in [
            "model",
            "agent",
            "stream",
            "stream_options",
            "metadata",
            "user_metadata",
            "user",
            "session_id",
            "safety_identifier",
            "service_tier",
            "prompt_cache_retention",
            "store",
            "background",
            "include",
            "webhook_config",
        ] {
            fields.remove(name);
        }
        if protocol == Protocol::Responses {
            fields.remove("client_metadata");
            fields.remove("max_output_tokens");
        }
        if wire::supports_controls(protocol) {
            fields.retain(|name, _| !wire::is_cache_field(name));
        }
        let settings = if fields.is_empty() {
            None
        } else {
            Some(serde_json::value::to_raw_value(&fields).ok()?)
        };
        Some(Self {
            model,
            cache_key: key,
            tools,
            settings,
            instructions,
            messages,
        })
    }

    /// Return the wire sections in the order used for prefix comparison.
    #[must_use]
    pub fn sections(&self) -> [(WirePromptSection, Option<&RawValue>); 4] {
        use WirePromptSection::{Instructions, Messages, Settings, Tools};
        [
            (Tools, self.tools),
            (Settings, self.settings.as_deref()),
            (Instructions, self.instructions),
            (Messages, self.messages),
        ]
    }
}
