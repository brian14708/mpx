use mpx_graph::{CallOutcome, snapshot::CallPath};
use mpx_protocol::{ContentBlock, EnumToken, Extensions, Message, Protocol, Role};
use serde::{Deserialize, Serialize, Serializer};
use serde_json::Value;

use crate::{Error, Result};

const MESSAGE_VERSION: u8 = 1;

#[derive(Serialize)]
struct CompactMessage<'a> {
    v: u8,
    role: RoleRef<'a>,
    #[serde(skip_serializing_if = "Blocks::is_empty")]
    content: Blocks<'a>,
    #[serde(skip_serializing_if = "Option::is_none")]
    protocol: Option<Protocol>,
    #[serde(skip_serializing_if = "Extensions::is_empty")]
    extensions: &'a Extensions,
}

#[derive(Serialize)]
#[serde(untagged)]
enum RoleRef<'a> {
    Canonical(Role),
    Exact(&'a EnumToken<Role>),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum StoredRole {
    Canonical(Role),
    Exact(EnumToken<Role>),
}

#[derive(Serialize)]
#[serde(untagged)]
enum BlockRef<'a> {
    Text(&'a str),
    Full(&'a ContentBlock),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum StoredBlock {
    Text(String),
    Full(ContentBlock),
}

struct Blocks<'a>(&'a [ContentBlock]);

impl Blocks<'_> {
    const fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl Serialize for Blocks<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.collect_seq(
            self.0
                .iter()
                .map(|block| plain_text(block).map_or(BlockRef::Full(block), BlockRef::Text)),
        )
    }
}

fn plain_text(block: &ContentBlock) -> Option<&str> {
    match block {
        ContentBlock::Text { text, extensions } if extensions.is_empty() => Some(text),
        _ => None,
    }
}

pub(super) fn encode_message(message: &Message) -> Result<Vec<u8>> {
    let role = message
        .role
        .value()
        .copied()
        .filter(|role| role.as_str() == message.role.text());
    if role.is_none()
        && !message
            .content
            .iter()
            .any(|block| plain_text(block).is_some())
    {
        return Ok(serde_json::to_vec(message)?);
    }
    Ok(serde_json::to_vec(&CompactMessage {
        v: MESSAGE_VERSION,
        role: role.map_or(RoleRef::Exact(&message.role), RoleRef::Canonical),
        content: Blocks(&message.content),
        protocol: message.protocol,
        extensions: &message.extensions,
    })?)
}

#[derive(Deserialize)]
struct StoredMessage {
    v: Option<u8>,
    role: StoredRole,
    #[serde(default)]
    content: Vec<StoredBlock>,
    #[serde(default)]
    protocol: Option<Protocol>,
    #[serde(default)]
    extensions: Extensions,
}

pub(super) fn decode_message(payload: &[u8]) -> Result<Message> {
    let wire: StoredMessage = serde_json::from_slice(payload)?;
    match wire.v {
        None | Some(MESSAGE_VERSION) => Ok(Message::builder()
            .role(match wire.role {
                StoredRole::Canonical(role) => role.into(),
                StoredRole::Exact(role) => role,
            })
            .content(
                wire.content
                    .into_iter()
                    .map(|block| match block {
                        StoredBlock::Text(text) => ContentBlock::text(text),
                        StoredBlock::Full(block) => block,
                    })
                    .collect(),
            )
            .maybe_protocol(wire.protocol)
            .extensions(wire.extensions)
            .build()),
        Some(_) => Err(Error::Invalid("stored message encoding version")),
    }
}

pub(super) fn encode_call(call: &CallPath) -> Result<Vec<u8>> {
    let scores = match &call.envelope.outcome {
        CallOutcome::Complete { response, .. }
        | CallOutcome::Interrupted {
            partial: Some(response),
            ..
        } => !response.logprobs.is_empty(),
        _ => false,
    };
    let has_tools = !call.envelope.request.tools.is_empty();
    if !scores && !has_tools {
        return Ok(serde_json::to_vec(call)?);
    }
    let mut payload = serde_json::to_value(call)?;
    if has_tools {
        let request = payload["envelope"]["request"]
            .as_object_mut()
            .ok_or(Error::Invalid("call request payload"))?;
        request.remove("tools");
    }
    if scores && let Some(outcome) = payload["envelope"]["outcome"].as_object_mut() {
        let response_key = if outcome.contains_key("response") {
            "response"
        } else {
            "partial"
        };
        if let Some(Value::Object(blocks)) = outcome
            .get_mut(response_key)
            .and_then(|response| response.get_mut("logprobs"))
        {
            for token in blocks
                .values_mut()
                .filter_map(Value::as_array_mut)
                .flatten()
            {
                compact_token(token);
            }
        }
    }
    Ok(serde_json::to_vec(&payload)?)
}

fn compact_token(token: &mut Value) {
    if let Some(token) = token.as_object_mut() {
        if token.get("bytes").is_some_and(Value::is_null) {
            token.remove("bytes");
        }
        if let Some(alternatives) = token.get_mut("top_logprobs").and_then(Value::as_array_mut) {
            if alternatives.is_empty() {
                token.remove("top_logprobs");
            } else {
                for alternative in alternatives.iter_mut().filter_map(Value::as_object_mut) {
                    if alternative.get("bytes").is_some_and(Value::is_null) {
                        alternative.remove("bytes");
                    }
                }
            }
        }
    }
}
