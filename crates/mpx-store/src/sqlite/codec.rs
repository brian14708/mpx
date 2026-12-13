use mpx_graph::snapshot::CallPath;
use mpx_protocol::{ContentBlock, EnumToken, Extensions, Message, Protocol, Role};
use serde::{Deserialize, Serialize, Serializer};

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
    if call.envelope.request.tools.is_empty() {
        return Ok(serde_json::to_vec(call)?);
    }
    let mut payload = serde_json::to_value(call)?;
    let request = payload["envelope"]["request"]
        .as_object_mut()
        .ok_or(Error::Invalid("call request payload"))?;
    request.remove("tools");
    Ok(serde_json::to_vec(&payload)?)
}
