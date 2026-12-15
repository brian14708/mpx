use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde::Deserialize;

use crate::{Error, Result};
use mpx_model::{Extensions, Protocol, ReasoningSeal};

// Base64 of `mpx-rs-1:`. The marker is three-byte aligned so the whole
// signature remains valid base64.
const CARRIED_SIGNATURE_PREFIX: &str = "bXB4LXJzLTE6";

#[derive(Deserialize)]
#[serde(untagged)]
enum CarriedSeal {
    Responses(String, Option<String>),
    Foreign(ReasoningSeal),
}

pub(super) fn is_foreign_seal(seal: &ReasoningSeal) -> bool {
    seal.protocol != Protocol::Messages && !seal.value.is_empty()
}

pub(super) fn wrap_foreign_seal(seal: &ReasoningSeal, extensions: &Extensions) -> String {
    let item_id = if seal.protocol == Protocol::Responses {
        seal.item_id.as_deref().or_else(|| {
            extensions
                .wire_field(Protocol::Responses, "id")
                .and_then(serde_json::Value::as_str)
        })
    } else {
        None
    };
    let payload = serde_json::json!({"protocol":seal.protocol,"kind":seal.kind,"value":seal.value,"item_id":item_id});
    format!(
        "{CARRIED_SIGNATURE_PREFIX}{}",
        STANDARD.encode(payload.to_string())
    )
}

pub(super) fn decode_signature(signature: String) -> Result<ReasoningSeal> {
    let Some(encoded) = signature.strip_prefix(CARRIED_SIGNATURE_PREFIX) else {
        return Ok(ReasoningSeal::new(Protocol::Messages, signature));
    };
    let seal = STANDARD
        .decode(encoded)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<CarriedSeal>(&bytes).ok())
        .map(|payload| match payload {
            CarriedSeal::Foreign(seal) => seal,
            CarriedSeal::Responses(value, item_id) => ReasoningSeal::builder()
                .protocol(Protocol::Responses)
                .kind(mpx_model::SealKind::EncryptedContent)
                .value(value)
                .maybe_item_id(item_id)
                .build(),
        })
        .filter(is_foreign_seal);
    seal.ok_or_else(|| Error::Protocol {
        protocol: Protocol::Messages,
        message: "invalid MPX reasoning signature".to_owned(),
    })
}
