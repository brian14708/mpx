//! Inline preview truncation (`modified_fields`) and content-addressed blob offloading.

use std::collections::BTreeMap;

use mpx_model::BlobReference;
use serde_json::{Map, Value};
use sha2::{Digest as _, Sha256};

use super::wire::{
    AtifTrajectoriesDocument, ContentPart, ModifiedFields, OutputContentPart, TruncationInfo,
    TruncationStrategy,
};

/// Recommended ATIF v2.0 inline preview threshold (16 KiB).
pub const DEFAULT_INLINE_LIMIT_BYTES: usize = 16 * 1024;

/// Configuration for Phase 3 inline preview truncation and blob offloading.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TruncationConfig {
    /// Maximum inline UTF-8 byte length before truncation (`None` or `Some(0)` disables).
    pub max_inline_bytes: Option<usize>,
    /// Preview extraction strategy (`Head`, `Tail`, or `HeadTail`).
    pub strategy: TruncationStrategy,
    /// When true, compute SHA-256 `BlobReference`s and return offloaded payloads for archiving.
    pub offload_blobs: bool,
}

impl Default for TruncationConfig {
    fn default() -> Self {
        Self {
            max_inline_bytes: Some(DEFAULT_INLINE_LIMIT_BYTES),
            strategy: TruncationStrategy::Head,
            offload_blobs: false,
        }
    }
}

impl TruncationConfig {
    /// Returns a configuration with truncation disabled.
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            max_inline_bytes: None,
            strategy: TruncationStrategy::Head,
            offload_blobs: false,
        }
    }
}

/// Content-addressed payload extracted during truncation or media offloading.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OffloadedBlob {
    /// Lowercase 64-character SHA-256 hex digest.
    pub digest_hex: String,
    /// Relative archive URI (`blobs/sha256/<first-2-hex>/<64-hex>`).
    pub archive_path: String,
    /// Canonical `BlobReference` attached to `TruncationInfo.blob`.
    pub reference: BlobReference,
    /// Unencoded, uncompressed logical payload bytes.
    pub bytes: Vec<u8>,
}

/// Applies ATIF v2.0 inline preview truncation across a consolidated document.
///
/// Preserves existing truncation, redaction, and extension metadata.
#[must_use]
pub fn apply_truncation(
    doc: &mut AtifTrajectoriesDocument,
    config: &TruncationConfig,
) -> Vec<OffloadedBlob> {
    truncate_with_blobs(doc, config, BTreeMap::new())
}

// Use a single digest index for extracted media and truncated fields. The
// reference on each field keeps its own media type even when the bytes match.
pub(super) fn truncate_with_blobs(
    doc: &mut AtifTrajectoriesDocument,
    config: &TruncationConfig,
    mut blobs: BTreeMap<String, OffloadedBlob>,
) -> Vec<OffloadedBlob> {
    let Some(limit) = config.max_inline_bytes.filter(|&n| n > 0) else {
        return blobs.into_values().collect();
    };

    for entry in &mut doc.trajectories {
        if let Some(agent) = entry.trajectory.agent.as_mut() {
            if let Some(instructions) = agent.system_instructions.as_mut() {
                truncate_string_field(
                    instructions,
                    "system_instructions",
                    &mut agent.modified_fields,
                    limit,
                    config,
                    &mut blobs,
                );
            }
            for sub in agent.subagents.iter_mut().flatten() {
                if let Some(instructions) = sub.system_instructions.as_mut() {
                    truncate_string_field(
                        instructions,
                        "system_instructions",
                        &mut sub.modified_fields,
                        limit,
                        config,
                        &mut blobs,
                    );
                }
            }
        }

        for step in &mut entry.steps {
            for part in &mut step.content {
                truncate_content_part(part, limit, config, &mut blobs);
            }
            for action in &mut step.actions {
                if let Some(arguments) = action.arguments.as_mut() {
                    truncate_json_object_fields(
                        arguments,
                        "arguments",
                        &mut action.modified_fields,
                        limit,
                        config,
                        &mut blobs,
                    );
                }
                for out_part in &mut action.output {
                    truncate_output_part(out_part, limit, config, &mut blobs);
                }
            }
        }
    }

    blobs.into_values().collect()
}

fn truncate_content_part(
    part: &mut ContentPart,
    limit: usize,
    config: &TruncationConfig,
    blobs: &mut BTreeMap<String, OffloadedBlob>,
) {
    if let Some(text) = part.text.as_mut() {
        truncate_string_field(
            text,
            "text",
            &mut part.modified_fields,
            limit,
            config,
            blobs,
        );
    }
    if let Some(reasoning) = part.reasoning.as_mut()
        && let Some(text) = reasoning.text.as_mut()
    {
        truncate_string_field(
            text,
            "reasoning.text",
            &mut part.modified_fields,
            limit,
            config,
            blobs,
        );
    }
    if let Some(data) = part.data.as_mut() {
        truncate_json_object_fields(
            data,
            "data",
            &mut part.modified_fields,
            limit,
            config,
            blobs,
        );
    }
}

fn truncate_output_part(
    part: &mut OutputContentPart,
    limit: usize,
    config: &TruncationConfig,
    blobs: &mut BTreeMap<String, OffloadedBlob>,
) {
    if let Some(text) = part.text.as_mut() {
        truncate_string_field(
            text,
            "text",
            &mut part.modified_fields,
            limit,
            config,
            blobs,
        );
    }
    if let Some(reasoning) = part.reasoning.as_mut()
        && let Some(text) = reasoning.text.as_mut()
    {
        truncate_string_field(
            text,
            "reasoning.text",
            &mut part.modified_fields,
            limit,
            config,
            blobs,
        );
    }
    if let Some(data) = part.data.as_mut() {
        truncate_json_object_fields(
            data,
            "data",
            &mut part.modified_fields,
            limit,
            config,
            blobs,
        );
    }
}

fn truncate_json_object_fields(
    map: &mut Map<String, Value>,
    prefix: &str,
    modified_fields: &mut ModifiedFields,
    limit: usize,
    config: &TruncationConfig,
    blobs: &mut BTreeMap<String, OffloadedBlob>,
) {
    let keys: Vec<String> = map.keys().cloned().collect();
    for key in keys {
        let field_path = format!("{prefix}.{key}");
        if modified_fields
            .get(&field_path)
            .is_some_and(|field| field.truncation.is_some())
        {
            continue;
        }
        let Some(value) = map.get_mut(&key) else {
            continue;
        };
        match value {
            Value::String(text) => {
                truncate_string_field(text, &field_path, modified_fields, limit, config, blobs);
            }
            Value::Array(_) | Value::Object(_) => {
                let Ok(serialized) = serde_json::to_vec(value) else {
                    continue;
                };
                if serialized.len() <= limit {
                    continue;
                }
                let preview = match value {
                    Value::Array(items) => {
                        let mut kept = Vec::new();
                        let mut budget = 2_usize; // "[]"
                        for item in items.iter() {
                            let item_len = serde_json::to_vec(item).map_or(usize::MAX, |v| v.len());
                            let sep = usize::from(!kept.is_empty());
                            if budget.saturating_add(sep).saturating_add(item_len) > limit {
                                break;
                            }
                            budget += sep + item_len;
                            kept.push(item.clone());
                        }
                        Value::Array(kept)
                    }
                    Value::Object(obj) => {
                        let mut kept = Map::new();
                        let mut budget = 2_usize; // "{}"
                        for (k, v) in obj.iter() {
                            let key_len = serde_json::to_vec(k).map_or(usize::MAX, |b| b.len());
                            let val_len = serde_json::to_vec(v).map_or(usize::MAX, |b| b.len());
                            let entry_len = key_len.saturating_add(1).saturating_add(val_len);
                            let sep = usize::from(!kept.is_empty());
                            if budget.saturating_add(sep).saturating_add(entry_len) > limit {
                                break;
                            }
                            budget += sep + entry_len;
                            kept.insert(k.clone(), v.clone());
                        }
                        Value::Object(kept)
                    }
                    _ => continue,
                };
                let blob = config
                    .offload_blobs
                    .then(|| offload_bytes(&serialized, "application/json", blobs));
                let info = TruncationInfo::builder()
                    .original_bytes(u64::try_from(serialized.len()).unwrap_or(u64::MAX))
                    .strategy(TruncationStrategy::Head)
                    .maybe_blob(blob)
                    .build();
                *value = preview;
                modified_fields.entry(field_path).or_default().truncation = Some(info);
            }
            _ => {}
        }
    }
}

fn truncate_string_field(
    text: &mut String,
    field_key: &str,
    modified_fields: &mut ModifiedFields,
    limit: usize,
    config: &TruncationConfig,
    blobs: &mut BTreeMap<String, OffloadedBlob>,
) {
    if text.len() <= limit
        || modified_fields
            .get(field_key)
            .is_some_and(|field| field.truncation.is_some())
    {
        return;
    }
    let Some((preview, mut info)) = truncate_utf8_preview(text, limit, config.strategy) else {
        return;
    };
    if config.offload_blobs {
        let blob = offload_bytes(text.as_bytes(), "text/plain", blobs);
        info.blob = Some(blob);
    }
    *text = preview;
    modified_fields
        .entry(field_key.to_owned())
        .or_default()
        .truncation = Some(info);
}

/// Registers logical bytes into the deduplicated blob map and returns a `BlobReference`.
pub(crate) fn offload_bytes(
    bytes: &[u8],
    media_type: &str,
    blobs: &mut BTreeMap<String, OffloadedBlob>,
) -> BlobReference {
    let digest: [u8; 32] = Sha256::digest(bytes).into();
    let urn = BlobReference::sha256_urn(&digest);
    let digest_hex = urn.strip_prefix("urn:sha256:").unwrap_or(&urn).to_owned();
    let archive_path = BlobReference::sha256_path(&digest);
    let reference = BlobReference::builder()
        .digest(urn)
        .uri(archive_path.clone())
        .media_type(media_type)
        .size_bytes(u64::try_from(bytes.len()).unwrap_or(u64::MAX))
        .build();
    blobs
        .entry(digest_hex.clone())
        .or_insert_with(|| OffloadedBlob {
            digest_hex,
            archive_path,
            reference: reference.clone(),
            bytes: bytes.to_vec(),
        });
    reference
}

/// Produces a UTF-8-safe inline preview and its metadata when the text exceeds the byte limit.
#[must_use]
fn truncate_utf8_preview(
    text: &str,
    max_bytes: usize,
    strategy: TruncationStrategy,
) -> Option<(String, TruncationInfo)> {
    if text.len() <= max_bytes {
        return None;
    }
    let preview = match strategy {
        TruncationStrategy::Head => text[..text.floor_char_boundary(max_bytes)].to_owned(),
        TruncationStrategy::Tail => {
            let start = text.ceil_char_boundary(text.len() - max_bytes);
            text[start..].to_owned()
        }
        TruncationStrategy::HeadTail => {
            let half = max_bytes / 2;
            let head_end = text.floor_char_boundary(half);
            let tail_start = text.ceil_char_boundary(text.len() - (max_bytes - half));
            let mut out = String::with_capacity(head_end + (text.len() - tail_start));
            out.push_str(&text[..head_end]);
            out.push_str(&text[tail_start..]);
            out
        }
    };
    let info = TruncationInfo::builder()
        .original_bytes(u64::try_from(text.len()).unwrap_or(u64::MAX))
        .strategy(strategy)
        .build();
    Some((preview, info))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncate_utf8_preview_respects_char_boundaries() {
        let text = "hello 🌍 world!";
        assert!(truncate_utf8_preview(text, text.len(), TruncationStrategy::Head).is_none());
        let (head, info) =
            truncate_utf8_preview(text, 8, TruncationStrategy::Head).expect("truncated");
        assert_eq!(head, "hello ");
        assert_eq!(info.original_bytes, Some(text.len() as u64));
        assert_eq!(info.strategy, Some(TruncationStrategy::Head));

        let (tail, _) =
            truncate_utf8_preview(text, 7, TruncationStrategy::Tail).expect("truncated");
        assert_eq!(tail, " world!");

        let (both, _) =
            truncate_utf8_preview(text, 8, TruncationStrategy::HeadTail).expect("truncated");
        assert_eq!(both, "hellrld!");
    }
}
