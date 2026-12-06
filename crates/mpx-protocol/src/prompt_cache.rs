//! Provider-independent cache intent and checked prompt boundaries.

use std::{
    collections::{BTreeMap, BTreeSet},
    num::NonZeroU64,
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::ModelRequest;

/// Request policy for selecting reusable prompt prefixes.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptCache {
    /// Automatic placement policy. Omission delegates placement to the route or MPX.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub automatic: Option<AutomaticCache>,
    /// Explicit cache declarations in source order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub breakpoints: Vec<Breakpoint>,
}

/// How the route should select implicit cache boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutomaticCache {
    /// Use only explicit breakpoints, or disable caching if there are no marks.
    Off,
    /// Delegate automatic boundary selection to the provider.
    ProviderManaged {
        /// Requested lifetime for automatically selected prefixes.
        lifetime: Option<Lifetime>,
    },
    /// Automatically mark the last eligible block or message.
    LastEligible {
        /// Requested lifetime for the moving boundary.
        lifetime: Option<Lifetime>,
    },
}

/// Declaration marking the end of a reusable prefix.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Breakpoint {
    /// Checked reference to the end of the prefix.
    pub after: PromptBoundary,
    /// Requested lifetime. Omission delegates to the selected route.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lifetime: Option<Lifetime>,
}

/// Prefix lifetime in nonzero seconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Lifetime {
    /// Minimum duration, allowing the provider to retain the prefix longer.
    Minimum(NonZeroU64),
    /// Inactivity duration, refreshed by a qualifying hit.
    IdleTimeout(NonZeroU64),
    /// Duration measured from creation.
    Fixed(NonZeroU64),
}

/// Zero-based location of a gap immediately after a prompt element.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptGap {
    /// After a tool definition.
    Tool(usize),
    /// After an instruction block.
    Instruction(usize),
    /// After an entire message.
    Message(usize),
    /// After a content block within a message.
    Part {
        /// Index of the message.
        message: usize,
        /// Index of the content block.
        part: usize,
    },
    /// After a content block inside a tool result.
    ToolResultPart {
        /// Index of the message.
        message: usize,
        /// Index of the tool result within the message.
        part: usize,
        /// Index of the block within the result.
        result_part: usize,
    },
}

impl PromptGap {
    const fn shift_messages(self, prepended: usize) -> Self {
        match self {
            Self::Message(message) => Self::Message(message + prepended),
            Self::Part { message, part } => Self::Part {
                message: message + prepended,
                part,
            },
            Self::ToolResultPart {
                message,
                part,
                result_part,
            } => Self::ToolResultPart {
                message: message + prepended,
                part,
                result_part,
            },
            Self::Tool(_) | Self::Instruction(_) => self,
        }
    }
}

/// A gap bound to the prompt prefix at construction time.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptBoundary {
    gap: PromptGap,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    late_instructions: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    message_mark: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    wire_layout: Option<[u8; 32]>,
    // A history prepend changes the layout digest, but decoded lifetime
    // provenance still applies to the mark.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    shifted: bool,
    prefix: [u8; 32],
}

impl PromptBoundary {
    /// Binds an existing gap in an editable request's canonical prompt order.
    #[must_use]
    pub fn bind(request: &ModelRequest, gap: PromptGap) -> Option<Self> {
        Self::in_layout(request, gap, false)
    }

    /// Returns the gap in the request that this boundary was bound to.
    #[must_use]
    pub const fn gap(&self) -> PromptGap {
        self.gap
    }

    /// Checks that the request still has the original prefix at this gap.
    #[must_use]
    pub fn matches(&self, request: &ModelRequest) -> bool {
        Self::in_layout(request, self.gap, self.late_instructions)
            .is_some_and(|boundary| self.matches_bound(&boundary))
    }

    /// Binds the same gap to the current prompt after an intentional prefix edit.
    #[must_use]
    pub fn rebind(&self, request: &ModelRequest) -> Option<Self> {
        Self::in_layout(request, self.gap, self.late_instructions)
            .map(|bound| self.rebind_to(bound))
    }

    /// Applies a trusted edit that preserves prompt sites, such as masking text.
    /// Rebinds only cache breakpoints that matched before the edit. The edit
    /// must not change the order or structure of prompt elements or edit the
    /// cache breakpoints themselves.
    pub fn edit_request<T>(
        request: &mut ModelRequest,
        edit: impl FnOnce(&mut ModelRequest) -> T,
    ) -> T {
        Self::edit_request_with_history(request, 0, edit)
    }

    pub(crate) fn edit_request_with_history<T>(
        request: &mut ModelRequest,
        prepended_messages: usize,
        edit: impl FnOnce(&mut ModelRequest) -> T,
    ) -> T {
        let Some(cache) = request
            .prompt_cache
            .as_ref()
            .filter(|cache| !cache.breakpoints.is_empty())
        else {
            return edit(request);
        };
        let mut old_gaps = [BTreeSet::new(), BTreeSet::new()];
        for mark in &cache.breakpoints {
            old_gaps[usize::from(mark.after.late_instructions)].insert(mark.after.gap);
        }
        let before =
            [false, true].map(|late| Self::catalog(request, late, &old_gaps[usize::from(late)]));
        let mut new_gaps = [BTreeSet::new(), BTreeSet::new()];
        let valid = |boundary: &Self| {
            before[usize::from(boundary.late_instructions)]
                .get(&boundary.gap)
                .is_some_and(|bound| boundary.matches_bound(bound))
        };
        for mark in &cache.breakpoints {
            let boundary = &mark.after;
            if valid(boundary) {
                new_gaps[usize::from(boundary.late_instructions)]
                    .insert(boundary.gap.shift_messages(prepended_messages));
            }
        }
        let result = edit(request);
        let after =
            [false, true].map(|late| Self::catalog(request, late, &new_gaps[usize::from(late)]));
        if let Some(cache) = &mut request.prompt_cache {
            cache.breakpoints.retain_mut(|mark| {
                let boundary = &mut mark.after;
                if !valid(boundary) {
                    return true;
                }
                let gap = boundary.gap.shift_messages(prepended_messages);
                let Some(bound) = after[usize::from(boundary.late_instructions)].get(&gap) else {
                    return false;
                };
                let mut rebound = boundary.rebind_to(bound.clone());
                rebound.wire_layout = boundary.wire_layout;
                rebound.shifted =
                    boundary.shifted || (gap != boundary.gap && rebound.wire_layout.is_some());
                *boundary = rebound;
                true
            });
        }
        result
    }

    pub(super) fn required_wire_layout(&self) -> Option<[u8; 32]> {
        self.wire_layout.filter(|_| !self.shifted)
    }

    fn matches_bound(&self, bound: &Self) -> bool {
        self.prefix == bound.prefix
    }

    const fn rebind_to(&self, mut bound: Self) -> Self {
        bound.message_mark = self.message_mark;
        bound
    }

    pub(crate) fn in_layout(request: &ModelRequest, gap: PromptGap, late: bool) -> Option<Self> {
        Self::catalog(request, late, &BTreeSet::from([gap])).remove(&gap)
    }

    // Hash each prompt element once, even when the request has many historical marks.
    pub(crate) fn catalog(
        request: &ModelRequest,
        late: bool,
        wanted: &BTreeSet<PromptGap>,
    ) -> BTreeMap<PromptGap, Self> {
        let mut boundaries = BTreeMap::new();
        if wanted.is_empty() {
            return boundaries;
        }
        let mut hash = Sha256::new();
        hash.update(
            serde_json::to_vec(&(
                &request.tool_choice,
                &request.output_format,
                &request.continuation,
                &request.reasoning,
                request.parallel_tool_calls,
                &request.assistant_prefill,
                request.extra.as_ref().and_then(prompt_extra),
            ))
            .expect("serializable model request"),
        );
        let mut buffer = Vec::new();
        let mut record = |gap, hash: &Sha256| {
            if wanted.contains(&gap) {
                boundaries.insert(
                    gap,
                    Self {
                        gap,
                        late_instructions: late,
                        message_mark: matches!(gap, PromptGap::Message(_)),
                        wire_layout: None,
                        shifted: false,
                        prefix: hash.clone().finalize().into(),
                    },
                );
            }
            boundaries.len() == wanted.len()
        };
        for (index, tool) in request.tools.iter().enumerate() {
            hash_element(&mut hash, &mut buffer, "tool", tool);
            if record(PromptGap::Tool(index), &hash) {
                return boundaries;
            }
        }
        if !late {
            for (index, block) in request.instructions.iter().enumerate() {
                hash_element(&mut hash, &mut buffer, "instruction", block);
                if record(PromptGap::Instruction(index), &hash) {
                    return boundaries;
                }
            }
        }
        for (message_index, message) in request.messages.iter().enumerate() {
            hash_element(
                &mut hash,
                &mut buffer,
                "message",
                &(message.role, &message.extra),
            );
            for (part, block) in message.content.iter().enumerate() {
                if let crate::ContentBlock::ToolResult {
                    call_id,
                    name,
                    content,
                    discovered_tools,
                    is_error,
                    extra,
                } = block
                {
                    hash_element(
                        &mut hash,
                        &mut buffer,
                        "tool_result",
                        &(call_id, name, discovered_tools, is_error, extra),
                    );
                    for (result_part, nested) in content.iter().enumerate() {
                        hash_element(&mut hash, &mut buffer, "result_part", nested);
                        if record(
                            PromptGap::ToolResultPart {
                                message: message_index,
                                part,
                                result_part,
                            },
                            &hash,
                        ) {
                            return boundaries;
                        }
                    }
                } else {
                    hash_element(&mut hash, &mut buffer, "part", block);
                }
                if record(
                    PromptGap::Part {
                        message: message_index,
                        part,
                    },
                    &hash,
                ) {
                    return boundaries;
                }
            }
            if record(PromptGap::Message(message_index), &hash) {
                return boundaries;
            }
        }
        boundaries
    }
}

fn prompt_extra(extra: &crate::Extra) -> Option<serde_json::Value> {
    let fields: serde_json::Map<_, _> = extra
        .fields
        .iter()
        .filter(|(key, _)| {
            !matches!(
                key.as_str(),
                "store" | "include" | "client_metadata" | "speed" | "session_id"
            )
        })
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    (!fields.is_empty() || extra.nested.values().any(|fields| !fields.is_empty()))
        .then(|| serde_json::json!([extra.protocol, fields, extra.nested]))
}

fn hash_element(hash: &mut Sha256, buffer: &mut Vec<u8>, kind: &str, value: &impl Serialize) {
    hash.update(kind.as_bytes());
    buffer.clear();
    serde_json::to_writer(&mut *buffer, value).expect("serializable prompt element");
    hash.update(buffer);
}

mod profile;
pub use profile::PromptCacheProfile;
mod inspection;
mod wire;

pub use inspection::{WirePrompt, WirePromptSection};
pub(crate) use wire::{
    CacheDestination, CacheRestrictions, CacheSource, SentCache, UnmarkedChatUsage, decode, encode,
    encode_json, has_untyped_fields, inspect, merge_message_probe, preserve_parts, replay_allowed,
    replay_honors_opt_out, supports_controls, unmarked_chat_write_hint, validate,
};

#[cfg(test)]
mod tests;
