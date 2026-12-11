//! Provider-independent cache intent and checked prompt boundaries.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    num::NonZeroU64,
    str::FromStr,
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{EnumToken, ModelRequest};

/// A client's prompt-cache retention preference.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptCacheRetention {
    /// Use the provider's short-lived in-memory cache.
    InMemory,
    /// Request a specific lifetime in seconds.
    Seconds(u64),
}

impl FromStr for PromptCacheRetention {
    type Err = strum::ParseError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        if text == "in_memory" {
            return Ok(Self::InMemory);
        }
        [("h", 3600), ("m", 60), ("s", 1)]
            .into_iter()
            .find_map(|(unit, seconds)| {
                text.strip_suffix(unit)?
                    .parse::<u64>()
                    .ok()?
                    .checked_mul(seconds)
            })
            .map(Self::Seconds)
            .ok_or(strum::ParseError::VariantNotFound)
    }
}

impl From<String> for EnumToken<PromptCacheRetention> {
    fn from(text: String) -> Self {
        Self::parse_text(text)
    }
}

impl From<&str> for EnumToken<PromptCacheRetention> {
    fn from(text: &str) -> Self {
        Self::parse_text(text.to_owned())
    }
}

impl From<PromptCacheRetention> for EnumToken<PromptCacheRetention> {
    fn from(value: PromptCacheRetention) -> Self {
        match value {
            PromptCacheRetention::InMemory => Self::with_text(value, "in_memory"),
            PromptCacheRetention::Seconds(_) => Self::with_text(value, value.to_string()),
        }
    }
}

impl fmt::Display for PromptCacheRetention {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InMemory => f.write_str("in_memory"),
            Self::Seconds(seconds) => {
                if *seconds > 0 && seconds.is_multiple_of(3600) {
                    write!(f, "{}h", seconds / 3600)
                } else if *seconds > 0 && seconds.is_multiple_of(60) {
                    write!(f, "{}m", seconds / 60)
                } else {
                    write!(f, "{seconds}s")
                }
            }
        }
    }
}

/// Request policy for selecting reusable prompt prefixes.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptCache {
    /// Automatic placement policy. Omission delegates placement to the route or MPX.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub automatic: Option<AutomaticCache>,
    /// Explicit cache declarations in source order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub breakpoints: Vec<Breakpoint>,
    /// Key grouping requests that share a prompt cache (`prompt_cache_key`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
    /// How long a provider keeps the prompt cache, such as `in_memory` or
    /// `24h` (`prompt_cache_retention`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retention: Option<EnumToken<PromptCacheRetention>>,
}

impl PromptCache {
    /// Returns whether no prompt-cache controls, key, or retention are set.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.automatic.is_none()
            && self.breakpoints.is_empty()
            && self.key.is_none()
            && self.retention.is_none()
    }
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
    const fn shift_messages(self, start: usize, count: usize) -> Self {
        match self {
            Self::Message(message) if message >= start => Self::Message(message + count),
            Self::Part { message, part } if message >= start => Self::Part {
                message: message + count,
                part,
            },
            Self::ToolResultPart {
                message,
                part,
                result_part,
            } if message >= start => Self::ToolResultPart {
                message: message + count,
                part,
                result_part,
            },
            _ => self,
        }
    }
}

/// A gap bound to the prompt prefix at construction time.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptBoundary {
    gap: PromptGap,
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
        Self::in_layout(request, gap)
    }

    /// Returns the gap in the request that this boundary was bound to.
    #[must_use]
    pub const fn gap(&self) -> PromptGap {
        self.gap
    }

    /// Checks that the request still has the original prefix at this gap.
    #[must_use]
    pub fn matches(&self, request: &ModelRequest) -> bool {
        Self::in_layout(request, self.gap).is_some_and(|boundary| self.matches_bound(&boundary))
    }

    /// Binds the same gap to the current prompt after an intentional prefix edit.
    #[must_use]
    pub fn rebind(&self, request: &ModelRequest) -> Option<Self> {
        Self::in_layout(request, self.gap).map(|bound| self.rebind_to(bound))
    }

    /// Applies a trusted edit that preserves prompt sites, such as masking text.
    /// Rebinds only cache breakpoints that matched before the edit. The edit
    /// must not change the order or structure of prompt elements or edit the
    /// cache breakpoints themselves.
    pub fn edit_request<T>(
        request: &mut ModelRequest,
        edit: impl FnOnce(&mut ModelRequest) -> T,
    ) -> T {
        Self::edit_request_with_history(request, 0, 0, edit)
    }

    pub(crate) fn edit_request_with_history<T>(
        request: &mut ModelRequest,
        start: usize,
        count: usize,
        edit: impl FnOnce(&mut ModelRequest) -> T,
    ) -> T {
        let Some(cache) = request
            .prompt_cache
            .as_ref()
            .filter(|cache| !cache.breakpoints.is_empty())
        else {
            return edit(request);
        };
        let old_gaps: BTreeSet<_> = cache
            .breakpoints
            .iter()
            .map(|mark| mark.after.gap)
            .collect();
        let before = Self::catalog(request, &old_gaps);
        let mut new_gaps = BTreeSet::new();
        let valid = |boundary: &Self| {
            before
                .get(&boundary.gap)
                .is_some_and(|bound| boundary.matches_bound(bound))
        };
        for mark in &cache.breakpoints {
            let boundary = &mark.after;
            if valid(boundary) {
                new_gaps.insert(boundary.gap.shift_messages(start, count));
            }
        }
        let result = edit(request);
        let after = Self::catalog(request, &new_gaps);
        if let Some(cache) = &mut request.prompt_cache {
            cache.breakpoints.retain_mut(|mark| {
                let boundary = &mut mark.after;
                if !valid(boundary) {
                    return true;
                }
                let gap = boundary.gap.shift_messages(start, count);
                let Some(bound) = after.get(&gap) else {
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

    pub(crate) fn in_layout(request: &ModelRequest, gap: PromptGap) -> Option<Self> {
        Self::catalog(request, &BTreeSet::from([gap])).remove(&gap)
    }

    // Hash each prompt element once, even when the request has many historical marks.
    pub(crate) fn catalog(
        request: &ModelRequest,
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
                prompt_extensions(&request.extensions),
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
        for (message_index, message) in request.messages.iter().enumerate() {
            hash_element(
                &mut hash,
                &mut buffer,
                "message",
                &(
                    &message.role,
                    (!message.extensions.is_empty()).then_some(&message.extensions),
                ),
            );
            for (part, block) in message.content.iter().enumerate() {
                if let crate::ContentBlock::ToolResult {
                    call_id,
                    name,
                    content,
                    discovered_tools,
                    is_error,
                    extensions,
                } = block
                {
                    hash_element(
                        &mut hash,
                        &mut buffer,
                        "tool_result",
                        &(call_id, name, discovered_tools, is_error, extensions),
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

fn prompt_extensions(extensions: &crate::Extensions) -> Option<serde_json::Value> {
    let mut filtered = serde_json::Map::new();
    for (namespace, fields) in extensions.as_map() {
        let Some(origin) = namespace.strip_prefix(crate::WIRE_NAMESPACE_PREFIX) else {
            continue;
        };
        let kept: serde_json::Map<_, _> = fields
            .iter()
            .filter(|(key, value)| {
                !value.as_object().is_some_and(serde_json::Map::is_empty)
                    && !matches!(
                        key.as_str(),
                        "store" | "include" | "client_metadata" | "speed" | "session_id"
                    )
            })
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        if !kept.is_empty() {
            filtered.insert(origin.to_owned(), serde_json::Value::Object(kept));
        }
    }
    (!filtered.is_empty()).then_some(serde_json::Value::Object(filtered))
}

fn hash_element(hash: &mut Sha256, buffer: &mut Vec<u8>, kind: &str, value: &impl Serialize) {
    hash.update(kind.as_bytes());
    buffer.clear();
    serde_json::to_writer(&mut *buffer, value).expect("serializable prompt element");
    hash.update(buffer);
}

mod codec;
mod dialect;
mod inspection;

pub use inspection::{WirePrompt, WirePromptSection};
pub(crate) const fn supports_breakpoints(protocol: crate::Protocol) -> bool {
    dialect::CacheDialect::from_protocol(protocol).supports_breakpoints()
}
pub(crate) use codec::{
    CacheEncodeContext, DecodedCache, RejectedCacheFields, SentCacheFields, UnmarkedChatHints,
    contains_untyped_cache_fields, decode_request_cache, encode_request_cache,
    request_cache_write_hint, requires_cache_sites, unmarked_chat_write_hint,
    validate_request_cache,
};

#[cfg(test)]
mod tests;
