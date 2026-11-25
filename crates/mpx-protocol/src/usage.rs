use bon::Builder;
use serde::{Deserialize, Serialize};

use crate::Extra;

/// Input tokens written to a provider cache for a particular lifetime.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheWrite {
    /// Number of input tokens written.
    pub tokens: u64,
    /// Cache lifetime in seconds. `None` means the provider did not report it.
    pub lifetime_seconds: Option<u64>,
}

impl CacheWrite {
    /// Records cache-write tokens with an optional reported lifetime in seconds.
    #[must_use]
    pub const fn new(tokens: u64, lifetime_seconds: Option<u64>) -> Self {
        Self {
            tokens,
            lifetime_seconds,
        }
    }
}

/// Normalized token accounting.
///
/// `input_tokens` excludes cached input tokens. Cache-read, cache-write, and
/// reasoning counts are separate so providers need not agree on a total.
/// Optional counters are `None` when the provider did not report them, which
/// differs from a reported zero.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct Usage {
    /// Uncached input tokens.
    #[builder(default)]
    pub input_tokens: u64,
    /// Generated output tokens.
    #[builder(default)]
    pub output_tokens: u64,
    /// Input tokens served from a provider cache, when reported.
    #[serde(default)]
    pub cached_input_tokens: Option<u64>,
    /// Input tokens written to a provider cache, grouped by reported lifetime.
    /// An empty list means unreported. An explicit zero has a zero-token entry.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cache_writes: Vec<CacheWrite>,
    /// Output tokens attributed to reasoning, when reported.
    #[serde(default)]
    pub reasoning_tokens: Option<u64>,
    /// Provider-specific accounting not modeled above.
    pub extra: Option<Extra>,
}

/// A partial streaming usage report. Each present count replaces the previous count.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct UsageUpdate {
    /// Uncached input tokens.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_tokens: Option<u64>,
    /// Generated output tokens.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_tokens: Option<u64>,
    /// Input tokens served from cache.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cached_input_tokens: Option<u64>,
    /// Replacement cache-write breakdown. An empty list means unreported.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cache_writes: Vec<CacheWrite>,
    /// Output tokens attributed to reasoning.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_tokens: Option<u64>,
    /// Provider-specific accounting.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extra: Option<Extra>,
}

impl Usage {
    /// Applies a partial report, including any explicitly reported zeros.
    pub fn apply_update(&mut self, update: &UsageUpdate) {
        for (current, reported) in [
            (&mut self.input_tokens, update.input_tokens),
            (&mut self.output_tokens, update.output_tokens),
        ] {
            if let Some(reported) = reported {
                *current = reported;
            }
        }
        for (current, reported) in self
            .optional_counters_mut()
            .into_iter()
            .zip([update.cached_input_tokens, update.reasoning_tokens])
        {
            if reported.is_some() {
                *current = reported;
            }
        }
        if !update.cache_writes.is_empty() {
            self.cache_writes.clone_from(&update.cache_writes);
        }
        if update.extra.is_some() {
            self.extra.clone_from(&update.extra);
        }
    }

    /// Merges reports within one segment using non-zero-overwrites semantics.
    ///
    /// A reported zero still replaces an unknown optional count.
    pub fn merge_nonzero(&mut self, other: &Self) {
        merge_field(&mut self.input_tokens, other.input_tokens);
        merge_field(&mut self.output_tokens, other.output_tokens);
        for (target, value) in self
            .optional_counters_mut()
            .into_iter()
            .zip(other.optional_counters())
        {
            match (target.as_mut(), value) {
                (Some(target), Some(value)) => merge_field(target, value),
                (None, Some(_)) => *target = value,
                (_, None) => {}
            }
        }
        if !other.cache_writes.is_empty()
            && (self.cache_writes.is_empty() || other.cache_creation_input() != 0)
        {
            self.cache_writes.clone_from(&other.cache_writes);
        }
        self.merge_extra(other);
    }

    /// Adds another segment's usage to continuation totals.
    ///
    /// An optional count stays unknown only if neither segment reported it.
    pub fn add_segment(&mut self, other: &Self) {
        self.input_tokens = self.input_tokens.saturating_add(other.input_tokens);
        self.output_tokens = self.output_tokens.saturating_add(other.output_tokens);
        for (target, value) in self
            .optional_counters_mut()
            .into_iter()
            .zip(other.optional_counters())
        {
            if let Some(value) = value {
                *target = Some(target.unwrap_or(0).saturating_add(value));
            }
        }
        for write in &other.cache_writes {
            if let Some(current) = self
                .cache_writes
                .iter_mut()
                .find(|current| current.lifetime_seconds == write.lifetime_seconds)
            {
                current.tokens = current.tokens.saturating_add(write.tokens);
            } else {
                self.cache_writes.push(*write);
            }
        }
        self.merge_extra(other);
    }

    const fn optional_counters(&self) -> [Option<u64>; 2] {
        [self.cached_input_tokens, self.reasoning_tokens]
    }

    const fn optional_counters_mut(&mut self) -> [&mut Option<u64>; 2] {
        [&mut self.cached_input_tokens, &mut self.reasoning_tokens]
    }

    /// Input tokens served from cache, or zero when not reported.
    #[must_use]
    pub const fn cached_input(&self) -> u64 {
        match self.cached_input_tokens {
            Some(tokens) => tokens,
            None => 0,
        }
    }

    /// Input tokens written to a provider cache, or zero when not reported.
    #[must_use]
    pub fn cache_creation_input(&self) -> u64 {
        self.cache_writes
            .iter()
            .map(|write| write.tokens)
            .fold(0, u64::saturating_add)
    }

    /// Output tokens attributed to reasoning, or zero when not reported.
    #[must_use]
    pub const fn reasoning(&self) -> u64 {
        match self.reasoning_tokens {
            Some(tokens) => tokens,
            None => 0,
        }
    }

    fn merge_extra(&mut self, other: &Self) {
        if other.extra.is_some() {
            self.extra.clone_from(&other.extra);
        }
    }

    /// Returns every prompt token the provider processed: uncached input plus
    /// cache reads and cache writes.
    #[must_use]
    pub fn prompt_tokens(&self) -> u64 {
        self.input_tokens
            .saturating_add(self.cached_input())
            .saturating_add(self.cache_creation_input())
    }

    /// Returns output tokens excluding reasoning (Gemini `candidatesTokenCount`).
    #[must_use]
    pub const fn visible_output_tokens(&self) -> u64 {
        self.output_tokens.saturating_sub(self.reasoning())
    }

    /// Returns prompt plus output tokens.
    #[must_use]
    pub fn total_tokens(&self) -> u64 {
        self.prompt_tokens().saturating_add(self.output_tokens)
    }

    /// Returns whether every normalized count is zero.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.input_tokens == 0
            && self.output_tokens == 0
            && self.cached_input() == 0
            && self.cache_creation_input() == 0
            && self.reasoning() == 0
    }
}

const fn merge_field(target: &mut u64, value: u64) {
    if value != 0 {
        *target = value;
    }
}
