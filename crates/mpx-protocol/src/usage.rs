use bon::Builder;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use strum::{AsRefStr, Display, EnumString, IntoStaticStr};

use crate::{EnumToken, Extensions, Protocol};

/// Requested or reported processing tier.
#[non_exhaustive]
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    AsRefStr,
    Display,
    EnumString,
    IntoStaticStr,
    Serialize,
    Deserialize,
)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
pub enum ServiceTier {
    /// Use the tier configured for the project.
    Auto,
    /// Use the provider's default tier.
    Default,
    /// Use `OpenAI`'s flexible processing tier.
    Flex,
    /// Use `OpenAI`'s scale tier.
    Scale,
    /// Use priority processing.
    Priority,
    /// Use fast processing.
    Fast,
    /// Use standard processing.
    Standard,
    /// Request Anthropic's standard tier only.
    StandardOnly,
    /// Use batch processing.
    Batch,
}

impl From<String> for EnumToken<ServiceTier> {
    fn from(text: String) -> Self {
        Self::parse_text(text)
    }
}

impl From<&str> for EnumToken<ServiceTier> {
    fn from(text: &str) -> Self {
        Self::parse_text(text.to_owned())
    }
}

impl From<String> for EnumToken<Modality> {
    fn from(text: String) -> Self {
        Self::parse_text(text)
    }
}

impl From<&str> for EnumToken<Modality> {
    fn from(text: &str) -> Self {
        Self::parse_text(text.to_owned())
    }
}

impl EnumToken<ServiceTier> {
    pub(crate) fn wire_text(&self) -> &str {
        self.value()
            .map_or_else(|| self.text(), AsRef::<str>::as_ref)
    }
}

/// Usage-related options read from an outbound model request.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct RequestUsageHints {
    /// Model named in the request body.
    pub model: Option<String>,
    /// Requested service tier or speed.
    pub service_tier: Option<EnumToken<ServiceTier>>,
    /// Cache-write lifetimes allowed by the request.
    pub cache_write: CacheWriteHint,
}

/// Lifetime evidence from a request's cache-write options.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheWriteHint {
    /// Every eligible cache write uses the same lifetime.
    Uniform {
        /// Lifetime in seconds.
        seconds: u64,
    },
    /// The request allows writes at different lifetimes.
    Mixed,
    /// The request provides no usable lifetime evidence.
    #[default]
    Unknown,
}

impl CacheWriteHint {
    /// Returns whether the request supplied no usable lifetime evidence.
    #[must_use]
    pub const fn is_unknown(&self) -> bool {
        matches!(self, Self::Unknown)
    }

    pub(crate) fn from_lifetimes(lifetimes: impl IntoIterator<Item = Option<u64>>) -> Self {
        let mut lifetimes = lifetimes.into_iter();
        let Some(Some(seconds)) = lifetimes.next() else {
            return Self::Unknown;
        };
        let mut hint = Self::Uniform { seconds };
        for lifetime in lifetimes {
            match lifetime {
                None => return Self::Unknown,
                Some(lifetime) if lifetime != seconds => hint = Self::Mixed,
                Some(_) => {}
            }
        }
        hint
    }

    /// Infers a lifetime for unclassified writes if the reported split agrees.
    #[must_use]
    pub fn inferred_lifetime(self, writes: &[CacheWrite]) -> Option<u64> {
        let Self::Uniform { seconds } = self else {
            return None;
        };
        let mut writes = writes.iter().filter(|write| write.tokens > 0);
        (writes.clone().any(|write| write.lifetime_seconds.is_none())
            && writes.all(|write| write.lifetime_seconds.is_none_or(|ttl| ttl == seconds)))
        .then_some(seconds)
    }
}

/// Input tokens written to a provider cache for a particular lifetime.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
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

/// Media modality for granular token accounting.
#[non_exhaustive]
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Hash,
    AsRefStr,
    Display,
    EnumString,
    IntoStaticStr,
    Serialize,
    Deserialize,
)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
pub enum Modality {
    /// Text tokens.
    Text,
    /// Image tokens.
    Image,
    /// Audio tokens.
    Audio,
    /// Video tokens.
    Video,
    /// Document/PDF tokens.
    Document,
}

/// Per-model or per-modality token usage slice.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct GranularTokenUsage {
    /// Optional model identifier when a turn aggregates multiple models.
    #[builder(into)]
    pub model_name: Option<String>,
    /// Media modality covered by this slice.
    #[builder(into)]
    pub modality: Option<EnumToken<Modality>>,
    /// Uncached input tokens for this slice.
    pub input_tokens: Option<u64>,
    /// Output tokens for this slice.
    pub output_tokens: Option<u64>,
    /// Cache-read input tokens for this slice.
    pub cache_read_tokens: Option<u64>,
    /// Cache-write input tokens for this slice.
    pub cache_write_tokens: Option<u64>,
    /// Reasoning output tokens for this slice.
    pub reasoning_tokens: Option<u64>,
}

/// Normalized token accounting.
///
/// `input_tokens` excludes cached input tokens. Cache-read, cache-write, and
/// reasoning counts are separate so providers need not agree on a total.
/// Optional counters are `None` when the provider did not report them, which
/// differs from a reported zero.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct Usage {
    /// Uncached input tokens.
    pub input_tokens: Option<u64>,
    /// Generated output tokens.
    pub output_tokens: Option<u64>,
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
    /// Optional per-model or per-modality token breakdown.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub granular: Vec<GranularTokenUsage>,
    /// Namespaced usage extensions (including `mpx.wire.<protocol>`).
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

impl Usage {
    /// Returns the generation speed when the provider reports it alongside usage.
    #[must_use]
    pub fn reported_speed(&self) -> Option<&str> {
        self.extensions
            .wire_field(Protocol::Messages, "speed")?
            .as_str()
    }

    /// Applies a partial report, including any extensions.
    pub fn apply_update(&mut self, update: &Self) {
        self.apply_counters(update);
        self.merge_extensions(update);
    }

    /// Applies the normalized counters supplied by a partial report without changing `extra`.
    pub fn apply_counters(&mut self, update: &Self) {
        for (target, value) in self.counters_mut().into_iter().zip(update.counters()) {
            if value.is_some() {
                *target = value;
            }
        }
        merge_cache_writes(&mut self.cache_writes, &update.cache_writes);
        if !update.granular.is_empty() {
            self.granular.clone_from(&update.granular);
        }
    }

    /// Copies the normalized counters without provider-specific accounting.
    #[must_use]
    pub fn counters_only(&self) -> Self {
        let mut usage = Self::default();
        usage.apply_counters(self);
        usage
    }

    /// Adds another segment's usage to continuation totals.
    ///
    /// An optional count stays unknown only if neither segment reported it.
    pub fn add_segment(&mut self, other: &Self) {
        for (target, value) in self.counters_mut().into_iter().zip(other.counters()) {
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
        self.granular.extend(other.granular.iter().cloned());
        self.merge_extensions(other);
    }

    const fn counters(&self) -> [Option<u64>; 4] {
        [
            self.input_tokens,
            self.output_tokens,
            self.cached_input_tokens,
            self.reasoning_tokens,
        ]
    }

    const fn counters_mut(&mut self) -> [&mut Option<u64>; 4] {
        [
            &mut self.input_tokens,
            &mut self.output_tokens,
            &mut self.cached_input_tokens,
            &mut self.reasoning_tokens,
        ]
    }

    /// Input tokens served from cache, or zero when not reported.
    #[must_use]
    pub const fn cached_input(&self) -> u64 {
        match self.cached_input_tokens {
            Some(tokens) => tokens,
            None => 0,
        }
    }

    /// Total input including cache reads and writes, if any bucket was reported.
    #[must_use]
    pub fn reported_prompt_tokens(&self) -> Option<u64> {
        [
            self.input_tokens,
            self.cached_input_tokens,
            self.reported_cache_writes(),
        ]
        .into_iter()
        .flatten()
        .reduce(u64::saturating_add)
    }

    /// Input tokens written to cache, if reported.
    #[must_use]
    pub fn reported_cache_writes(&self) -> Option<u64> {
        (!self.cache_writes.is_empty()).then(|| self.cache_write_tokens())
    }

    /// Input tokens written to a provider cache, or zero when not reported.
    #[must_use]
    pub fn cache_write_tokens(&self) -> u64 {
        cache_write_tokens(&self.cache_writes)
    }

    /// Output tokens attributed to reasoning, or zero when not reported.
    #[must_use]
    pub const fn reasoning(&self) -> u64 {
        match self.reasoning_tokens {
            Some(tokens) => tokens,
            None => 0,
        }
    }

    fn merge_extensions(&mut self, other: &Self) {
        if !other.extensions.is_empty() {
            self.extensions.merge_from(&other.extensions);
        }
    }

    /// Returns every prompt token the provider processed: uncached input plus
    /// cache reads and cache writes.
    #[must_use]
    pub fn prompt_tokens(&self) -> u64 {
        self.input_tokens
            .unwrap_or(0)
            .saturating_add(self.cached_input())
            .saturating_add(self.cache_write_tokens())
    }

    /// Returns output tokens excluding reasoning (Gemini `candidatesTokenCount`).
    #[must_use]
    pub(crate) fn visible_output_tokens(&self) -> u64 {
        self.output_tokens
            .unwrap_or(0)
            .saturating_sub(self.reasoning())
    }

    /// Returns prompt plus output tokens.
    #[must_use]
    pub fn total_tokens(&self) -> u64 {
        self.prompt_tokens()
            .saturating_add(self.output_tokens.unwrap_or(0))
    }

    // Wire totals require the primary counters; reporting rollups can be partial.
    pub(crate) fn wire_prompt_tokens(&self) -> Option<u64> {
        self.input_tokens.map(|_| self.prompt_tokens())
    }

    pub(crate) fn wire_visible_output_tokens(&self) -> Option<u64> {
        self.output_tokens.map(|_| self.visible_output_tokens())
    }

    pub(crate) fn wire_total_tokens(&self) -> Option<u64> {
        self.input_tokens
            .zip(self.output_tokens)
            .map(|_| self.total_tokens())
    }

    /// Returns whether every normalized count is zero.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.input_tokens.unwrap_or(0) == 0
            && self.output_tokens.unwrap_or(0) == 0
            && self.cached_input() == 0
            && self.cache_write_tokens() == 0
            && self.reasoning() == 0
    }
}

pub(crate) fn cache_write_tokens(writes: &[CacheWrite]) -> u64 {
    writes
        .iter()
        .map(|write| write.tokens)
        .fold(0, u64::saturating_add)
}

fn merge_cache_writes(current: &mut Vec<CacheWrite>, update: &[CacheWrite]) {
    if update.is_empty() {
        return;
    }
    let unknown = update
        .iter()
        .filter(|write| write.lifetime_seconds.is_none())
        .map(|write| write.tokens)
        .reduce(u64::saturating_add);
    let Some(unknown) = unknown.filter(|_| !current.is_empty()) else {
        current.clear();
        current.extend_from_slice(update);
        return;
    };
    // An aggregate-only update can refine the total without replacing a TTL split.
    current.retain(|write| {
        write.lifetime_seconds.is_some()
            && !update
                .iter()
                .any(|new| new.tokens > 0 && new.lifetime_seconds == write.lifetime_seconds)
    });
    let retained = cache_write_tokens(current);
    let remaining = unknown.checked_sub(retained).unwrap_or_else(|| {
        current.clear();
        unknown
    });
    for write in update
        .iter()
        .filter(|write| write.lifetime_seconds.is_some())
    {
        if write.tokens > 0
            || !current
                .iter()
                .any(|previous| previous.lifetime_seconds == write.lifetime_seconds)
        {
            current.push(*write);
        }
    }
    if remaining > 0 || current.is_empty() {
        current.push(CacheWrite::new(remaining, None));
    }
    current.sort_by_key(|write| write.lifetime_seconds.unwrap_or(u64::MAX));
}

/// Extracts recognized lifetime counters without discarding unmodeled details.
pub(crate) fn take_cache_writes(
    total: Option<u64>,
    fields: &mut Map<String, Value>,
    detail_key: &str,
    lifetimes: &[(&str, u64)],
) -> Vec<CacheWrite> {
    let mut writes = Vec::new();
    if let Some(details) = fields.get_mut(detail_key).and_then(Value::as_object_mut) {
        for &(key, seconds) in lifetimes {
            if let Some(tokens) = crate::json::take_opt_u64(details, key) {
                writes.push(CacheWrite::new(tokens, Some(seconds)));
            }
        }
        if details.is_empty() {
            fields.remove(detail_key);
        }
    }
    let known = cache_write_tokens(&writes);
    if let Some(total) = total
        && (writes.is_empty() || total > known)
    {
        writes.push(CacheWrite::new(total.saturating_sub(known), None));
    }
    writes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merges_aggregate_and_classified_cache_write_updates() {
        let short = |tokens| CacheWrite::new(tokens, Some(300));
        let long = |tokens| CacheWrite::new(tokens, Some(3600));
        let unknown = |tokens| CacheWrite::new(tokens, None);
        let mut writes = vec![short(4), long(6)];

        merge_cache_writes(&mut writes, &[unknown(10)]);
        assert_eq!(writes, [short(4), long(6)]);
        merge_cache_writes(&mut writes, &[short(0), long(0), unknown(10)]);
        assert_eq!(writes, [short(4), long(6)]);
        merge_cache_writes(&mut writes, &[unknown(12)]);
        assert_eq!(writes, [short(4), long(6), unknown(2)]);
        merge_cache_writes(&mut writes, &[short(7), unknown(5)]);
        assert_eq!(writes, [short(7), unknown(5)]);
        merge_cache_writes(&mut writes, &[short(12), long(0)]);
        assert_eq!(writes, [short(12), long(0)]);
        merge_cache_writes(&mut writes, &[unknown(3)]);
        assert_eq!(writes, [unknown(3)]);
    }
}
