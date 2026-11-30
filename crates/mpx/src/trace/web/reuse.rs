use std::{
    collections::{BTreeMap, HashMap},
    sync::{Arc, Mutex, PoisonError},
};

use hashlink::LinkedHashMap;
use mpx_protocol::{Operation, Protocol};
use mpx_store::{CapturedAttemptRequest, Event, Outcome, RequestSummary, Sqlite, digest_counted};
use serde_json::{Value, value::RawValue};
use sha2::{Digest, Sha256};

use crate::OWNER;

const MAX_CACHED_ATTEMPTS: usize = 8_192;
const MAX_CACHED_BLOCKS: usize = 524_288;
const MAX_BLOCK_ENCODINGS_PER_SCAN: usize = 32_768;

pub(super) type AttemptRows = HashMap<String, Vec<AttemptHit>>;

#[derive(Default)]
pub(super) struct PrefixReuse {
    pub(super) prompt: u128,
    pub(super) reusable: u128,
    pub(super) cache_reads: u128,
    pub(super) rows: AttemptRows,
}

#[derive(Clone, Copy)]
pub(super) struct AttemptHit {
    pub(super) ordinal: u32,
    pub(super) prompt: u128,
    pub(super) cache_reads: Option<u128>,
}

pub(super) async fn load(
    store: &Sqlite,
    cache: &PromptCache,
    session: &str,
    rows: &[RequestSummary],
) -> mpx_store::Result<PrefixReuse> {
    let state = Analysis {
        history: HashMap::new(),
        reuse: PrefixReuse {
            rows: rows
                .iter()
                .map(|row| (row.request_id.clone(), Vec::new()))
                .collect(),
            ..PrefixReuse::default()
        },
    };
    let cache = cache.clone();
    let mut block_encodings = HashMap::new();
    let mut state = store
        .fold_session_attempt_requests(OWNER, session, state, move |state, capture| {
            if let Some(prompt) = cache.prompt(&capture, &mut block_encodings)? {
                state.observe(capture.request_id, capture.ordinal, &prompt);
            }
            Ok(())
        })
        .await?;
    for attempts in state.reuse.rows.values_mut() {
        attempts.sort_unstable_by_key(|attempt| attempt.ordinal);
    }
    Ok(state.reuse)
}

type PrefixDigest = [u8; 32];
type BlockEncodings = HashMap<[u8; 32], ([u8; 32], usize)>;

#[derive(Debug, Clone, Default)]
pub(super) struct PromptCache(Arc<Mutex<CachedPrompts>>);

#[derive(Debug, Default)]
struct CachedPrompts {
    attempts: LinkedHashMap<([u8; 32], u32), Option<Arc<Prompt>>>,
    blocks: usize,
}

impl PromptCache {
    fn prompt(
        &self,
        capture: &CapturedAttemptRequest<'_>,
        block_encodings: &mut BlockEncodings,
    ) -> mpx_store::Result<Option<Arc<Prompt>>> {
        // The bundle digest covers attempt metadata and captured bodies, including retries.
        let key = (capture.bundle_digest, capture.ordinal);
        if let Some(prompt) = self
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .attempts
            .to_back(&key)
        {
            return Ok(prompt.clone());
        }
        let (event, body) = capture.read()?;
        let prompt = parse_prompt(&event, &body.bytes, block_encodings).map(Arc::new);
        let blocks = block_count(prompt.as_deref());
        if blocks <= MAX_CACHED_BLOCKS {
            let mut cache = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            let previous = cache.attempts.insert(key, prompt.clone()).flatten();
            cache.blocks -= block_count(previous.as_deref());
            cache.blocks += blocks;
            while cache.attempts.len() > MAX_CACHED_ATTEMPTS || cache.blocks > MAX_CACHED_BLOCKS {
                let (_, evicted) = cache.attempts.pop_front().expect("cache exceeds capacity");
                cache.blocks -= block_count(evicted.as_deref());
            }
            drop(cache);
        }
        Ok(prompt)
    }
}

fn block_count(prompt: Option<&Prompt>) -> usize {
    prompt.map_or(0, |prompt| prompt.blocks.len())
}

#[derive(Debug)]
struct Prompt {
    scope: [u8; 32],
    blocks: Box<[(PrefixDigest, usize)]>,
    started_at: u64,
    completed_at: Option<u64>,
    input_tokens: Option<u128>,
    has_uncached_count: bool,
    cache_reads: Option<u128>,
}

#[derive(Default)]
struct CompletedPrompts {
    // The first completion for each prefix determines when it becomes eligible for reuse.
    prefixes: HashMap<PrefixDigest, u64>,
    // Only whole prompts have reported totals. Keep the earliest usable completion for each.
    totals: HashMap<PrefixDigest, (u64, u128)>,
}

struct Analysis {
    history: HashMap<[u8; 32], CompletedPrompts>,
    reuse: PrefixReuse,
}

impl Analysis {
    fn observe(&mut self, id: &str, ordinal: u32, prompt: &Prompt) {
        let completed = self.history.entry(prompt.scope).or_default();
        let &(full_prompt, total_bytes) = prompt.blocks.last().expect("prompt has blocks");
        // Every completed prefix also records its shorter prefixes at the same time or earlier.
        let matched = prompt.blocks.partition_point(|(prefix, _)| {
            completed
                .prefixes
                .get(prefix)
                .is_some_and(|&time| time < prompt.started_at)
        });
        let matched_block = matched.checked_sub(1).map(|index| prompt.blocks[index]);
        let prior_tokens = matched_block.and_then(|(prefix, _)| {
            let &(observed_at, tokens) = completed.totals.get(&prefix)?;
            (observed_at < prompt.started_at).then_some(tokens)
        });
        if let Some(observed_at) = prompt.completed_at {
            let pending = &prompt.blocks[matched..];
            let already_completed = pending.partition_point(|(prefix, _)| {
                completed
                    .prefixes
                    .get(prefix)
                    .is_some_and(|&time| time <= observed_at)
            });
            for &(prefix, _) in &pending[already_completed..] {
                let first = completed.prefixes.entry(prefix).or_insert(observed_at);
                *first = (*first).min(observed_at);
            }
            if prompt.has_uncached_count
                && let Some(tokens) = prompt.input_tokens
            {
                let observed = (observed_at, tokens);
                let first = completed.totals.entry(full_prompt).or_insert(observed);
                *first = (*first).min(observed);
            }
        }
        let Some(input_tokens) = prompt.input_tokens else {
            return;
        };
        let matching_bytes = matched_block.map_or(0, |(_, bytes)| bytes);
        let reusable = if matched == prompt.blocks.len() {
            input_tokens
        } else {
            // When the match is a complete earlier prompt, its usage already measures the prefix.
            prior_tokens
                .filter(|&tokens| tokens <= input_tokens)
                .unwrap_or_else(|| input_tokens * matching_bytes as u128 / total_bytes as u128)
        };
        if let Some(cache_reads) = prompt.cache_reads {
            self.reuse.prompt += input_tokens;
            self.reuse.reusable += reusable;
            self.reuse.cache_reads += cache_reads;
        }
        if let Some(attempts) = self.reuse.rows.get_mut(id) {
            attempts.push(AttemptHit {
                ordinal,
                prompt: input_tokens,
                cache_reads: prompt.cache_reads,
            });
        }
    }
}

fn parse_prompt(
    event: &Event,
    body: &[u8],
    block_encodings: &mut BlockEncodings,
) -> Option<Prompt> {
    if event
        .operation
        .as_deref()
        .is_some_and(|operation| operation != Operation::Generate.as_str())
    {
        return None;
    }
    let protocol = event.protocol.as_deref()?.parse().ok()?;
    let (instruction_fields, message_field): (&[&str], &str) = match protocol {
        Protocol::Messages => (&["system"], "messages"),
        Protocol::ChatCompletions => (&[], "messages"),
        Protocol::Responses => (&["instructions"], "input"),
        Protocol::GenerateContent => (&["systemInstruction", "system_instruction"], "contents"),
        Protocol::Interactions => (&["system_instruction"], "input"),
        _ => return None,
    };
    let url = event.http.url.as_deref()?;
    let endpoint = if url.starts_with('/') {
        let host = event.http.host.as_deref()?;
        let scheme = event.http.scheme.as_deref().unwrap_or_default();
        format!("{scheme}://{host}{url}")
    } else {
        url.to_owned()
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
    let model = model.as_deref().or(event.model.as_deref())?;
    let (scope, _) = digest_counted(&(endpoint, protocol, model, key)).ok()?;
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
    let settings = if fields.is_empty() {
        None
    } else {
        Some(serde_json::value::to_raw_value(&fields).ok()?)
    };
    let blocks = fingerprint_prefixes(
        [tools, settings.as_deref(), instructions, messages],
        block_encodings,
    )?;
    Some(Prompt {
        scope,
        blocks,
        started_at: event.started_at,
        completed_at: (event.outcome == Outcome::Complete)
            .then(|| event.observed_at.max(event.started_at)),
        input_tokens: event
            .usage
            .reported_prompt_tokens()
            .filter(|&count| count > 0),
        has_uncached_count: event.usage.input_tokens.is_some(),
        cache_reads: event.usage.cached_input_tokens.map(u128::from),
    })
}

fn fingerprint_prefixes(
    sections: [Option<&RawValue>; 4],
    block_encodings: &mut BlockEncodings,
) -> Option<Box<[(PrefixDigest, usize)]>> {
    let mut blocks = Vec::new();
    let mut prefix = PrefixDigest::default();
    let mut prefix_bytes = 0;
    for (kind, section) in (0_u8..).zip(sections) {
        let Some(section) = section.filter(|value| value.get() != "null") else {
            continue;
        };
        let values = if section.get().starts_with('[') {
            serde_json::from_str::<Vec<&RawValue>>(section.get()).ok()?
        } else {
            vec![section]
        };
        for value in values {
            let (digest, bytes) = block_encoding(value, block_encodings)?;
            // Chaining the digests identifies each complete prefix, including block order.
            let mut hasher = Sha256::new();
            hasher.update(prefix);
            hasher.update([kind]);
            hasher.update(digest);
            prefix = hasher.finalize().into();
            prefix_bytes += bytes;
            blocks.push((prefix, prefix_bytes));
        }
    }
    (!blocks.is_empty()).then(|| blocks.into_boxed_slice())
}

fn block_encoding(value: &RawValue, encodings: &mut BlockEncodings) -> Option<([u8; 32], usize)> {
    // Equal wire JSON can reuse its canonical fingerprint and byte count within this scan.
    let wire_digest: [u8; 32] = Sha256::digest(value.get()).into();
    if let Some(&encoding) = encodings.get(&wire_digest) {
        return Some(encoding);
    }
    let value = serde_json::from_str::<Value>(value.get()).ok()?;
    let encoding = digest_counted(&value).ok()?;
    if encodings.len() < MAX_BLOCK_ENCODINGS_PER_SCAN {
        encodings.insert(wire_digest, encoding);
    }
    Some(encoding)
}
