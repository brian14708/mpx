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
type BlockEncodings = HashMap<(Protocol, Section, [u8; 32]), ([u8; 32], usize)>;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Section {
    Tools,
    Settings,
    Instructions,
    Messages,
}

const CACHE_MARKERS: [&str; 2] = ["cache_control", "prompt_cache_breakpoint"];

const fn has_cache_annotations(protocol: Protocol) -> bool {
    matches!(
        protocol,
        Protocol::Messages | Protocol::ChatCompletions | Protocol::Responses
    )
}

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
    if has_cache_annotations(protocol) {
        for name in [
            "cache_control",
            "prompt_cache_options",
            "prompt_cache_breakpoint",
        ] {
            fields.remove(name);
        }
    }
    let settings = if fields.is_empty() {
        None
    } else {
        Some(serde_json::value::to_raw_value(&fields).ok()?)
    };
    let blocks = fingerprint_prefixes(
        protocol,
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
    protocol: Protocol,
    sections: [Option<&RawValue>; 4],
    block_encodings: &mut BlockEncodings,
) -> Option<Box<[(PrefixDigest, usize)]>> {
    let mut blocks = Vec::new();
    let mut prefix = PrefixDigest::default();
    let mut prefix_bytes = 0;
    let kinds = [
        Section::Tools,
        Section::Settings,
        Section::Instructions,
        Section::Messages,
    ];
    for (kind, section) in kinds.into_iter().zip(sections) {
        let Some(section) = section.filter(|value| value.get() != "null") else {
            continue;
        };
        let values = if section.get().starts_with('[') {
            serde_json::from_str::<Vec<&RawValue>>(section.get()).ok()?
        } else {
            vec![section]
        };
        for value in values {
            let (digest, bytes) = block_encoding(protocol, kind, value, block_encodings)?;
            // Chaining the digests identifies each complete prefix, including block order.
            let mut hasher = Sha256::new();
            hasher.update(prefix);
            hasher.update([kind as u8]);
            hasher.update(digest);
            prefix = hasher.finalize().into();
            prefix_bytes += bytes;
            blocks.push((prefix, prefix_bytes));
        }
    }
    (!blocks.is_empty()).then(|| blocks.into_boxed_slice())
}

fn block_encoding(
    protocol: Protocol,
    section: Section,
    value: &RawValue,
    encodings: &mut BlockEncodings,
) -> Option<([u8; 32], usize)> {
    // Equal wire JSON can reuse its canonical fingerprint and byte count within a site context.
    let wire_digest = Sha256::digest(value.get()).into();
    let key = (protocol, section, wire_digest);
    if let Some(&encoding) = encodings.get(&key) {
        return Some(encoding);
    }
    let mut value = serde_json::from_str::<Value>(value.get()).ok()?;
    strip_cache_annotations(protocol, section, &mut value);
    let encoding = digest_counted(&value).ok()?;
    if encodings.len() < MAX_BLOCK_ENCODINGS_PER_SCAN {
        encodings.insert(key, encoding);
    }
    Some(encoding)
}

fn strip_cache_annotations(protocol: Protocol, section: Section, block: &mut Value) {
    if !has_cache_annotations(protocol) {
        return;
    }
    // Follow the wire envelope: tool definitions, Messages system blocks, and message
    // objects and their immediate parts. Never descend into schemas or content payloads.
    match section {
        Section::Tools => strip_cache_markers(block),
        Section::Instructions if protocol == Protocol::Messages => strip_cache_markers(block),
        Section::Messages if protocol == Protocol::Responses => match block["type"].as_str() {
            None | Some("message") => {
                strip_cache_markers(block);
                strip_part_markers(block, "content", |_| true);
            }
            Some("function_call_output" | "custom_tool_call_output") => {
                // Only wire content parts in a result array have an annotation envelope.
                strip_part_markers(block, "output", |part| {
                    matches!(
                        part["type"].as_str(),
                        Some(
                            "input_text"
                                | "text"
                                | "input_image"
                                | "image_url"
                                | "input_file"
                                | "file"
                                | "input_audio"
                        )
                    )
                });
            }
            Some(_) => {}
        },
        Section::Messages => {
            strip_cache_markers(block);
            strip_part_markers(block, "content", |_| true);
        }
        Section::Settings | Section::Instructions => {}
    }
}

fn strip_part_markers(block: &mut Value, field: &str, is_annotation_site: impl Fn(&Value) -> bool) {
    if let Some(parts) = block.get_mut(field).and_then(Value::as_array_mut) {
        for part in parts.iter_mut().filter(|part| is_annotation_site(part)) {
            strip_cache_markers(part);
        }
    }
}

fn strip_cache_markers(block: &mut Value) {
    if let Some(fields) = block.as_object_mut() {
        for key in CACHE_MARKERS {
            fields.remove(key);
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn prompt(protocol: Protocol, body: &Value, encodings: &mut BlockEncodings) -> Prompt {
        let event = serde_json::from_value(json!({
            "started_at":1, "observed_at":2, "duration_ns":1,
            "protocol":protocol.as_str(), "http":{"url":"https://provider.example/generate"},
            "outcome":"complete", "streaming":false, "usage":{}
        }))
        .unwrap();
        parse_prompt(&event, &serde_json::to_vec(body).unwrap(), encodings).unwrap()
    }

    #[test]
    fn wire_cache_directives_do_not_change_prompt_fingerprints() {
        let mut encodings = BlockEncodings::new();
        let messages = json!({"model":"test",
            "tools":[{"name":"lookup","input_schema":{"type":"object"}}],
            "system":[{"type":"text","text":"instructions"}],
            "messages":[{"role":"user","content":[{"type":"text","text":"question"}]}]
        });
        let mut marked = messages.clone();
        let cache_control = json!({"type":"ephemeral","ttl":"1h"});
        marked["cache_control"] = cache_control.clone();
        marked["tools"][0]["cache_control"] = cache_control.clone();
        marked["system"][0]["cache_control"] = cache_control.clone();
        marked["messages"][0]["content"][0]["cache_control"] = cache_control;
        assert_eq!(
            prompt(Protocol::Messages, &messages, &mut encodings).blocks,
            prompt(Protocol::Messages, &marked, &mut encodings).blocks,
        );

        let chat = json!({"model":"test", "messages":[
            {"role":"developer","content":"instructions"},
            {"role":"user","content":[{"type":"text","text":"question"}]}
        ]});
        let mut marked = chat.clone();
        marked["prompt_cache_options"] = json!({"mode":"explicit","ttl":"1h"});
        marked["messages"][0]["prompt_cache_breakpoint"] = json!({"mode":"explicit"});
        marked["messages"][1]["content"][0]["cache_control"] = json!({"type":"ephemeral"});
        assert_eq!(
            prompt(Protocol::ChatCompletions, &chat, &mut encodings).blocks,
            prompt(Protocol::ChatCompletions, &marked, &mut encodings).blocks,
        );

        let responses = json!({"model":"test", "input":[
            {"type":"function_call_output","call_id":"call_1","output":[
                {"type":"input_text","text":"result"}
            ]}
        ]});
        let mut marked = responses.clone();
        marked["prompt_cache_options"] = json!({"mode":"implicit","ttl":"12h"});
        marked["prompt_cache_retention"] = json!("24h");
        marked["input"][0]["output"][0]["prompt_cache_breakpoint"] = json!({"ttl":"30m"});
        assert_eq!(
            prompt(Protocol::Responses, &responses, &mut encodings).blocks,
            prompt(Protocol::Responses, &marked, &mut encodings).blocks,
        );
    }

    #[test]
    fn same_named_schema_and_payload_fields_still_change_fingerprints() {
        let mut encodings = BlockEncodings::new();
        let original = json!({"model":"test",
            "tools":[{"name":"lookup","input_schema":{"type":"object","properties":{
                "cache_control":{"type":"string"}
            }}}],
            "messages":[
                {"role":"user","content":[{"type":"text","text":"prompt_cache_breakpoint"}]},
                {"role":"assistant","content":[
                    {"type":"tool_use","id":"call_1","name":"lookup","input":{"cache_control":"value"}}
                ]},
                {"role":"user","content":[
                    {"type":"tool_result","tool_use_id":"call_1","content":[
                        {"type":"text","text":"result","prompt_cache_breakpoint":"payload"}
                    ]}
                ]}
            ]
        });
        let before = prompt(Protocol::Messages, &original, &mut encodings);
        for (path, value) in [
            (
                "/tools/0/input_schema/properties/cache_control/type",
                "number",
            ),
            ("/messages/0/content/0/text", "cache_control"),
            ("/messages/1/content/0/input/cache_control", "other"),
            (
                "/messages/2/content/0/content/0/prompt_cache_breakpoint",
                "other",
            ),
        ] {
            let mut changed = original.clone();
            *changed.pointer_mut(path).unwrap() = json!(value);
            assert_ne!(
                before.blocks,
                prompt(Protocol::Messages, &changed, &mut encodings).blocks,
                "payload at {path} must affect the fingerprint",
            );
        }

        let original = json!({"model":"test", "input":[
            {"type":"function_call_output","call_id":"call_1","output":{"cache_control":"payload"}},
            {"type":"function_call_output","call_id":"call_2","output":[{"cache_control":"payload"}]},
            {"type":"tool_search_output","call_id":"call_3","output":[{"prompt_cache_breakpoint":"payload"}]}
        ]});
        let before = prompt(Protocol::Responses, &original, &mut encodings);
        for path in [
            "/input/0/output/cache_control",
            "/input/1/output/0/cache_control",
            "/input/2/output/0/prompt_cache_breakpoint",
        ] {
            let mut changed = original.clone();
            *changed.pointer_mut(path).unwrap() = json!("other");
            assert_ne!(
                before.blocks,
                prompt(Protocol::Responses, &changed, &mut encodings).blocks,
                "payload at {path} must affect the fingerprint",
            );
        }
    }

    #[test]
    fn cache_keys_and_gemini_cache_resources_still_affect_reuse() {
        let mut encodings = BlockEncodings::new();
        let first = json!({"model":"test","input":"question","prompt_cache_key":"first"});
        let mut second = first.clone();
        second["prompt_cache_key"] = json!("second");
        let first = prompt(Protocol::Responses, &first, &mut encodings);
        let second = prompt(Protocol::Responses, &second, &mut encodings);
        assert_eq!(first.blocks, second.blocks);
        assert_ne!(first.scope, second.scope);

        for field in ["cachedContent", "cached_content"] {
            let mut first = json!({"model":"test", "contents":[
                {"role":"user","parts":[{"text":"question"}]}
            ]});
            first[field] = json!("cachedContents/first");
            let mut second = first.clone();
            second[field] = json!("cachedContents/second");
            assert_ne!(
                prompt(Protocol::GenerateContent, &first, &mut encodings).blocks,
                prompt(Protocol::GenerateContent, &second, &mut encodings).blocks,
            );
        }
    }

    #[test]
    fn memoized_blocks_are_specific_to_their_wire_site() {
        let mut encodings = BlockEncodings::new();
        let annotated = serde_json::value::to_raw_value(&json!({
            "type":"text","text":"instructions","cache_control":{"type":"ephemeral"}
        }))
        .unwrap();
        let plain = serde_json::value::to_raw_value(&json!({
            "type":"text","text":"instructions"
        }))
        .unwrap();
        let mut encoding = |protocol, section, value: &RawValue| {
            block_encoding(protocol, section, value, &mut encodings).unwrap()
        };
        assert_eq!(
            encoding(Protocol::Messages, Section::Instructions, &annotated),
            encoding(Protocol::Messages, Section::Instructions, &plain),
        );
        assert_ne!(
            encoding(Protocol::Messages, Section::Settings, &annotated),
            encoding(Protocol::Messages, Section::Settings, &plain),
        );
        assert_ne!(
            encoding(Protocol::Responses, Section::Instructions, &annotated),
            encoding(Protocol::Responses, Section::Instructions, &plain),
        );
    }
}
