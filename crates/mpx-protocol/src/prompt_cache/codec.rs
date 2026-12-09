use serde_json::value::RawValue;
use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value, json};

use super::{
    AutomaticCache, Breakpoint, Lifetime, PromptBoundary, PromptCache, PromptGap,
    dialect::{
        CACHE_CONTROL, CacheDialect, CacheMode, PROMPT_CACHE_BREAKPOINT, PROMPT_CACHE_OPTIONS,
        idle_lifetime,
    },
};
use crate::{
    AdapterContext, CacheWriteHint, ContentBlock, DiagnosticKind, Error, Extra, ModelRequest,
    Protocol, Result, Tool,
};

/// Cache syntax extracted from a client request before translation.
#[derive(Debug, Clone, Default)]
pub(crate) struct DecodedCache {
    dialect: Option<CacheDialect>,
    options: Map<String, Value>,
    automatic: Option<AutomaticCache>,
    opaque: Vec<OpaqueCacheField>,
}

impl DecodedCache {
    pub(crate) fn discard_opaque(&mut self, protocol: Protocol) -> Result<bool> {
        if self.options.values().any(prewarms) {
            return Err(Error::InvalidRequest {
                protocol,
                message: "redaction cannot forward opaque cache prewarm options".into(),
            });
        }
        let removed = !self.options.is_empty() || !self.opaque.is_empty();
        self.options.clear();
        self.opaque.clear();
        Ok(removed)
    }
}

#[derive(Debug, Clone)]
struct OpaqueCacheField {
    boundary: Option<PromptBoundary>,
    key: &'static str,
    value: Value,
}

/// Evidence produced by encoding a generation attempt.
#[derive(Debug, Clone)]
pub(crate) struct SentCacheFields {
    protocol: Protocol,
    fields: Vec<(Option<CacheSite>, &'static str)>,
}

/// A prompt object that can carry a cache breakpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum CacheSite {
    Tool(usize),
    System(usize),
    Message(usize),
    Part(usize, usize),
    ResultPart(usize, usize),
}

impl CacheSite {
    fn value<'a>(self, body: &'a mut Value, list: &str) -> Option<&'a mut Map<String, Value>> {
        match self {
            Self::Tool(index) => body["tools"].get_mut(index),
            Self::System(index) => body["system"].get_mut(index),
            Self::Message(index) => body[list].get_mut(index),
            Self::Part(message, part) => body[list][message]["content"].get_mut(part),
            Self::ResultPart(message, part) => body[list][message]["output"].get_mut(part),
        }?
        .as_object_mut()
    }

    fn eligible(self, body: &Value, protocol: Protocol, dialect: CacheDialect) -> bool {
        let list = list_key(protocol);
        let kind = self.kind(body, list);
        match dialect {
            CacheDialect::AnthropicMessages => match self {
                Self::Tool(_) | Self::System(_) => true,
                Self::Part(_, _) => !matches!(kind, "thinking" | "redacted_thinking"),
                Self::Message(_) | Self::ResultPart(_, _) => false,
            },
            CacheDialect::OpenAiChatCompletions | CacheDialect::OpenAiResponses => {
                let (Self::Part(message, _)
                | Self::Message(message)
                | Self::ResultPart(message, _)) = self
                else {
                    return false;
                };
                let role = body[list][message]["role"].as_str().unwrap_or_default();
                let eligible_role = matches!(role, "system" | "developer" | "user")
                    || protocol == Protocol::ChatCompletions
                        && matches!(role, "assistant" | "tool")
                        && !matches!(self, Self::Message(_))
                    || protocol == Protocol::Responses
                        && role == "assistant"
                        && matches!(self, Self::Part(_, _))
                    || protocol == Protocol::Responses
                        && matches!(self, Self::ResultPart(_, _))
                        && matches!(
                            body[list][message]["type"].as_str(),
                            Some("function_call_output" | "custom_tool_call_output")
                        );
                eligible_role && !matches!(self, Self::Message(_)) && cacheable_content_kind(kind)
            }
            CacheDialect::Unsupported => false,
        }
    }

    fn read<'a>(self, body: &'a Value, list: &str) -> &'a Value {
        match self {
            Self::Tool(index) => &body["tools"][index],
            Self::System(index) => &body["system"][index],
            Self::Message(index) => &body[list][index],
            Self::Part(message, part) => &body[list][message]["content"][part],
            Self::ResultPart(message, part) => &body[list][message]["output"][part],
        }
    }

    fn kind<'a>(self, body: &'a Value, list: &str) -> &'a str {
        self.read(body, list)["type"].as_str().unwrap_or_default()
    }
}

const fn list_key(protocol: Protocol) -> &'static str {
    if matches!(protocol, Protocol::Responses) {
        "input"
    } else {
        "messages"
    }
}

fn sites(body: &Value, list: &str) -> Vec<CacheSite> {
    let mut sites = Vec::new();
    sites.extend((0..crate::json::array(body.get("tools")).len()).map(CacheSite::Tool));
    sites.extend((0..crate::json::array(body.get("system")).len()).map(CacheSite::System));
    for (index, message) in crate::json::array(body.get(list)).iter().enumerate() {
        sites.extend(message_sites(message, index, list));
    }
    sites
}

fn message_sites(
    message: &Value,
    index: usize,
    list: &str,
) -> impl Iterator<Item = CacheSite> + use<> {
    let parts = crate::json::array(message.get("content")).len();
    let results = if list == "input" {
        crate::json::array(message.get("output")).len()
    } else {
        0
    };
    (0..parts)
        .map(move |part| CacheSite::Part(index, part))
        .chain((0..results).map(move |part| CacheSite::ResultPart(index, part)))
        .chain(std::iter::once(CacheSite::Message(index)))
}

fn cacheable_content_kind(kind: &str) -> bool {
    matches!(
        kind,
        "input_text" | "text" | "input_image" | "image_url" | "input_file" | "file" | "input_audio"
    )
}

pub(super) fn strip_cache_markers(
    protocol: Protocol,
    section: super::WirePromptSection,
    block: &mut Value,
) {
    use super::WirePromptSection::{Instructions, Messages, Settings, Tools};
    if !supports_cache_controls(protocol) {
        return;
    }
    let fields = match section {
        Tools => block.as_object_mut(),
        Instructions if protocol == Protocol::Messages => block.as_object_mut(),
        Messages => {
            let (message, result) = if protocol == Protocol::Responses {
                match block["type"].as_str() {
                    None | Some("message") => (true, false),
                    Some("function_call_output" | "custom_tool_call_output") => (false, true),
                    Some(_) => (false, false),
                }
            } else {
                (true, false)
            };
            for site in message_sites(block, 0, list_key(protocol)) {
                let value = match site {
                    CacheSite::Part(_, index) if message => block["content"].get_mut(index),
                    CacheSite::ResultPart(_, index) if result => block["output"]
                        .get_mut(index)
                        .filter(|part| part["type"].as_str().is_some_and(cacheable_content_kind)),
                    CacheSite::Message(_) if message => Some(&mut *block),
                    _ => None,
                };
                if let Some(fields) = value.and_then(Value::as_object_mut) {
                    fields.remove(CACHE_CONTROL);
                    fields.remove(PROMPT_CACHE_BREAKPOINT);
                }
            }
            return;
        }
        Instructions | Settings => None,
    };
    if let Some(fields) = fields {
        fields.remove(CACHE_CONTROL);
        fields.remove(PROMPT_CACHE_BREAKPOINT);
    }
}

pub(crate) const fn supports_cache_controls(protocol: Protocol) -> bool {
    CacheDialect::from_protocol(protocol).supports_breakpoints()
}

pub(super) fn is_cache_control_field(key: &str) -> bool {
    matches!(
        key,
        CACHE_CONTROL | PROMPT_CACHE_BREAKPOINT | PROMPT_CACHE_OPTIONS
    )
}

fn add_probe(object: &mut Map<String, Value>, key: &str, id: usize) {
    object
        .entry(key)
        .or_insert_with(|| json!([]))
        .as_array_mut()
        .expect("cache probe list")
        .push(json!(id));
}

fn probe_key(body: &Value) -> String {
    const BASE: &str = "_mpx_cache_probe";
    fn visit(value: &Value, used: &mut BTreeSet<usize>) {
        let mut record = |key: &str| {
            if let Some(suffix) = key.strip_prefix(BASE)
                && suffix.bytes().all(|byte| byte == b'_')
            {
                used.insert(suffix.len());
            }
        };
        match value {
            Value::Object(fields) => {
                for key in fields.keys() {
                    record(key);
                }
                for value in fields.values() {
                    visit(value, used);
                }
            }
            Value::Array(values) => {
                for value in values {
                    visit(value, used);
                }
            }
            Value::String(value) => record(value),
            _ => {}
        }
    }
    let mut used = BTreeSet::new();
    visit(body, &mut used);
    let suffix = (0..=used.len())
        .find(|length| !used.contains(length))
        .expect("unused probe key");
    format!("{BASE}{}", "_".repeat(suffix))
}

/// Returns whether every retained field of `extra` is the injected cache probe.
///
/// A message whose only extra fields are the probe can be folded away without
/// losing anything but the probe, which [`merge_message_probe`] relocates.
pub(crate) fn carries_only_probe(extra: Option<&Extra>, key: Option<&str>) -> bool {
    extra.is_none_or(|extra| extra.fields.keys().all(|field| Some(field.as_str()) == key))
}

pub(crate) fn merge_message_probe(message: &mut crate::Message, key: Option<&str>) {
    let Some(key) = key else { return };
    let Some(source) = &mut message.extra else {
        return;
    };
    let protocol = source.protocol;
    let Some(ids) = source.fields.remove(key) else {
        return;
    };
    if let Some(
        ContentBlock::Text { extra, .. }
        | ContentBlock::Image { extra, .. }
        | ContentBlock::File { extra, .. }
        | ContentBlock::Audio { extra, .. },
    ) = message.content.last_mut()
    {
        let Some(extra) = Extra::get_or_insert_for(extra, protocol) else {
            source.insert(key.to_owned(), ids);
            return;
        };
        let fields = &mut extra.fields;
        let ids = ids.as_array().expect("cache probe list");
        fields
            .entry(key)
            .or_insert_with(|| json!([]))
            .as_array_mut()
            .expect("cache probe list")
            .extend(ids.iter().cloned());
    }
}

fn take_probe(extra: &mut Option<Extra>, key: &str) -> Option<Value> {
    let extra_value = extra.as_mut()?;
    let ids = extra_value.fields.remove(key);
    if ids.is_some() && extra_value.fields.is_empty() && extra_value.nested.is_empty() {
        *extra = None;
    }
    ids
}

fn take_block_probe(block: &mut ContentBlock, key: &str) -> Option<Value> {
    match block {
        ContentBlock::Native { json, .. } => json.as_object_mut()?.remove(key),
        _ => take_probe(block.extra_slot_mut()?, key),
    }
}

fn take_probes(request: &mut ModelRequest, key: &str) -> BTreeMap<usize, PromptGap> {
    let mut gaps = BTreeMap::new();
    let mut record = |ids: Option<Value>, gap| {
        for id in crate::json::array(ids.as_ref())
            .iter()
            .filter_map(Value::as_u64)
        {
            gaps.insert(usize::try_from(id).expect("local index"), gap);
        }
    };
    for (index, tool) in request.tools.iter_mut().enumerate() {
        let ids = match tool {
            Tool::Function { extra, .. } | Tool::Custom { extra, .. } => take_probe(extra, key),
            Tool::Hosted { json, .. } => json.as_object_mut().and_then(|fields| fields.remove(key)),
        };
        record(ids, PromptGap::Tool(index));
    }
    for (index, block) in request.instructions.iter_mut().enumerate() {
        record(take_block_probe(block, key), PromptGap::Instruction(index));
    }
    for (index, message) in request.messages.iter_mut().enumerate() {
        record(
            take_probe(&mut message.extra, key),
            PromptGap::Message(index),
        );
        for (part, block) in message.content.iter_mut().enumerate() {
            record(
                take_block_probe(block, key),
                PromptGap::Part {
                    message: index,
                    part,
                },
            );
            if let ContentBlock::ToolResult { content, .. } = block {
                for (result_part, nested) in content.iter_mut().enumerate() {
                    record(
                        take_block_probe(nested, key),
                        PromptGap::ToolResultPart {
                            message: index,
                            part,
                            result_part,
                        },
                    );
                }
            }
        }
    }
    gaps
}

pub(crate) fn decode_request_cache(
    protocol: Protocol,
    body: &RawValue,
    run: impl FnOnce(&RawValue, Option<&str>) -> Result<ModelRequest>,
) -> Result<(ModelRequest, DecodedCache)> {
    let Some(mut value) = (supports_cache_controls(protocol)
        && has_cache_field(body.get().as_bytes()))
    .then(|| serde_json::from_str::<Value>(body.get()).ok())
    .flatten()
    .filter(Value::is_object) else {
        return run(body, None).map(|request| (request, DecodedCache::default()));
    };
    let dialect = CacheDialect::from_protocol(protocol);
    let mut decoded = DecodedCache {
        dialect: Some(dialect),
        ..DecodedCache::default()
    };
    let mut seen = Vec::new();
    let mut has_recognized_mark = false;
    let list = list_key(protocol);
    for site in sites(&value, list) {
        let eligible = site.eligible(&value, protocol, dialect);
        if let Some(fields) = site.value(&mut value, list) {
            for key in [CACHE_CONTROL, PROMPT_CACHE_BREAKPOINT] {
                if let Some(raw) = fields.remove(key) {
                    has_recognized_mark |= eligible
                        && dialect
                            .decode_breakpoint(key, &raw, dialect.default_lifetime())
                            .is_some();
                    seen.push((site, key, raw, eligible));
                }
            }
        }
    }
    let probe = (!seen.is_empty()).then(|| {
        let key = probe_key(&value);
        for (id, (site, ..)) in seen.iter().enumerate() {
            if let Some(fields) = site.value(&mut value, list) {
                add_probe(fields, &key, id);
            }
        }
        key
    });
    let mut known = None;
    let fields = value.as_object_mut().expect("request object");
    for key in [CACHE_CONTROL, PROMPT_CACHE_OPTIONS, PROMPT_CACHE_BREAKPOINT] {
        if let Some(mut raw) = fields.remove(key) {
            // Preserve operation-specific and extra options for origin checks.
            if key == dialect.options_field()
                && let Some(options) = raw.as_object_mut()
            {
                let recognized = recognized_options(options);
                if dialect.decode_automatic(&recognized).is_some() {
                    for key in ["mode", "type", "ttl"] {
                        options.remove(key);
                    }
                    if !options.is_empty() {
                        decoded.options.insert(key.into(), raw);
                    }
                    known = Some(recognized);
                    continue;
                }
            }
            decoded.options.insert(key.into(), raw);
        }
    }
    if known.is_none() && seen.is_empty() && decoded.options.is_empty() {
        return run(body, None).map(|request| (request, DecodedCache::default()));
    }
    let ttl = known.as_ref().and_then(|options| options.get("ttl"));
    let inherited = dialect.automatic_ttl(ttl);
    let unknown_ttl = decoded
        .options
        .get(dialect.options_field())
        .and_then(|options| options.get("ttl"))
        .is_some()
        || inherited.is_none();
    let inherited = inherited.flatten();
    let mut request = run(&crate::json::to_raw(protocol, &value)?, probe.as_deref())?;
    let gaps = probe.map_or_else(BTreeMap::new, |key| take_probes(&mut request, &key));
    let prefixes = prefixes(&request, &gaps);
    let layouts = layouts(
        &value,
        protocol,
        &seen.iter().map(|(site, ..)| *site).collect(),
    );
    let mut breakpoints = Vec::new();
    for (id, (site, key, raw, eligible)) in seen.into_iter().enumerate() {
        let boundary = gaps.get(&id).and_then(|gap| {
            let mut boundary = prefixes.get(gap)?.clone();
            boundary.message_mark = matches!(site, CacheSite::Message(_));
            boundary.wire_layout = layouts.get(&site).copied();
            Some(boundary)
        });
        if eligible
            && (!unknown_ttl || raw.get("ttl").is_some())
            && let Some(lifetime) = dialect.decode_breakpoint(key, &raw, inherited)
            && let Some(after) = &boundary
        {
            breakpoints.push(Breakpoint {
                after: after.clone(),
                lifetime,
            });
        } else {
            decoded.opaque.push(OpaqueCacheField {
                boundary: eligible.then_some(boundary).flatten(),
                key,
                value: raw,
            });
        }
    }
    let explicit = decoded
        .options
        .get(PROMPT_CACHE_OPTIONS)
        .and_then(|options| options.get("mode"))
        .and_then(Value::as_str)
        .and_then(|value| value.parse::<CacheMode>().ok())
        == Some(CacheMode::Explicit);
    let automatic = known
        .as_ref()
        .and_then(|raw| dialect.decode_automatic(raw))
        .or_else(|| {
            (explicit
                && matches!(
                    dialect,
                    CacheDialect::OpenAiChatCompletions | CacheDialect::OpenAiResponses
                ))
            .then_some(AutomaticCache::Off)
        })
        .or_else(|| dialect.infer_automatic(has_recognized_mark));
    if automatic.is_some() || !breakpoints.is_empty() {
        request.prompt_cache = Some(PromptCache {
            automatic,
            breakpoints,
        });
    }
    decoded.automatic = automatic;
    Ok((request, decoded))
}

fn has_cache_field(body: &[u8]) -> bool {
    // All three keys contain "cache_" unless a character is Unicode escaped.
    if memchr::memmem::find(body, b"cache_").is_none()
        && memchr::memmem::find(body, b"\\u00").is_none()
    {
        return false;
    }
    let mut quotes = memchr::memchr_iter(b'"', body);
    while let Some(start) = quotes.next() {
        let Some(end) = quotes.by_ref().find(|&end| {
            body[start + 1..end]
                .iter()
                .rev()
                .take_while(|&&byte| byte == b'\\')
                .count()
                .is_multiple_of(2)
        }) else {
            break;
        };
        let name = &body[start + 1..end];
        if name.len() < CACHE_CONTROL.len()
            || name.len()
                > PROMPT_CACHE_BREAKPOINT
                    .len()
                    .max(PROMPT_CACHE_OPTIONS.len())
                    * 6
            || body[end + 1..]
                .iter()
                .find(|byte| !byte.is_ascii_whitespace())
                != Some(&b':')
        {
            continue;
        }
        if str::from_utf8(name).is_ok_and(is_cache_control_field)
            // ASCII key characters can only be escaped as \u00XX.
            || (memchr::memmem::find(name, b"\\u00").is_some()
                && serde_json::from_slice::<String>(&body[start..=end])
                    .is_ok_and(|name| is_cache_control_field(&name)))
        {
            return true;
        }
    }
    false
}

pub(crate) fn requires_cache_sites(request: &ModelRequest, decoded: &DecodedCache) -> bool {
    request
        .prompt_cache
        .as_ref()
        .is_some_and(|cache| !cache.breakpoints.is_empty())
        || !decoded.opaque.is_empty()
}

pub(crate) fn validate_request_cache(
    request: &ModelRequest,
    source_protocol: Protocol,
    protocol: Protocol,
    verified_origin: bool,
) -> Result<()> {
    if (!verified_origin
        || source_protocol != Protocol::GenerateContent
        || protocol != source_protocol)
        && crate::gemini::has_cached_content(request)
    {
        return Err(Error::InvalidRequest {
            protocol,
            message: "cachedContent requires its origin generation route".into(),
        });
    }
    if let Some(cache) = &request.prompt_cache {
        let gaps: BTreeSet<_> = cache
            .breakpoints
            .iter()
            .map(|mark| mark.after.gap())
            .collect();
        let catalog = PromptBoundary::catalog(request, &gaps);
        for (index, mark) in cache.breakpoints.iter().enumerate() {
            if catalog
                .get(&mark.after.gap())
                .is_none_or(|expected| expected.prefix != mark.after.prefix)
            {
                return Err(Error::InvalidRequest {
                    protocol,
                    message: format!(
                        "prompt_cache.breakpoints[{index}].after is stale; rebind the boundary after editing the prefix"
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Cache fields known to have been rejected by a routed upstream.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct RejectedCacheFields {
    pub(crate) marks: bool,
    pub(crate) options: bool,
}

impl RejectedCacheFields {
    pub(crate) const fn any_rejected(self) -> bool {
        self.marks || self.options
    }

    pub(crate) const fn merge(self, other: Self) -> Self {
        Self {
            marks: self.marks || other.marks,
            options: self.options || other.options,
        }
    }
}

impl SentCacheFields {
    pub(crate) fn from_encoded_request(protocol: Protocol, body: &RawValue) -> Option<Self> {
        if !supports_cache_controls(protocol) || !has_cache_field(body.get().as_bytes()) {
            return None;
        }
        Self::from_encoded_body(protocol, &serde_json::from_str(body.get()).ok()?)
    }

    fn from_encoded_body(protocol: Protocol, body: &Value) -> Option<Self> {
        let mut fields = Vec::new();
        for key in [CACHE_CONTROL, PROMPT_CACHE_OPTIONS, PROMPT_CACHE_BREAKPOINT] {
            if body.get(key).is_some() {
                fields.push((None, key));
            }
        }
        let list = list_key(protocol);
        for site in sites(body, list) {
            let value = site.read(body, list);
            for key in [CACHE_CONTROL, PROMPT_CACHE_BREAKPOINT] {
                if value.get(key).is_some() {
                    fields.push((Some(site), key));
                }
            }
        }
        (!fields.is_empty()).then_some(Self { protocol, fields })
    }

    pub(crate) fn rejected(&self, error: &crate::ApiError) -> RejectedCacheFields {
        if !matches!(
            error.kind,
            crate::ApiErrorKind::InvalidRequest | crate::ApiErrorKind::Unsupported
        ) {
            return RejectedCacheFields::default();
        }
        let message = error.message.to_ascii_lowercase();
        if ![
            "unknown",
            "unrecognized",
            "unsupported",
            "not supported",
            "unexpected",
            "extra fields",
        ]
        .iter()
        .any(|phrase| message.contains(phrase))
        {
            return RejectedCacheFields::default();
        }
        if let Some(param) = error
            .param
            .as_deref()
            .filter(|param| !param.trim().is_empty())
        {
            // Accept dot/bracket paths and JSON pointers. Match the actual emitted
            // site, allowing a provider to name a member of the cache option.
            let path: Vec<_> = param
                .split(['.', '[', ']', '/', '"', '\'', ' '])
                .filter(|part| !part.is_empty() && *part != "$")
                .collect();
            let list = list_key(self.protocol);
            let mut rejected = RejectedCacheFields::default();
            for &(site, key) in &self.fields {
                let is_key = |segment: &str| segment == key;
                let is_index =
                    |segment: &str, expected| segment.parse::<usize>().ok() == Some(expected);
                match (site, path.as_slice()) {
                    (None, [field, ..]) => rejected.options |= is_key(field),
                    (Some(CacheSite::Tool(i)), ["tools", index, field, ..])
                    | (Some(CacheSite::System(i)), ["system", index, field, ..]) => {
                        rejected.marks |= is_index(index, i) && is_key(field);
                    }
                    (Some(CacheSite::Message(i)), [root, index, field, ..]) => {
                        rejected.marks |= *root == list && is_index(index, i) && is_key(field);
                    }
                    (
                        Some(CacheSite::Part(i, j) | CacheSite::ResultPart(i, j)),
                        [root, index, section, part, field, ..],
                    ) => {
                        let expected = if matches!(site, Some(CacheSite::Part(..))) {
                            "content"
                        } else {
                            "output"
                        };
                        rejected.marks |= *root == list
                            && *section == expected
                            && is_index(index, i)
                            && is_index(part, j)
                            && is_key(field);
                    }
                    _ => {}
                }
            }
            if !rejected.any_rejected()
                && let [key] = path.as_slice()
                && param.trim() == *key
            {
                // A bare key with no matching root may name an unsupported inline field.
                rejected.marks = self
                    .fields
                    .iter()
                    .any(|(site, sent)| site.is_some() && sent == key);
            }
            return rejected;
        }
        let mut rejected = RejectedCacheFields::default();
        for key in message.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
            for &(site, sent) in &self.fields {
                if key == sent {
                    rejected.marks |= site.is_some();
                    rejected.options |= site.is_none();
                }
            }
        }
        if rejected.marks && rejected.options {
            RejectedCacheFields::default()
        } else {
            rejected
        }
    }
}

/// Inputs that determine how decoded cache syntax is applied to an encoded request.
pub(crate) struct CacheEncodeContext<'a> {
    pub(crate) protocol: Protocol,
    pub(crate) decoded: &'a DecodedCache,
    pub(crate) translated: bool,
    pub(crate) origin_matches: bool,
    pub(crate) rejected_fields: RejectedCacheFields,
}

impl CacheEncodeContext<'_> {
    pub(crate) fn is_cache_free_chat(&self, request: &ModelRequest) -> bool {
        self.protocol == Protocol::ChatCompletions
            && request.prompt_cache.is_none()
            && self.decoded.options.is_empty()
            && self.decoded.opaque.is_empty()
    }
}

pub(crate) fn encode_request_cache(
    encode_context: CacheEncodeContext<'_>,
    request: &ModelRequest,
    wire: &mut http::Request<Box<RawValue>>,
    cx: &AdapterContext,
    run: impl FnOnce(&RawValue, &str) -> Result<ModelRequest>,
) -> Result<()> {
    let CacheEncodeContext {
        protocol, decoded, ..
    } = encode_context;
    if !supports_cache_controls(protocol) {
        if decoded.options.values().any(prewarms) {
            return Err(prewarm_error(protocol));
        }
        if let Some(cache) = &request.prompt_cache {
            if cache.automatic == Some(AutomaticCache::Off) {
                return Err(opt_out_error(protocol));
            }
            if cache.automatic.is_some() {
                dropped(
                    cx,
                    protocol,
                    "prompt_cache.automatic",
                    "route cannot represent the requested automatic cache policy",
                )?;
            }
            if !cache.breakpoints.is_empty() {
                cx.note(
                    DiagnosticKind::Dropped,
                    protocol,
                    "prompt_cache.breakpoints",
                    "route has no configured support for explicit cache breakpoints",
                )?;
            }
        }
        if !decoded.opaque.is_empty() || !decoded.options.is_empty() {
            dropped(
                cx,
                protocol,
                "prompt_cache",
                "opaque cache controls require their origin route",
            )?;
        }
        return Ok(());
    }
    // The cache-free Chat wire can be inspected directly by the encoder.
    if cx.check_unmarked_chat
        && let Some(hints) = wire.extensions_mut().remove::<UnmarkedChatHints>()
        && hints.body.get() == wire.body().get()
    {
        wire.extensions_mut().insert(hints.usage);
        return Ok(());
    }
    let mut body: Value =
        serde_json::from_str(wire.body().get()).map_err(|error| Error::Internal {
            message: format!("invalid encoded generation JSON: {error}"),
        })?;
    if encode_value(
        encode_context,
        request,
        &mut body,
        wire.extensions_mut(),
        cx,
        run,
    )? {
        *wire.body_mut() = crate::json::to_raw(protocol, &body)?;
    }
    Ok(())
}

/// Usage evidence supplied by the Chat encoder after checking its typed fields.
#[derive(Clone)]
pub(crate) struct UnmarkedChatHints {
    // A wrapping adapter can edit the bytes after delegating to the built-in.
    pub(crate) body: Box<RawValue>,
    pub(crate) usage: crate::RequestUsageHints,
}

pub(crate) fn contains_untyped_cache_fields(fields: &Map<String, Value>) -> bool {
    [CACHE_CONTROL, PROMPT_CACHE_BREAKPOINT, PROMPT_CACHE_OPTIONS]
        .into_iter()
        .any(|key| fields.contains_key(key))
}

pub(crate) fn unmarked_chat_write_hint() -> CacheWriteHint {
    unmarked_write_hint(CacheDialect::from_protocol(Protocol::ChatCompletions))
}

fn encode_value(
    encode_context: CacheEncodeContext<'_>,
    request: &ModelRequest,
    wire_body: &mut Value,
    extensions: &mut http::Extensions,
    cx: &AdapterContext,
    run: impl FnOnce(&RawValue, &str) -> Result<ModelRequest>,
) -> Result<bool> {
    let CacheEncodeContext {
        protocol,
        decoded,
        translated,
        origin_matches,
        rejected_fields,
    } = encode_context;
    if !wire_body.is_object() {
        return Err(Error::Internal {
            message: "encoded generation JSON must be an object".to_owned(),
        });
    }
    let dialect = CacheDialect::from_protocol(protocol);
    let cache = request.prompt_cache.as_ref();
    let automatic = cache.and_then(|cache| cache.automatic);
    let marks = cache.map_or(&[][..], |cache| cache.breakpoints.as_slice());
    let same_dialect =
        origin_matches && decoded.dialect == Some(dialect) && dialect != CacheDialect::Unsupported;
    let options_key = dialect.options_field();
    let has_opaque = !decoded.options.is_empty() || !decoded.opaque.is_empty();
    let list = list_key(protocol);
    let legacy_controls = strip_untyped_controls(wire_body, list);
    if legacy_controls {
        dropped(
            cx,
            protocol,
            "prompt_cache",
            "cache controls on a model request must use typed prompt_cache",
        )?;
    }

    let mut expanded = Vec::new();
    let candidates = if (!marks.is_empty() || (same_dialect && !decoded.opaque.is_empty()))
        && !rejected_fields.marks
    {
        expanded = expand_text(wire_body, protocol, list);
        project_candidates(
            wire_body,
            protocol,
            dialect,
            same_dialect && !decoded.opaque.is_empty(),
            run,
        )
    } else {
        BTreeMap::new()
    };
    let mut scheduled = BTreeSet::new();
    let mut planned = Vec::new();
    for (index, mark) in marks.iter().enumerate() {
        let ttl = dialect.encode_breakpoint_ttl(mark.lifetime).filter(|_| {
            mark.lifetime.is_none()
                || mark.after.wire_layout.is_none()
                || decoded.dialect.is_none_or(|source| source == dialect)
        });
        let candidate = matching_site(&candidates, &mark.after, |site| {
            site.eligible(wire_body, protocol, dialect) && !scheduled.contains(&site)
        });
        if let (Some(site), Some(_)) = (candidate, ttl) {
            scheduled.insert(site);
            planned.push((site, mark.lifetime));
        } else if !rejected_fields.marks && dialect.default_lifetime().is_none() {
            cx.note(
                DiagnosticKind::Dropped,
                protocol,
                format!("prompt_cache.breakpoints[{index}]"),
                "omitted the explicit cache breakpoint because this route has no configured support for it. Automatic caching can still apply.",
            )?;
        } else {
            dropped(
                cx,
                protocol,
                format!("prompt_cache.breakpoints[{index}]"),
                if rejected_fields.marks {
                    "upstream rejected the cache marker field"
                } else if ttl.is_none() {
                    "route cannot represent the requested cache lifetime"
                } else {
                    "the final prompt has no eligible site with the same prefix"
                },
            )?;
        }
    }
    if marks.is_empty()
        && automatic.is_none()
        && !has_opaque
        && dialect == CacheDialect::AnthropicMessages
        && translated
        && !rejected_fields.marks
    {
        let hour = cx
            .options
            .default_prompt_cache_duration
            .is_some_and(|duration| duration.as_secs() >= 3600);
        let lifetime = Some(idle_lifetime(if hour { 3600 } else { 300 }));
        planned.extend(default_claude_sites(wire_body).map(|site| (site, lifetime)));
    }
    let mut option = encode_automatic(
        dialect,
        decoded.dialect.filter(|_| decoded.automatic == automatic),
        automatic,
        rejected_fields,
        protocol,
        cx,
    )?;
    enforce_limits(
        &mut planned,
        wire_body,
        dialect,
        automatic,
        &mut option,
        protocol,
        cx,
    )?;

    let off = automatic == Some(AutomaticCache::Off);
    let fields = wire_body
        .as_object_mut()
        .expect("encoded generation object");
    let has_options = option.is_some();
    if let Some(option) = option {
        fields.insert(options_key.into(), option);
    }
    for (key, raw) in &decoded.options {
        if same_dialect && !rejected_fields.options {
            let original = fields.get(key);
            let mut candidate = raw.clone();
            if let (Some(existing), Some(raw)) =
                (original.and_then(Value::as_object), raw.as_object())
            {
                let mut merged = existing.clone();
                for (key, value) in raw {
                    merged.entry(key).or_insert_with(|| value.clone());
                }
                candidate = Value::Object(merged);
            } else if let Some(existing) = original {
                // An opaque non-object must not replace a known selector.
                candidate = existing.clone();
            }
            // Keep known Off semantics in the actual root.
            if (off && !off_option_compatible(dialect, key, &candidate))
                || (original.is_some() && !raw.is_object())
            {
                if prewarms(raw) {
                    return Err(prewarm_error(protocol));
                }
                dropped(
                    cx,
                    protocol,
                    "prompt_cache.automatic",
                    "opaque cache options conflict with the emitted cache policy or lifetime",
                )?;
            } else {
                fields.insert(key.clone(), candidate);
            }
        } else if prewarms(raw) {
            return Err(prewarm_error(protocol));
        } else {
            dropped(
                cx,
                protocol,
                "prompt_cache.automatic",
                "opaque cache controls require their origin route",
            )?;
        }
    }
    let inherited = dialect.automatic_ttl(wire_body[options_key].get("ttl"));
    let mut typed_marks = false;
    for (site, lifetime) in planned {
        let ttl = dialect.encode_inherited_ttl(lifetime, inherited);
        let Some(ttl) = ttl else {
            dropped(
                cx,
                protocol,
                "prompt_cache.breakpoints",
                "route cannot override the emitted request-wide cache lifetime",
            )?;
            continue;
        };
        if let Some(fields) = site.value(wire_body, list) {
            fields.insert(
                dialect.breakpoint_field().into(),
                dialect.encode_breakpoint(ttl),
            );
            typed_marks = true;
        }
    }
    for mark in &decoded.opaque {
        if same_dialect
            && !rejected_fields.marks
            && (!off || typed_marks)
            && let Some(boundary) = &mark.boundary
            && let Some(site) = matching_site(&candidates, boundary, |_| true)
            && let Some(fields) = site.value(wire_body, list)
            && !fields.contains_key(mark.key)
        {
            fields.insert(mark.key.into(), mark.value.clone());
        } else {
            dropped(
                cx,
                protocol,
                "prompt_cache.breakpoints",
                "opaque cache marker requires its origin route and prefix",
            )?;
        }
    }
    for (index, field) in expanded {
        let content = &mut wire_body[list][index][field];
        if let Some(text) = content[0]
            .as_object()
            .filter(|fields| fields.len() == 2)
            .and_then(|fields| fields.get("text"))
        {
            *content = text.clone();
        }
    }
    if off && !honors_opt_out(dialect, wire_body) {
        return Err(opt_out_error(protocol));
    }
    let cache_write = if typed_marks || has_options || has_opaque {
        if let Some(sent) = SentCacheFields::from_encoded_body(protocol, wire_body) {
            extensions.insert(sent);
        }
        request_cache_write_hint(protocol, wire_body)
    } else {
        unmarked_write_hint(CacheDialect::from_protocol(protocol))
    };
    extensions.insert(protocol.usage_hints(wire_body, cache_write));
    Ok(legacy_controls || cache.is_some() || has_opaque || typed_marks || has_options)
}

fn default_claude_sites(body: &Value) -> impl Iterator<Item = CacheSite> {
    let last_index = |items| crate::json::array(items).len().checked_sub(1);
    let preamble = last_index(body.get("system"))
        .map(CacheSite::System)
        .or_else(|| last_index(body.get("tools")).map(CacheSite::Tool));
    let list = list_key(Protocol::Messages);
    let messages = crate::json::array(body.get(list));
    let user = messages
        .iter()
        .rposition(|message| message["role"] != "system")
        .and_then(|index| {
            let message = &messages[index];
            if message["role"] != "user" {
                return None;
            }
            last_index(message.get("content"))
                .map(|part| CacheSite::Part(index, part))
                .filter(|site| {
                    site.eligible(body, Protocol::Messages, CacheDialect::AnthropicMessages)
                })
        });
    preamble.into_iter().chain(user)
}

// Project the final adapter layout back through its decoder. Probe tags record
// which exact emitted objects survive grouping, splitting, and role handling.
type Candidates = BTreeMap<[u8; 32], Vec<(CacheSite, Option<[u8; 32]>)>>;

fn project_candidates(
    body: &mut Value,
    protocol: Protocol,
    dialect: CacheDialect,
    include_opaque: bool,
    run: impl FnOnce(&RawValue, &str) -> Result<ModelRequest>,
) -> Candidates {
    let list = list_key(protocol);
    let candidates: Vec<_> = sites(body, list)
        .into_iter()
        .filter(|site| include_opaque || site.eligible(body, protocol, dialect))
        .collect();
    let mut by_prefix = BTreeMap::<_, Vec<_>>::new();
    if candidates.is_empty() {
        return by_prefix;
    }
    let probe = probe_key(body);
    for (index, site) in candidates.iter().enumerate() {
        if let Some(fields) = site.value(body, list) {
            add_probe(fields, &probe, index);
        }
    }
    let raw = serde_json::value::to_raw_value(body).expect("JSON request");
    for site in &candidates {
        if let Some(fields) = site.value(body, list) {
            fields.remove(&probe);
        }
    }
    let Ok(mut projected) = run(&raw, &probe) else {
        return by_prefix;
    };
    let gaps = take_probes(&mut projected, &probe);
    let prefixes = prefixes(&projected, &gaps);
    let wanted = gaps
        .keys()
        .filter_map(|&index| candidates.get(index).copied())
        .collect();
    let layouts = layouts(body, protocol, &wanted);
    for (index, gap) in gaps {
        if let (Some(&site), Some(boundary)) = (candidates.get(index), prefixes.get(&gap)) {
            by_prefix
                .entry(boundary.prefix)
                .or_default()
                .push((site, layouts.get(&site).copied()));
        }
    }
    by_prefix
}

fn matching_site(
    candidates: &Candidates,
    boundary: &PromptBoundary,
    eligible: impl Fn(CacheSite) -> bool,
) -> Option<CacheSite> {
    candidates
        .get(&boundary.prefix)?
        .iter()
        .filter(|(site, target)| {
            eligible(*site)
                && boundary
                    .required_wire_layout()
                    .is_none_or(|layout| *target == Some(layout))
        })
        .min_by_key(|(site, _)| matches!(site, CacheSite::Message(_)) != boundary.message_mark)
        .map(|(site, _)| *site)
}

fn strip_untyped_controls(body: &mut Value, list: &str) -> bool {
    let remove = |fields: &mut Map<String, Value>| {
        let mut removed = false;
        for key in [CACHE_CONTROL, PROMPT_CACHE_BREAKPOINT, PROMPT_CACHE_OPTIONS] {
            removed |= fields.remove(key).is_some();
        }
        removed
    };
    let mut removed = body.as_object_mut().is_some_and(remove);
    for site in sites(body, list) {
        removed |= site.value(body, list).is_some_and(remove);
    }
    removed
}

fn expand_text(body: &mut Value, protocol: Protocol, list: &str) -> Vec<(usize, &'static str)> {
    let Some(messages) = body.get_mut(list).and_then(Value::as_array_mut) else {
        return Vec::new();
    };
    let mut expanded = Vec::new();
    for (index, message) in messages.iter_mut().enumerate() {
        let field = if protocol == Protocol::Responses
            && matches!(
                message["type"].as_str(),
                Some("function_call_output" | "custom_tool_call_output")
            ) {
            "output"
        } else {
            "content"
        };
        let Some(content) = message.get_mut(field) else {
            continue;
        };
        if let Some(text) = content.as_str() {
            let kind = if protocol == Protocol::Responses {
                "input_text"
            } else {
                "text"
            };
            *content = json!([{ "type": kind, "text": text }]);
            expanded.push((index, field));
        }
    }
    expanded
}

fn dropped(
    cx: &AdapterContext,
    protocol: Protocol,
    path: impl Into<String>,
    message: &str,
) -> Result<()> {
    cx.diagnose(DiagnosticKind::Dropped, protocol, path, message)
}

fn prewarms(raw: &Value) -> bool {
    raw.get("prewarm")
        .is_some_and(|value| value != false && !value.is_null())
}

fn prewarm_error(protocol: Protocol) -> Error {
    Error::InvalidRequest {
        protocol,
        message: "cache prewarm requires its origin route".into(),
    }
}

fn opt_out_error(protocol: Protocol) -> Error {
    Error::InvalidRequest {
        protocol,
        message: "the selected route cannot honor the explicit prompt-cache opt-out".into(),
    }
}

fn off_option_compatible(dialect: CacheDialect, key: &str, raw: &Value) -> bool {
    if raw.is_null() {
        return true;
    }
    if key != dialect.options_field() || prewarms(raw) {
        return false;
    }
    let Some(fields) = raw.as_object() else {
        return false;
    };
    dialect.decode_automatic(&recognized_options(fields)) == Some(AutomaticCache::Off)
}

fn honors_opt_out(dialect: CacheDialect, body: &Value) -> bool {
    if [CACHE_CONTROL, PROMPT_CACHE_OPTIONS, PROMPT_CACHE_BREAKPOINT]
        .iter()
        .any(|key| {
            body.get(key)
                .is_some_and(|raw| !off_option_compatible(dialect, key, raw))
        })
    {
        return false;
    }
    match dialect {
        CacheDialect::AnthropicMessages => true,
        CacheDialect::OpenAiChatCompletions | CacheDialect::OpenAiResponses => {
            !body[dialect.options_field()].is_null()
        }
        CacheDialect::Unsupported => false,
    }
}

fn recognized_options(fields: &Map<String, Value>) -> Value {
    Value::Object(
        fields
            .iter()
            .filter(|(key, _)| matches!(key.as_str(), "mode" | "type" | "ttl"))
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect(),
    )
}

fn encode_automatic(
    dialect: CacheDialect,
    source_dialect: Option<CacheDialect>,
    automatic: Option<AutomaticCache>,
    rejected_fields: RejectedCacheFields,
    protocol: Protocol,
    cx: &AdapterContext,
) -> Result<Option<Value>> {
    let Some(automatic) = automatic else {
        return Ok(None);
    };
    let (lifetime, selector) = match automatic {
        AutomaticCache::Off => {
            return match dialect {
                CacheDialect::AnthropicMessages => Ok(None),
                CacheDialect::OpenAiChatCompletions | CacheDialect::OpenAiResponses
                    if !rejected_fields.options =>
                {
                    Ok(Some(dialect.encode_automatic(CacheMode::Explicit, None)))
                }
                _ => Err(opt_out_error(protocol)),
            };
        }
        AutomaticCache::ProviderManaged { lifetime } => (
            lifetime,
            matches!(
                dialect,
                CacheDialect::OpenAiChatCompletions | CacheDialect::OpenAiResponses
            ),
        ),
        AutomaticCache::LastEligible { lifetime } => (
            lifetime,
            matches!(
                dialect,
                CacheDialect::AnthropicMessages
                    | CacheDialect::OpenAiChatCompletions
                    | CacheDialect::OpenAiResponses
            ),
        ),
    };
    // Moving selectors have different eligibility on different providers even
    // when their wire controls have similar names.
    let compatible_source = source_dialect.is_none_or(|source| source == dialect);
    if selector
        && compatible_source
        && !rejected_fields.options
        && let Some(ttl) = dialect.encode_automatic_ttl(lifetime)
    {
        return Ok(Some(dialect.encode_automatic(CacheMode::Implicit, ttl)));
    }
    dropped(
        cx,
        protocol,
        "prompt_cache.automatic",
        "route cannot represent the requested automatic selector or lifetime",
    )?;
    Ok(None)
}

fn enforce_limits(
    planned: &mut Vec<(CacheSite, Option<Lifetime>)>,
    body: &Value,
    dialect: CacheDialect,
    automatic: Option<AutomaticCache>,
    option: &mut Option<Value>,
    protocol: Protocol,
    cx: &AdapterContext,
) -> Result<()> {
    let mut remaining = match dialect {
        CacheDialect::AnthropicMessages => 4,
        _ => return Ok(()),
    };
    // OpenAI's write budget does not cap declarations.
    let declared = planned.len();
    planned.sort_unstable_by_key(|(site, _)| match *site {
        CacheSite::Tool(index) => (0, index, 0),
        CacheSite::System(index) => (1, index, 0),
        CacheSite::Part(message, part) | CacheSite::ResultPart(message, part) => (2, message, part),
        CacheSite::Message(message) => (2, message, usize::MAX),
    });
    let mut previous = u64::MAX;
    planned.retain(|(_, lifetime)| {
        let ttl = lifetime
            .or_else(|| dialect.default_lifetime())
            .map_or(previous, seconds);
        if remaining == 0 || dialect == CacheDialect::AnthropicMessages && ttl > previous {
            return false;
        }
        remaining -= 1;
        previous = ttl;
        true
    });
    if planned.len() < declared {
        dropped(
            cx,
            protocol,
            "prompt_cache.breakpoints",
            "route declaration limit or TTL order prevents some cache marks",
        )?;
    }
    if dialect == CacheDialect::AnthropicMessages
        && option.is_some()
        && let Some(AutomaticCache::LastEligible { lifetime }) = automatic
    {
        let tail = sites(body, list_key(protocol))
            .into_iter()
            .rev()
            .find(|site| site.eligible(body, protocol, dialect));
        let ttl = lifetime.or_else(|| dialect.default_lifetime());
        let final_mark = planned.last().map(|(site, mark)| (*site, mark.or(ttl)));
        if final_mark.is_some_and(|(site, mark)| Some(site) == tail && mark != ttl)
            || (remaining == 0
                && final_mark.is_none_or(|(site, mark)| Some(site) != tail || mark != ttl))
            || final_mark.is_some_and(|(_, mark)| mark.map(seconds) < ttl.map(seconds))
        {
            dropped(
                cx,
                protocol,
                "prompt_cache.automatic",
                "automatic checkpoint conflicts with Anthropic's cache slots or TTL order",
            )?;
            *option = None;
        }
    }
    Ok(())
}

const fn seconds(lifetime: Lifetime) -> u64 {
    match lifetime {
        Lifetime::Minimum(seconds) | Lifetime::IdleTimeout(seconds) | Lifetime::Fixed(seconds) => {
            seconds.get()
        }
    }
}

fn hosted_claude(body: &Value, dialect: CacheDialect) -> bool {
    dialect == CacheDialect::AnthropicMessages
        && (crate::json::array(body.get("tools"))
            .iter()
            .any(|tool| !matches!(tool["type"].as_str(), None | Some("custom")))
            || !crate::json::array(body.get("mcp_servers")).is_empty())
}

pub(crate) fn request_cache_write_hint(protocol: Protocol, body: &Value) -> CacheWriteHint {
    let dialect = CacheDialect::from_protocol(protocol);
    if hosted_claude(body, dialect) {
        return CacheWriteHint::Unknown;
    }
    let options = body
        .get(dialect.options_field())
        .filter(|value| !value.is_null())
        .cloned();
    let list = list_key(protocol);
    let sites = sites(body, list);
    let options = options.as_ref();
    let Some(default) = dialect.automatic_ttl(options.and_then(|options| options.get("ttl")))
    else {
        return CacheWriteHint::Unknown;
    };
    let mut lifetimes = Vec::new();
    for site in sites
        .into_iter()
        .filter(|site| site.eligible(body, protocol, dialect))
    {
        let fields = site.read(body, list);
        for key in [CACHE_CONTROL, PROMPT_CACHE_BREAKPOINT] {
            if let Some(value) = fields.get(key).filter(|value| !value.is_null()) {
                let Some(ttl) = dialect.decode_breakpoint(key, value, default) else {
                    return CacheWriteHint::Unknown;
                };
                lifetimes.push(ttl);
            }
        }
    }
    let automatic = options.and_then(|options| dialect.decode_automatic(options));
    match automatic {
        Some(
            AutomaticCache::LastEligible { lifetime }
            | AutomaticCache::ProviderManaged { lifetime },
        ) => lifetimes.push(lifetime),
        Some(AutomaticCache::Off) => (),
        None if options.is_some() => return CacheWriteHint::Unknown,
        None if matches!(
            dialect,
            CacheDialect::OpenAiChatCompletions | CacheDialect::OpenAiResponses
        ) =>
        {
            lifetimes.push(default);
        }
        None => (),
    }
    CacheWriteHint::from_lifetimes(lifetimes.into_iter().map(|ttl| ttl.map(seconds)))
}

fn unmarked_write_hint(dialect: CacheDialect) -> CacheWriteHint {
    if matches!(
        dialect,
        CacheDialect::OpenAiChatCompletions | CacheDialect::OpenAiResponses
    ) {
        CacheWriteHint::from_lifetimes([dialect.automatic_ttl(None).flatten().map(seconds)])
    } else {
        CacheWriteHint::Unknown
    }
}

// Retain grouping and phase information that a canonical adapter may flatten.
fn prefixes(
    request: &ModelRequest,
    gaps: &BTreeMap<usize, PromptGap>,
) -> BTreeMap<PromptGap, PromptBoundary> {
    let wanted: BTreeSet<_> = gaps.values().copied().collect();
    PromptBoundary::catalog(request, &wanted)
}

fn layouts(
    body: &Value,
    protocol: Protocol,
    wanted: &BTreeSet<CacheSite>,
) -> BTreeMap<CacheSite, [u8; 32]> {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    let mut layouts = BTreeMap::new();
    if wanted.is_empty() {
        return layouts;
    }
    let mut record = |site, hash: &Sha256| {
        if wanted.contains(&site) {
            layouts.insert(site, hash.clone().finalize().into());
        }
    };
    for (index, tool) in crate::json::array(body.get("tools")).iter().enumerate() {
        hash.update(b"tool\0");
        hash.update(
            tool["type"]
                .as_str()
                .filter(|kind| !matches!(*kind, "function" | "custom"))
                .unwrap_or("")
                .as_bytes(),
        );
        record(CacheSite::Tool(index), &hash);
    }
    let instructions = if protocol == Protocol::Responses {
        "instructions"
    } else {
        "system"
    };
    if let Some(content) = body.get(instructions) {
        if content.is_string() {
            hash.update(b"instruction:text\0");
        } else {
            for (index, part) in crate::json::array(Some(content)).iter().enumerate() {
                hash.update(b"instruction:");
                hash.update(shape(part).as_bytes());
                hash.update(b"\0");
                record(CacheSite::System(index), &hash);
            }
        }
    }
    for (index, message) in crate::json::array(body.get(list_key(protocol)))
        .iter()
        .enumerate()
    {
        hash.update(b"message:");
        let role = message
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or_default();
        hash.update(role.as_bytes());
        hash.update(b"\0");
        if let Some(kind) = message
            .get("type")
            .and_then(Value::as_str)
            .filter(|kind| *kind != "message")
        {
            hash.update(kind.as_bytes());
            hash.update(b"\0");
        }
        if message["content"].is_string() {
            hash.update(b"text\0");
        }
        for (part_index, part) in crate::json::array(message.get("content"))
            .iter()
            .enumerate()
        {
            hash.update(shape(part).as_bytes());
            hash.update(b"\0");
            record(CacheSite::Part(index, part_index), &hash);
        }
        if protocol == Protocol::Responses {
            if message["output"].is_string() {
                hash.update(b"result:text\0");
            }
            for (part_index, part) in crate::json::array(message.get("output")).iter().enumerate() {
                hash.update(b"result:");
                hash.update(shape(part).as_bytes());
                hash.update(b"\0");
                record(CacheSite::ResultPart(index, part_index), &hash);
            }
        }
        for field in ["tool_calls", "refusal", "audio"] {
            if message.get(field).is_some_and(|value| !value.is_null()) {
                hash.update(field.as_bytes());
                hash.update(b"\0");
            }
        }
        record(CacheSite::Message(index), &hash);
    }
    layouts
}

fn shape(part: &Value) -> &str {
    match part["type"].as_str().unwrap_or_default() {
        "input_text" | "output_text" => "text",
        "input_image" | "image_url" => "image",
        "input_file" => "file",
        kind => kind,
    }
}

#[cfg(test)]
mod sent_cache_fields_tests {
    use super::*;
    use crate::{ApiError, ApiErrorKind};

    #[test]
    fn rejection_requires_a_sent_site_or_unambiguous_key() {
        let sent = SentCacheFields::from_encoded_body(
            Protocol::Messages,
            &json!({
                "cache_control":{"type":"ephemeral"},
                "messages":[{"content":[{"type":"text", "text":"hello",
                    "cache_control":{"vendor_extension":true},
                    "prompt_cache_breakpoint":{"vendor_extension":true}}]}]
            }),
        )
        .unwrap();
        let mut error = ApiError::new(ApiErrorKind::InvalidRequest, "Unknown cache_control field");
        assert!(!sent.rejected(&error).any_rejected());
        error.param = Some("messages[0].content[1].cache_control".into());
        assert!(!sent.rejected(&error).any_rejected());
        error.param = Some("$.messages[0].content[0].prompt_cache_breakpoint".into());
        assert!(sent.rejected(&error).marks);
        assert!(!sent.rejected(&error).options);
        error.param = None;
        error.message = "Unknown my_prompt_cache_breakpoint field".into();
        assert!(!sent.rejected(&error).any_rejected());
        error.message = "Unsupported `prompt_cache_breakpoint`".into();
        assert!(sent.rejected(&error).marks);
    }
}
