//! Deterministic starting cases. Each target also accepts arbitrary mutations.

use crate::{
    flags,
    protocol_input::{
        COMPACTION_RESPONSE, CaseKind, DIFFERENT, EQUIVALENT, FIXTURES, GENERATE_RESPONSES_ITEMS,
        RESPONSES_COMPACTION, RESPONSES_INTERLEAVED, STREAM_PREFIXES, UNRESOLVED,
    },
    selector, status_selector,
};
use mpx_graph::{CallOutcome, CallRecord, MessageGraph};
use mpx_model::{ApiError, ApiErrorKind, Block, Message, ModelRequest, ModelResponse};

const ATIF_EVENTS: &str = r#"{"type":"meta","meta":{"schema_version":"ATIF-v2.0","document_type":"events","create_time":"2026-10-30T18:00:00Z"}}
{"type":"event","session_id":"s1","trajectory_id":"t1","event":{"event_id":"e0","timestamp":"2026-10-30T18:00:00Z","trajectory":{"agent":{"name":"fuzz","version":"1","model":{"name":"model","provider":"provider"}},"environments":[{"os":"linux","cwd":"/workspace"}]}}}
{"type":"event","session_id":"s1","trajectory_id":"t1","event":{"event_id":"e1","timestamp":"2026-10-30T18:00:01Z","step":{"source":"user","content":[{"text":"Inspect the repository."}]}}}
{"type":"event","session_id":"s1","trajectory_id":"t1","event":{"event_id":"e2","timestamp":"2026-10-30T18:00:02Z","response_id":"msg_1","step":{"source":"agent","content":[{"reasoning":{"text":"Run the checks."}},{"text":"Running checks."},{"action_id":"a1"}],"actions":[{"action_id":"a1","type":"tool","name":"Bash","arguments":{"command":"cargo test"},"canonical":{"shell_command":{"cwd":"/workspace","command":"cargo test"}}}],"stop_reason":"tools","metrics":{"input_tokens":100,"output_tokens":20}}}}
{"type":"event","session_id":"s1","trajectory_id":"t1","event":{"event_id":"e3","timestamp":"2026-10-30T18:00:03Z","action":{"action_id":"a1","output":[{"text":"passed"}]}}}
{"type":"event","session_id":"s1","trajectory_id":"t1","event":{"event_id":"e4","branch":{"after_event_id":"e1","reason":"retry"},"timestamp":"2026-10-30T18:00:04Z","response_id":"msg_2","step":{"source":"agent","content":[{"text":"Retried."}],"stop_reason":"completed"}}}
{"type":"extension","session_id":"s1","trajectory_id":"t1","extension":{"namespace":"com.example.fuzz","data":{"score":1}}}
"#;

const ATIF_TRAJECTORIES: &str = r#"{"type":"meta","meta":{"schema_version":"ATIF-v2.0","document_type":"trajectories"}}
{"type":"trajectory","session_id":"s1","trajectory_id":"t1","trajectory":{"status":"completed","step_count":2,"first_step_id":1}}
{"type":"step","session_id":"s1","trajectory_id":"t1","step":{"step_id":1,"source":"user","start_time":"2026-10-30T18:00:00Z","content":[{"text":"A unicode-safe seed: ąęįőú 日本語 🦉 repeated repeated repeated repeated repeated."}]}}
{"type":"step","session_id":"s1","trajectory_id":"t1","step":{"step_id":2,"source":"agent","start_time":"2026-10-30T18:00:01Z","content":[{"text":"Another long response with multibyte chars αβγδεζηθ and enough text to cross small limits."}]}}
"#;

/// Index of `200 OK` in [`crate::STATUSES`].
const OK: usize = 3;
const RAW: u8 = CaseKind::Raw as u8;
const FIXTURE: u8 = CaseKind::Fixture as u8;
const GENERATED: u8 = CaseKind::Generated as u8;
const ROUNDTRIP_TEXTS: [(&str, &[u8]); 2] = [
    ("emoji", b"Hi \xf0\x9f\xa6\x89 \"\\\n\0"),
    ("escapes", b"quote \"\\\n\0 \xe6\x9c\xab "),
];

pub struct Seed {
    pub target: &'static str,
    pub name: String,
    pub bytes: Vec<u8>,
}

fn seed(target: &'static str, name: impl Into<String>, header: &[u8], payload: &[u8]) -> Seed {
    Seed {
        target,
        name: name.into(),
        bytes: [header, payload].concat(),
    }
}

/// Encodes a stream header with its cut-byte count and cut points.
fn stream_header(header: [u8; 4], cuts: &[u16]) -> Vec<u8> {
    let mut bytes = header.to_vec();
    bytes.push(u8::try_from(cuts.len() * 2).expect("few cuts"));
    bytes.extend(cuts.iter().flat_map(|cut| cut.to_le_bytes()));
    bytes
}

fn graph_seed_set(prefix: &str, records: Vec<CallRecord>) -> Vec<Seed> {
    let encoded_calls = serde_json::to_vec(&records).expect("graph call seeds serialize");

    let graph = MessageGraph::from_calls("seed", records).expect("graph call seeds resolve");
    let encoded_parts =
        serde_json::to_vec(&graph.into_parts()).expect("graph parts seeds serialize");
    vec![
        seed(
            "graph_resolve",
            format!("{prefix}calls"),
            &[0],
            &encoded_calls,
        ),
        seed(
            "graph_resolve",
            format!("{prefix}parts"),
            &[1],
            &encoded_parts,
        ),
        seed("atif_v1", format!("{prefix}calls"), &[], &encoded_calls),
    ]
}

fn graph_seeds() -> Vec<Seed> {
    let prompt = Message::user("Inspect the repository.");
    let first_reply = ModelResponse::builder()
        .id("resp-1")
        .model("model")
        .content([Block::text("Inspection complete.")])
        .build();
    let first = CallRecord::new(
        "first",
        1,
        ModelRequest::new("model", [prompt.clone()]),
        first_reply.clone(),
    );
    let mut second_request = ModelRequest::new(
        "model",
        [
            prompt.clone(),
            first_reply.to_message(),
            Message::user("Fix the failure."),
        ],
    );
    second_request.previous_response_id = Some("resp-1".into());
    let second_reply = ModelResponse::builder()
        .id("resp-2")
        .model("model")
        .content([Block::text("Fixed.")])
        .build();
    let second = CallRecord::new("second", 2, second_request.clone(), second_reply);
    let retry = CallRecord::new(
        "retry",
        3,
        second_request,
        ApiError::new(ApiErrorKind::Upstream, "temporary failure"),
    );
    let mut interrupted_request =
        ModelRequest::new("model", [prompt.clone(), first_reply.to_message()]);
    interrupted_request.previous_response_id = Some("resp-1".into());
    let interrupted = CallRecord::new(
        "interrupted",
        2,
        interrupted_request,
        CallOutcome::Interrupted {
            partial: Some(
                ModelResponse::builder()
                    .id("resp-partial")
                    .model("model")
                    .content([Block::text("We")])
                    .build(),
            ),
            error: None,
        },
    );
    let mut done_request = ModelRequest::new(
        "model",
        [
            prompt,
            first_reply.to_message(),
            Message::user("Change the MSRV."),
        ],
    );
    done_request.previous_response_id = Some("resp-1".into());
    let done = CallRecord::new(
        "done",
        3,
        done_request,
        ModelResponse::builder()
            .id("resp-2")
            .model("model")
            .content([Block::text("Finished.")])
            .build(),
    );

    let mut seeds = graph_seed_set("", vec![first.clone(), second, retry]);
    seeds.extend(graph_seed_set(
        "interrupted-",
        vec![first, interrupted, done],
    ));
    seeds
}

pub fn catalog() -> Vec<Seed> {
    let mut seeds = Vec::new();
    protocol_seeds(&mut seeds);
    redaction_seeds(&mut seeds);
    serde_seeds(&mut seeds);
    catalog_parser_seeds(&mut seeds);
    structured_seeds(&mut seeds);
    seeds
}

fn protocol_seeds(seeds: &mut Vec<Seed>) {
    fixture_protocol_seeds(seeds);
    protocol_edge_seeds(seeds);
    request_profile_seeds(seeds);
    responses_stream_seeds(seeds);
}

fn fixture_protocol_seeds(seeds: &mut Vec<Seed>) {
    for (index, fixture) in FIXTURES.iter().enumerate() {
        let name = fixture.name;
        let native = selector(index, 0);
        let next = (index + 1) % FIXTURES.len();
        let next_stream = selector(next, flags::STREAM_SELECTOR);
        let upstream = status_selector(index, OK);
        let transcoder_flags = if index % 2 == 0 {
            0
        } else {
            flags::REJECT_LOSS
        };
        seeds.push(seed(
            "protocol_request",
            format!("{name}-native"),
            &[native, native, 0],
            fixture.request,
        ));
        seeds.push(seed(
            "protocol_request",
            format!("{name}-cross"),
            &[native, selector(next, 0), transcoder_flags],
            fixture.request,
        ));
        for kind in CaseKind::ALL {
            let mode = kind as u8;
            // Fixture inputs ignore the payload; Generated inputs embed it.
            let payload = |raw| match kind {
                CaseKind::Raw => raw,
                CaseKind::Fixture => &[][..],
                CaseKind::Generated => b"seed \"\\\n\0".as_slice(),
            };
            let name = format!("{name}-{}", kind.label());
            seeds.push(seed(
                "protocol_response",
                &name,
                &[mode, upstream, native, transcoder_flags],
                payload(fixture.response),
            ));
            let stream_payload = match kind {
                CaseKind::Generated => &[index as u8][..],
                _ => payload(fixture.stream),
            };
            seeds.push(seed(
                "protocol_stream",
                &name,
                &stream_header(
                    [mode, native, next_stream, transcoder_flags],
                    &[1, u16::MAX / 2],
                ),
                stream_payload,
            ));
        }
        for (label, text) in ROUNDTRIP_TEXTS {
            seeds.push(seed(
                "protocol_roundtrip",
                format!("{name}-{label}"),
                &[native, selector(next, 0), transcoder_flags],
                text,
            ));
        }
        let translated = flags::STREAM_SELECTOR;
        seeds.push(seed(
            "protocol_response",
            format!("{name}-translated-stream"),
            &[
                FIXTURE,
                upstream,
                selector(next, translated),
                transcoder_flags,
            ],
            &[],
        ));
        for (target_index, target_fixture) in FIXTURES.iter().enumerate() {
            let target = selector(target_index, 0);
            seeds.push(seed(
                "protocol_response",
                format!("{name}-semantic-to-{}", target_fixture.name),
                &[GENERATED, upstream, target, transcoder_flags],
                b"semantic \"\\\n\0".as_slice(),
            ));
            seeds.push(seed(
                "protocol_roundtrip",
                format!("{name}-semantic-to-{}", target_fixture.name),
                &[native, target, transcoder_flags | flags::TOOL_RESPONSE],
                ROUNDTRIP_TEXTS[0].1,
            ));
        }
    }
}

fn protocol_edge_seeds(seeds: &mut Vec<Seed>) {
    for (status, message) in ["bad request", "rate limited", "server error"]
        .into_iter()
        .enumerate()
    {
        seeds.push(seed(
            "protocol_response",
            format!("http-error-{status}"),
            &[RAW, status_selector(0, status), 0, 0],
            format!(r#"{{"error":{{"message":"{message}"}}}}"#).as_bytes(),
        ));
    }
    let gemini = selector(3, 0);
    let chat = selector(0, 0);
    seeds.push(seed(
        "protocol_response",
        "mislabeled-sse",
        &[RAW, status_selector(0, OK), chat, 0],
        FIXTURES[0].stream,
    ));
    seeds.push(seed(
        "protocol_response",
        "stop-without-tool-calls",
        &[RAW, status_selector(0, OK), chat, 0],
        br#"{"id":"chat_1","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"tool_calls"}]}"#,
    ));
    seeds.push(seed(
        "protocol_response",
        "chat-envelope-message",
        &[RAW, status_selector(0, OK), chat, 0],
        br#"{"choices":[{}],"message":{"role":""}}"#,
    ));
    let missing_gemini_tool_id = b"data: {\"candidates\":[{\"index\":0,\"content\":{\"role\":\"model\",\"parts\":[{\"functionCall\":{\"name\":\"lookup\",\"args\":{}}}]},\"finishReason\":\"STOP\"}]}\n\n";
    for (transcoder_flags, name) in [
        (0, "gemini-missing-tool-id"),
        (flags::REJECT_LOSS, "gemini-missing-tool-id-reject"),
    ] {
        seeds.push(seed(
            "protocol_stream",
            name,
            &stream_header([RAW, gemini, gemini, transcoder_flags], &[1, u16::MAX / 2]),
            missing_gemini_tool_id,
        ));
    }
    for (prefix, name) in [(2, "double-bom"), (3, "comment-before-bom")] {
        debug_assert!(prefix < STREAM_PREFIXES.len());
        seeds.push(seed(
            "protocol_stream",
            name,
            &stream_header([GENERATED, gemini, gemini, 0], &[1, 2, 3]),
            &[prefix as u8],
        ));
    }
    seeds.push(seed(
        "protocol_roundtrip",
        "chat-stream-portable-extension",
        &[0, 0, 105],
        &[],
    ));
    seeds.push(seed(
        "protocol_stream",
        "invalid-utf8",
        &stream_header([RAW, gemini, gemini, 0], &[1, 2, 3]),
        &[b"data: \xff\n\n".as_slice(), FIXTURES[3].stream].concat(),
    ));
}

fn request_profile_seeds(seeds: &mut Vec<Seed>) {
    let chat = selector(0, 0);
    let responses = selector(1, 0);
    let gemini = selector(3, 0);
    let controls = br#"{"model":"m","input":"hi","temperature":0.3,"reasoning":{"effort":"high"}}"#;
    for (name, target, model_flags, body) in [
        ("alias", responses, EQUIVALENT, controls.as_slice()),
        ("unresolved", responses, UNRESOLVED, controls),
        ("reroute", responses, DIFFERENT, controls),
        (
            "unknown-effort",
            selector(2, 0),
            EQUIVALENT,
            br#"{"model":"m","input":"hi","temperature":0.3,"reasoning":{"effort":"future"}}"#,
        ),
        (
            "strict-schema",
            gemini,
            DIFFERENT,
            br#"{"model":"m","input":"hi","text":{"format":{"type":"json_schema","schema":{},"strict":true}}}"#,
        ),
        (
            "persistent",
            chat,
            DIFFERENT,
            br#"{"model":"m","input":"hi","reasoning":{"effort":"disabled"}}"#,
        ),
        (
            "tier",
            gemini,
            DIFFERENT,
            br#"{"model":"m","input":"hi","service_tier":"priority"}"#,
        ),
        (
            "opaque-tier",
            chat,
            EQUIVALENT,
            br#"{"model":"m","input":"hi","service_tier":"future"}"#,
        ),
        (
            "opaque-retention",
            responses,
            DIFFERENT,
            br#"{"model":"m","input":"hi","prompt_cache_retention":"future"}"#,
        ),
    ] {
        seeds.push(seed(
            "protocol_request",
            name,
            &[responses, target, model_flags],
            body,
        ));
    }
    let continuation = br#"{"model":null,"previous_response_id":"resp_previous"}"#;
    for (name, upstream, request) in [
        ("compact-input", responses, br#"{"model":"m","input":[{"role":"user","content":"hello"},{"type":"compaction","id":"cmp_1","encrypted_content":"opaque"}]}"#.as_slice()),
        ("compact-continuation", responses, continuation.as_slice()),
        ("compact-stream-rejected", responses, br#"{"model":"m","input":"hello","stream":true}"#.as_slice()),
        ("compact-cross-rejected", chat, continuation.as_slice()),
    ] {
        seeds.push(seed(
            "protocol_request",
            name,
            &[responses, upstream, RESPONSES_COMPACTION],
            request,
        ));
    }
}

fn responses_stream_seeds(seeds: &mut Vec<Seed>) {
    let responses = selector(1, 0);
    for kind in CaseKind::ALL {
        let payload = match kind {
            CaseKind::Raw => COMPACTION_RESPONSE,
            CaseKind::Fixture => &[],
            CaseKind::Generated => ROUNDTRIP_TEXTS[0].1,
        };
        seeds.push(seed(
            "protocol_response",
            format!("compact-{}", kind.label()),
            &[
                kind as u8,
                status_selector(1, OK),
                responses,
                RESPONSES_COMPACTION,
            ],
            payload,
        ));
    }
    seeds.push(seed(
        "protocol_response",
        "compact-stream-rejected",
        &[RAW, status_selector(1, OK), responses, RESPONSES_COMPACTION],
        FIXTURES[1].stream,
    ));
    seeds.push(seed(
        "protocol_response",
        "float-roundtrip-in-extras",
        &[RAW, status_selector(1, OK), responses, 0],
        br#"{"":9696E63}"#,
    ));
    let responses_stream = selector(1, flags::STREAM_SELECTOR);
    let reject = flags::REJECT_LOSS;
    let cuts = [1, u16::MAX / 2, u16::MAX - 1];
    seeds.push(seed(
        "protocol_stream",
        "responses-interleaved-raw",
        &stream_header([RAW, responses, responses_stream, reject], &cuts),
        RESPONSES_INTERLEAVED.as_bytes(),
    ));
    for (variant, name) in [
        (0, "interleaved"),
        (1, "terminal-only"),
        (6, "arguments-first-crlf"),
    ] {
        let payload = [
            &[GENERATE_RESPONSES_ITEMS | variant][..],
            ROUNDTRIP_TEXTS[0].1,
        ]
        .concat();
        seeds.push(seed(
            "protocol_stream",
            format!("responses-items-{name}"),
            &stream_header([GENERATED, responses, responses_stream, reject], &cuts),
            &payload,
        ));
    }
}

fn redaction_seeds(seeds: &mut Vec<Seed>) {
    for target in [
        "redact_roundtrip",
        "redact_spans",
        "redact_mixed",
        "redact_stateful",
    ] {
        for (name, byte) in [("empty", 0), ("ones", 1), ("max", 255)] {
            seeds.push(seed(target, name, &[byte; 96], &[]));
        }
        let varied: Vec<u8> = (0..=255_u8)
            .map(|index| index.wrapping_mul(73).wrapping_add(19))
            .collect();
        seeds.push(seed(target, "varied", &varied, &[]));
    }
    for detector in 0_u8..12 {
        seeds.push(seed(
            "redact_builtin",
            format!("detector-{detector}"),
            &[detector, detector.wrapping_mul(23)],
            &[0; 96],
        ));
    }
    for kind in 0..6 {
        seeds.push(seed(
            "redact_builtin",
            format!("api-key-{kind}"),
            &[10, kind, 3],
            &[0; 96],
        ));
    }
    for place in 0..20 {
        seeds.push(seed(
            "redact_middleware",
            format!("place-{place}"),
            &[place],
            &[0; 128],
        ));
    }
    // A streamed tool call must keep the stop reason issued by the echo.
    let mut streamed_tool = [0; 33];
    streamed_tool[0] = 3; // Place::ToolCall
    streamed_tool[11] = 64; // Upstream::Stream
    seeds.push(seed(
        "redact_middleware",
        "streamed-tool",
        &[],
        &streamed_tool,
    ));
}

fn serde_seeds(seeds: &mut Vec<Seed>) {
    seeds.push(seed(
        "protocol_serde",
        "request",
        &[0],
        br#"{
            "model":"m",
            "extensions":{
                "mpx.wire.responses":{"vendor":{"value":1},"message":{"id":"msg_1"}},
                "mpx.eval":{"score":1.0,"tags":["a","b"]}
            }
        }"#,
    ));
    seeds.push(seed(
        "protocol_serde",
        "response",
        &[1],
        br#"{
            "id":"resp_1",
            "model":"m",
            "citations":[{"uri":"https://example.com","title":"Docs"}],
            "extensions":{
                "mpx.wire.generate_content":{"vendor":[1,true,null],"candidate":{"safety":"unknown"}}
            }
        }"#,
    ));
    seeds.push(seed(
        "protocol_serde",
        "extensions",
        &[5],
        br#"{
            "mpx.wire.chat_completions":{"include_usage":true},
            "io.opentelemetry":{"trace_id":"abc","sampled":true}
        }"#,
    ));
    seeds.push(seed(
        "protocol_serde",
        "blob_reference",
        &[7],
        br#"{
            "digest":"urn:sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            "media_type":"image/png",
            "size_bytes":42,
            "filename":"screen.png"
        }"#,
    ));
    seeds.push(seed(
        "protocol_serde",
        "truncation_info",
        &[8],
        br#"{
            "original_bytes":65536,
            "strategy":"head_tail",
            "blob":{"digest":"urn:sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","media_type":"text/plain"}
        }"#,
    ));
    seeds.push(seed(
        "protocol_serde",
        "citation",
        &[9],
        br#"{"uri":"https://example.com/spec","title":"Spec","cited_text":"quote"}"#,
    ));
    seeds.push(seed(
        "protocol_serde",
        "error_info",
        &[10],
        br#"{"code":"exit_1","message":"command failed"}"#,
    ));
    seeds.push(seed(
        "protocol_serde",
        "tool_metadata",
        &[11],
        br#"{"title":"Shell","executor":"environment","mcp_server":"local","identifier":"urn:air:mpx:tools:bash"}"#,
    ));
    let fixture: Vec<serde_json::Value> = serde_json::from_str(include_str!(
        "../../crates/mpx-model/tests/model/fixtures/content-blocks.json"
    ))
    .unwrap();
    for (index, block) in fixture.iter().enumerate() {
        seeds.push(seed(
            "protocol_serde",
            format!("block-{index}"),
            &[12],
            &serde_json::to_vec(block).unwrap(),
        ));
    }
    for (name, bytes) in [
        ("conflict", br#"{"type":"tool_result","call_id":"c","content":[],"discovery":[]}"#.as_slice()),
        ("hidden", br#"{"type":"reasoning","visibility":"redacted","text":"hidden"}"#),
        ("span", br#"{"type":"text","text":"","annotations":[{"protocol":"responses","source":"native","span":{"start":1,"end":2},"fields":{}}]}"#),
    ] {
        seeds.push(seed("protocol_serde", name, &[12], bytes));
    }
}

fn catalog_parser_seeds(seeds: &mut Vec<Seed>) {
    seeds.push(seed(
        "catalog_parse",
        "metadata-only",
        &[],
        br#"{"relay":{"models":{
            "maker/model-1.2":{"temperature":true,"reasoning_options":[
                {"type":"effort","values":["custom:disabled","light"]}
            ]}
        }}}"#,
    ));
    seeds.push(seed(
        "catalog_parse",
        "empty-provider",
        &[],
        br#"{
            "":{"models":{"ghost":{"cost":{"input":1,"output":2}}}},
            "relay":{"models":{"model-1":{}}}
        }"#,
    ));
    seeds.push(seed(
        "catalog_parse",
        "pricing-modes",
        &[],
        br#"{
            "openai":{"models":{
                "gpt-6.2-sol":{
                    "temperature":false,
                    "limit":{"output":128000},
                    "reasoning_options":[{"type":"effort","values":["low","high"]}],
                    "cost":{
                        "input":1.25,"output":10,"cache_read":0.125,"cache_write":1.5,
                        "cache_write_12h":2.5,
                        "tiers":[{"tier":{"type":"context","size":200000},"input":2.5,"output":15}]
                    },
                    "experimental":{"modes":{"priority":{
                        "cost":{"input":2.5,"output":20},
                        "provider":{"body":{"service_tier":"priority"}}
                    }}}
                },
                "gpt-6.3-astra":{
                    "canonical_model_id":"openai/gpt-6.3-astra",
                    "cost":{"input":1,"output":2},
                    "reasoning_options":[{"type":"effort","values":["low","high"]}]
                }
            }},
            "anthropic":{"models":{
                "claude-opus-4-8":{
                    "canonical_model_id":"anthropic/claude-opus-4-8",
                    "cost":{"input":5,"output":25,"cache_write_1h":10},
                    "reasoning_options":[{"type":"effort","values":["low","high"]}]
                },
                "opus":{"canonical_model_id":"anthropic/claude-opus-4-8","temperature":false}
            }},
            "google":{"models":{
                "gemini-4-neon":{"limit":{"output":65536},"cost":{"input":0.5,"output":2}}
            }},
            "openrouter":{"models":{
                "vendor/alias":{"canonical_model_id":"openai/gpt-6.2-sol","cost":{"input":1,"output":8}}
            }}
        }"#,
    ));
}

fn structured_seeds(seeds: &mut Vec<Seed>) {
    seeds.extend(graph_seeds());
    seeds.push(seed(
        "atif_v2",
        "events-consolidate",
        &[0],
        ATIF_EVENTS.as_bytes(),
    ));
    seeds.push(seed(
        "atif_v2",
        "trajectories-archive",
        &[1],
        ATIF_TRAJECTORIES.as_bytes(),
    ));
    for (name, control) in [
        ("truncate-head", 0),
        ("truncate-tail", 1),
        ("truncate-head-tail", 2),
    ] {
        seeds.push(seed(
            "atif_v2",
            name,
            &[2, control],
            ATIF_TRAJECTORIES.as_bytes(),
        ));
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::protocol_input::{ResponseInput, StreamInput};

    #[test]
    fn every_target_has_unique_nonempty_seeds() {
        let mut names = HashSet::new();
        for seed in catalog() {
            assert!(!seed.bytes.is_empty(), "{}: {}", seed.target, seed.name);
            assert!(names.insert((seed.target, seed.name)), "duplicate seed");
        }
        assert_eq!(
            names
                .iter()
                .map(|(target, _)| *target)
                .collect::<HashSet<_>>()
                .len(),
            15
        );
    }

    #[test]
    fn structured_target_seeds_parse_in_every_mode() {
        use mpx_atif::v2::{
            ProjectOptions, SessionInput, project_sessions, read_events_jsonl,
            read_trajectories_jsonl,
        };

        for seed in catalog() {
            match seed.target {
                "graph_resolve" => {
                    let body = &seed.bytes[1..];
                    let graph = if seed.bytes[0] & 1 == 0 {
                        let records: Vec<CallRecord> = serde_json::from_slice(body).unwrap();
                        MessageGraph::from_calls("seed", records).unwrap()
                    } else {
                        let parts: mpx_graph::GraphParts = serde_json::from_slice(body).unwrap();
                        MessageGraph::try_from(parts).unwrap()
                    };
                    if seed.name.starts_with("interrupted-") {
                        let input = [SessionInput {
                            graph: &graph,
                            extensions: &[],
                        }];
                        let (doc, _) =
                            project_sessions(&input, &ProjectOptions::default()).unwrap();
                        assert!(
                            doc.trajectories.iter().any(|trajectory| {
                                trajectory.trajectory.parent_reason.as_deref()
                                    == Some("interrupted")
                            }),
                            "interrupted seed did not produce an interrupted branch"
                        );
                    }
                }
                "atif_v2" => {
                    let header_len = if seed.bytes[0] % 3 == 2 { 2 } else { 1 };
                    let body = &seed.bytes[header_len..];
                    if seed.bytes[0] % 3 == 0 {
                        let events = read_events_jsonl(body).unwrap();
                        assert!(!events.events.is_empty());
                    } else {
                        let doc = read_trajectories_jsonl(body).unwrap();
                        assert!(!doc.trajectories.is_empty());
                    }
                }
                "atif_v1" => {
                    let records: Vec<CallRecord> = serde_json::from_slice(&seed.bytes).unwrap();
                    let graph = MessageGraph::from_calls("seed", records).unwrap();
                    let mut exported = 0;
                    mpx_atif::v1::visit_session(
                        &graph,
                        None,
                        |document| -> mpx_graph::Result<()> {
                            assert_eq!(document["schema_version"], mpx_atif::v1::SCHEMA_VERSION);
                            exported += 1;
                            Ok(())
                        },
                    )
                    .unwrap();
                    assert!(exported > 0);
                }
                "catalog_parse" => {
                    let snapshot = mpx_catalog::ModelsDev::parse(&seed.bytes).unwrap();
                    assert!(!snapshot.catalog.is_empty());
                    if seed.name == "pricing-modes" {
                        assert!(snapshot.pricing.is_ok(), "{:?}", snapshot.pricing.err());
                    }
                }
                _ => {}
            }
        }
    }

    #[test]
    fn protocol_seeds_decode_to_their_named_mode_and_wire_data() {
        for seed in catalog() {
            let Some(expected) = CaseKind::ALL
                .into_iter()
                .find(|kind| seed.name.ends_with(&format!("-{}", kind.label())))
            else {
                continue;
            };
            let (kind, body, is_json) = match seed.target {
                "protocol_response" => {
                    let input = ResponseInput::from_bytes(&seed.bytes);
                    (input.kind, input.body, true)
                }
                "protocol_stream" => {
                    let input = StreamInput::from_bytes(&seed.bytes);
                    (input.kind, input.body, false)
                }
                _ => continue,
            };
            assert_eq!(kind, expected, "{}: {}", seed.target, seed.name);
            if is_json {
                serde_json::from_slice::<serde_json::Value>(&body).unwrap();
            } else {
                assert!(crate::find(&body, b"data: ").is_some(), "{}", seed.name);
            }
        }
    }
}
