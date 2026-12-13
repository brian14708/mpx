//! Deterministic starting cases. Each target also accepts arbitrary mutations.

use crate::{
    flags::{SelectorFlags, TranscoderFlags},
    protocol_input::{
        COMPACTION_RESPONSE, CaseKind, FIXTURES, GENERATE_RESPONSES_ITEMS, RESPONSES_COMPACTION,
        RESPONSES_INTERLEAVED, STREAM_PREFIXES,
    },
    selector, status_selector,
};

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

pub fn catalog() -> Vec<Seed> {
    let mut seeds = Vec::new();
    for (index, fixture) in FIXTURES.iter().enumerate() {
        let name = fixture.name;
        let native = selector(index, 0);
        let next = (index + 1) % FIXTURES.len();
        let next_stream = selector(next, SelectorFlags::STREAM.bits());
        let upstream = status_selector(index, OK);
        let transcoder_flags = if index % 2 == 0 {
            0
        } else {
            TranscoderFlags::REJECT_LOSS.bits()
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
        let translated = SelectorFlags::STREAM.bits();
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
                &[native, target, transcoder_flags | 64],
                ROUNDTRIP_TEXTS[0].1,
            ));
        }
    }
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
    let missing_gemini_tool_id = b"data: {\"candidates\":[{\"index\":0,\"content\":{\"role\":\"model\",\"parts\":[{\"functionCall\":{\"name\":\"lookup\",\"args\":{}}}]},\"finishReason\":\"STOP\"}]}\n\n";
    for (flags, name) in [
        (0, "gemini-missing-tool-id"),
        (
            TranscoderFlags::REJECT_LOSS.bits(),
            "gemini-missing-tool-id-reject",
        ),
    ] {
        seeds.push(seed(
            "protocol_stream",
            name,
            &stream_header([RAW, gemini, gemini, flags], &[1, u16::MAX / 2]),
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
    let responses = selector(1, 0);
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
    let responses_stream = selector(1, SelectorFlags::STREAM.bits());
    let reject = TranscoderFlags::REJECT_LOSS.bits();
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
    seeds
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
            11
        );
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
