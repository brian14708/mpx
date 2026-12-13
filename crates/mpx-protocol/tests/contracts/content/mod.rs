//! Cross-protocol request content shapes: media, files, and reasoning.

mod reasoning;

use crate::test_support::{encode_request_json, translate, wire_json};
use mpx_protocol::{
    Diagnostic, DiagnosticKind, EnumToken, Error, LossPolicy, ModelRequest, Protocol, Result,
    ServiceTier, Transcoder, prompt_cache::PromptCacheRetention,
};
use mpx_tower::transport::HttpTranscoder as _;
use serde_json::{Value, json};

use crate::request;

const PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB";
const PDF: &str = "JVBERi0xLjQK";

fn try_translate(path: &str, body: &Value, target: Protocol) -> Result<(Value, Vec<Diagnostic>)> {
    let transcoder = Transcoder::default();
    let encoded = transcoder.translate_http_request(request(path, body), target)?;
    Ok((wire_json(&encoded), encoded.reply.diagnostics().entries()))
}

fn responses_user(content: &Value) -> Value {
    json!({"model":"m","input":[{"role":"user","content":content}]})
}

fn chat_user(content: &Value) -> Value {
    json!({"model":"m","messages":[{"role":"user","content":content}]})
}

#[test]
fn responses_input_file_reads_data_urls_and_file_urls() {
    let wire = translate(
        "/v1/responses",
        &responses_user(&json!([
            {"type":"input_file","filename":"a.pdf","file_data":format!("data:application/pdf;base64,{PDF}")},
            {"type":"input_file","file_url":"https://x.test/b.pdf"}
        ])),
        Protocol::Messages,
    );
    let content = &wire["messages"][0]["content"];
    assert_eq!(
        content[0]["source"],
        json!({"type":"base64","media_type":"application/pdf","data":PDF})
    );
    assert_eq!(content[0]["title"], "a.pdf");
    assert_eq!(
        content[1]["source"],
        json!({"type":"url","url":"https://x.test/b.pdf"})
    );
}

#[test]
fn responses_input_file_writes_a_data_url() {
    let wire = translate(
        "/v1/messages",
        &json!({"model":"m","max_tokens":8,"messages":[{"role":"user","content":[
            {"type":"document","source":{"type":"base64","media_type":"application/pdf","data":PDF}}
        ]}]}),
        Protocol::Responses,
    );
    assert_eq!(
        wire["input"][0]["content"][0]["file_data"],
        format!("data:application/pdf;base64,{PDF}")
    );
}

#[test]
fn image_detail_is_portable_between_openai_apis() {
    let wire = translate(
        "/v1/chat/completions",
        &chat_user(
            &json!([{"type":"image_url","image_url":{"url":"https://x.test/a.png","detail":"low"}}]),
        ),
        Protocol::Responses,
    );
    assert_eq!(wire["input"][0]["content"][0]["detail"], "low");

    let (wire, diagnostics) = try_translate(
        "/v1/responses",
        &responses_user(
            &json!([{"type":"input_image","image_url":"https://x.test/a.png","detail":"original"}]),
        ),
        Protocol::ChatCompletions,
    )
    .expect("request translates");
    assert_eq!(
        wire["messages"][0]["content"][0]["image_url"]["detail"],
        "high"
    );
    assert!(diagnostics.iter().any(|d| d.path.ends_with(".detail")));

    let wire = translate(
        "/v1/messages",
        &json!({"model":"m","max_tokens":8,"messages":[{"role":"user","content":[
            {"type":"image","source":{"type":"base64","media_type":"image/png","data":PNG}}
        ]}]}),
        Protocol::Responses,
    );
    assert_eq!(wire["input"][0]["content"][0]["detail"], "auto");
}

#[test]
fn foreign_provider_files_fail_the_current_turn_and_become_notes_in_history() {
    let current = responses_user(&json!([
        {"type":"input_text","text":"read"},
        {"type":"input_image","file_id":"file-abc"}
    ]));
    for target in [
        Protocol::ChatCompletions,
        Protocol::Messages,
        Protocol::GenerateContent,
    ] {
        let error = try_translate("/v1/responses", &current, target).unwrap_err();
        assert!(
            matches!(error, Error::InvalidRequest { .. }),
            "{target}: {error}"
        );
    }
    let wire = translate("/v1/responses", &current, Protocol::Responses);
    assert_eq!(wire["input"][0]["content"][1]["file_id"], "file-abc");

    let history = json!({"model":"m","input":[
        {"role":"user","content":[{"type":"input_image","file_id":"file-abc"}]},
        {"role":"assistant","content":[{"type":"output_text","text":"seen"}]},
        {"role":"user","content":[{"type":"input_text","text":"now"}]}
    ]});
    let (wire, diagnostics) =
        try_translate("/v1/responses", &history, Protocol::ChatCompletions).expect("translates");
    let text = wire["messages"][0]["content"].to_string();
    assert!(text.contains("Image omitted"), "{wire}");
    assert!(!wire.to_string().contains("file-abc"));
    assert_ne!(diagnostics.len(), 0);
}

#[test]
fn gemini_file_uris_are_owned_by_gemini() {
    let body = json!({"contents":[{"role":"user","parts":[
        {"fileData":{"mimeType":"application/pdf","fileUri":"https://generativelanguage.googleapis.com/v1beta/files/abc"}}
    ]}]});
    let error = try_translate(
        "/v1beta/models/gemini-3-pro-preview:generateContent",
        &body,
        Protocol::Messages,
    )
    .unwrap_err();
    assert!(matches!(error, Error::InvalidRequest { .. }), "{error}");
    let chat = chat_user(&json!([{"type":"image_url","image_url":{"url":"gs://bucket/a.png"}}]));
    let wire = translate("/v1/chat/completions", &chat, Protocol::GenerateContent);
    assert_eq!(
        wire["contents"][0]["parts"][0]["fileData"]["fileUri"],
        "gs://bucket/a.png"
    );
    assert!(try_translate("/v1/chat/completions", &chat, Protocol::Messages).is_err());
}

#[test]
fn anthropic_url_and_file_sources_carry_no_media_type() {
    let wire = translate(
        "/v1beta/models/gemini-3-pro-preview:generateContent",
        &json!({"contents":[{"role":"user","parts":[
            {"fileData":{"mimeType":"image/png","fileUri":"https://x.test/a.png"}},
            {"fileData":{"mimeType":"application/pdf","fileUri":"https://x.test/b.pdf"}}
        ]}]}),
        Protocol::Messages,
    );
    let content = &wire["messages"][0]["content"];
    assert_eq!(
        content[0]["source"],
        json!({"type":"url","url":"https://x.test/a.png"})
    );
    assert_eq!(
        content[1]["source"],
        json!({"type":"url","url":"https://x.test/b.pdf"})
    );
}

#[test]
fn unreadable_file_types_become_notes() {
    let docx = "application/vnd.openxmlformats-officedocument.wordprocessingml.document";
    let body = chat_user(&json!([
        {"type":"file","file":{"filename":"a.docx","file_data":format!("data:{docx};base64,UEsDBA==")}},
        {"type":"file","file":{"filename":"b.txt","file_data":"data:text/plain;base64,aGVsbG8="}}
    ]));
    let (wire, diagnostics) =
        try_translate("/v1/chat/completions", &body, Protocol::Messages).expect("translates");
    let content = &wire["messages"][0]["content"];
    assert_eq!(content[0]["type"], "text");
    assert!(content[0]["text"].as_str().unwrap().contains("a.docx"));
    assert_eq!(
        content[1]["source"],
        json!({"type":"text","media_type":"text/plain","data":"hello"})
    );
    assert!(diagnostics.iter().any(|d| d.message.contains(docx)));

    let (wire, diagnostics) = try_translate(
        "/v1/responses",
        &responses_user(&json!([{"type":"input_file","filename":"a.docx","file_data":format!("data:{docx};base64,UEsDBA==")}])),
        Protocol::ChatCompletions,
    )
    .expect("translates");
    // A text-only message collapses to a string.
    let content = wire["messages"][0]["content"]
        .as_str()
        .expect("text content");
    assert!(content.contains("a.docx"), "{wire}");
    assert_ne!(diagnostics.len(), 0);
}

#[test]
fn chat_rejects_legacy_relay_video_parts() {
    let transcoder = Transcoder::default();
    for url in ["https://x.test/clip.mp4", "data:video/webm;base64,GkXfow=="] {
        let body = chat_user(&json!([
            {"type":"text","text":"what happens?"},
            {"type":"video_url","video_url":{"url":url}}
        ]));
        let result = transcoder.decode_http_request(request("/v1/chat/completions", &body));
        assert!(matches!(result, Err(Error::InvalidRequest { .. })), "{url}");
    }
}

#[test]
fn gemini_video_stays_native_and_falls_back_to_text_in_chat() {
    let path = "/v1beta/models/gemini-3-pro-preview:generateContent";
    let video = json!([
        {"fileData":{"mimeType":"video/mp4","fileUri":"https://x.test/clip.mp4"}},
        {"inlineData":{"mimeType":"video/webm","data":"GkXfow=="}}
    ]);
    let body = json!({"contents":[{"role":"user","parts":video}]});
    let transcoder = Transcoder::default();
    let mut decoded = transcoder
        .decode_http_request(request(path, &body))
        .unwrap();
    decoded.body_mut().sampling.temperature = Some(0.5);
    let native = encode_request_json(&transcoder, &decoded, Protocol::GenerateContent);
    assert_eq!(native["contents"][0]["parts"], video);

    let (wire, diagnostics) = try_translate(path, &body, Protocol::ChatCompletions).unwrap();
    let text = wire["messages"][0]["content"]
        .as_str()
        .expect("text fallback");
    assert!(
        text.contains("video/mp4") && text.contains("video/webm"),
        "{wire}"
    );
    for media_type in ["video/mp4", "video/webm"] {
        assert!(
            diagnostics
                .iter()
                .any(|diagnostic| diagnostic.kind == DiagnosticKind::Fallback
                    && diagnostic.message.contains(media_type))
        );
    }

    let strict = Transcoder::builder()
        .loss_policy(LossPolicy::Reject)
        .build();
    let decoded = strict.decode_http_request(request(path, &body)).unwrap();
    assert!(matches!(
        strict.encode_http_request(&decoded, Protocol::ChatCompletions),
        Err(Error::LossPolicy { .. })
    ));
}

#[test]
fn missing_media_types_are_detected_from_bytes_and_urls() {
    let wire = translate(
        "/v1/chat/completions",
        &chat_user(&json!([
            {"type":"image_url","image_url":{"url":format!("data:;base64,{PNG}")}},
            {"type":"image_url","image_url":{"url":"https://x.test/a.jpg?x=1"}}
        ])),
        Protocol::GenerateContent,
    );
    let parts = &wire["contents"][0]["parts"];
    assert_eq!(parts[0]["inlineData"]["mimeType"], "image/png");
    assert_eq!(parts[1]["fileData"]["mimeType"], "image/jpeg");
    let wire = translate(
        "/v1beta/models/gemini-3-pro-preview:generateContent",
        &json!({"contents":[{"role":"user","parts":[{"inlineData":{"mimeType":"application/octet-stream","data":PNG}}]}]}),
        Protocol::Messages,
    );
    let block = &wire["messages"][0]["content"][0];
    assert_eq!(block["type"], "image");
    assert_eq!(block["source"]["media_type"], "image/png");
}

#[test]
fn shared_openai_fields_cross_between_chat_and_responses() {
    let fields = json!({
        "prompt_cache_key":"thread-7",
        "prompt_cache_retention":"120m",
        "safety_identifier":"user-hash",
        "service_tier":"flex"
    });
    let mut chat = chat_user(&json!("hi"));
    let mut responses = json!({"model":"m","input":"hi"});
    for (key, value) in fields.as_object().expect("object") {
        chat[key] = value.clone();
        responses[key] = value.clone();
    }
    let wire = translate("/v1/chat/completions", &chat, Protocol::Responses);
    let back = translate("/v1/responses", &responses, Protocol::ChatCompletions);
    for (key, value) in fields.as_object().expect("object") {
        assert_eq!(&wire[key], value, "{key} to Responses");
        assert_eq!(&back[key], value, "{key} to Chat");
    }
    let transcoder = Transcoder::default();
    let decoded = transcoder
        .decode_http_request(request("/v1/responses", &responses))
        .expect("decodes");
    let cache = decoded.body().prompt_cache.as_ref().expect("prompt cache");
    assert_eq!(cache.key.as_deref(), Some("thread-7"));
    assert_eq!(
        cache.retention,
        Some(EnumToken::with_text(
            PromptCacheRetention::Seconds(7_200),
            "120m"
        ))
    );
    let stored = serde_json::to_value(decoded.body()).expect("stores normalized request");
    assert_eq!(
        stored["prompt_cache"]["retention"],
        json!({"value":{"seconds":7200},"text":"120m"})
    );
    let restored: ModelRequest = serde_json::from_value(stored).expect("reads stored request");
    assert_eq!(
        restored
            .prompt_cache
            .as_ref()
            .and_then(|c| c.retention.as_ref()),
        cache.retention.as_ref()
    );
    assert_eq!(decoded.body().service_tier, Some(ServiceTier::Flex.into()));
}
