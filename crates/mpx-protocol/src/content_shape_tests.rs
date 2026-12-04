//! Cross-protocol request content shapes: media, files, and citations.

use serde_json::{Value, json};

use crate::test_support::request;
use crate::{Diagnostic, DiagnosticKind, Error, LossPolicy, Protocol, Translator};

const PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB";
const PDF: &str = "JVBERi0xLjQK";

fn try_translate(
    path: &str,
    body: &Value,
    target: Protocol,
) -> crate::Result<(Value, Vec<Diagnostic>)> {
    let translator = Translator::default();
    let decoded = translator.decode_request(request(path, body))?;
    let encoded = translator.encode_request(&decoded, target)?;
    let diagnostics = encoded.reply.diagnostics().entries();
    let wire = serde_json::from_slice(&encoded.wire.into_body()).expect("JSON body");
    Ok((wire, diagnostics))
}

fn translate(path: &str, body: &Value, target: Protocol) -> Value {
    try_translate(path, body, target)
        .expect("request translates")
        .0
}

fn responses_user(content: Value) -> Value {
    json!({"model":"m","input":[{"role":"user","content":content}]})
}

fn chat_user(content: Value) -> Value {
    json!({"model":"m","messages":[{"role":"user","content":content}]})
}

#[test]
fn responses_input_file_reads_data_urls_and_file_urls() {
    let wire = translate(
        "/v1/responses",
        &responses_user(json!([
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
            json!([{"type":"image_url","image_url":{"url":"https://x.test/a.png","detail":"low"}}]),
        ),
        Protocol::Responses,
    );
    assert_eq!(wire["input"][0]["content"][0]["detail"], "low");

    let (wire, diagnostics) = try_translate(
        "/v1/responses",
        &responses_user(
            json!([{"type":"input_image","image_url":"https://x.test/a.png","detail":"original"}]),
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
    let current = responses_user(json!([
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
        "/v1beta/models/gemini-2.5-pro:generateContent",
        &body,
        Protocol::Messages,
    )
    .unwrap_err();
    assert!(matches!(error, Error::InvalidRequest { .. }), "{error}");
    let chat = chat_user(json!([{"type":"image_url","image_url":{"url":"gs://bucket/a.png"}}]));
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
        "/v1beta/models/gemini-2.5-pro:generateContent",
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
    let body = chat_user(json!([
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
        &responses_user(json!([{"type":"input_file","filename":"a.docx","file_data":format!("data:{docx};base64,UEsDBA==")}])),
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
    let translator = Translator::default();
    for url in ["https://x.test/clip.mp4", "data:video/webm;base64,GkXfow=="] {
        let body = chat_user(json!([
            {"type":"text","text":"what happens?"},
            {"type":"video_url","video_url":{"url":url}}
        ]));
        let result = translator.decode_request(request("/v1/chat/completions", &body));
        assert!(matches!(result, Err(Error::InvalidRequest { .. })), "{url}");
    }
}

#[test]
fn gemini_video_stays_native_and_falls_back_to_text_in_chat() {
    let path = "/v1beta/models/gemini-2.5-pro:generateContent";
    let video = json!([
        {"fileData":{"mimeType":"video/mp4","fileUri":"https://x.test/clip.mp4"}},
        {"inlineData":{"mimeType":"video/webm","data":"GkXfow=="}}
    ]);
    let body = json!({"contents":[{"role":"user","parts":video}]});
    let translator = Translator::default();
    let mut decoded = translator.decode_request(request(path, &body)).unwrap();
    decoded.body_mut().sampling.temperature = Some(0.5);
    let native = translator
        .encode_request(&decoded, Protocol::GenerateContent)
        .unwrap();
    let native: Value = serde_json::from_slice(native.wire.body()).unwrap();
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

    let strict = Translator::builder()
        .loss_policy(LossPolicy::Reject)
        .build();
    let decoded = strict.decode_request(request(path, &body)).unwrap();
    assert!(matches!(
        strict.encode_request(&decoded, Protocol::ChatCompletions),
        Err(Error::LossPolicy { .. })
    ));
}

#[test]
fn missing_media_types_are_detected_from_bytes_and_urls() {
    let wire = translate(
        "/v1/chat/completions",
        &chat_user(json!([
            {"type":"image_url","image_url":{"url":format!("data:;base64,{PNG}")}},
            {"type":"image_url","image_url":{"url":"https://x.test/a.jpg?x=1"}}
        ])),
        Protocol::GenerateContent,
    );
    let parts = &wire["contents"][0]["parts"];
    assert_eq!(parts[0]["inlineData"]["mimeType"], "image/png");
    assert_eq!(parts[1]["fileData"]["mimeType"], "image/jpeg");
    let wire = translate(
        "/v1beta/models/gemini-2.5-pro:generateContent",
        &json!({"contents":[{"role":"user","parts":[{"inlineData":{"mimeType":"application/octet-stream","data":PNG}}]}]}),
        Protocol::Messages,
    );
    let block = &wire["messages"][0]["content"][0];
    assert_eq!(block["type"], "image");
    assert_eq!(block["source"]["media_type"], "image/png");
}

#[test]
fn translated_system_turns_leave_responses_input() {
    let body = json!({"model":"m","messages":[
        {"role":"system","content":"You are a harness."},
        {"role":"developer","content":"env: /home/me"},
        {"role":"user","content":"hi"},
        {"role":"assistant","content":"hello"},
        {"role":"system","content":"the user switched rooms"}
    ]});
    let (wire, diagnostics) =
        try_translate("/v1/chat/completions", &body, Protocol::Responses).expect("translates");
    let instructions = wire["instructions"].as_str().expect("instructions");
    assert!(instructions.contains("You are a harness.") && instructions.contains("env: /home/me"));
    let input = wire["input"].as_array().expect("input");
    assert!(
        input
            .iter()
            .all(|item| !matches!(item["role"].as_str(), Some("system" | "developer"))),
        "{wire}"
    );
    let reminder = &input[2];
    assert_eq!(reminder["role"], "user");
    assert_eq!(
        reminder["content"][0]["text"],
        "<system-reminder>\nthe user switched rooms\n</system-reminder>"
    );
    assert!(diagnostics.iter().any(|d| d.path.starts_with("input[")));

    let native = json!({"model":"m","instructions":"Be brief.","input":[
        {"role":"developer","content":"Plan only."},
        {"role":"user","content":"Plan."},
        {"role":"system","content":"Now implement."}
    ]});
    let translator = Translator::default();
    let mut decoded = translator
        .decode_request(request("/v1/responses", &native))
        .expect("decodes");
    decoded.body_mut().model = "edited".to_owned();
    let encoded = translator
        .encode_request(&decoded, Protocol::Responses)
        .expect("encodes");
    let wire: Value = serde_json::from_slice(encoded.wire.body()).expect("JSON");
    assert_eq!(wire["instructions"], "Be brief.");
    assert_eq!(wire["input"][0]["role"], "developer");
    assert_eq!(wire["input"][2]["role"], "system");
}

#[test]
fn non_text_instructions_become_a_developer_message() {
    let body = json!({"model":"m","messages":[
        {"role":"system","content":[
            {"type":"text","text":"Match this style."},
            {"type":"image_url","image_url":{"url":"https://x.test/style.png"}}
        ]},
        {"role":"user","content":"hi"}
    ]});
    let wire = translate("/v1/chat/completions", &body, Protocol::Responses);
    assert!(wire.get("instructions").is_none(), "{wire}");
    let first = &wire["input"][0];
    assert_eq!(first["role"], "developer");
    assert_eq!(first["content"][0]["text"], "Match this style.");
    assert_eq!(first["content"][1]["image_url"], "https://x.test/style.png");
}

#[test]
fn shared_openai_fields_cross_between_chat_and_responses() {
    let fields = json!({
        "prompt_cache_key":"thread-7",
        "prompt_cache_retention":"24h",
        "safety_identifier":"user-hash",
        "service_tier":"flex"
    });
    let mut chat = chat_user(json!("hi"));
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
    let translator = Translator::default();
    let decoded = translator
        .decode_request(request("/v1/responses", &responses))
        .expect("decodes");
    assert_eq!(decoded.body().prompt_cache_key.as_deref(), Some("thread-7"));
    assert_eq!(
        decoded.body().prompt_cache_retention,
        Some(crate::PromptCacheRetention::Seconds(86_400))
    );
    let stored = serde_json::to_value(decoded.body()).expect("stores normalized request");
    assert_eq!(stored["prompt_cache_retention"], "24h");
    let restored: crate::ModelRequest =
        serde_json::from_value(stored).expect("reads stored request");
    assert_eq!(
        restored.prompt_cache_retention,
        decoded.body().prompt_cache_retention
    );
    assert_eq!(decoded.body().service_tier.as_deref(), Some("flex"));
}

#[test]
fn anthropic_default_max_tokens_follow_the_model() {
    for (model, expected) in [
        ("claude-sonnet-4-5-20250929", 64_000),
        ("anthropic.claude-haiku-4-5-v1", 64_000),
        ("claude-opus-4-6", 64_000),
        ("claude-3-5-haiku-latest", 8192),
        ("relay-model", 8192),
    ] {
        let wire = translate(
            "/v1/chat/completions",
            &json!({"model":model,"messages":[{"role":"user","content":"hi"}]}),
            Protocol::Messages,
        );
        assert_eq!(wire["max_tokens"], expected, "{model}");
    }
    let translator = Translator::builder().default_max_tokens(100).build();
    let decoded = translator
        .decode_request(request(
            "/v1/chat/completions",
            &json!({"model":"claude-opus-4-6","messages":[{"role":"user","content":"hi"}]}),
        ))
        .expect("decodes");
    let encoded = translator
        .encode_request(&decoded, Protocol::Messages)
        .expect("encodes");
    let wire: Value = serde_json::from_slice(encoded.wire.body()).expect("JSON");
    assert_eq!(wire["max_tokens"], 100);
}

#[test]
fn chat_part_cache_control_reaches_anthropic() {
    let hour = json!({"type":"ephemeral","ttl":"1h"});
    let body = json!({"model":"claude-sonnet-4-5","messages":[
        {"role":"system","content":[{"type":"text","text":"Long prompt","cache_control":hour}]},
        {"role":"user","content":[
            {"type":"text","text":"Big document","cache_control":{"type":"ephemeral"}},
            {"type":"text","text":"Question"}
        ]}
    ]});
    let (wire, diagnostics) =
        try_translate("/v1/chat/completions", &body, Protocol::Messages).expect("translates");
    assert_eq!(wire["system"][0]["cache_control"], hour);
    assert_eq!(
        wire["messages"][0]["content"][0]["cache_control"],
        json!({"type":"ephemeral"})
    );
    assert!(
        diagnostics
            .iter()
            .all(|d| !d.message.contains("extension fields")),
        "{diagnostics:?}"
    );
}

#[test]
fn responses_drops_url_citations_without_offsets() {
    let kept = json!({"type":"url_citation","url":"https://a.test","title":"A","start_index":0,"end_index":4});
    let offsetless = json!({"type":"url_citation","url":"https://b.test","title":"B"});
    let body = json!({"model":"m","input":[
        {"role":"user","content":"search"},
        {"role":"assistant","content":[{"type":"output_text","text":"Done","annotations":[offsetless, kept]}]},
        {"role":"user","content":"thanks"}
    ]});
    let (wire, diagnostics) =
        try_translate("/v1/responses", &body, Protocol::Responses).expect("translates");
    assert_eq!(
        wire["input"][1]["content"][0]["annotations"],
        json!([&kept])
    );
    assert!(diagnostics.iter().any(|d| d.path.ends_with("annotations")));

    let response = crate::ModelResponse {
        id: "resp_1".to_owned(),
        model: "m".to_owned(),
        content: vec![crate::ContentBlock::Text {
            text: "Done".to_owned(),
            extra: Some(crate::Extra::with_fields(
                Protocol::Responses,
                json!({"annotations":[offsetless, kept]})
                    .as_object()
                    .cloned()
                    .expect("object"),
            )),
        }],
        ..crate::ModelResponse::default()
    };
    let output = crate::adapter_test_support::encode_response(
        &crate::openai_responses::ResponsesAdapter::default(),
        &response,
    );
    assert_eq!(
        output["output"][0]["content"][0]["annotations"],
        json!([kept])
    );
}
