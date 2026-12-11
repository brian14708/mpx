use crate::test_transport::HttpTranslator as _;
use http::header;
use serde_json::{Value, json};

use crate::test_support::{body, collect_body, request, sse_data};
use crate::{
    ClientContext, ContentBlock, Endpoint, LossPolicy, ModelResponseBody, Protocol, RefusalCause,
    StopReason, StreamEvent, Tool, Translator, prelude::*,
};

#[tokio::test]
async fn gemini_decodes_snake_case_and_reencodes_structured_multimodal_results() {
    let translator = Translator::default();
    let output = json!({"output":"image attached","details":{"width":480}});
    let literal = json!({"output":"{\"key\":true}"});
    let decoded = translator
        .decode_http_request(request(
            "/v1beta/models/gemini-3-pro-preview:generateContent",
            &json!({
                "contents": [
                    {"role":"user","parts":[{"text":"view file"}]},
                    {"role":"model","parts":[
                        {"functionCall":{"id":"call_1","name":"view_file","args":{}}},
                        {"functionCall":{"id":"call_2","name":"read_file","args":{}}}
                    ]},
                    {"role":"user","parts":[{"function_response":{
                        "id":"call_1",
                        "name":"view_file",
                        "response":output,
                        "parts":[{"inline_data":{"mime_type":"image/jpeg","data":"/9j/4AAQ"}}]
                    }},{"function_response":{
                        "id":"call_2",
                        "name":"read_file",
                        "response":literal
                    }}]}
                ]
            }),
        ))
        .expect("Gemini function response decodes");
    let result = decoded
        .body()
        .messages
        .get(2)
        .and_then(|message| message.content.first())
        .expect("tool result is present");
    let ContentBlock::ToolResult { content, .. } = result else {
        panic!("expected tool result");
    };
    assert!(matches!(&content[0], ContentBlock::Json { value, .. } if value == &output));
    assert!(content.iter().any(|block| matches!(
        block,
        ContentBlock::Image { source: crate::MediaSource::Base64 { media_type, data }, .. }
            if media_type == "image/jpeg" && &**data == "/9j/4AAQ"
    )));

    let encoded = translator
        .encode_http_request(&decoded, Protocol::GenerateContent)
        .expect("Gemini function response encodes");
    let body = encoded.wire.into_body();
    let value: Value = serde_json::from_slice(&body).expect("encoded body is JSON");
    let parts = &value["contents"][2]["parts"];
    assert_eq!(parts[0]["functionResponse"]["name"], "view_file");
    assert_eq!(parts[0]["functionResponse"]["response"], output);
    assert_eq!(parts[1]["functionResponse"]["response"], literal);
    assert_eq!(
        parts[0]["functionResponse"]["parts"]
            .as_array()
            .and_then(|parts| parts.iter().find(|part| part.get("inlineData").is_some()))
            .and_then(|part| part["inlineData"]["data"].as_str()),
        Some("/9j/4AAQ")
    );
}

#[tokio::test]
async fn gemini_pairs_idless_results_by_name_and_order_without_overriding_explicit_ids() {
    let translator = Translator::default();
    let decoded = translator
        .decode_http_request(request(
            "/v1beta/models/gemini:generateContent",
            &json!({
                "contents":[
                    {"role":"user","parts":[{"text":"Look up the weather"}]},
                    {"role":"model","parts":[
                        {"functionCall":{"id":"named_id","name":"weather","args":{}}},
                        {"functionCall":{"name":"weather","args":{}}},
                        {"functionCall":{"name":"traffic","args":{}}},
                        {"functionCall":{"name":"weather","args":{}}}
                    ]},
                    {"role":"user","parts":[
                        {"functionResponse":{"name":"traffic","response":{"output":"light"}}},
                        {"functionResponse":{"name":"weather","response":{"output":"sunny"}}},
                        {"functionResponse":{"id":"named_id","response":{"output":"cloudy"}}},
                        {"functionResponse":{"name":"weather","response":{"output":"rain"}}},
                        {"text":"Summarize the results"}
                    ]}
                ]
            }),
        ))
        .expect("Gemini request decodes");
    let encoded = translator
        .encode_http_request(&decoded, Protocol::ChatCompletions)
        .expect("tool history translates to Chat");
    let wire: Value =
        serde_json::from_slice(&encoded.wire.into_body()).expect("encoded request is JSON");
    let messages = wire["messages"].as_array().expect("messages is an array");
    let calls = &messages[1]["tool_calls"];
    for (message, (call, expected)) in
        messages[2..6]
            .iter()
            .zip([(2, "light"), (1, "sunny"), (0, "cloudy"), (3, "rain")])
    {
        assert_eq!(message["role"], "tool");
        assert_eq!(message["tool_call_id"], calls[call]["id"]);
        assert_eq!(message["content"], expected);
    }
    assert_eq!(messages.len(), 7);
    assert_eq!(messages[6]["role"], "user");
    assert_eq!(messages[6]["content"], "Summarize the results");
}

#[test]
fn gemini_rejects_retired_schema_and_thinking_fields() {
    let translator = Translator::default();
    for fields in [
        json!({"tools":[{"functionDeclarations":[{"name":"lookup","parameters":{}}]}]}),
        json!({"generationConfig":{"responseSchema":{"type":"OBJECT"}}}),
        json!({"generation_config":{"thinking_config":{"thinking_budget":1024}}}),
    ] {
        let result = translator.decode_http_request(request(
            "/v1beta/models/gemini-4-argon:generateContent",
            &fields,
        ));
        assert!(matches!(result, Err(crate::Error::InvalidRequest { .. })));
    }
}

#[test]
fn gemini_3_translates_legacy_thinking_budgets() {
    let translator = Translator::default();
    let path = "/v1beta/models/gemini-3-flash-preview:streamGenerateContent?alt=sse";
    for (budget, level) in [
        (0, "minimal"),
        (1024, "low"),
        (8192, "medium"),
        (-1, "high"),
    ] {
        let client = json!({
            "contents": [{"role":"user","parts":[{"text":"hi"}]}],
            "generationConfig": {"thinkingConfig": {
                "thinking_budget": budget,
                "includeThoughts": true
            }}
        });
        let prepared = translator
            .translate_http_request(request(path, &client), Protocol::GenerateContent)
            .unwrap();
        let diagnostics = prepared.reply.diagnostics().entries();
        assert!(diagnostics.iter().any(|diagnostic| {
            diagnostic.kind == crate::DiagnosticKind::Approximated
                && diagnostic.path == "generationConfig.thinkingConfig.thinkingBudget"
        }));
        let wire: Value = serde_json::from_slice(prepared.wire.body()).unwrap();
        assert_eq!(
            wire["generationConfig"]["thinkingConfig"],
            json!({"thinkingLevel":level,"includeThoughts":true})
        );
    }
}

#[test]
fn gemini_3_rejects_invalid_or_conflicting_thinking_budgets() {
    let translator = Translator::default();
    let path = "/v1beta/models/gemini-3.1-pro-preview:generateContent";
    for thinking in [
        json!({"thinkingBudget": -2}),
        json!({"thinkingBudget": 1024, "thinkingLevel": "low"}),
    ] {
        let client = json!({"generationConfig":{"thinkingConfig":thinking}});
        assert!(matches!(
            translator.decode_http_request(request(path, &client)),
            Err(crate::Error::InvalidRequest { .. })
        ));
    }
}

#[test]
fn gemini_rejects_explicit_null_thinking_budgets_before_native_replay() {
    let translator = Translator::default();
    for model in ["gemini-3.1-pro-preview", "gemini-4-argon"] {
        let path = format!("/v1beta/models/{model}:generateContent");
        for config in [
            json!({"generationConfig":{"thinkingConfig":{"thinkingBudget":null}}}),
            json!({"generation_config":{"thinking_config":{"thinking_budget":null}}}),
            json!({"generationConfig":{"thinkingConfig":{
                "thinkingBudget":null,"thinking_level":"low"
            }}}),
            json!({"generationConfig":{"thinkingConfig":{
                "thinking_budget":null,"thinkingBudget":1024
            }}}),
            json!({"generationConfig":{"thinkingConfig":{
                "thinkingBudget":null,"thinking_budget":1024
            }}}),
        ] {
            let mut client = json!({"contents":[{"role":"user","parts":[{"text":"hello"}]}]});
            client
                .as_object_mut()
                .unwrap()
                .extend(config.as_object().unwrap().clone());
            let Err(error) = translator
                .translate_http_request(request(&path, &client), Protocol::GenerateContent)
            else {
                panic!("request unexpectedly accepted for {model}: {client}");
            };
            assert!(error.to_string().contains("thinkingBudget"), "{error}");
        }
    }
}

#[test]
fn gemini_mixed_model_result_turn_does_not_close_parallel_calls() {
    let client = json!({"contents": [
        {"role":"user","parts":[{"text":"look up two items"}]},
        {"role":"model","parts":[
            {"functionCall":{"name":"lookup","id":"a","args":{}}},
            {"functionCall":{"name":"lookup","id":"b","args":{}}}
        ]},
        {"role":"model","parts":[
            {"functionResponse":{"id":"a","response":{"output":"first"}}},
            {"text":"I found both items."}
        ]},
        {"role":"user","parts":[
            {"functionResponse":{"id":"b","response":{"output":"second"}}},
            {"text":"Thanks!"}
        ]}
    ]});
    let path = "/v1beta/models/gemini-4-neon:generateContent";
    let prepared = Translator::default()
        .translate_http_request(request(path, &client), Protocol::ChatCompletions)
        .unwrap();
    assert!(prepared.reply.diagnostics().entries().iter().any(|entry| {
        entry.path == "contents"
            && entry.kind == crate::DiagnosticKind::Approximated
            && entry.severity == crate::DiagnosticSeverity::Warning
    }));
    let strict = Translator::builder()
        .loss_policy(LossPolicy::Reject)
        .build();
    assert!(matches!(
        strict.decode_http_request(request(path, &client)),
        Err(crate::Error::LossPolicy { message }) if message.contains("moved ahead")
    ));
    let mut ordered = client;
    let assistant = ordered["contents"][2]["parts"].as_array_mut().unwrap();
    let text = assistant.pop().unwrap();
    ordered["contents"]
        .as_array_mut()
        .unwrap()
        .push(json!({"role":"model","parts":[text]}));
    strict.decode_http_request(request(path, &ordered)).unwrap();

    let wire: Value = serde_json::from_slice(prepared.wire.body()).unwrap();
    let messages = wire["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 6, "{wire}");
    assert_eq!(
        messages[2],
        json!({"role":"tool","name":"lookup","tool_call_id":"a","content":"first"})
    );
    assert_eq!(
        messages[3],
        json!({"role":"tool","name":"lookup","tool_call_id":"b","content":"second"})
    );
    assert_eq!(messages[4]["role"], "assistant");
    assert_eq!(messages[4]["content"], "I found both items.");
    assert_eq!(messages[5]["role"], "user");
    assert_eq!(messages[5]["content"], "Thanks!");
}

#[test]
fn gemini_named_model_results_pair_across_consecutive_idless_model_calls() {
    let client = json!({"contents": [
        {"role":"user","parts":[{"text":"look up two items"}]},
        {"role":"model","parts":[{"functionCall":{"name":"weather","args":{}}}]},
        {"role":"model","parts":[{"functionCall":{"name":"traffic","args":{}}}]},
        {"role":"model","parts":[{"functionResponse":{"name":"traffic","response":{"output":"light"}}}]},
        {"role":"model","parts":[{"functionResponse":{"name":"weather","response":{"output":"sunny"}}}]}
    ]});
    let prepared = Translator::default()
        .translate_http_request(
            request("/v1beta/models/gemini-4-neon:generateContent", &client),
            Protocol::ChatCompletions,
        )
        .unwrap();
    let wire: Value = serde_json::from_slice(prepared.wire.body()).unwrap();
    let messages = wire["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 4, "{wire}");
    let calls = &messages[1]["tool_calls"];
    assert_eq!(calls[0]["function"]["name"], "weather");
    assert_eq!(calls[1]["function"]["name"], "traffic");
    assert_eq!(messages[2]["tool_call_id"], calls[1]["id"]);
    assert_eq!(messages[2]["content"], "light");
    assert_eq!(messages[3]["tool_call_id"], calls[0]["id"]);
    assert_eq!(messages[3]["content"], "sunny");
}

#[test]
fn gemini_model_role_tool_results_are_reencoded_for_native_translation() {
    let client = json!({"contents": [
        {"role":"user","parts":[{"text":"look up an item"}]},
        {"role":"model","parts":[{"functionCall":{"name":"lookup","id":"a","args":{}}}]},
        {"role":"model","parts":[{"functionResponse":{"name":"lookup","id":"a","response":{"output":"found"}}}]}
    ]});
    let prepared = Translator::default()
        .translate_http_request(
            request("/v1beta/models/gemini-4-neon:generateContent", &client),
            Protocol::GenerateContent,
        )
        .unwrap();
    let wire: Value = serde_json::from_slice(prepared.wire.body()).unwrap();
    assert_eq!(wire["contents"][2]["role"], "user");
    assert_eq!(
        wire["contents"][2]["parts"][0]["functionResponse"]["response"],
        json!({"output":"found"})
    );
}

#[test]
fn gemini_model_role_tool_results_keep_responses_history_append_only() {
    let model_call = |id: &str| json!({"role":"model","parts":[{"functionCall":{"name":"lookup","id":id,"args":{}}}]});
    let model_result = |id: &str| {
        json!({"role":"model","parts":[{"functionResponse":{"name":"lookup","id":id,
            "response":{"output":"found"}}}]})
    };
    let mut history = vec![
        json!({"role":"user","parts":[{"text":"look up two items"}]}),
        model_call("a"),
        model_call("b"),
        model_result("b"),
        model_result("a"),
    ];
    let translator = Translator::default();
    let translate = |contents: &[Value]| {
        let prepared = translator
            .translate_http_request(
                request(
                    "/v1beta/models/gemini-4-neon:streamGenerateContent?alt=sse",
                    &json!({"contents":contents}),
                ),
                Protocol::Responses,
            )
            .unwrap();
        assert!(prepared.reply.diagnostics().is_empty());
        let wire: Value = serde_json::from_slice(prepared.wire.body()).unwrap();
        wire["input"].as_array().unwrap().clone()
    };
    let first = translate(&history);
    assert_eq!(first.len(), 5);
    assert_eq!(first[3]["type"], "function_call_output");
    assert_eq!(first[3]["call_id"], "b");
    assert_eq!(first[4]["type"], "function_call_output");
    assert_eq!(first[4]["call_id"], "a");
    history.extend([model_call("c"), model_result("c")]);
    let second = translate(&history);
    assert_eq!(&second[..first.len()], first.as_slice());
    assert_eq!(second.len(), 7);
}

#[test]
fn gemini_stream_reports_omitted_responses_seals_as_notes() {
    use crate::{
        AdapterContext, BlockDelta, DiagnosticKind, DiagnosticSeverity, Extra, ReasoningSeal,
        StreamEncoder,
    };

    let mut encoder = super::stream::GeminiStreamEncoder::default();
    let cx = AdapterContext::default();
    encoder
        .encode(
            StreamEvent::BlockStart {
                index: 0,
                block: ContentBlock::Reasoning {
                    text: String::new(),
                    summary: Vec::new(),
                    seal: Some(ReasoningSeal::new(Protocol::Responses, "foreign-start")),
                    redacted: false,
                    extra: Extra::from_unknown(
                        Protocol::Responses,
                        serde_json::Map::from_iter([("id".into(), json!("rs_1"))]),
                    ),
                },
            },
            &cx,
        )
        .unwrap();
    let mut emit = |delta| {
        encoder
            .encode(StreamEvent::BlockDelta { index: 0, delta }, &cx)
            .unwrap()
    };
    for text in ["first", "second"] {
        let frames = emit(BlockDelta::ReasoningSummary(text.to_owned()));
        let frame: Value = serde_json::from_str(&frames[0].data).unwrap();
        assert_eq!(
            frame["candidates"][0]["content"]["parts"][0],
            json!({"text":text,"thought":true})
        );
    }
    let late = ReasoningSeal::new(Protocol::Responses, "foreign-late");
    assert_eq!(emit(BlockDelta::Seal(late.clone())), []);
    assert_eq!(emit(BlockDelta::Seal(late)), []);
    let native = ReasoningSeal::new(Protocol::GenerateContent, "bmF0aXZl");
    let frames = emit(BlockDelta::Seal(native.clone()));
    let frame: Value = serde_json::from_str(&frames[0].data).unwrap();
    assert_eq!(
        frame["candidates"][0]["content"]["parts"][0],
        json!({"thoughtSignature":"bmF0aXZl"})
    );
    assert_eq!(emit(BlockDelta::Seal(native)), []);
    let notes = cx.diagnostics.entries();
    assert_eq!(notes.len(), 2);
    assert_eq!(cx.diagnostics.emissions(), 3);
    assert_eq!(notes[0].path, "stream.content.seal");
    assert!(notes.iter().all(|note| {
        note.kind == DiagnosticKind::Dropped && note.severity == DiagnosticSeverity::Info
    }));
}

#[test]
fn gemini_stream_skips_reasoning_with_only_a_responses_seal() {
    use crate::{AdapterContext, ReasoningSeal, StreamEncoder};

    let mut encoder = super::stream::GeminiStreamEncoder::default();
    let cx = AdapterContext::default();
    let block = ContentBlock::Reasoning {
        text: String::new(),
        summary: Vec::new(),
        seal: Some(ReasoningSeal::new(Protocol::Responses, "encrypted")),
        redacted: false,
        extra: None,
    };
    assert_eq!(
        encoder
            .encode(StreamEvent::BlockStart { index: 0, block }, &cx)
            .unwrap(),
        [] as [crate::SseEvent; 0]
    );
    assert_eq!(
        encoder
            .encode(StreamEvent::BlockStop { index: 0 }, &cx)
            .unwrap(),
        [] as [crate::SseEvent; 0]
    );
    assert_eq!(cx.diagnostics.entries()[0].path, "stream.content.seal");
    let frames = encoder.finish(&cx).unwrap();
    assert_eq!(frames.len(), 1);
    let frame: Value = serde_json::from_str(&frames[0].data).unwrap();
    assert!(frame["candidates"][0].get("content").is_none());
}

#[test]
fn gemini_seal_loss_in_requests_warns_and_strict_responses_reject() {
    use super::conversion::{Target, encode_seal};
    use crate::{AdapterContext, DiagnosticSeverity, ReasoningSeal, adapter::AdapterOptions};

    let seal = ReasoningSeal::new(Protocol::Responses, "encrypted");
    let cx = AdapterContext::default();
    assert_eq!(
        encode_seal(Some(&seal), Target::Request, &cx, "contents[0]").unwrap(),
        None
    );
    assert_eq!(
        cx.diagnostics.entries()[0].severity,
        DiagnosticSeverity::Warning
    );

    let strict = AdapterContext::new(
        std::sync::Arc::new(AdapterOptions {
            loss_policy: LossPolicy::Reject,
            ..AdapterOptions::default()
        }),
        crate::Diagnostics::new(),
    );
    assert!(matches!(
        encode_seal(Some(&seal), Target::Response, &strict, "stream.content"),
        Err(crate::Error::LossPolicy { .. })
    ));
    assert_eq!(
        strict.diagnostics.entries()[0].severity,
        DiagnosticSeverity::Info
    );
}

#[test]
fn gemini_reports_response_metadata_and_cache_write_details_as_info() {
    use super::conversion::{Target, encode_part, encode_usage};
    use crate::{
        AdapterContext, CacheWrite, DiagnosticSeverity, Extra, Usage, adapter::AdapterOptions,
    };

    let extra = Extra::from_unknown(
        Protocol::Responses,
        serde_json::Map::from_iter([("logprobs".into(), json!([]))]),
    );
    let block = ContentBlock::Text {
        text: "hello".into(),
        extra,
    };
    let usage = Usage::builder()
        .input_tokens(100)
        .cache_writes(vec![CacheWrite::new(10, None)])
        .build();
    let cx = AdapterContext::default();
    let part = encode_part(&block, "stream.content", Target::Response, &cx)
        .unwrap()
        .unwrap();
    assert_eq!(part.text.as_deref(), Some("hello"));
    assert!(part.extra.is_empty());
    let metadata = encode_usage(&usage, &cx).unwrap();
    assert_eq!(metadata.prompt_token_count, Some(110));
    let notes = cx.diagnostics.entries();
    assert_eq!(notes.len(), 2);
    assert!(
        notes
            .iter()
            .all(|note| note.severity == DiagnosticSeverity::Info)
    );

    encode_part(&block, "contents[0]", Target::Request, &cx).unwrap();
    assert_eq!(
        cx.diagnostics.entries()[2].severity,
        DiagnosticSeverity::Warning
    );

    let strict = AdapterContext::new(
        std::sync::Arc::new(AdapterOptions {
            loss_policy: LossPolicy::Reject,
            ..AdapterOptions::default()
        }),
        crate::Diagnostics::new(),
    );
    assert!(matches!(
        encode_usage(&usage, &strict),
        Err(crate::Error::LossPolicy { .. })
    ));
    assert_eq!(
        strict.diagnostics.entries()[0].severity,
        DiagnosticSeverity::Info
    );
}

#[tokio::test]
async fn buffered_gemini_warns_when_responses_citations_are_dropped() {
    let translator = Translator::default();
    let response = json!({"id":"resp_1", "model":"m", "status":"completed", "output":[
        {"type":"message", "role":"assistant", "content":[
            {"type":"output_text", "text":"hi", "annotations":[{
                "type":"url_citation", "url":"https://example.test", "start_index":0, "end_index":2
            }], "logprobs":[]}
        ]}
    ]});
    let decoded = translator
        .decode_response(
            http::Response::new(body(response.to_string())),
            Protocol::Responses,
        )
        .await
        .unwrap();
    let diagnostics = decoded
        .extensions()
        .get::<crate::Diagnostics>()
        .unwrap()
        .clone();
    let output = translator
        .encode_response(decoded, &ClientContext::new(Protocol::GenerateContent))
        .await
        .unwrap();
    let wire: Value = serde_json::from_slice(&collect_body(output.into_body()).await).unwrap();
    assert_eq!(
        wire["candidates"][0]["content"]["parts"],
        json!([{"text":"hi"}])
    );
    assert!(diagnostics.entries().iter().any(|entry| {
        entry.path == "candidates[0].content.parts[0].extra.annotations"
            && entry.kind == crate::DiagnosticKind::Dropped
            && entry.severity == crate::DiagnosticSeverity::Warning
    }));
}

#[tokio::test]
async fn gemini_passes_translated_json_schemas_through() {
    let translator = Translator::builder()
        .loss_policy(LossPolicy::Reject)
        .build();
    let schema = json!({
        "type": "object",
        "properties": {"value": {"anyOf": [{"type": "string"}, {"type": "null"}]}},
        "additionalProperties": false
    });
    let decoded = translator
        .decode_http_request(request(
            "/v1/messages",
            &json!({
                "model": "m", "max_tokens": 64,
                "messages": [{"role": "user", "content": "hello"}],
                "tools": [
                    {"name": "lookup", "input_schema": schema},
                    {"name": "ping", "input_schema": {}}
                ],
                "output_config": {"format": {"type": "json_schema", "schema": schema}}
            }),
        ))
        .expect("request decodes");
    let encoded = translator
        .encode_http_request(&decoded, Protocol::GenerateContent)
        .expect("request encodes without loss");
    let actual: Value = serde_json::from_slice(&encoded.wire.into_body()).expect("request is JSON");
    assert_eq!(
        actual["tools"][0]["functionDeclarations"],
        json!([{"name": "lookup", "parametersJsonSchema": schema}, {"name": "ping"}])
    );
    assert_eq!(
        actual["generationConfig"],
        json!({"maxOutputTokens": 64, "responseMimeType": "application/json", "responseJsonSchema": schema})
    );
}

#[tokio::test]
async fn gemini_keeps_native_schema_fields_when_schemas_are_edited() {
    let translator = Translator::default();
    let original = json!({"type":"object","properties":{"value":{"type":["string","null"]}}});
    let updated = json!({"type":"object","properties":{"value":{"type":"string","minLength":1}}});
    let mut decoded = translator
            .decode_http_request(request(
                "/v1beta/models/m:generateContent",
                &json!({
                    "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
                    "tools": [{"functionDeclarations": [{"name": "lookup", "parametersJsonSchema": original}]}],
                    "generationConfig": {"responseMimeType": "application/json", "responseJsonSchema": original}
                }),
            ))
            .expect("request decodes");
    let Tool::Function { parameters, .. } = &mut decoded.body_mut().tools[0] else {
        panic!("expected a function tool");
    };
    *parameters = updated.clone();
    decoded
        .body_mut()
        .output_format
        .as_mut()
        .expect("output format decodes")
        .schema = Some(updated.clone());

    let encoded = translator
        .encode_http_request(&decoded, Protocol::GenerateContent)
        .expect("edited request encodes");
    let actual: Value = serde_json::from_slice(&encoded.wire.into_body()).expect("request is JSON");
    assert_eq!(
        actual["tools"][0]["functionDeclarations"],
        json!([{"name": "lookup", "parametersJsonSchema": updated}])
    );
    assert_eq!(
        actual["generationConfig"],
        json!({"responseMimeType": "application/json", "responseJsonSchema": updated})
    );
}

#[tokio::test]
async fn gemini_nested_modeled_fields_win_over_part_extensions() {
    let translator = Translator::default();
    let native = json!({"contents":[{"role":"model","parts":[
        {"functionCall":{"id":"call-1","name":"lookup","args":{"a":1}},"id":"outer-id","name":"outer-name","args":"outer-args"},
        {"inlineData":{"mimeType":"image/png","data":"AAAA"},"mimeType":"outer-type","data":"outer-data"},
        {"fileData":{"mimeType":"image/png","fileUri":"https://example.org/image"},"mimeType":"outer-type","fileUri":"outer-uri"}
    ]}]});
    let decoded = translator
        .decode_http_request(request("/v1beta/models/m:generateContent", &native))
        .unwrap();
    let encoded = translator
        .encode_http_request(&decoded, Protocol::GenerateContent)
        .unwrap();
    let (mut parts, bytes) = encoded.wire.into_parts();
    parts.extensions.clear();
    let decoded = translator
        .decode_http_request(http::Request::from_parts(parts, bytes))
        .expect("encoder emits no duplicate modeled fields");
    // Gemini histories may not open or end with a model turn, so the encoder
    // brackets this one with user turns.
    let blocks = &decoded
        .body()
        .messages
        .iter()
        .find(|message| message.role.is(crate::Role::Assistant))
        .expect("model turn survives")
        .content;
    assert!(
        matches!(&blocks[0], ContentBlock::ToolCall { name, arguments, .. } if name == "lookup" && arguments.value().unwrap() == json!({"a":1}))
    );
    assert!(
        matches!(&blocks[1], ContentBlock::Image { source: crate::MediaSource::Base64 { media_type, data }, .. } if media_type == "image/png" && &**data == "AAAA")
    );
    assert!(
        matches!(&blocks[2], ContentBlock::Image { source: crate::MediaSource::Url { url, .. }, .. } if url == "https://example.org/image")
    );
}

#[tokio::test]
async fn gemini_recognizes_tool_use_from_stop_finish_reason() {
    let translator = Translator::default();
    for (finish_reason, expected) in [
        ("STOP", StopReason::ToolUse),
        ("MAX_TOKENS", StopReason::MaxTokens),
    ] {
        let value = json!({"candidates":[{
            "content":{"role":"model","parts":[{"functionCall":{"name":"weather","args":{}}}]},
            "finishReason":finish_reason
        }]});
        let wire = http::Response::new(body(value.to_string()));
        let decoded = translator
            .decode_response(wire, Protocol::GenerateContent)
            .await
            .expect("complete Gemini response decodes");
        let ModelResponseBody::Complete(response) = decoded.into_body() else {
            panic!("expected complete response");
        };
        assert_eq!(
            response.stop_reason,
            crate::EnumToken::with_text(expected.clone(), finish_reason)
        );

        let wire = http::Response::builder()
            .header(header::CONTENT_TYPE, "text/event-stream")
            .body(body(format!("data: {value}\n\n")))
            .expect("test response is valid");
        let decoded = translator
            .decode_response(wire, Protocol::GenerateContent)
            .await
            .expect("streaming Gemini response decodes");
        let ModelResponseBody::Stream(events) = decoded.into_body() else {
            panic!("expected stream");
        };
        let events = events.into_events().await.expect("events decode");
        assert_eq!(
            events.last(),
            Some(&StreamEvent::MessageStop {
                stop_reason: crate::EnumToken::with_text(expected, finish_reason)
            })
        );
    }
}

#[tokio::test]
async fn gemini_candidate_extensions_cannot_shadow_modeled_response_fields() {
    let translator = Translator::default();
    let value = json!({"candidates":[{
        "content":{"role":"model","parts":[{"text":"hi"}]},
        "finishReason":"STOP",
        "candidates":[],
        "usageMetadata":{},
        "vendorField":1
    }]});
    for stream in [false, true] {
        let wire = http::Response::new(body(value.to_string()));
        let decoded = translator
            .decode_response(wire, Protocol::GenerateContent)
            .await
            .expect("complete Gemini response decodes");
        let encoded = translator
            .encode_response(
                decoded,
                &ClientContext::new(Endpoint::from(Protocol::GenerateContent).with_stream(stream)),
            )
            .await
            .expect("response encodes");
        let bytes = collect_body(encoded.into_body()).await;
        let chunks = if stream {
            sse_data(&bytes).await
        } else {
            vec![String::from_utf8(bytes.to_vec()).expect("UTF-8 JSON")]
        };
        for chunk in chunks {
            // Decoding rejects duplicate modeled keys.
            let wire = http::Response::new(body(chunk));
            translator
                .decode_response(wire, Protocol::GenerateContent)
                .await
                .expect("encoded chunk has no duplicate keys");
        }
    }
}

#[tokio::test]
async fn nested_gemini_fields_named_like_response_fields_reencode_without_duplicates() {
    let translator = Translator::default();
    let upstream = http::Response::builder()
        .header(header::CONTENT_TYPE, "application/json")
        .body(body(
            json!({
                "candidates": [{"index": 0, "candidates": [], "usageMetadata": {}, "custom": 1}],
                "promptFeedback": {"responseId": "x"},
            })
            .to_string(),
        ))
        .unwrap();
    let decoded = translator
        .decode_response(upstream, Protocol::GenerateContent)
        .await
        .expect("response decodes");
    let encoded = translator
        .encode_response(decoded, &ClientContext::new(Protocol::GenerateContent))
        .await
        .expect("response encodes");
    let bytes = collect_body(encoded.into_body()).await;
    let reencoded = http::Response::builder()
        .header(header::CONTENT_TYPE, "application/json")
        .body(body(bytes.clone()))
        .unwrap();
    translator
        .decode_response(reencoded, Protocol::GenerateContent)
        .await
        .expect("re-encoded response has no duplicate fields");
    // Candidate and prompt-feedback fields return to their own objects.
    let value: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(value["candidates"][0]["custom"], 1);
    assert_eq!(value["candidates"][0]["usageMetadata"], json!({}));
    assert_eq!(value["promptFeedback"], json!({"responseId": "x"}));
    assert!(value.get("custom").is_none());
}

#[tokio::test]
async fn gemini_preserves_top_level_extension_fields_after_serialization() {
    let translator = Translator::default();
    let top_level = json!({"vendor": true});
    let wire = json!({
        "candidates": [{"index": 0, "finishReason": "STOP"}],
        "gemini_candidate_fields": top_level,
    });
    let modern = translator
        .decode_response(
            http::Response::new(body(wire.to_string())),
            Protocol::GenerateContent,
        )
        .await
        .unwrap()
        .into_body();
    let ModelResponseBody::Complete(modern) = modern else {
        panic!("expected complete response");
    };
    let modern = serde_json::to_value(modern).unwrap();
    let response: crate::ModelResponse = serde_json::from_value(modern).unwrap();
    for stream in [false, true] {
        let encoded = translator
            .encode_response(
                http::Response::new(ModelResponseBody::Complete(response.clone())),
                &ClientContext::new(Endpoint::from(Protocol::GenerateContent).with_stream(stream)),
            )
            .await
            .unwrap();
        let bytes = collect_body(encoded.into_body()).await;
        let chunk = if stream {
            sse_data(&bytes).await.pop().unwrap()
        } else {
            String::from_utf8(bytes.to_vec()).unwrap()
        };
        let wire: Value = serde_json::from_str(&chunk).unwrap();
        assert_eq!(wire["gemini_candidate_fields"], top_level);
        translator
            .decode_response(http::Response::new(body(chunk)), Protocol::GenerateContent)
            .await
            .expect("encoded response has no duplicate modeled fields");
    }
}

fn encode_to_gemini(path: &str, client: &Value) -> Value {
    let translator = Translator::default();
    let decoded = translator
        .decode_http_request(request(path, client))
        .expect("client request decodes");
    let encoded = translator
        .encode_http_request(&decoded, Protocol::GenerateContent)
        .expect("request encodes for Gemini");
    serde_json::from_slice(&encoded.wire.into_body()).expect("request is JSON")
}

async fn decode_gemini_response(upstream: &Value) -> crate::ModelResponse {
    let decoded = Translator::default()
        .decode_response(
            http::Response::new(body(upstream.to_string())),
            Protocol::GenerateContent,
        )
        .await
        .expect("Gemini response decodes");
    let ModelResponseBody::Complete(response) = decoded.into_body() else {
        panic!("expected complete response");
    };
    response
}

async fn encode_for_client(response: crate::ModelResponse, client: Protocol) -> Value {
    let encoded = Translator::default()
        .encode_response(
            http::Response::new(ModelResponseBody::Complete(response)),
            &ClientContext::new(client),
        )
        .await
        .expect("response encodes");
    serde_json::from_slice(&collect_body(encoded.into_body()).await).expect("response is JSON")
}

#[tokio::test]
async fn gemini_signed_text_stays_text_and_returns_its_signature() {
    let response = decode_gemini_response(&json!({"candidates":[{
        "content":{"role":"model","parts":[{"text":"Hello","thoughtSignature":"sig"}]},
        "finishReason":"STOP"
    }]}))
    .await;
    assert!(matches!(&response.content[..], [ContentBlock::Text { text, .. }] if text == "Hello"));
    let gemini = encode_for_client(response.clone(), Protocol::GenerateContent).await;
    assert_eq!(
        gemini["candidates"][0]["content"]["parts"],
        json!([{"text":"Hello","thoughtSignature":"sig"}])
    );
    let chat = encode_for_client(response, Protocol::ChatCompletions).await;
    assert_eq!(chat["choices"][0]["message"]["content"], "Hello");
}

#[tokio::test]
async fn gemini_response_call_ids_are_unique_across_turns() {
    let upstream = json!({"candidates":[{
        "content":{"role":"model","parts":[{"functionCall":{"name":"ls","args":{}}}]},
        "finishReason":"STOP"
    }]});
    let first = decode_gemini_response(&upstream).await;
    let second = decode_gemini_response(&upstream).await;
    let id = |response: &crate::ModelResponse| match &response.content[0] {
        ContentBlock::ToolCall { id, .. } => id.clone(),
        other => panic!("expected a call, got {other:?}"),
    };
    assert_ne!(id(&first), id(&second));

    let decoded = Translator::default()
        .decode_http_request(request(
            "/v1beta/models/gemini:generateContent",
            &json!({"contents":[
                {"role":"user","parts":[{"text":"go"}]},
                {"role":"model","parts":[{"functionCall":{"name":"ls","args":{}}}]},
                {"role":"user","parts":[{"functionResponse":{"name":"ls","response":{"output":"a"}}}]},
                {"role":"model","parts":[{"functionCall":{"name":"ls","args":{}}}]},
                {"role":"user","parts":[{"functionResponse":{"name":"ls","response":{"output":"b"}}}]}
            ]}),
        ))
        .expect("request decodes");
    let messages = &decoded.body().messages;
    let (ContentBlock::ToolCall { id: first, .. }, ContentBlock::ToolCall { id: second, .. }) =
        (&messages[1].content[0], &messages[3].content[0])
    else {
        panic!("expected calls");
    };
    assert_ne!(first, second);
    assert!(matches!(
        &messages[4].content[0],
        ContentBlock::ToolResult { call_id, .. } if call_id == second
    ));
}

#[tokio::test]
async fn gemini_history_groups_parallel_results_in_call_order() {
    let wire = encode_to_gemini(
        "/v1/chat/completions",
        &json!({
            "model": "gemini-3-flash-preview",
            "messages": [
                {"role":"assistant","content":null,"tool_calls":[
                    {"id":"a","type":"function","function":{"name":"one","arguments":"{}"}},
                    {"id":"b","type":"function","function":{"name":"two","arguments":"{}"}}
                ]},
                {"role":"tool","tool_call_id":"b","content":"second"},
                {"role":"tool","tool_call_id":"a","content":"first"},
                {"role":"tool","tool_call_id":"a","content":"again"},
                {"role":"user","content":"thanks"},
                {"role":"assistant","content":"done"}
            ]
        }),
    );
    let contents = wire["contents"].as_array().expect("contents");
    let roles: Vec<_> = contents
        .iter()
        .map(|content| content["role"].clone())
        .collect();
    assert_eq!(roles, ["user", "model", "user", "user", "model", "user"]);
    assert_eq!(
        contents[0]["parts"][0]["text"],
        "[Continuing from previous AI thoughts...]"
    );
    let responses = contents[2]["parts"].as_array().expect("responses");
    assert_eq!(responses.len(), 2, "the second answer to `a` is dropped");
    assert_eq!(responses[0]["functionResponse"]["id"], "a");
    assert_eq!(
        responses[0]["functionResponse"]["response"],
        json!({"output":"first"})
    );
    assert_eq!(responses[1]["functionResponse"]["id"], "b");
    assert_eq!(contents[3]["parts"], json!([{"text":"thanks"}]));
    assert_eq!(contents[5]["parts"], json!([{"text":"Continue."}]));
}

#[tokio::test]
async fn gemini_function_responses_keep_media_in_the_tool_result() {
    let history = |model: &str| {
        json!({
            "model": model, "max_tokens": 64,
            "messages": [
                {"role":"user","content":"look"},
                {"role":"assistant","content":[
                    {"type":"tool_use","id":"t1","name":"view","input":{}},
                    {"type":"tool_use","id":"t2","name":"count","input":{}}
                ]},
                {"role":"user","content":[
                    {"type":"tool_result","tool_use_id":"t1","content":[
                        {"type":"text","text":"an image"},
                        {"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}}
                    ]},
                    {"type":"tool_result","tool_use_id":"t2","content":"[1,2]"}
                ]}
            ]
        })
    };
    let wire = encode_to_gemini("/v1/messages", &history("gemini-4-argon"));
    let responses = &wire["contents"][2]["parts"];
    assert_eq!(
        responses[0]["functionResponse"]["response"],
        json!({"output":"an image"})
    );
    assert_eq!(
        responses[1]["functionResponse"]["response"],
        json!({"output":"[1,2]"})
    );
    assert_eq!(
        responses[0]["functionResponse"]["parts"],
        json!([{"inlineData":{"mimeType":"image/png","data":"AAAA"}}])
    );
}

#[tokio::test]
async fn gemini_usage_counts_thoughts_as_output() {
    let response = decode_gemini_response(&json!({
        "candidates":[{"content":{"role":"model","parts":[{"text":"hi"}]},"finishReason":"STOP"}],
        "usageMetadata":{"promptTokenCount":20,"cachedContentTokenCount":4,
            "candidatesTokenCount":10,"thoughtsTokenCount":5,"totalTokenCount":35}
    }))
    .await;
    assert_eq!(response.usage.input_tokens, Some(16));
    assert_eq!(response.usage.cached_input_tokens, Some(4));
    assert_eq!(response.usage.output_tokens, Some(15));
    assert_eq!(response.usage.reasoning_tokens, Some(5));
    let gemini = encode_for_client(response, Protocol::GenerateContent).await;
    assert_eq!(
        gemini["usageMetadata"],
        json!({"promptTokenCount":20,"cachedContentTokenCount":4,
            "candidatesTokenCount":10,"thoughtsTokenCount":5,"totalTokenCount":35})
    );
}

#[test]
fn gemini_thinking_levels_follow_model_capabilities() {
    let chat = |model: &str, effort: &str| {
        json!({"model": model, "reasoning_effort": effort,
            "messages":[{"role":"user","content":"hi"}]})
    };
    let config = |wire: &Value| wire["generationConfig"]["thinkingConfig"].clone();
    for (model, effort, expected) in [
        (
            "unknown-model",
            "xhigh",
            json!({"thinkingLevel":"high","includeThoughts":true}),
        ),
        (
            "gemini-3.6-flash",
            "minimal",
            json!({"thinkingLevel":"minimal","includeThoughts":true}),
        ),
        (
            "relay/custom_GEMINI-4-HYDROGEN-snapshot",
            "xhigh",
            json!({"thinkingLevel":"xhigh","includeThoughts":true}),
        ),
        (
            "gemini-4-carbon",
            "xhigh",
            json!({"thinkingLevel":"high","includeThoughts":true}),
        ),
        ("gemini-3.8-flash", "none", json!({"thinkingLevel":"low"})),
        (
            "gemini-3.8-flash-latest",
            "medium",
            json!({"thinkingLevel":"medium","includeThoughts":true}),
        ),
    ] {
        let wire = encode_to_gemini("/v1/chat/completions", &chat(model, effort));
        assert_eq!(config(&wire), expected, "{model} {effort}");
    }

    let native = json!({"contents":[{"role":"user","parts":[{"text":"hi"}]}],
        "generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}}});
    let decoded = Translator::default()
        .decode_http_request(request(
            "/v1beta/models/gemini-3-pro:generateContent",
            &native,
        ))
        .expect("request decodes");
    let reasoning = decoded
        .body()
        .reasoning
        .as_ref()
        .expect("reasoning decodes");
    assert_eq!(
        reasoning.effort.as_ref().map(crate::EnumToken::text),
        Some("HIGH")
    );
    let wire = encode_to_gemini("/v1beta/models/gemini-3-pro:generateContent", &native);
    assert_eq!(config(&wire), json!({"thinkingLevel":"high"}));
}

#[tokio::test]
async fn gemini_json_output_is_named_and_stated_for_openai() {
    let translator = Translator::default();
    let decoded = translator
        .decode_http_request(request(
            "/v1beta/models/gemini:generateContent",
            &json!({"contents":[{"role":"user","parts":[{"text":"hi"}]}],
                "generationConfig":{"responseMimeType":"application/json",
                    "responseJsonSchema":{"type":"object"}}}),
        ))
        .expect("request decodes");
    let encoded = translator
        .encode_http_request(&decoded, Protocol::ChatCompletions)
        .expect("schema output encodes for Chat");
    let chat: Value = serde_json::from_slice(&encoded.wire.into_body()).unwrap();
    assert_eq!(chat["response_format"]["json_schema"]["name"], "response");

    let client = json!({"contents":[{"role":"user","parts":[{"text":"hi"}]}],
        "generationConfig":{"responseMimeType":"application/json"}});
    let decoded = translator
        .decode_http_request(request("/v1beta/models/gemini:generateContent", &client))
        .expect("request decodes");
    let encoded = translator
        .encode_http_request(&decoded, Protocol::ChatCompletions)
        .expect("JSON output encodes for Chat");
    let chat: Value = serde_json::from_slice(&encoded.wire.into_body()).unwrap();
    assert!(
        chat["messages"]
            .to_string()
            .contains("Respond with a single JSON value.")
    );
    let gemini = encode_to_gemini("/v1beta/models/gemini:generateContent", &client);
    assert!(gemini.get("systemInstruction").is_none());
}

#[test]
fn gemini_stream_pings_emit_no_frames() {
    use crate::StreamEncoder;
    let mut encoder = super::stream::GeminiStreamEncoder::default();
    let frames = encoder
        .encode(StreamEvent::Ping, &crate::AdapterContext::default())
        .expect("ping encodes");
    assert_eq!(frames.len(), 0, "pings emit no frames");
}

#[tokio::test]
async fn gemini_accepts_snake_case_request_fields() {
    let decoded = Translator::default()
        .decode_http_request(request(
            "/v1beta/models/gemini-3-flash-preview:generateContent",
            &json!({
                "contents":[{"role":"user","parts":[{"text":"hi"}]}],
                "system_instruction":{"parts":[{"text":"be brief"}]},
                "tools":[{"function_declarations":[
                    {"name":"a","parameters_json_schema":{"type":"object"}},
                    {"name":"b"},{"name":"c"}
                ]}],
                "tool_config":{"function_calling_config":{"mode":"ANY","allowed_function_names":["a"]}},
                "generation_config":{"max_output_tokens":7,"top_p":0.5,
                    "response_mime_type":"text/plain",
                    "thinking_config":{"thinking_level":"low","include_thoughts":true}}
            }),
        ))
        .expect("snake_case request decodes");
    let request = decoded.body();
    assert_eq!(
        request.messages[0],
        crate::Message::text(crate::Role::System, "be brief")
    );
    assert_eq!(request.tools.len(), 3);
    assert_eq!(
        request.tool_choice(),
        Some(&crate::ToolChoice::AllowedFunctions {
            names: vec!["a".to_owned()],
            required: true,
        })
    );
    assert_eq!(request.sampling.max_output_tokens, Some(7));
    assert_eq!(request.sampling.top_p, Some(0.5));
    let reasoning = request.reasoning.as_ref().expect("thinking decodes");
    assert_eq!(reasoning.effort(), Some(&crate::ReasoningEffort::Low));
    assert_eq!(reasoning.summary(), Some(&crate::ReasoningSummary::Auto));
}

#[tokio::test]
async fn gemini_3_calls_without_gemini_signatures_skip_validation() {
    let history = |model: &str| {
        json!({"model": model, "messages":[
            {"role":"user","content":"go"},
            {"role":"assistant","content":null,"tool_calls":[
                {"id":"a","type":"function","function":{"name":"ls","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"a","content":"ok"}
        ]})
    };
    let wire = encode_to_gemini("/v1/chat/completions", &history("gemini-3-flash-preview"));
    assert_eq!(
        wire["contents"][1]["parts"][0]["thoughtSignature"],
        "skip_thought_signature_validator"
    );
    // An Interactions signature is a Gemini signature.
    let wire = encode_to_gemini(
        "/v1/interactions",
        &json!({"model":"gemini-3-flash-preview","input":[
            {"type":"user_input","content":[{"type":"text","text":"go"}]},
            {"type":"function_call","id":"a","name":"ls","arguments":{},"signature":"sig"},
            {"type":"function_result","call_id":"a","name":"ls","result":"ok"}
        ]}),
    );
    assert_eq!(wire["contents"][1]["parts"][0]["thoughtSignature"], "sig");
}

#[tokio::test]
async fn gemini_function_names_are_made_valid_and_restored() {
    let wire = encode_to_gemini(
        "/v1/chat/completions",
        &json!({"model":"gemini-3-flash-preview","messages":[{"role":"user","content":"hi"}],
            "tools":[{"type":"function","function":{"name":"1password lookup","parameters":{"type":"object"}}}],
            "tool_choice":{"type":"function","function":{"name":"1password lookup"}}}),
    );
    let name = wire["tools"][0]["functionDeclarations"][0]["name"]
        .as_str()
        .expect("declaration name")
        .to_owned();
    assert_eq!(name, "_x_1password:20lookup");
    assert_eq!(
        wire["toolConfig"]["functionCallingConfig"]["allowedFunctionNames"],
        json!([name])
    );
    let response = decode_gemini_response(&json!({"candidates":[{
        "content":{"role":"model","parts":[{"functionCall":{"name":name,"args":{}}}]},
        "finishReason":"STOP"
    }]}))
    .await;
    assert!(matches!(
        &response.content[0],
        ContentBlock::ToolCall { name, .. } if name == "1password lookup"
    ));
}

#[tokio::test]
async fn gemini_google_search_translates_both_ways() {
    let wire = encode_to_gemini(
        "/v1/responses",
        &json!({"model":"gemini-3-flash-preview","input":"news?","tools":[{"type":"web_search"}]}),
    );
    assert_eq!(wire["tools"], json!([{"googleSearch":{}}]));

    let grounding = json!({"webSearchQueries":["rust news"],
        "groundingChunks":[{"web":{"uri":"https://example.org/a","title":"A"}}]});
    let response = decode_gemini_response(&json!({"candidates":[{
        "content":{"role":"model","parts":[{"text":"Rust 2.0"}]},
        "finishReason":"STOP",
        "groundingMetadata": grounding
    }]}))
    .await;
    let ContentBlock::WebSearchResult { query, results, .. } = &response.content[0] else {
        panic!("expected search results first");
    };
    assert_eq!(query.as_deref(), Some("rust news"));
    assert_eq!(results[0].url.as_deref(), Some("https://example.org/a"));
    let gemini = encode_for_client(response.clone(), Protocol::GenerateContent).await;
    assert_eq!(gemini["candidates"][0]["groundingMetadata"], grounding);
    assert_eq!(
        gemini["candidates"][0]["content"]["parts"],
        json!([{"text":"Rust 2.0"}])
    );

    // Search results from another protocol become groundingMetadata.
    let mut foreign = response;
    foreign.extra = None;
    let gemini = encode_for_client(foreign, Protocol::GenerateContent).await;
    assert_eq!(gemini["candidates"][0]["groundingMetadata"], grounding);
}

#[tokio::test]
async fn gemini_code_execution_renders_as_text_elsewhere() {
    let response = decode_gemini_response(&json!({"candidates":[{
        "content":{"role":"model","parts":[
            {"executableCode":{"language":"PYTHON","code":"print(1)\n"}},
            {"codeExecutionResult":{"outcome":"OUTCOME_OK","output":"1\n"}}
        ]},
        "finishReason":"STOP"
    }]}))
    .await;
    let chat = encode_for_client(response.clone(), Protocol::ChatCompletions).await;
    assert_eq!(
        chat["choices"][0]["message"]["content"],
        "\n```python\nprint(1)\n```\n\n```\n1\n```\n"
    );
    let gemini = encode_for_client(response, Protocol::GenerateContent).await;
    assert_eq!(
        gemini["candidates"][0]["content"]["parts"],
        json!([
            {"executableCode":{"language":"PYTHON","code":"print(1)\n"}},
            {"codeExecutionResult":{"outcome":"OUTCOME_OK","output":"1\n"}}
        ])
    );
}

#[tokio::test]
async fn gemini_preserves_declarations_and_the_function_allowlist() {
    let decoded = Translator::default()
        .decode_http_request(request(
            "/v1beta/models/gemini:generateContent",
            &json!({"contents":[{"role":"user","parts":[{"text":"hi"}]}],
                "tools":[{"functionDeclarations":[{"name":"a"},{"name":"b"},{"name":"c"}]}],
                "toolConfig":{"functionCallingConfig":{"mode":"ANY","allowedFunctionNames":["a","c"]}}}),
        ))
        .expect("request decodes");
    let request = decoded.body();
    let names: Vec<_> = request
        .tools
        .iter()
        .map(|tool| match tool {
            Tool::Function { name, .. } => name.as_str(),
            _ => "",
        })
        .collect();
    assert_eq!(names, ["a", "b", "c"]);
    assert_eq!(
        request.tool_choice(),
        Some(&crate::ToolChoice::AllowedFunctions {
            names: vec!["a".to_owned(), "c".to_owned()],
            required: true,
        })
    );
}

#[tokio::test]
async fn gemini_errors_use_rpc_statuses_and_detect_context_overflow() {
    let error = crate::ApiError::new(crate::ApiErrorKind::InvalidRequest, "bad")
        .with_code(Some("invalid_request_error"));
    let value = serde_json::to_value(super::conversion::encode_error_value(&error)).unwrap();
    assert_eq!(value["error"]["status"], "INVALID_ARGUMENT");
    assert_eq!(value["error"]["code"], 400);

    let upstream = http::Response::builder()
        .status(400)
        .body(body(
            json!({"error":{"code":400,"status":"INVALID_ARGUMENT",
                "message":"The input token count (1200000) exceeds the maximum number of tokens allowed (1048576)."}})
            .to_string(),
        ))
        .unwrap();
    let decoded = Translator::default()
        .decode_response(upstream, Protocol::GenerateContent)
        .await
        .expect("error decodes");
    let ModelResponseBody::Error(error) = decoded.into_body() else {
        panic!("expected an error");
    };
    assert_eq!(error.kind, crate::ApiErrorKind::ContextLengthExceeded);
}

#[tokio::test]
async fn gemini_finish_reasons_map_both_ways() {
    const FILTERED: StopReason = StopReason::Refusal(RefusalCause::ContentFilter);
    for (gemini, expected) in [
        ("SAFETY", FILTERED),
        ("RECITATION", FILTERED),
        ("BLOCKLIST", FILTERED),
        ("PROHIBITED_CONTENT", FILTERED),
        ("SPII", FILTERED),
        ("MAX_TOKENS", StopReason::MaxTokens),
        ("MALFORMED_FUNCTION_CALL", StopReason::Incomplete),
        ("MISSING_THOUGHT_SIGNATURE", StopReason::Incomplete),
    ] {
        let response = decode_gemini_response(&json!({"candidates":[{
            "content":{"role":"model","parts":[{"text":"x"}]},"finishReason":gemini
        }]}))
        .await;
        assert_eq!(response.stop_reason.value(), Some(&expected), "{gemini}");
        assert_eq!(response.stop_reason.text(), gemini);
    }
    for (stop, expected) in [
        (StopReason::EndTurn.into(), "STOP"),
        (StopReason::ToolUse.into(), "STOP"),
        (StopReason::MaxTokens.into(), "MAX_TOKENS"),
        (FILTERED.into(), "SAFETY"),
        (crate::EnumToken::unknown("OTHER"), "OTHER"),
        (crate::EnumToken::unknown("cancelled"), "STOP"),
    ] {
        let response = crate::ModelResponse {
            content: vec![ContentBlock::text("x")],
            stop_reason: stop,
            ..crate::ModelResponse::default()
        };
        let gemini = encode_for_client(response, Protocol::GenerateContent).await;
        assert_eq!(gemini["candidates"][0]["finishReason"], expected);
    }
}

#[tokio::test]
async fn gemini_replays_a_finish_reason_only_when_it_agrees_with_the_value() {
    let response = decode_gemini_response(&json!({"candidates":[{
        "content":{"role":"model","parts":[{"text":"x"}]},"finishReason":"RECITATION"
    }]}))
    .await;
    let model = serde_json::to_value(&response).unwrap();
    let response: crate::ModelResponse = serde_json::from_value(model).unwrap();
    let replayed = encode_for_client(response.clone(), Protocol::GenerateContent).await;
    assert_eq!(replayed["candidates"][0]["finishReason"], "RECITATION");

    let mut edited = response;
    edited.stop_reason = crate::EnumToken::with_text(StopReason::MaxTokens, "RECITATION");
    let wire = encode_for_client(edited, Protocol::GenerateContent).await;
    assert_eq!(wire["candidates"][0]["finishReason"], "MAX_TOKENS");
}

#[tokio::test]
async fn gemini_unsupported_image_types_become_notes() {
    let wire = encode_to_gemini(
        "/v1/chat/completions",
        &json!({"model":"gemini-3-flash-preview","messages":[{"role":"user","content":[
            {"type":"text","text":"what is this"},
            {"type":"image_url","image_url":{"url":"data:image/gif;base64,R0lGODlh"}}
        ]}]}),
    );
    let parts = &wire["contents"][0]["parts"];
    assert!(parts[1].get("inlineData").is_none());
    assert!(
        parts[1]["text"]
            .as_str()
            .is_some_and(|text| text.contains("image/gif"))
    );
}

#[tokio::test]
async fn gemini_complete_response_unwraps_code_assist_envelope() {
    let response = decode_gemini_response(&json!({"response":{
        "candidates":[{"content":{"role":"model","parts":[{"text":"hi"}]},"finishReason":"STOP"}],
        "responseId":"r1"
    }}))
    .await;
    assert_eq!(response.id, "r1");
    assert_eq!(response.content, vec![ContentBlock::text("hi")]);
}

#[tokio::test]
async fn gemini_streams_keep_signed_text_and_unique_call_ids() {
    let translator = Translator::default();
    let sse = concat!(
        r#"data: {"candidates":[{"content":{"role":"model","parts":[{"text":"Hel"}]}}]}"#,
        "\n\n",
        r#"data: {"candidates":[{"content":{"role":"model","parts":[{"text":"lo","thoughtSignature":"sig"}]}}]}"#,
        "\n\n",
        r#"data: {"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"ls","args":{}}}]},"finishReason":"STOP"}]}"#,
        "\n\n",
    );
    let decode = || async {
        let decoded = translator
            .decode_response(
                http::Response::builder()
                    .header(header::CONTENT_TYPE, "text/event-stream")
                    .body(body(sse))
                    .unwrap(),
                Protocol::GenerateContent,
            )
            .await
            .expect("stream decodes");
        let ModelResponseBody::Stream(events) = decoded.into_body() else {
            panic!("expected a stream");
        };
        events.into_events().await.expect("events decode")
    };
    let events = decode().await;
    assert!(!events.iter().any(|event| matches!(
        event,
        StreamEvent::BlockStart {
            block: ContentBlock::Reasoning { .. },
            ..
        }
    )));
    let call_id = |events: &[StreamEvent]| {
        events
            .iter()
            .find_map(|event| match event {
                StreamEvent::BlockStart {
                    block: ContentBlock::ToolCall { id, .. },
                    ..
                } => Some(id.clone()),
                _ => None,
            })
            .expect("a call")
    };
    assert_ne!(call_id(&events), call_id(&decode().await));

    let decoded = translator
        .decode_response(
            http::Response::builder()
                .header(header::CONTENT_TYPE, "text/event-stream")
                .body(body(sse))
                .unwrap(),
            Protocol::GenerateContent,
        )
        .await
        .unwrap();
    let encoded = translator
        .encode_response(
            decoded,
            &ClientContext::new(Endpoint::from(Protocol::GenerateContent).with_stream(true)),
        )
        .await
        .expect("stream encodes");
    let chunks = sse_data(&collect_body(encoded.into_body()).await).await;
    let parts: Vec<Value> = chunks
        .iter()
        .filter_map(|chunk| {
            let value: Value = serde_json::from_str(chunk).ok()?;
            value["candidates"][0]["content"]["parts"][0]
                .as_object()
                .map(|part| Value::Object(part.clone()))
        })
        .collect();
    assert_eq!(parts[0], json!({"text":"Hel"}));
    assert_eq!(parts[1], json!({"text":"lo","thoughtSignature":"sig"}));
}

#[tokio::test]
async fn gemini_part_and_nested_extensions_return_to_their_own_objects() {
    let translator = Translator::default();
    let native = json!({"contents":[
        {"role":"user","parts":[
            {"fileData":{"mimeType":"video/mp4","fileUri":"gs://b/v.mp4","vendor":1},
             "videoMetadata":{"startOffset":"1s"},"vendor":2},
            {"inlineData":{"mimeType":"image/png","data":"AAAA","vendor":3},"data":"part"}
        ]},
        {"role":"model","parts":[
            {"functionCall":{"id":"c","name":"lookup","args":{},"vendor":4},"thoughtSignature":"sig","vendor":5}
        ]},
        {"role":"user","parts":[
            {"functionResponse":{"id":"c","name":"lookup","response":{"ok":true},"vendor":6},
             "vendor":7}
        ]}
    ]});
    let decoded = translator
        .decode_http_request(request("/v1beta/models/m:generateContent", &native))
        .unwrap();
    let encoded = translator
        .encode_http_request(&decoded, Protocol::GenerateContent)
        .unwrap();
    let wire: Value = serde_json::from_slice(&encoded.wire.into_body()).unwrap();
    assert_eq!(wire["contents"], native["contents"]);
}

#[tokio::test]
async fn gemini_stop_without_content_is_an_empty_reply() {
    let empty = decode_gemini_response(&json!({
        "candidates": [{"finishReason": "STOP", "index": 0}],
        "usageMetadata": {"promptTokenCount": 5}
    }))
    .await;
    assert!(empty.is_empty_reply());
    let thoughts = decode_gemini_response(&json!({
        "candidates": [{"content": {"role": "model", "parts": [{"text": "hmm", "thought": true}]},
                        "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 5, "thoughtsTokenCount": 4}
    }))
    .await;
    assert!(thoughts.is_empty_reply());
    let none = decode_gemini_response(&json!({"usageMetadata": {"promptTokenCount": 5}})).await;
    assert!(none.is_empty_reply());
    let said = decode_gemini_response(&json!({
        "candidates": [{"content": {"role": "model", "parts": [{"text": "hi"}]}, "finishReason": "STOP"}]
    }))
    .await;
    assert!(!said.is_empty_reply());
    // Counted output the provider never sent is still a reply.
    let counted = decode_gemini_response(&json!({
        "candidates": [{"finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 2}
    }))
    .await;
    assert!(!counted.is_empty_reply());
}

#[test]
fn cached_content_requires_verified_origin_for_reencoding() {
    use crate::UpstreamScope;

    let translator = Translator::default();
    let origin = UpstreamScope {
        protocol: Protocol::GenerateContent,
        base_uri: "https://provider.example/project-a".parse().unwrap(),
        account_id: Some("account-a".into()),
    };
    for key in ["cachedContent", "cached_content"] {
        let body = json!({
            (key): "cachedContents/thread",
            "contents": [{"role": "user", "parts": [{"text": "question"}]}]
        });
        let mut raw = request("/v1beta/models/gemini-3-pro-preview:generateContent", &body);
        let unverified = translator
            .decode_http_request(request(
                "/v1beta/models/gemini-3-pro-preview:generateContent",
                &body,
            ))
            .unwrap();
        assert!(
            translator
                .encode_http_request_for_upstream(&unverified, &origin)
                .is_err()
        );
        raw.context_mut()
            .set_source_prompt_cache_scope(origin.clone());
        let decoded = translator.decode_http_request(raw).unwrap();
        let wire = translator
            .encode_http_request_for_upstream(&decoded, &origin)
            .unwrap()
            .wire;
        let outgoing: Value = serde_json::from_slice(wire.body()).unwrap();
        assert_eq!(outgoing[key], body[key]);
        for different in [
            UpstreamScope {
                base_uri: "https://provider.example/project-b".parse().unwrap(),
                ..origin.clone()
            },
            UpstreamScope {
                account_id: Some("account-b".into()),
                ..origin.clone()
            },
            UpstreamScope {
                protocol: Protocol::Responses,
                ..origin.clone()
            },
        ] {
            assert!(
                translator
                    .encode_http_request_for_upstream(&decoded, &different)
                    .is_err()
            );
        }
    }
}
