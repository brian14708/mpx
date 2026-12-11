use crate::test_transport::{HttpTranslator as _, ResponsesSocket};
use http::header;
use serde_json::{Value, json};

use crate::test_support::{
    body, collect_body, collect_json, request, sse_data, sse_frames, sse_json,
};
use crate::{
    ApiError, ApiErrorKind, BlockDelta, ClientContext, ContentBlock, Endpoint, Error, EventStream,
    Extra, LossPolicy, Message, ModelResponse, ModelResponseBody, Protocol, Role, StreamEvent,
    Tool, Translator, UpstreamScope, prelude::*,
};

#[test]
fn responses_reasoning_repair_rebinds_valid_marks_but_not_stale_ones() {
    let translator = Translator::default();
    let input = json!({"model":"gpt-5.6-sol","reasoning":{"effort":"high"},
        "prompt_cache_options":{"mode":"explicit"},
        "input":[{"role":"user","content":[
            {"type":"input_text","text":"prefix","prompt_cache_breakpoint":{"mode":"explicit"}},
            {"type":"input_text","text":"suffix"}]}]});
    let decode = || {
        translator
            .decode_http_request(request("/v1/responses", &input))
            .unwrap()
    };
    let upstream = UpstreamScope {
        protocol: Protocol::Responses,
        base_uri: "https://api.openai.com".parse().unwrap(),
        account_id: None,
    };
    let mut error = ApiError::new(ApiErrorKind::InvalidRequest, "Supported values are: 'low'.");
    error.param = Some("reasoning.effort".to_owned());
    let mut retried = decode();
    assert!(translator.prepare_retry_for_upstream(
        &mut retried,
        &upstream,
        http::StatusCode::BAD_REQUEST,
        &error
    ));
    let mut cached = decode();
    assert!(translator.apply_cached_repair(&mut cached, &upstream));
    for repaired in [retried, cached] {
        let encoded = translator
            .encode_http_request(&repaired, Protocol::Responses)
            .unwrap();
        let wire: Value = serde_json::from_slice(encoded.wire.body()).unwrap();
        assert_eq!(wire["reasoning"]["effort"], "low");
        assert!(encoded.reply.diagnostics().entries().iter().any(|entry| {
            entry.path == "reasoning.effort" && entry.severity == crate::DiagnosticSeverity::Warning
        }));
        let parts = &wire["input"][0]["content"];
        assert_eq!(parts[0]["prompt_cache_breakpoint"]["mode"], "explicit");
        assert!(parts[1].get("prompt_cache_breakpoint").is_none());
    }

    let mut stale = decode();
    stale.body_mut().messages[0].content[0] = ContentBlock::text("caller changed this prefix");
    assert!(translator.apply_cached_repair(&mut stale, &upstream));
    assert!(
        translator
            .encode_http_request(&stale, Protocol::Responses)
            .unwrap_err()
            .to_string()
            .contains("stale")
    );
}

#[tokio::test]
async fn foreign_response_headers_report_echo_as_info_and_unknown_fields_as_warnings() {
    use crate::{DiagnosticSeverity, Diagnostics};

    let translator = Translator::default();
    for (extra, expected) in [
        (
            json!({"created_at": 1, "instructions": "be brief", "error": null}),
            DiagnosticSeverity::Info,
        ),
        (
            json!({"instructions": "be brief", "content_filters": [{"blocked": true}]}),
            DiagnosticSeverity::Warning,
        ),
    ] {
        let mut response = json!({"id":"resp_1", "object":"response", "model":"m", "status":"completed", "output":[
            {"type":"message", "role":"assistant", "content":[{"type":"output_text", "text":"hi"}]}
        ]});
        response
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let model = translator
            .decode_response(
                http::Response::new(body(response.to_string())),
                Protocol::Responses,
            )
            .await
            .unwrap();
        let diagnostics = model.extensions().get::<Diagnostics>().unwrap().clone();
        let reply = translator
            .encode_response(model, &ClientContext::new(Protocol::Messages))
            .await
            .unwrap();
        let wire: Value = collect_json(reply.into_body()).await;
        assert_eq!(wire["content"][0]["text"], "hi");
        assert!(wire.get("instructions").is_none());
        let entries = diagnostics.entries();
        let diagnostic = entries
            .iter()
            .find(|entry| entry.path == "response.extra")
            .unwrap();
        assert_eq!(diagnostic.severity, expected);
        if expected == DiagnosticSeverity::Warning {
            assert_eq!(
                diagnostic.message,
                r#"Omitted unknown fields ("content_filters", "instructions", "object") from responses while encoding messages"#
            );
        }
    }
}

#[tokio::test]
async fn responses_preserves_storage_preference_with_or_without_continuation() {
    let translator = Translator::default();
    for previous_response_id in [None, Some("resp_previous")] {
        for store in [false, true] {
            let mut input = json!({"model":"gpt-5.6-sol", "input":"hello", "store":store});
            if let Some(id) = previous_response_id {
                input["previous_response_id"] = json!(id);
            }
            let decoded = translator
                .decode_http_request(request("/v1/responses", &input))
                .expect("Responses request decodes");
            let encoded = translator
                .encode_http_request(&decoded, Protocol::Responses)
                .expect("Responses request encodes");
            let wire: Value =
                serde_json::from_slice(&encoded.wire.into_body()).expect("encoded request is JSON");
            assert_eq!(wire["store"], store);
            assert_eq!(wire["previous_response_id"].as_str(), previous_response_id);
        }
    }
}

#[tokio::test]
async fn responses_accepts_string_and_array_message_content() {
    let translator = Translator::default();
    let decoded = translator
        .decode_http_request(request(
            "/v1/responses",
            &json!({
                "model":"gpt-5.6-sol",
                "input":[
                    {"role":"developer","content":"Be concise"},
                    {"role":"user","content":"First question"},
                    {"role":"user","content":[{"type":"input_text","text":"Second question"}]}
                ]
            }),
        ))
        .expect("Responses request decodes");
    let encoded = translator
        .encode_http_request(&decoded, Protocol::Responses)
        .expect("Responses request encodes");
    let wire: Value =
        serde_json::from_slice(&encoded.wire.into_body()).expect("encoded request is JSON");
    assert!(wire.get("instructions").is_none());
    assert_eq!(
        decoded.body().messages,
        [
            Message::text(
                crate::EnumToken::with_text(Role::System, "developer"),
                "Be concise",
            ),
            Message::text(Role::User, "First question"),
            Message::text(Role::User, "Second question"),
        ]
    );
    assert_eq!(
        wire["input"][0]["content"],
        json!([{"type":"input_text","text":"Be concise"}])
    );
    assert_eq!(
        wire["input"][1]["content"],
        json!([{"type":"input_text","text":"First question"}])
    );
    assert_eq!(wire["input"][2]["content"][0]["text"], "Second question");
}

#[test]
fn native_input_items_use_their_reported_role() {
    let translator = Translator::default();
    let decoded = translator
        .decode_http_request(request(
            "/v1/responses",
            &json!({
                "model":"gpt-5.6-sol",
                "input":[
                    {
                        "type":"future_item",
                        "role":"developer",
                        "payload":"native content"
                    },
                    {"role":"user","content":"question"}
                ]
            }),
        ))
        .expect("Responses request decodes");

    let [native, user] = decoded.body().messages.as_slice() else {
        panic!("expected two input messages");
    };
    assert_eq!(
        native.role,
        crate::EnumToken::with_text(Role::System, "developer")
    );
    assert_eq!(user.role.value(), Some(&Role::User));
    let [ContentBlock::Native { protocol, json, .. }] = native.content.as_slice() else {
        panic!("expected one native block");
    };
    assert_eq!(*protocol, Protocol::Responses);
    assert_eq!(json["type"], "future_item");
    assert_eq!(json["role"], "developer");
}

#[test]
fn agent_messages_preserve_message_boundaries_while_output_items_merge() {
    let translator = Translator::default();
    let input = json!([
        {"type":"message","role":"assistant","content":[
            {"type":"output_text","text":"before"}
        ]},
        {"type":"agent_message","author":"/root","recipient":"/root/worker",
         "content":[{"type":"input_text","text":"task"}]},
        {"type":"agent_message","author":"/root","recipient":"/root/worker",
         "content":[{"type":"input_text","text":"Message Type: NEW_TASK\nPayload:\n"},
                    {"type":"encrypted_content","encrypted_content":"sealed"}]},
        {"type":"message","role":"assistant","content":[
            {"type":"output_text","text":"after"}
        ]},
        {"type":"function_call","call_id":"call_1","name":"lookup","arguments":"{}"}
    ]);
    let decoded = translator
        .decode_http_request(request(
            "/v1/responses",
            &json!({"model":"gpt-5.6-sol", "input":input}),
        ))
        .unwrap();
    let messages = &decoded.body().messages;
    assert_eq!(messages.len(), 4);
    assert_eq!(messages[0].content, [ContentBlock::text("before")]);
    assert_eq!(messages[1].role.value(), Some(&Role::User));
    assert!(
        matches!(&messages[1].content[..], [ContentBlock::Native { fallback, .. }] if fallback == &[ContentBlock::text("task")])
    );
    assert_eq!(messages[2].role.value(), Some(&Role::User));
    assert!(matches!(
        &messages[2].content[..],
        [ContentBlock::Native { fallback, .. }] if fallback.is_empty()
    ));
    assert!(matches!(
        &messages[3].content[..],
        [ContentBlock::Text { text, .. }, ContentBlock::ToolCall { name, .. }]
            if text == "after" && name == "lookup"
    ));

    let encoded = translator
        .encode_http_request(&decoded, Protocol::Responses)
        .unwrap();
    let wire: Value = serde_json::from_slice(encoded.wire.body()).unwrap();
    assert_eq!(wire["input"], input);
}

#[test]
fn chat_translation_uses_agent_message_fallback_and_skips_unknown_items() {
    let translator = Translator::default();
    let task = "Message Type: NEW_TASK\nPayload:\nReview the patch.";
    let body = json!({"model":"test", "input":[
        {"role":"user", "content":"Earlier prompt"},
        {"role":"assistant", "content":"Earlier reply"},
        {"type":"unrecognized_item", "id":"opaque_1"},
        {"type":"agent_message", "id":"amsg_1", "author":"/root", "recipient":"/root/worker",
         "content":[{"type":"input_text", "text":task}]}
    ]});
    let decoded = translator
        .decode_http_request(request("/v1/responses", &body))
        .unwrap();
    let translated = translator
        .encode_http_request(&decoded, Protocol::ChatCompletions)
        .unwrap();
    let wire: Value = serde_json::from_slice(translated.wire.body()).unwrap();
    let messages = wire["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 3);
    assert_eq!(messages[2]["role"], "user");
    assert_eq!(messages[2]["content"], task);
}

#[test]
fn leading_additional_tools_are_normalized_and_reencoded_as_the_first_input_item() {
    let leading = json!({
        "type":"additional_tools", "id":"at_1", "role":"developer", "tools":[
            {"type":"namespace", "name":"clock", "description":"Clock tools", "tools":[
                {"type":"function", "name":"sleep", "strict":null},
                {"type":"custom", "name":"set_time"}
            ]},
            {"type":"tool_search", "execution":"client"}
        ]
    });
    let later = json!({"type":"additional_tools", "tools":[{"type":"custom", "name":"later"}]});
    let translator = Translator::default();
    let mut decoded = translator
        .decode_http_request(request(
            "/v1/responses",
            &json!({
                "model":"m", "instructions":"policy",
                "tools":[{"type":"function", "name":"lookup", "parameters":{}}],
                "input":[leading, {"role":"user", "content":"hello"}, later]
            }),
        ))
        .unwrap();
    let body = decoded.body();
    assert_eq!(body.messages[0].content, [ContentBlock::text("policy")]);
    assert_eq!(body.messages[1], Message::text(Role::User, "hello"));
    assert!(
        matches!(&body.messages[2].content[..], [ContentBlock::Native { json, .. }] if json == &later)
    );
    let [
        Tool::Function { name: lookup, .. },
        Tool::Function { name: sleep, .. },
        Tool::Custom { name: set_time, .. },
        Tool::Hosted { .. },
    ] = &body.tools[..]
    else {
        panic!("expected regular, namespaced, and hosted tools");
    };
    assert_eq!(
        [lookup.as_str(), sleep.as_str(), set_time.as_str()],
        ["lookup", "sleep", "set_time"]
    );
    assert!(body.tools[0].extra().is_none());
    assert_eq!(
        body.tools[1].extra().unwrap().nested()["additional_tools"]["namespace"],
        "clock"
    );
    assert!(
        body.tools[3]
            .extra()
            .unwrap()
            .nested()
            .contains_key("additional_tools")
    );

    let Tool::Function {
        description,
        parameters,
        strict,
        ..
    } = &mut decoded.body_mut().tools[1]
    else {
        unreachable!();
    };
    *description = Some("Updated description".to_owned());
    *parameters = json!({"type":"object"});
    *strict = Some(false);
    let encoded = translator
        .encode_http_request(&decoded, Protocol::Responses)
        .unwrap();
    let wire: Value = serde_json::from_slice(encoded.wire.body()).unwrap();
    let mut expected = leading;
    expected["tools"][0]["tools"][0] = json!({
        "type":"function", "name":"sleep", "description":"Updated description",
        "parameters":{"type":"object"}, "strict":false
    });
    assert_eq!(wire["input"][0], expected);
    assert_eq!(wire["input"][2], later);
    assert_eq!(wire["tools"].as_array().unwrap().len(), 1);
    assert_eq!(wire["tools"][0]["name"], "lookup");
}

#[test]
fn namespaced_tools_keep_local_names_through_normalized_serialization() {
    let translator = Translator::default();
    let original = json!({
        "model": "m",
        "tools": [
            {"type": "namespace", "name": "clock", "description": "Clock tools", "tools": [
                {"type": "function", "name": "clock__inspect", "strict": null}
            ]},
            {"type": "function", "name": "clock__plain", "parameters": {}, "strict": false}
        ],
        "tool_choice": {"type": "function", "namespace": "clock", "name": "clock__inspect"},
        "input": [
            {"type": "function_call", "call_id": "c", "namespace": "clock", "name": "clock__inspect", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c", "output": "done"}
        ]
    });
    let decoded = translator
        .decode_http_request(request("/v1/responses", &original))
        .unwrap();
    let normalized = serde_json::to_value(decoded.body()).unwrap();
    assert_eq!(normalized["tools"][0]["name"], "clock__inspect");
    assert_eq!(normalized["tools"][1]["name"], "clock__plain");
    assert_eq!(
        normalized["messages"][0]["content"][0]["name"],
        "clock__inspect"
    );
    let choice = decoded.body().tool_choice.as_ref().unwrap();
    assert_eq!(
        choice.value().and_then(crate::ToolChoice::name),
        Some("clock__inspect")
    );
    let call = &decoded.body().messages[0].content[0];
    assert_eq!(
        call.native_tool_call_name(),
        Some(("clock", "clock__inspect"))
    );

    let recorded = http::Request::new(serde_json::from_value(normalized).unwrap());
    assert_eq!(recorded.body(), decoded.body());
    let encoded = translator
        .encode_http_request(&recorded, Protocol::Responses)
        .unwrap();
    let wire: Value = serde_json::from_slice(encoded.wire.body()).unwrap();
    for field in ["tools", "tool_choice", "input"] {
        assert_eq!(wire[field], original[field], "{field}");
    }
    let encoded = translator
        .encode_http_request(&recorded, Protocol::ChatCompletions)
        .unwrap();
    let wire: Value = serde_json::from_slice(encoded.wire.body()).unwrap();
    assert_eq!(
        wire["tools"][0]["function"]["name"],
        "clock__clock__inspect"
    );
    assert_eq!(
        wire["tool_choice"]["function"]["name"],
        "clock__clock__inspect"
    );
}

#[test]
fn additional_tools_round_trip_through_serialized_model_requests() {
    let translator = Translator::default();
    let original = json!({
        "model":"m", "stream":false, "input":[
            {"type":"additional_tools", "id":"at_1", "role":"developer", "tools":[
                {"type":"function", "name":"lookup", "description":null, "strict":null, "defer_loading":null},
                {"name":"functions", "tools":[{"type":"custom", "name":"edit", "format":null}]},
                {"type":"namespace", "name":"empty", "tools":[]},
                {"type":"namespace", "name":"functions", "tools":[
                    {"type":"function", "name":"inspect", "parameters":{}, "strict":false, "defer_loading":true, "vendor_field":{"value":null}}
                ]},
                {"type":"future_tool", "details":{"payload":[1, null]}}
            ]},
            {"type":"message", "role":"user", "content":[{"type":"input_text", "text":"hello"}]}
        ]
    });
    let decoded = translator
        .decode_http_request(request("/v1/responses", &original))
        .unwrap();
    let serialized = serde_json::to_vec(decoded.body()).unwrap();
    // Start with a new HTTP request so the original wire body is unavailable.
    let restored = http::Request::new(serde_json::from_slice(&serialized).unwrap());
    assert_eq!(restored.body(), decoded.body());
    let encoded = translator
        .encode_http_request(&restored, Protocol::Responses)
        .unwrap();
    let wire: Value = serde_json::from_slice(encoded.wire.body()).unwrap();
    assert_eq!(wire, original);
}

#[test]
fn responses_reports_unsupported_sampling_controls_in_warn_and_reject_modes() {
    let translator = Translator::default();
    let strict = Translator::builder()
        .loss_policy(LossPolicy::Reject)
        .build();
    for (field, value, path) in [
        ("stop", json!("STOP"), "sampling.stop_sequences"),
        ("top_k", json!(5), "sampling.top_k"),
        ("seed", json!(123), "sampling.seed"),
        ("presence_penalty", json!(0.2), "sampling.presence_penalty"),
        (
            "frequency_penalty",
            json!(0.3),
            "sampling.frequency_penalty",
        ),
    ] {
        let mut input = json!({"model":"m","messages":[{"role":"user","content":"Hello"}]});
        input[field] = value;
        let decoded = translator
            .decode_http_request(request("/v1/chat/completions", &input))
            .expect("Chat request decodes");
        translator
            .encode_http_request(&decoded, Protocol::Responses)
            .expect("warn mode permits translation");
        let diagnostics = decoded.context().unwrap().diagnostics();
        assert!(
            diagnostics
                .entries()
                .iter()
                .any(|diagnostic| diagnostic.path == path)
        );
        assert!(matches!(
            strict.encode_http_request(&decoded, Protocol::Responses),
            Err(Error::LossPolicy { message }) if message.contains(path)
        ));
    }
}

#[tokio::test]
async fn response_echo_preserves_request_configuration_and_response_extensions() {
    let translator = Translator::default();
    let decoded = translator
        .decode_http_request(request(
            "/v1/responses",
            &json!({"model":"gpt-5.6-sol","instructions":"be concise","input":"hello",
                "metadata":{"tenant":"a"},"stream":false,"include":["reasoning.encrypted_content"],
                "prompt_cache_key":"k","generate":true,"temperature":0.5,"store":false}),
        ))
        .expect("request decodes");
    let client = decoded.context().unwrap().client_context().unwrap().clone();
    let complete = ModelResponse::builder()
        .id("resp")
        .model("m")
        .content(vec![ContentBlock::text("hello")])
        .stop_reason(crate::StopReason::EndTurn)
        .extra(Extra::from_fields(
            Protocol::Responses,
            std::iter::once(("custom".to_owned(), json!(true))),
        ))
        .build();
    let response = || http::Response::new(ModelResponseBody::Complete(complete.clone()));
    let encoded = translator
        .encode_response(response(), &client)
        .await
        .expect("response encodes");
    let value = collect_json(encoded.into_body()).await;
    for absent in ["input", "stream", "include", "prompt_cache_key", "generate"] {
        assert!(value.get(absent).is_none(), "{absent} was echoed");
    }
    assert_eq!(value["instructions"], "be concise");
    assert_eq!(value["metadata"]["tenant"], "a");
    assert_eq!(value["temperature"], 0.5);
    assert_eq!(value["store"], false);
    assert_eq!(value["custom"], true);
    assert!(value["created_at"].as_u64().unwrap() > 1_600_000_000);

    let echo = serde_json::from_value(json!({
        "instructions": "use a list",
        "input": "exclude from echo",
    }))
    .unwrap();
    let client = client.with_response_echo(echo);
    let encoded = translator
        .encode_response(response(), &client)
        .await
        .unwrap();
    let value = collect_json(encoded.into_body()).await;
    assert_eq!(value["instructions"], "use a list");
    assert!(value.get("input").is_none());
    assert!(value["metadata"].is_null());
}

#[tokio::test]
async fn responses_sse_errors_survive_streaming_and_buffering() {
    let translator = Translator::default();
    for value in [
        json!({"type":"error","code":"server_error","message":"oops"}),
        json!({"type":"response.failed","response":{"error":{"code":"server_error","message":"oops"}}}),
    ] {
        let kind = value["type"].as_str().expect("event type is a string");
        let wire = || {
            http::Response::builder()
                .header(header::CONTENT_TYPE, "text/event-stream")
                .body(body(format!("event: {kind}\ndata: {value}\n\n")))
                .expect("test response is valid")
        };
        let decoded = translator
            .decode_response(wire(), Protocol::Responses)
            .await
            .expect("upstream response decodes");
        let ModelResponseBody::Stream(events) = decoded.into_body() else {
            panic!("expected stream");
        };
        let events = events.into_events().await.expect("events decode");
        assert!(matches!(
            events.as_slice(),
            [StreamEvent::Error { error }] if error.message == "oops"
        ));

        let decoded = translator
            .decode_response(wire(), Protocol::Responses)
            .await
            .expect("upstream response decodes");
        let client = ClientContext::new(Protocol::ChatCompletions);
        let encoded = translator
            .encode_response(decoded, &client)
            .await
            .expect("response encodes");
        assert_eq!(encoded.status(), http::StatusCode::BAD_GATEWAY);
        let output: Value = serde_json::from_slice(&collect_body(encoded.into_body()).await)
            .expect("encoded error is JSON");
        assert_eq!(output["error"]["message"], "oops");

        for protocol in [Protocol::ChatCompletions, Protocol::Messages] {
            let decoded = translator
                .decode_response(wire(), Protocol::Responses)
                .await
                .expect("upstream response decodes");
            let client = ClientContext::new(Endpoint::from(protocol).with_stream(true));
            let encoded = translator
                .encode_response(decoded, &client)
                .await
                .expect("response encodes");
            let bytes = collect_body(encoded.into_body()).await;
            let events = sse_data(&bytes).await;
            let [data] = events.as_slice() else {
                panic!("expected one error event: {events:?}");
            };
            let error: Value = serde_json::from_str(data).expect("error event data is JSON");
            assert_eq!(error["error"]["message"], "oops");
        }
    }
}

#[tokio::test]
async fn responses_preserves_annotations_in_live_and_synthesized_streams() {
    let translator = Translator::default();
    let citation = json!({"type":"url_citation","start_index":0,"end_index":2,"url":"https://example.test","title":"Source"});
    let completed = json!({
        "id":"r","model":"m","status":"completed",
        "output":[{"type":"message","role":"assistant","content":[
            {"type":"output_text","text":"hi","annotations":[citation]}
        ]}]
    });
    let live = sse_frames(&[
        json!({"type":"response.created","response":{"id":"r","model":"m"}}),
        json!({"type":"response.content_part.added","output_index":0,"content_index":0,"part":{"type":"output_text","text":"","annotations":[]}}),
        json!({"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"hi"}),
        json!({"type":"response.output_text.annotation.added","output_index":0,"content_index":0,"annotation_index":0,"annotation":citation}),
        json!({"type":"response.content_part.done","output_index":0,"content_index":0}),
        json!({"type":"response.completed","response":{"id":"r","model":"m"}}),
    ]);
    for (upstream_stream, client_stream) in [(true, false), (true, true), (false, true)] {
        let upstream = http::Response::builder()
            .header(
                header::CONTENT_TYPE,
                if upstream_stream {
                    "text/event-stream"
                } else {
                    "application/json"
                },
            )
            .body(body(if upstream_stream {
                live.clone()
            } else {
                completed.to_string()
            }))
            .unwrap();
        let mut decoded = translator
            .decode_response(upstream, Protocol::Responses)
            .await
            .unwrap();
        if upstream_stream {
            let ModelResponseBody::Stream(events) = decoded.body_mut() else {
                panic!("expected event stream");
            };
            let frames = std::mem::take(events).into_events().await.unwrap();
            assert!(frames.iter().any(|event| {
                matches!(
                    event,
                    StreamEvent::BlockDelta {
                        delta: BlockDelta::Annotation(_),
                        ..
                    }
                )
            }));
            *events = EventStream::from_events(frames);
        }
        let client =
            ClientContext::new(Endpoint::from(Protocol::Responses).with_stream(client_stream));
        let encoded = translator.encode_response(decoded, &client).await.unwrap();
        let bytes = collect_body(encoded.into_body()).await;
        let output = if client_stream {
            let mut annotation = None;
            let mut output = Value::Null;
            for event in sse_json(&bytes).await {
                match event["type"].as_str() {
                    Some("response.output_text.annotation.added") => {
                        assert!(annotation.replace(event["annotation"].clone()).is_none());
                    }
                    Some("response.output_text.done") => {
                        assert_eq!(annotation.as_ref(), Some(&citation));
                    }
                    Some("response.completed") => output = event["response"].clone(),
                    _ => {}
                }
            }
            output
        } else {
            serde_json::from_slice(&bytes).unwrap()
        };
        assert_eq!(
            output["output"][0]["content"][0]["annotations"],
            json!([citation])
        );
    }
}

// Conformance regressions: each test pins one wire behavior Responses
// clients and upstreams depend on.

mod conformance {
    use crate::test_transport::HttpTranslator as _;
    use serde_json::{Value, json};

    use crate::adapter_test_support::json_frames;
    use crate::openai_responses::ToolAliases;
    use crate::openai_responses::stream::{ResponsesStreamDecoder, ResponsesStreamEncoder};
    use crate::test_support::request;
    use crate::{
        AdapterContext, ApiError, ApiErrorKind, BlockDelta, ClientContext, ContentBlock, Endpoint,
        Error, Extra, LossPolicy, Message, ModelResponse, Protocol, ProtocolAdapter, ReasoningSeal,
        Role, SseEvent, StopReason, StreamDecoder, StreamEvent, ToolArguments, ToolCallId,
        Translator, UpstreamScope, Usage,
    };

    fn translate(path: &str, body: &Value, target: Protocol) -> Value {
        let translator = Translator::default();
        let decoded = translator
            .decode_http_request(request(path, body))
            .expect("request decodes");
        let encoded = translator
            .encode_http_request(&decoded, target)
            .expect("request encodes");
        serde_json::from_slice(&encoded.wire.into_body()).expect("JSON body")
    }

    fn encode_stream(client: ClientContext, events: Vec<StreamEvent>) -> Vec<SseEvent> {
        crate::adapter_test_support::encode_stream(
            &mut ResponsesStreamEncoder::new(&client),
            events,
        )
    }

    fn of_type<'a>(events: &'a [Value], kind: &str) -> Vec<&'a Value> {
        events
            .iter()
            .filter(|event| event["type"] == kind)
            .collect()
    }

    fn start(id: &str) -> StreamEvent {
        StreamEvent::MessageStart {
            id: id.to_owned(),
            model: "m".to_owned(),
            extra: None,
        }
    }

    fn call(name: &str, arguments: &str, extra: Option<Extra>) -> ContentBlock {
        ContentBlock::ToolCall {
            executor: crate::ToolExecutor::Client,
            id: ToolCallId::new("call_1"),
            name: name.to_owned(),
            arguments: ToolArguments::new(arguments),
            seal: None,
            extra,
        }
    }

    fn stop(reason: StopReason) -> StreamEvent {
        StreamEvent::MessageStop {
            stop_reason: reason.into(),
        }
    }

    fn complete_output(response: &ModelResponse) -> Value {
        let client = ClientContext::new(Protocol::Responses);
        let cx = AdapterContext::default();
        Value::Object(
            super::super::adapter::response_object(response, &client, &cx)
                .expect("response encodes"),
        )
    }

    #[tokio::test]
    async fn assistant_history_uses_output_text() {
        let wire = translate(
            "/v1/chat/completions",
            &json!({"model":"m","messages":[
                {"role":"user","content":"hi"},
                {"role":"assistant","content":"hello"},
                {"role":"user","content":"again"}
            ]}),
            Protocol::Responses,
        );
        assert_eq!(wire["input"][0]["content"][0]["type"], "input_text");
        assert_eq!(wire["input"][1]["role"], "assistant");
        assert_eq!(wire["input"][1]["content"][0]["type"], "output_text");
        assert_eq!(wire["input"][2]["content"][0]["type"], "input_text");
    }

    #[tokio::test]
    async fn tool_outputs_never_carry_is_error_and_functions_say_strict() {
        let wire = translate(
            "/v1/messages",
            &json!({"model":"m","max_tokens":10,
                "tools":[{"name":"run","input_schema":{"type":"object"}}],
                "messages":[
                {"role":"user","content":"go"},
                {"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"run","input":{}}]},
                {"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","is_error":true,"content":"boom"}]}
            ]}),
            Protocol::Responses,
        );
        let output = wire["input"]
            .as_array()
            .unwrap()
            .iter()
            .find(|item| item["type"] == "function_call_output")
            .expect("tool output");
        assert!(output.get("is_error").is_none());
        assert_eq!(wire["tools"][0]["strict"], false);
        let call = wire["input"]
            .as_array()
            .unwrap()
            .iter()
            .find(|item| item["type"] == "function_call")
            .expect("tool call");
        assert_eq!(call["arguments"], "{}");
    }

    #[tokio::test]
    async fn custom_tools_translate_as_functions_taking_their_input() {
        let wire = translate(
            "/v1/responses",
            &json!({"model":"m",
            "tools":[{"type":"namespace","name":"workspace","tools":[
                {"type":"custom","name":"apply_patch","description":"Patch files"}
            ]}],
            "input":[
                {"role":"user","content":"fix it"},
                {"type":"custom_tool_call","call_id":"c1","namespace":"workspace","name":"apply_patch","input":"*** Begin Patch"},
                {"type":"custom_tool_call_output","call_id":"c1","output":"done"}
            ]}),
            Protocol::Messages,
        );
        let tool = &wire["tools"][0];
        assert_eq!(tool["name"], "workspace__apply_patch");
        assert_eq!(
            tool["input_schema"]["properties"]["input"]["type"],
            "string"
        );
        let use_block = &wire["messages"][1]["content"][0];
        assert_eq!(use_block["type"], "tool_use");
        assert_eq!(use_block["name"], tool["name"]);
        assert_eq!(use_block["input"], json!({"input":"*** Begin Patch"}));
        let result = &wire["messages"][2]["content"][0];
        assert_eq!(result["type"], "tool_result");
        assert_eq!(result["tool_use_id"], "c1");
    }

    fn custom_namespaces() -> ToolAliases {
        let translator = Translator::default();
        let decoded = translator
            .decode_http_request(request(
                "/v1/responses",
                &json!({"model":"m","input":"x","tools":[
                    {"type":"custom","name":"apply_patch"},
                    {"type":"namespace","name":"mcp","tools":[{"type":"function","name":"read","parameters":{}}]},
                    {"type":"namespace","name":"functions","tools":[{"type":"function","name":"lookup","parameters":{}}]}
                ]}),
            ))
            .unwrap();
        let mut body = decoded.into_body();
        ToolAliases::translate(&mut body, Protocol::Messages).unwrap()
    }

    #[test]
    fn restored_custom_calls_are_custom_tool_calls_with_raw_input() {
        let namespaces = custom_namespaces();
        let mut block = call("apply_patch", r#"{"input":"line\n"}"#, None);
        namespaces.restore(&mut block);
        let mut flat = call("mcp__read", "{}", None);
        namespaces.restore(&mut flat);
        assert!(matches!(&flat, ContentBlock::ToolCall { name, .. } if name == "read"));
        let mut plain = call("lookup", "{}", None);
        namespaces.restore(&mut plain);
        let response = ModelResponse {
            id: "resp_1".to_owned(),
            model: "m".to_owned(),
            content: vec![block, flat, plain],
            stop_reason: StopReason::ToolUse.into(),
            ..ModelResponse::default()
        };
        let output = complete_output(&response);
        let item = &output["output"][0];
        assert_eq!(item["type"], "custom_tool_call");
        assert_eq!(item["input"], "line\n");
        assert!(item.get("arguments").is_none());
        let item = &output["output"][1];
        assert_eq!(item["type"], "function_call");
        assert_eq!(item["name"], "read");
        assert_eq!(item["namespace"], "mcp");
        assert_eq!(item["encrypted_function_args"], json!([]));
        let item = &output["output"][2];
        assert_eq!(item["name"], "lookup");
        assert_eq!(item["namespace"], "functions");
    }

    #[tokio::test]
    async fn streamed_custom_calls_unwrap_their_input_as_it_streams() {
        let namespaces = std::sync::Arc::new(custom_namespaces());
        let block = call("apply_patch", "", None);
        let mut events = vec![start("r"), StreamEvent::BlockStart { index: 0, block }];
        for piece in [r#"{"inp"#, r#"ut": "a\"b\n"#, r"é\ud83d", r#"\ude00c"}"#] {
            events.push(StreamEvent::BlockDelta {
                index: 0,
                delta: BlockDelta::ToolArguments(piece.to_owned()),
            });
        }
        events.extend([
            StreamEvent::BlockStop { index: 0 },
            stop(StopReason::ToolUse),
        ]);
        let events = namespaces
            .restore_stream(crate::EventStream::from_events(events))
            .into_events()
            .await
            .unwrap();
        let mut accumulator = crate::ResponseAccumulator::new();
        accumulator.extend(events.iter().cloned());
        let response = accumulator.finish();
        let expected = "a\"b\n\u{e9}\u{1f600}c";
        assert!(
            matches!(&response.content[0], ContentBlock::ToolCall { arguments, .. }
            if arguments.is_text() && arguments.as_str() == expected)
        );
        let events = json_frames(&encode_stream(
            ClientContext::new(Protocol::Responses),
            events,
        ));
        let streamed: String = of_type(&events, "response.custom_tool_call_input.delta")
            .iter()
            .filter_map(|event| event["delta"].as_str())
            .collect();
        assert_eq!(streamed, expected);
        assert_eq!(
            of_type(&events, "response.custom_tool_call_input.done")[0]["input"],
            expected
        );
        let done = of_type(&events, "response.output_item.done")[0];
        assert_eq!(done["item"]["type"], "custom_tool_call");
        assert_eq!(done["item"]["input"], expected);
        assert!(done["item"].get("_mpx_custom_input").is_none());
    }

    #[tokio::test]
    async fn retained_history_keeps_reasoning_native_items_and_seals() {
        let translator = Translator::default();
        let decoded = translator
            .decode_http_request(request(
                "/v1/responses",
                &json!({"model":"m","input":[
                    {"role":"user","content":"hi"},
                    {"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"sealed"},
                    {"type":"function_call","id":"fc_1","call_id":"c1","name":"f","arguments":"{}"},
                    {"type":"compaction","id":"cmp_1","encrypted_content":"opaque"}
                ]}),
            ))
            .unwrap();
        let history = crate::retention::retained_history(decoded.body());
        let blocks: Vec<_> = history
            .iter()
            .flat_map(|message| &message.content)
            .collect();
        assert!(blocks.iter().any(|block| matches!(block,
            ContentBlock::Reasoning { seal: Some(seal), extra: Some(extra), .. }
                if seal.value == "sealed" && extra.fields()["id"] == "rs_1")));
        assert!(blocks.iter().any(|block| matches!(block,
            ContentBlock::ToolCall { extra: Some(extra), .. } if extra.fields()["id"] == "fc_1")));
        assert!(blocks.iter().any(|block| matches!(block,
            ContentBlock::Native { json, .. } if json["type"] == "compaction")));
    }

    #[tokio::test]
    async fn foreign_thinking_streams_as_summary_and_seals_round_trip() {
        let events = vec![
            start("r"),
            StreamEvent::BlockStart {
                index: 0,
                block: ContentBlock::Reasoning {
                    text: String::new(),
                    summary: Vec::new(),
                    seal: None,
                    redacted: false,
                    extra: None,
                },
            },
            StreamEvent::BlockDelta {
                index: 0,
                delta: BlockDelta::Reasoning("think".to_owned()),
            },
            StreamEvent::BlockDelta {
                index: 0,
                delta: BlockDelta::Seal(ReasoningSeal::new(Protocol::Messages, "sig")),
            },
            StreamEvent::BlockStop { index: 0 },
            stop(StopReason::EndTurn),
        ];
        let events = json_frames(&encode_stream(
            ClientContext::new(Protocol::Responses),
            events,
        ));
        let kinds: Vec<_> = events
            .iter()
            .filter_map(|event| event["type"].as_str())
            .collect();
        for kind in [
            "response.reasoning_summary_part.added",
            "response.reasoning_summary_text.delta",
            "response.reasoning_summary_text.done",
            "response.reasoning_summary_part.done",
        ] {
            assert!(kinds.contains(&kind), "{kind} missing from {kinds:?}");
        }
        assert!(!kinds.contains(&"response.reasoning_text.delta"));
        let item = &of_type(&events, "response.output_item.done")[0]["item"];
        assert_eq!(item["summary"][0]["text"], "think");
        let sealed = item["encrypted_content"].as_str().unwrap();
        assert!(sealed.starts_with("mpx-seal1:"));

        // The client's next request gives Claude its signed thinking back.
        let wire = translate(
            "/v1/responses",
            &json!({"model":"m","input":[
                {"role":"user","content":"hi"},
                {"type":"reasoning","id":"rs_x","summary":[{"type":"summary_text","text":"think"}],"encrypted_content":sealed},
                {"role":"assistant","content":"answer"},
                {"role":"user","content":"more"}
            ]}),
            Protocol::Messages,
        );
        let thinking = &wire["messages"][1]["content"][0];
        assert_eq!(thinking["type"], "thinking");
        assert_eq!(thinking["thinking"], "think");
        assert_eq!(thinking["signature"], "sig");

        let native = json!({"type":"reasoning","id":"rs_native","summary":[],"encrypted_content":"native-seal"});
        let wire = translate(
            "/v1/responses",
            &json!({"model":"m","input":[
                {"role":"user","content":"hi"},
                item,
                native,
                {"role":"assistant","content":"answer"},
                {"role":"user","content":"more"}
            ]}),
            Protocol::Responses,
        );
        let reasoning: Vec<_> = wire["input"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|item| item["type"] == "reasoning")
            .collect();
        assert_eq!(reasoning, vec![&native]);
    }

    #[test]
    fn zero_argument_calls_finish_with_an_empty_object() {
        let events = vec![
            start("r"),
            StreamEvent::BlockStart {
                index: 0,
                block: call("now", "", None),
            },
            StreamEvent::BlockStop { index: 0 },
            stop(StopReason::ToolUse),
        ];
        let events = json_frames(&encode_stream(
            ClientContext::new(Protocol::Responses),
            events,
        ));
        assert_eq!(
            of_type(&events, "response.function_call_arguments.done")[0]["arguments"],
            "{}"
        );
        assert_eq!(
            of_type(&events, "response.output_item.done")[0]["item"]["arguments"],
            "{}"
        );
    }

    #[tokio::test]
    async fn only_sealed_reasoning_is_replayed_to_a_responses_api() {
        let wire = translate(
            "/v1/messages",
            &json!({"model":"m","max_tokens":10,"messages":[
                {"role":"user","content":"hi"},
                {"role":"assistant","content":[
                    {"type":"thinking","thinking":"hmm","signature":"sig"},
                    {"type":"text","text":"answer"}
                ]},
                {"role":"user","content":"more"}
            ]}),
            Protocol::Responses,
        );
        assert!(
            wire["input"]
                .as_array()
                .unwrap()
                .iter()
                .all(|item| item["type"] != "reasoning")
        );
        let translator = Translator::default();
        let decoded = translator
            .decode_http_request(request(
                "/v1/responses",
                &json!({"model":"m","input":[
                    {"type":"reasoning","id":"rs_1","summary":[],"content":[{"type":"reasoning_text","text":"raw"}],"encrypted_content":"enc"},
                    {"role":"user","content":"x"}
                ]}),
            ))
            .unwrap();
        let mut body = decoded.into_body();
        body.messages[0].content.push(ContentBlock::Reasoning {
            text: "unsealed".to_owned(),
            summary: Vec::new(),
            seal: None,
            redacted: false,
            extra: None,
        });
        let encoded = ResponsesAdapterRef::default()
            .encode_request(&body, None, &AdapterContext::default())
            .unwrap();
        let wire: Value = serde_json::from_str(encoded.body().get()).unwrap();
        let reasoning: Vec<_> = wire["input"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|item| item["type"] == "reasoning")
            .collect();
        assert_eq!(reasoning.len(), 1);
        assert_eq!(reasoning[0]["id"], "rs_1");
        assert_eq!(reasoning[0]["encrypted_content"], "enc");
        assert!(reasoning[0].get("content").is_none());
    }

    use super::super::adapter::ResponsesAdapter as ResponsesAdapterRef;

    #[test]
    fn text_parts_carry_logprobs_and_searches_use_ws_ids() {
        let events = vec![
            start("r"),
            StreamEvent::BlockStart {
                index: 0,
                block: ContentBlock::text(""),
            },
            StreamEvent::BlockDelta {
                index: 0,
                delta: BlockDelta::Text("hi".to_owned()),
            },
            StreamEvent::BlockStop { index: 0 },
            stop(StopReason::EndTurn),
        ];
        let events = json_frames(&encode_stream(
            ClientContext::new(Protocol::Responses),
            events,
        ));
        assert_eq!(
            of_type(&events, "response.content_part.added")[0]["part"]["logprobs"],
            json!([])
        );
        assert_eq!(
            of_type(&events, "response.output_text.delta")[0]["logprobs"],
            json!([])
        );
        assert_eq!(
            of_type(&events, "response.output_text.done")[0]["logprobs"],
            json!([])
        );
        let part = &of_type(&events, "response.content_part.done")[0]["part"];
        assert_eq!(part["annotations"], json!([]));
        assert_eq!(part["logprobs"], json!([]));

        let response = ModelResponse {
            id: "r".to_owned(),
            content: vec![
                ContentBlock::WebSearchResult {
                    query: Some("q".to_owned()),
                    results: Vec::new(),
                    extra: None,
                },
                ContentBlock::text("found"),
            ],
            ..ModelResponse::default()
        };
        let output = complete_output(&response);
        assert!(
            output["output"][0]["id"]
                .as_str()
                .unwrap()
                .starts_with("ws_")
        );
        assert_eq!(output["output"][1]["content"][0]["logprobs"], json!([]));
        assert_eq!(output["output"][1]["content"][0]["annotations"], json!([]));
    }

    #[test]
    fn server_tool_calls_are_not_function_calls() {
        let server = Extra::from_fields(
            Protocol::Messages,
            std::iter::once(("type".to_owned(), json!("server_tool_use"))),
        );
        let response = ModelResponse {
            id: "r".to_owned(),
            content: vec![
                call("web_search", r#"{"query":"q"}"#, Some(server.clone())),
                ContentBlock::WebSearchResult {
                    query: Some("q".to_owned()),
                    results: Vec::new(),
                    extra: None,
                },
            ],
            ..ModelResponse::default()
        };
        let output = complete_output(&response);
        let kinds: Vec<_> = output["output"]
            .as_array()
            .unwrap()
            .iter()
            .map(|item| item["type"].clone())
            .collect();
        assert_eq!(kinds, [json!("web_search_call")]);
        let events = json_frames(&encode_stream(
            ClientContext::new(Protocol::Responses),
            vec![
                start("r"),
                StreamEvent::BlockStart {
                    index: 0,
                    block: call("web_search", "", Some(server)),
                },
                StreamEvent::BlockDelta {
                    index: 0,
                    delta: BlockDelta::ToolArguments("{}".to_owned()),
                },
                StreamEvent::BlockStop { index: 0 },
                stop(StopReason::EndTurn),
            ],
        ));
        assert_eq!(of_type(&events, "response.output_item.added").len(), 0);
    }

    #[test]
    fn usage_reports_prompt_totals_and_details() {
        let usage = Usage {
            input_tokens: Some(10),
            output_tokens: Some(7),
            cached_input_tokens: Some(5),
            cache_writes: vec![crate::CacheWrite::new(3, None)],
            reasoning_tokens: Some(2),
            extra: None,
        };
        let value = super::super::adapter::encode_usage(&usage);
        assert_eq!(value["input_tokens"], 18);
        assert_eq!(value["total_tokens"], 25);
        assert_eq!(value["input_tokens_details"]["cached_tokens"], 5);
        assert_eq!(value["input_tokens_details"]["cache_write_tokens"], 3);
        assert_eq!(value["output_tokens_details"]["reasoning_tokens"], 2);
        let decoded = super::super::adapter::decode_usage(serde_json::from_value(value).unwrap());
        assert_eq!(decoded.input_tokens, usage.input_tokens);
        assert_eq!(decoded.cache_writes, usage.cache_writes);
    }

    #[test]
    fn responses_cache_writes_round_trip_by_lifetime() {
        let wire = json!({
            "input_tokens": 12000, "output_tokens": 5, "total_tokens": 12005,
            "input_tokens_details": {
                "cached_tokens": 4000,
                "cache_write_tokens": 7000,
                "cache_write_tokens_details": {"ttl_30m_tokens": 3000, "ttl_12h_tokens": 4000}
            }
        });
        let usage =
            super::super::adapter::decode_usage(serde_json::from_value(wire.clone()).unwrap());
        assert_eq!(usage.input_tokens, Some(1000));
        assert_eq!(usage.cached_input_tokens, Some(4000));
        assert_eq!(
            usage.cache_writes,
            [
                crate::CacheWrite::new(3000, Some(1800)),
                crate::CacheWrite::new(4000, Some(43200)),
            ]
        );
        assert_eq!(super::super::adapter::encode_usage(&usage), wire);
    }

    #[test]
    fn keepalives_are_in_progress_events() {
        let frames = encode_stream(
            ClientContext::new(Protocol::Responses),
            vec![
                StreamEvent::Ping,
                start("r"),
                StreamEvent::Ping,
                stop(StopReason::EndTurn),
            ],
        );
        assert_eq!(frames[0].event, crate::sse::COMMENT_EVENT);
        let events = json_frames(&frames);
        let progress = of_type(&events, "response.in_progress");
        assert_eq!(progress.len(), 2);
        assert_eq!(progress[1]["sequence_number"], 2);
        let numbers: Vec<_> = events
            .iter()
            .map(|event| event["sequence_number"].as_u64().unwrap())
            .collect();
        assert!(numbers.windows(2).all(|pair| pair[0] + 1 == pair[1]));
    }

    #[tokio::test]
    async fn errors_use_openai_types_and_codes() {
        let adapter = ResponsesAdapterRef::default();
        for (kind, status, kind_name, code) in [
            (
                ApiErrorKind::ContextLengthExceeded,
                400,
                "invalid_request_error",
                "context_length_exceeded",
            ),
            (
                ApiErrorKind::Overloaded,
                503,
                "server_error",
                "server_is_overloaded",
            ),
            (
                ApiErrorKind::RateLimit,
                429,
                "rate_limit_error",
                "rate_limit_exceeded",
            ),
            (ApiErrorKind::Upstream, 502, "server_error", "server_error"),
        ] {
            let response = adapter.encode_error(&ApiError::new(kind, "x"));
            assert_eq!(response.status().as_u16(), status);
            let value: Value = serde_json::from_str(response.body().get()).unwrap();
            assert_eq!(value["error"]["type"], kind_name);
            assert_eq!(value["error"]["code"], code);
        }
        let parts = http::Response::builder()
            .status(400)
            .body(())
            .unwrap()
            .into_parts()
            .0;
        let error = adapter.decode_error(
            &parts,
            serde_json::from_str(r#"{"error":{"message":"This model's maximum context length is 8192 tokens","type":"invalid_request_error"}}"#).unwrap(),
        );
        assert_eq!(error.kind, ApiErrorKind::ContextLengthExceeded);
        let events = json_frames(&encode_stream(
            ClientContext::new(Protocol::Responses),
            vec![
                start("r"),
                StreamEvent::Error {
                    error: ApiError::new(ApiErrorKind::ContextLengthExceeded, "too long"),
                },
            ],
        ));
        let failed = of_type(&events, "response.failed")[0];
        assert_eq!(
            failed["response"]["error"]["code"],
            "context_length_exceeded"
        );
        let mut decoder = ResponsesStreamDecoder::new();
        let failure = decoder
            .decode(
                SseEvent {
                    data: json!({"type":"response.failed","response":{"error":{"code":"context_length_exceeded","message":"m"}}}).to_string(),
                    ..SseEvent::default()
                },
                &AdapterContext::default(),
            )
            .unwrap();
        assert!(matches!(&failure[..], [StreamEvent::Error { error }]
            if error.kind == ApiErrorKind::ContextLengthExceeded));
    }

    #[test]
    fn assistant_messages_say_their_phase() {
        let response = ModelResponse {
            id: "r".to_owned(),
            content: vec![ContentBlock::text("looking"), call("f", "{}", None)],
            stop_reason: StopReason::ToolUse.into(),
            ..ModelResponse::default()
        };
        assert_eq!(
            complete_output(&response)["output"][0]["phase"],
            "commentary"
        );
        let response = ModelResponse {
            id: "r".to_owned(),
            content: vec![ContentBlock::text("answer")],
            ..ModelResponse::default()
        };
        assert_eq!(
            complete_output(&response)["output"][0]["phase"],
            "final_answer"
        );

        let events = json_frames(&encode_stream(
            ClientContext::new(Protocol::Responses),
            vec![
                start("r"),
                StreamEvent::BlockStart {
                    index: 0,
                    block: ContentBlock::text("looking"),
                },
                StreamEvent::BlockStop { index: 0 },
                StreamEvent::BlockStart {
                    index: 1,
                    block: call("f", "{}", None),
                },
                StreamEvent::BlockStop { index: 1 },
                StreamEvent::BlockStart {
                    index: 2,
                    block: ContentBlock::text("done"),
                },
                StreamEvent::BlockStop { index: 2 },
                stop(StopReason::EndTurn),
            ],
        ));
        let done = of_type(&events, "response.output_item.done");
        assert_eq!(done[0]["item"]["phase"], "commentary");
        assert_eq!(done[2]["item"]["phase"], "final_answer");
        let first_done = events
            .iter()
            .position(|event| event["type"] == "response.output_item.done")
            .unwrap();
        let call_added = events
            .iter()
            .position(|event| {
                event["type"] == "response.output_item.added"
                    && event["item"]["type"] == "function_call"
            })
            .unwrap();
        assert!(first_done < call_added);
        let output = &of_type(&events, "response.completed")[0]["response"]["output"];
        assert_eq!(output[0]["phase"], "commentary");
        assert_eq!(output[2]["phase"], "final_answer");
        let numbers: Vec<_> = events
            .iter()
            .map(|event| event["sequence_number"].as_u64().unwrap())
            .collect();
        assert!(numbers.windows(2).all(|pair| pair[0] + 1 == pair[1]));
    }

    #[tokio::test]
    async fn input_phase_is_preserved() {
        let wire = translate(
            "/v1/responses",
            &json!({"model":"m","input":[
                {"role":"user","content":"hi"},
                {"type":"message","role":"assistant","phase":"commentary","content":[{"type":"output_text","text":"working"}]}
            ]}),
            Protocol::Responses,
        );
        assert_eq!(wire["input"][1]["phase"], "commentary");
    }

    #[tokio::test]
    async fn translated_requests_keep_nothing_upstream_and_ask_for_sealed_reasoning() {
        let wire = translate(
            "/v1/chat/completions",
            &json!({"model":"m","reasoning_effort":"high","messages":[{"role":"user","content":"hi"}]}),
            Protocol::Responses,
        );
        assert_eq!(wire["store"], false);
        assert_eq!(wire["include"], json!(["reasoning.encrypted_content"]));
        let native = translate(
            "/v1/responses",
            &json!({"model":"m","input":"hi","reasoning":{"effort":"high"}}),
            Protocol::Responses,
        );
        assert!(native.get("store").is_none());
        assert!(native.get("include").is_none());
    }

    #[test]
    fn anthropic_marks_do_not_disable_responses_implicit_caching() {
        let sol = "gpt-6.2-sol";
        let synthetic_variant = format!("openai/{sol}-fixture");
        for model in [sol, synthetic_variant.as_str()] {
            let translated = |transcript| {
                translate(
                    "/v1/messages",
                    &json!({
                        "model":model,"max_tokens":64,
                        "system":[
                            {"type":"text","text":"First system block"},
                            {"type":"text","text":"Stable policy","cache_control":{"type":"ephemeral"}},
                            {"type":"text","text":"Extra instructions"}
                        ],
                        "messages":[{"role":"user","content":transcript}]
                    }),
                    Protocol::Responses,
                )
            };
            let first = translated("First transcript");
            let second = translated("Second transcript");
            assert!(first.get("prompt_cache_options").is_none());
            let policy = "First system block\nStable policy\nExtra instructions";
            assert_eq!(first["instructions"], policy);
            assert_eq!(first["instructions"], second["instructions"]);
            assert_eq!(first["input"][0]["content"][0]["text"], "First transcript");
        }

        let native = translate(
            "/v1/responses",
            &json!({"model":"gpt-6.2-sol","instructions":"Per-request instructions",
                "input":"Transcript","previous_response_id":"resp_earlier"}),
            Protocol::Responses,
        );
        assert_eq!(native["instructions"], "Per-request instructions");
        assert_eq!(
            native["input"],
            json!([{"type":"message","role":"user","content":[
                {"type":"input_text","text":"Transcript"}
            ]}])
        );
    }

    #[test]
    fn responses_relay_preserves_instruction_roles_and_prompt_prefix() {
        let translator = Translator::default();
        let upstream = UpstreamScope {
            protocol: Protocol::Responses,
            base_uri: "https://relay.example".parse().unwrap(),
            account_id: None,
        };
        let policy = "Stable policy. ".repeat(9000);
        let encode = |steer| {
            let decoded = translator.decode_http_request(request("/v1/messages", &json!({
                "model": "gpt-6.2-sol", "max_tokens": 64,
                "system": [{"type":"text","text":policy,"cache_control":{"type":"ephemeral"}}],
                "messages": [
                    {"role":"user", "content":"Initial request"},
                    {"role":"system", "content":"Workspace instructions"},
                    {"role":"developer", "content":"Formatting instructions"},
                    {"role":"user", "content":steer},
                ],
            }))).unwrap();
            let encoded = translator
                .encode_http_request_for_upstream(&decoded, &upstream)
                .unwrap();
            (
                serde_json::from_slice::<Value>(encoded.wire.body()).unwrap(),
                encoded.reply.diagnostics().entries(),
            )
        };
        let (first, diagnostics) = encode("First task");
        let (second, _) = encode("Updated task");
        assert_eq!(first["instructions"], policy);
        assert!(first.get("prompt_cache_options").is_none());
        let input = first["input"].as_array().unwrap();
        assert_eq!(input.len(), 4);
        assert_eq!(input[..3], second["input"].as_array().unwrap()[..3]);
        for (item, (role, text)) in input.iter().zip([
            ("user", "Initial request"),
            ("system", "Workspace instructions"),
            ("developer", "Formatting instructions"),
            ("user", "First task"),
        ]) {
            assert_eq!(
                item,
                &json!({"type":"message", "role":role,
                "content":[{"type":"input_text", "text":text}]})
            );
        }
        assert!(diagnostics.iter().any(|diagnostic| diagnostic.path
            == "prompt_cache.breakpoints[0]"
            && diagnostic.kind == crate::DiagnosticKind::Dropped));
    }

    #[test]
    fn messages_thinking_modes_already_translated_to_responses_are_not_losses() {
        let translator = Translator::builder()
            .loss_policy(LossPolicy::Reject)
            .build();
        for (thinking, output_config, expected) in [
            (
                json!({"type":"adaptive", "display":"summarized"}),
                json!({"effort":"medium"}),
                json!({"effort":"medium", "summary":"auto"}),
            ),
            (
                json!({"type":"disabled"}),
                json!(null),
                json!({"effort":"none"}),
            ),
        ] {
            let decoded = translator.decode_http_request(request("/v1/messages", &json!({
                "model":"m", "max_tokens":64, "thinking":thinking, "output_config":output_config,
                "messages":[{"role":"user", "content":"hi"}],
            }))).unwrap();
            let encoded = translator
                .encode_http_request(&decoded, Protocol::Responses)
                .unwrap();
            let wire: Value = serde_json::from_slice(encoded.wire.body()).unwrap();
            assert_eq!(wire["reasoning"], expected);
            assert!(encoded.reply.diagnostics().is_empty());
        }

        let decoded = translator.decode_http_request(request("/v1/messages", &json!({
            "model":"m", "max_tokens":64, "thinking":{"type":"adaptive", "vendor_control":true},
            "messages":[{"role":"user", "content":"hi"}],
        }))).unwrap();
        assert!(matches!(
            translator.encode_http_request(&decoded, Protocol::Responses),
            Err(Error::LossPolicy { message }) if message.starts_with("reasoning:")
        ));
    }

    #[tokio::test]
    async fn translated_reasoning_is_summarized_unless_hidden() {
        let wire = translate(
            "/v1/chat/completions",
            &json!({"model":"m","reasoning_effort":"high","messages":[{"role":"user","content":"hi"}]}),
            Protocol::Responses,
        );
        assert_eq!(wire["reasoning"], json!({"effort":"high","summary":"auto"}));
        let off = translate(
            "/v1/chat/completions",
            &json!({"model":"m","reasoning_effort":"none","messages":[{"role":"user","content":"hi"}]}),
            Protocol::Responses,
        );
        assert!(off["reasoning"].get("summary").is_none());
        let gemini = translate(
            "/v1/chat/completions",
            &json!({"model":"gemini-3-pro-preview","reasoning_effort":"high","messages":[{"role":"user","content":"hi"}]}),
            Protocol::GenerateContent,
        );
        assert_eq!(
            gemini["generationConfig"]["thinkingConfig"]["includeThoughts"],
            true
        );
    }

    #[tokio::test]
    async fn compaction_items_return_to_their_origin_unchanged() {
        let item = json!({"type":"compaction","id":"cmp_1","encrypted_content":"opaque"});
        let wire = translate(
            "/v1/responses",
            &json!({"model":"m","input":[item, {"role":"user","content":"next"}]}),
            Protocol::Responses,
        );
        assert_eq!(wire["input"][0], item);
    }

    #[tokio::test]
    async fn tool_search_allowed_tools_and_additional_tools_translate() {
        let wire = translate(
            "/v1/responses",
            &json!({"model":"m",
            "tools":[
                {"type":"tool_search","execution":"client","description":"find tools","parameters":{"type":"object","properties":{"query":{"type":"string"}}}},
                {"type":"function","name":"blocked","parameters":{}}
            ],
            "tool_choice":{"type":"allowed_tools","mode":"required","tools":[
                {"type":"function","name":"tool_search"},
                {"type":"function","name":"lifted"},
                {"type":"function","name":"found"},
                {"type":"function","name":"sleep","namespace":"clock"}
            ]},
            "input":[
                {"type":"additional_tools","tools":[
                    {"type":"function","name":"lifted","parameters":{}},
                    {"type":"namespace","name":"clock","tools":[{"type":"function","name":"sleep","parameters":{}}]}
                ]},
                {"role":"user","content":"hi"},
                {"type":"tool_search_call","call_id":"s1","execution":"client","arguments":{"query":"x"}},
                {"type":"tool_search_output","call_id":"s1","execution":"client","tools":[{"type":"function","name":"found","parameters":{}}]},
                {"type":"function_call","call_id":"s2","name":"sleep","namespace":"clock","arguments":"{}"},
                {"type":"function_call_output","call_id":"s2","output":"done"}
            ]}),
            Protocol::ChatCompletions,
        );
        let mut names: Vec<_> = wire["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|tool| tool["function"]["name"].as_str().unwrap().to_owned())
            .collect();
        names.sort();
        assert_eq!(names, ["clock__sleep", "found", "lifted", "tool_search"]);
        assert_eq!(wire["tool_choice"], "required");
        let messages = wire["messages"].as_array().unwrap();
        let search = messages
            .iter()
            .find(|message| message["role"] == "assistant")
            .unwrap();
        assert_eq!(search["tool_calls"][0]["function"]["name"], "tool_search");
        assert!(
            messages
                .iter()
                .any(|message| message["tool_calls"][0]["function"]["name"] == "clock__sleep")
        );
        let output = messages
            .iter()
            .find(|message| message["role"] == "tool")
            .unwrap();
        assert!(output["content"].as_str().unwrap().contains("found"));
    }

    #[test]
    fn restored_tool_search_calls_are_client_searches() {
        let translator = Translator::default();
        let decoded = translator
            .decode_http_request(request(
                "/v1/responses",
                &json!({"model":"m","input":"x","tools":[{"type":"tool_search","execution":"client"}]}),
            ))
            .unwrap();
        let mut body = decoded.into_body();
        let namespaces = ToolAliases::translate(&mut body, Protocol::Messages).unwrap();
        let mut block = call("tool_search", r#"{"query":"files"}"#, None);
        namespaces.restore(&mut block);
        let response = ModelResponse {
            id: "r".to_owned(),
            content: vec![block],
            stop_reason: StopReason::ToolUse.into(),
            ..ModelResponse::default()
        };
        let item = &complete_output(&response)["output"][0];
        assert_eq!(item["type"], "tool_search_call");
        assert_eq!(item["execution"], "client");
        assert_eq!(item["arguments"], json!({"query":"files"}));
        assert!(item["id"].as_str().unwrap().starts_with("tsc"));
    }

    fn decode_frames(frames: &[Value]) -> Vec<StreamEvent> {
        let cx = AdapterContext::default();
        let mut decoder = ResponsesStreamDecoder::new();
        frames
            .iter()
            .flat_map(|frame| {
                decoder
                    .decode(
                        SseEvent {
                            data: frame.to_string(),
                            ..SseEvent::default()
                        },
                        &cx,
                    )
                    .unwrap()
            })
            .collect()
    }

    #[test]
    fn done_arguments_replace_diverging_deltas() {
        let events = decode_frames(&[
            json!({"type":"response.created","response":{"id":"r","model":"m"}}),
            json!({"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","id":"fc_1","call_id":"c","name":"f","arguments":""}}),
            json!({"type":"response.function_call_arguments.delta","output_index":0,"delta":"{\"a\":"}),
            json!({"type":"response.function_call_arguments.delta","output_index":0,"delta":"1}"}),
            json!({"type":"response.function_call_arguments.done","output_index":0,"arguments":"{\"a\":12}"}),
            json!({"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","id":"fc_1","call_id":"c","name":"f","arguments":"{\"a\":12}"}}),
            json!({"type":"response.completed","response":{"id":"r","model":"m"}}),
            json!({"type":"codex.rate_limits","rate_limits":{}}),
        ]);
        let arguments: String = events
            .iter()
            .filter_map(|event| match event {
                StreamEvent::BlockDelta {
                    delta: BlockDelta::ToolArguments(text),
                    ..
                } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(arguments, r#"{"a":12}"#);
    }

    #[test]
    fn codex_events_are_not_relayed_to_typed_clients() {
        let events = decode_frames(&[
            json!({"type":"response.created","response":{"id":"r","model":"m"}}),
            json!({"type":"codex.rate_limits","rate_limits":{"primary":{}}}),
            json!({"type":"keepalive"}),
        ]);
        assert_eq!(events.len(), 1);
    }

    #[test]
    fn messages_round_trip_through_retained_turns_without_internal_fields() {
        let mut messages = vec![Message {
            role: Role::Assistant.into(),
            content: vec![ContentBlock::Text {
                text: "x".to_owned(),
                extra: Some(Extra::from_fields(
                    Protocol::Responses,
                    [
                        ("_mpx_message_part".to_owned(), json!({"id":"m","index":0})),
                        ("phase".to_owned(), json!("final_answer")),
                    ],
                )),
            }],
            extra: None,
        }];
        let request = crate::ModelRequest {
            messages: std::mem::take(&mut messages),
            ..crate::ModelRequest::default()
        };
        let history = crate::retention::retained_history(&request);
        let ContentBlock::Text {
            extra: Some(extra), ..
        } = &history[0].content[0]
        else {
            panic!("text kept");
        };
        assert!(!extra.fields().contains_key("_mpx_message_part"));
        assert!(extra.fields().contains_key("phase"));
        let _ = Endpoint::from(Protocol::Responses);
    }

    fn encode_reasoning_for(
        reasoning: crate::ReasoningParams,
        client: Protocol,
    ) -> (Value, Vec<crate::Diagnostic>) {
        let request = crate::ModelRequest::builder()
            .model("m")
            .messages(vec![Message::text(Role::User, "hi")])
            .reasoning(reasoning)
            .build();
        let cx = AdapterContext::default();
        let encoded = super::super::ResponsesAdapter::default()
            .encode_request(&request, Some(&ClientContext::new(client)), &cx)
            .expect("request encodes");
        let wire: Value = serde_json::from_str(encoded.body().get()).expect("JSON body");
        (wire["reasoning"].clone(), cx.diagnostics.entries())
    }

    #[test]
    fn translated_reasoning_effort_is_normalized() {
        let (reasoning, _) = encode_reasoning_for(
            crate::ReasoningParams::builder()
                .effort(crate::ReasoningEffort::Max)
                .build(),
            Protocol::ChatCompletions,
        );
        assert_eq!(reasoning["effort"], "xhigh");
        let (reasoning, _) = encode_reasoning_for(
            crate::ReasoningParams::builder()
                .effort(crate::ReasoningEffort::Off)
                .build(),
            Protocol::Messages,
        );
        assert_eq!(reasoning["effort"], "none");
        let request = Translator::default()
            .decode_http_request(request(
                "/v1/responses",
                &json!({"model":"m", "input":"hi", "reasoning":{"effort":"bogus"}}),
            ))
            .expect("provider request");
        let (reasoning, diagnostics) =
            encode_reasoning_for(request.into_body().reasoning.unwrap(), Protocol::Messages);
        assert!(reasoning.get("effort").is_none());
        assert!(
            diagnostics
                .iter()
                .any(|diagnostic| diagnostic.path == "reasoning.effort")
        );
        // A Responses client's own value is forwarded as written.
        let (reasoning, _) = encode_reasoning_for(
            crate::ReasoningParams::builder()
                .effort(crate::ReasoningEffort::Max)
                .build(),
            Protocol::Responses,
        );
        assert_eq!(reasoning["effort"], "max");
    }
}

#[test]
fn responses_socket_answers_interrupts() {
    let socket = ResponsesSocket::new(1024);
    assert!(
        socket
            .interrupt(br#"{"type":"response.create"}"#, None)
            .is_none()
    );
    let frames = socket
        .interrupt(
            br#"{"type":"response.interrupt","response_id":"resp_1"}"#,
            Some("resp_1"),
        )
        .unwrap();
    let frames: Vec<Value> = frames
        .iter()
        .map(|frame| serde_json::from_slice(frame).unwrap())
        .collect();
    assert_eq!(frames[0]["type"], "response.interrupt.accepted");
    assert_eq!(frames[1]["type"], "response.incomplete");
    assert_eq!(
        frames[1]["response"]["incomplete_details"]["reason"],
        "interrupted"
    );
    let failed = socket
        .interrupt(
            br#"{"type":"response.interrupt","response_id":"resp_2"}"#,
            Some("resp_1"),
        )
        .unwrap();
    let failed: Value = serde_json::from_slice(&failed[0]).unwrap();
    assert_eq!(failed["type"], "response.interrupt.failed");
}
