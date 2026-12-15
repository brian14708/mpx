use rstest::rstest;
use serde_json::{Value, json};

use crate::codec_test_support::{frames, json_body, json_frames, reply_json, sse_body};
use crate::openai_responses::ToolAliases;
use crate::openai_responses::stream::{ResponsesStreamDecoder, ResponsesStreamEncoder};
use crate::test_support::{
    decode_request_json, encode_request_json, strict_transcoder, translate, wire_json,
};
use crate::{
    ClientContext, Codec, CodecContext, Endpoint, Error, EventStream, ModelResponseBody,
    RequestExt as _, SseEvent, StreamDecoder, Transcoder, UpstreamScope,
};
use mpx_model::{
    ApiError, ApiErrorKind, Block, BlockDelta, Extensions, Message, ModelResponse, Protocol,
    ReasoningSeal, Role, StopReason, StreamEvent, Tool, ToolArguments, ToolCallId, Usage,
};

#[test]
fn responses_ignores_effort_suggestions_in_upstream_errors() {
    let transcoder = Transcoder::default();
    let input = json!({"model":"gpt-5.6-sol","reasoning":{"effort":"high"},
        "prompt_cache_options":{"mode":"explicit"},
        "input":[{"role":"user","content":[
            {"type":"input_text","text":"prefix","prompt_cache_breakpoint":{"mode":"explicit"}},
            {"type":"input_text","text":"suffix"}]}]});
    let upstream = UpstreamScope {
        protocol: Protocol::Responses,
        base_uri: "https://api.openai.com".parse().unwrap(),
        account_id: None,
    };
    let decode = || {
        let mut raw = crate::test_support::request("/v1/responses", &input);
        raw.context_mut()
            .set_source_prompt_cache_scope(upstream.clone());
        let mut decoded = transcoder.decode_json_request(raw).unwrap();
        "target-model".clone_into(&mut decoded.body_mut().model);
        let mut profile =
            mpx_model::capability::ModelCapabilities::for_protocol(Protocol::Responses);
        profile.reasoning_efforts = [mpx_model::ReasoningEffort::Medium].into();
        decoded.context_mut().set_model_capabilities(profile);
        decoded
    };
    let retried = decode();
    let attempt = transcoder
        .encode_request_for_upstream(&retried, &upstream)
        .unwrap();
    let original = wire_json(&attempt);
    assert_eq!(original["reasoning"]["effort"], "medium");
    assert_eq!(original["prompt_cache_options"]["mode"], "explicit");
    let error = json!({"error":{
        "type":"invalid_request_error",
        "param":"reasoning.effort",
        "message":"Unsupported value: 'medium' is not supported with the selected model. Supported values are: 'low'."
    }});
    let response = attempt
        .reply
        .decode_reply(
            http::Response::builder()
                .status(http::StatusCode::BAD_REQUEST)
                .body(json_body(&error))
                .unwrap(),
        )
        .unwrap();
    assert!(matches!(response.body(), ModelResponseBody::Error(_)));
    assert!(!transcoder.prepare_cache_retry(&retried, response.extensions()));
    for unchanged in [retried, decode()] {
        assert_eq!(
            wire_json(
                &transcoder
                    .encode_request_for_upstream(&unchanged, &upstream)
                    .unwrap()
            ),
            original
        );
    }

    let mut stale = decode();
    stale.body_mut().messages[0].content[0] = Block::text("caller changed this prefix");
    assert!(
        transcoder
            .encode_request_for_upstream(&stale, &upstream)
            .unwrap_err()
            .to_string()
            .contains("stale")
    );
}

#[rstest]
fn responses_preserves_storage_preference_with_or_without_continuation(
    #[values(None, Some("resp_previous"))] previous_response_id: Option<&str>,
    #[values(false, true)] store: bool,
) {
    let mut input = json!({"model":"gpt-5.6-sol", "input":"hello", "store":store});
    if let Some(id) = previous_response_id {
        input["previous_response_id"] = json!(id);
    }
    let wire = translate("/v1/responses", &input, Protocol::Responses);
    assert_eq!(wire["store"], store);
    assert_eq!(wire["previous_response_id"].as_str(), previous_response_id);
}

#[test]
fn responses_accepts_string_and_array_message_content() {
    let transcoder = Transcoder::default();
    let decoded = decode_request_json(
        &transcoder,
        "/v1/responses",
        &json!({
            "model":"gpt-5.6-sol",
            "input":[
                {"role":"developer","content":"Be concise"},
                {"role":"user","content":"First question"},
                {"role":"user","content":[{"type":"input_text","text":"Second question"}]}
            ]
        }),
    );
    let wire = encode_request_json(&transcoder, &decoded, Protocol::Responses);
    assert!(wire.get("instructions").is_none());
    assert_eq!(
        decoded.body().messages,
        [
            Message::text(
                mpx_model::EnumToken::with_text(Role::System, "developer"),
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
    let transcoder = Transcoder::default();
    let decoded = decode_request_json(
        &transcoder,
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
    );

    let [native, user] = decoded.body().messages.as_slice() else {
        panic!("expected two input messages");
    };
    assert_eq!(
        native.role,
        mpx_model::EnumToken::with_text(Role::System, "developer")
    );
    assert_eq!(user.role.value(), Some(&Role::User));
    let [Block::Native(mpx_model::NativeBlock { protocol, json, .. })] = native.content.as_slice()
    else {
        panic!("expected one native block");
    };
    assert_eq!(*protocol, Protocol::Responses);
    assert_eq!(json["type"], "future_item");
    assert_eq!(json["role"], "developer");
}

#[test]
fn agent_messages_preserve_message_boundaries_while_output_items_merge() {
    let transcoder = Transcoder::default();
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
    let decoded = decode_request_json(
        &transcoder,
        "/v1/responses",
        &json!({"model":"gpt-5.6-sol", "input":input}),
    );
    let messages = &decoded.body().messages;
    assert_eq!(messages.len(), 4);
    assert_eq!(messages[0].content, [Block::text("before")]);
    assert_eq!(messages[1].role.value(), Some(&Role::User));
    assert!(
        matches!(&messages[1].content[..], [Block::Native(mpx_model::NativeBlock { fallback, .. })] if fallback == &[Block::text("task")])
    );
    assert_eq!(messages[2].role.value(), Some(&Role::User));
    assert!(matches!(
        &messages[2].content[..],
        [Block::Native(mpx_model::NativeBlock { fallback, .. })] if fallback.is_empty()
    ));
    assert!(matches!(
        &messages[3].content[..],
        [Block::Text(text), Block::ToolCall(call)]
            if text.text() == "after" && call.name.local == "lookup"
    ));

    let wire = encode_request_json(&transcoder, &decoded, Protocol::Responses);
    assert_eq!(wire["input"], input);
}

#[test]
fn chat_translation_uses_agent_message_fallback_and_skips_unknown_items() {
    let task = "Message Type: NEW_TASK\nPayload:\nReview the patch.";
    let body = json!({"model":"test", "input":[
        {"role":"user", "content":"Earlier prompt"},
        {"role":"assistant", "content":"Earlier reply"},
        {"type":"unrecognized_item", "id":"opaque_1"},
        {"type":"agent_message", "id":"amsg_1", "author":"/root", "recipient":"/root/worker",
         "content":[{"type":"input_text", "text":task}]}
    ]});
    let wire = translate("/v1/responses", &body, Protocol::ChatCompletions);
    let messages = wire["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 3);
    assert_eq!(messages[2]["role"], "user");
    assert_eq!(messages[2]["content"], task);
}

#[test]
fn wire_extensions_cannot_replace_responses_grouping_or_message_placement() {
    let transcoder = strict_transcoder();
    let input = json!({
        "model":"client-model", "instructions":"only this call",
        "additional_tools":{"future":true}, "tool_namespaces":{}, "_mpx_future":null,
        "tools":[
            {"type":"function","name":"plain","parameters":{},"tool_namespaces":{"namespace":"future"}},
            {"type":"namespace","name":"group","tools":[
                {"type":"function","name":"lookup","parameters":{},"additional_tools":{"namespace":"future"}}
            ]}
        ],
        "input":[
            {"type":"additional_tools","tools":[{"type":"function","name":"other","parameters":{}}]},
            {"role":"system","content":"history","instructions":{}},
            {"role":"user","content":[
                {"type":"input_image","image_url":"https://example.test/image.png","detail":"future","input_image":{}}
            ]}
        ]
    });
    let mut decoded = decode_request_json(&transcoder, "/v1/responses", &input);
    let stored = serde_json::to_vec(decoded.body()).unwrap();
    *decoded.body_mut() = serde_json::from_slice(&stored).unwrap();
    let req = decoded.body();
    assert_eq!(req.tools[0].namespace(), None);
    assert_eq!(req.tools[1].namespace(), Some("group"));
    assert_eq!(
        req.messages
            .iter()
            .filter(|m| m.is_request_instruction())
            .count(),
        1
    );
    let wire = encode_request_json(&transcoder, &decoded, Protocol::Responses);
    for key in [
        "instructions",
        "additional_tools",
        "tool_namespaces",
        "_mpx_future",
        "tools",
    ] {
        assert_eq!(wire.get(key), input.get(key), "{key}");
    }
    assert_eq!(wire["input"][0], input["input"][0]);
    assert_eq!(wire["input"][1]["instructions"], json!({}));
    assert_eq!(wire["input"][2]["content"], input["input"][2]["content"]);
    assert!(decoded.context().unwrap().diagnostics().is_empty());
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
    let transcoder = Transcoder::default();
    let mut decoded = decode_request_json(
        &transcoder,
        "/v1/responses",
        &json!({
            "model":"m", "instructions":"policy",
            "tools":[{"type":"function", "name":"lookup", "parameters":{}}],
            "input":[leading, {"role":"user", "content":"hello"}, later]
        }),
    );
    let body = decoded.body();
    assert_eq!(body.messages[0].content, [Block::text("policy")]);
    assert_eq!(body.messages[1], Message::text(Role::User, "hello"));
    assert!(
        matches!(&body.messages[2].content[..], [Block::Native(mpx_model::NativeBlock { json, .. })] if json == &later)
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
    assert!(body.tools[0].extensions().is_empty());
    assert_eq!(body.tools[1].namespace(), Some("clock"));
    assert!(
        body.tools[3]
            .extensions()
            .wire(Protocol::Responses)
            .is_none()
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
    let wire = encode_request_json(&transcoder, &decoded, Protocol::Responses);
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
    let transcoder = Transcoder::default();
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
    let decoded = decode_request_json(&transcoder, "/v1/responses", &original);
    let normalized = serde_json::to_value(decoded.body()).unwrap();
    assert_eq!(normalized["tools"][0]["name"], "clock__inspect");
    assert_eq!(normalized["tools"][1]["name"], "clock__plain");
    assert_eq!(
        normalized["messages"][0]["content"][0]["name"],
        json!({"local":"clock__inspect","namespace":"clock"})
    );
    let choice = decoded.body().tool_choice.as_ref().unwrap();
    assert_eq!(
        choice.value().and_then(mpx_model::ToolChoice::name),
        Some("clock__inspect")
    );
    let call = &decoded.body().messages[0].content[0];
    assert_eq!(
        call.as_tool_call().and_then(|call| call.name.qualified()),
        Some(("clock", "clock__inspect"))
    );

    let recorded = http::Request::new(serde_json::from_value(normalized).unwrap());
    assert_eq!(recorded.body(), decoded.body());
    let wire = encode_request_json(&transcoder, &recorded, Protocol::Responses);
    for field in ["tools", "tool_choice", "input"] {
        assert_eq!(wire[field], original[field], "{field}");
    }
    let wire = encode_request_json(&transcoder, &recorded, Protocol::ChatCompletions);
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
    let transcoder = Transcoder::default();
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
    let decoded = decode_request_json(&transcoder, "/v1/responses", &original);
    let serialized = serde_json::to_vec(decoded.body()).unwrap();
    // Start with a new HTTP request so the original wire body is unavailable.
    let restored = http::Request::new(serde_json::from_slice(&serialized).unwrap());
    assert_eq!(restored.body(), decoded.body());
    let wire = encode_request_json(&transcoder, &restored, Protocol::Responses);
    assert_eq!(wire, original);
}

#[test]
fn responses_reports_unsupported_sampling_controls_in_warn_and_reject_modes() {
    let transcoder = Transcoder::default();
    let strict = strict_transcoder();
    for (field, value, path) in [
        ("stop", json!("STOP"), "sampling.stop_sequences"),
        ("top_k", json!(5), "sampling.top_k"),
        ("seed", json!(123), "sampling.seed"),
        ("presence_penalty", json!(0.2), "request.extra"),
        ("frequency_penalty", json!(0.3), "request.extra"),
    ] {
        let mut input = json!({"model":"m","messages":[{"role":"user","content":"Hello"}]});
        input[field] = value;
        let decoded = decode_request_json(&transcoder, "/v1/chat/completions", &input);
        transcoder
            .encode_request(&decoded, Protocol::Responses)
            .expect("warn mode permits translation");
        let diagnostics = decoded.context().unwrap().diagnostics();
        assert!(
            diagnostics
                .entries()
                .iter()
                .any(|diagnostic| diagnostic.path == path)
        );
        assert!(matches!(
            strict.encode_request(&decoded, Protocol::Responses),
            Err(Error::LossPolicy { message }) if message.contains(path)
        ));
    }
}

#[test]
fn response_echo_preserves_request_configuration_and_response_extensions() {
    let transcoder = Transcoder::default();
    let decoded = decode_request_json(
        &transcoder,
        "/v1/responses",
        &json!({"model":"gpt-5.6-sol","instructions":"be concise","input":"hello",
                "metadata":{"tenant":"a"},"stream":false,"include":["reasoning.encrypted_content"],
                "prompt_cache_key":"k","generate":true,"temperature":0.5,"store":false}),
    );
    let client = decoded.context().unwrap().client_context().unwrap().clone();
    let complete = ModelResponse::builder()
        .id("resp")
        .model("m")
        .protocol(Protocol::Responses)
        .content(vec![Block::text("hello")])
        .stop_reason(StopReason::EndTurn)
        .extensions(Extensions::from_wire_fields(
            Protocol::Responses,
            [("custom", json!(true))],
        ))
        .build();
    let response = || http::Response::new(ModelResponseBody::Complete(complete.clone()));
    let encoded = transcoder
        .encode_reply(response(), &client)
        .expect("response encodes");
    let value = reply_json(encoded.into_body());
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
    let encoded = transcoder.encode_reply(response(), &client).unwrap();
    let value = reply_json(encoded.into_body());
    assert_eq!(value["instructions"], "use a list");
    assert!(value.get("input").is_none());
    assert!(value["metadata"].is_null());
}

#[tokio::test]
async fn responses_sse_errors_survive_streaming_and_buffering() {
    let transcoder = Transcoder::default();
    for value in [
        json!({"type":"error","code":"server_error","message":"oops"}),
        json!({"type":"response.failed","response":{"error":{"code":"server_error","message":"oops"}}}),
    ] {
        let kind = value["type"].as_str().expect("event type is a string");
        let wire = || http::Response::new(sse_body([crate::sse::named(kind, value.to_string())]));
        let decoded = transcoder
            .decode_reply(wire(), Protocol::Responses)
            .expect("upstream response decodes");
        let ModelResponseBody::Stream(events) = decoded.into_body() else {
            panic!("expected stream");
        };
        let events = events.into_events().await.expect("events decode");
        assert!(matches!(
            events.as_slice(),
            [StreamEvent::Error { error }] if error.message == "oops"
        ));

        let decoded = transcoder
            .decode_reply(wire(), Protocol::Responses)
            .expect("upstream response decodes");
        let client = ClientContext::new(Protocol::ChatCompletions);
        let decoded = transcoder.buffer_stream(decoded, &client).await.unwrap();
        let encoded = transcoder
            .encode_reply(decoded, &client)
            .expect("response encodes");
        assert_eq!(encoded.status(), http::StatusCode::BAD_GATEWAY);
        let output = reply_json(encoded.into_body());
        assert_eq!(output["error"]["message"], "oops");

        for protocol in [Protocol::ChatCompletions, Protocol::Messages] {
            let decoded = transcoder
                .decode_reply(wire(), Protocol::Responses)
                .expect("upstream response decodes");
            let client = ClientContext::new(Endpoint::from(protocol).with_stream(true));
            let encoded = transcoder
                .encode_reply(decoded, &client)
                .expect("response encodes");
            let events = frames(encoded.into_body()).await;
            let [data] = events.as_slice() else {
                panic!("expected one error event: {events:?}");
            };
            let error: Value = serde_json::from_str(&data.data).expect("error event data is JSON");
            assert_eq!(error["error"]["message"], "oops");
        }
    }
}

#[tokio::test]
async fn responses_preserves_annotations_in_live_and_synthesized_streams() {
    let transcoder = Transcoder::default();
    let citation = json!({"type":"url_citation","start_index":0,"end_index":2,"url":"https://example.test","title":"Source"});
    let completed = json!({
        "id":"r","model":"m","status":"completed",
        "output":[{"type":"message","role":"assistant","content":[
            {"type":"output_text","text":"hi","annotations":[citation]}
        ]}]
    });
    let live = [
        json!({"type":"response.created","response":{"id":"r","model":"m"}}),
        json!({"type":"response.content_part.added","output_index":0,"content_index":0,"part":{"type":"output_text","text":"","annotations":[]}}),
        json!({"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"hi"}),
        json!({"type":"response.output_text.annotation.added","output_index":0,"content_index":0,"annotation_index":0,"annotation":citation}),
        json!({"type":"response.content_part.done","output_index":0,"content_index":0}),
        json!({"type":"response.completed","response":{"id":"r","model":"m"}}),
    ];
    for (upstream_stream, client_stream) in [(true, false), (true, true), (false, true)] {
        let upstream = http::Response::new(if upstream_stream {
            sse_body(
                live.iter()
                    .map(|value| crate::sse::named("", value.to_string())),
            )
        } else {
            json_body(&completed)
        });
        let decoded = transcoder
            .decode_reply(upstream, Protocol::Responses)
            .unwrap();
        let client =
            ClientContext::new(Endpoint::from(Protocol::Responses).with_stream(client_stream));
        let decoded = transcoder.buffer_stream(decoded, &client).await.unwrap();
        let body = transcoder
            .encode_reply(decoded, &client)
            .unwrap()
            .into_body();
        let output = if client_stream {
            let mut annotation = None;
            let mut output = Value::Null;
            for event in json_frames(&frames(body).await) {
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
            reply_json(body)
        };
        assert_eq!(
            output["output"][0]["content"][0]["annotations"],
            json!([citation])
        );
    }
}

// Conformance regressions: each test pins one wire behavior Responses
// clients and upstreams depend on.

fn encode_stream(events: Vec<StreamEvent>) -> Vec<SseEvent> {
    let client = ClientContext::new(Protocol::Responses);
    crate::codec_test_support::encode_stream(&mut ResponsesStreamEncoder::new(&client), events)
}

fn of_type<'a>(events: &'a [Value], kind: &str) -> Vec<&'a Value> {
    events
        .iter()
        .filter(|event| event["type"] == kind)
        .collect()
}

fn start(id: &str) -> StreamEvent {
    StreamEvent::MessageStart {
        id: id.into(),
        model: "m".to_owned(),
        protocol: None,
        extensions: Extensions::new(),
    }
}

fn call(name: &str, arguments: &str, extensions: Extensions) -> Block {
    Block::ToolCall(mpx_model::ToolCallBlock {
        executor: mpx_model::ToolExecutor::Client,
        id: ToolCallId::new("call_1"),
        name: mpx_model::ToolName::new(name.to_owned()),
        arguments: ToolArguments::json(arguments),
        seal: None,
        extensions,
    })
}

fn stop(reason: StopReason) -> StreamEvent {
    StreamEvent::MessageStop {
        stop_reason: reason.into(),
    }
}

fn complete_output(response: &ModelResponse) -> Value {
    let client = ClientContext::new(Protocol::Responses);
    let cx = CodecContext::default();
    Value::Object(super::codec::response_object(response, &client, &cx).expect("response encodes"))
}

#[test]
fn tool_outputs_never_carry_is_error_and_functions_say_strict() {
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

#[test]
fn custom_tools_translate_as_functions_taking_their_input() {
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
    let transcoder = Transcoder::default();
    let decoded = decode_request_json(
        &transcoder,
        "/v1/responses",
        &json!({"model":"m","input":"x","tools":[
            {"type":"custom","name":"apply_patch"},
            {"type":"namespace","name":"mcp","tools":[{"type":"function","name":"read","parameters":{}}]},
            {"type":"namespace","name":"functions","tools":[{"type":"function","name":"lookup","parameters":{}}]}
        ]}),
    );
    let mut body = decoded.into_body();
    ToolAliases::translate(&mut body, Protocol::Messages).unwrap()
}

#[test]
fn restored_custom_calls_are_custom_tool_calls_with_raw_input() {
    let namespaces = custom_namespaces();
    let mut block = call("apply_patch", r#"{"input":"line\n"}"#, Extensions::new());
    namespaces.restore((&mut block).into());
    let mut flat = call("mcp__read", "{}", Extensions::new());
    namespaces.restore((&mut flat).into());
    assert_eq!(flat.as_tool_call().unwrap().name.local, "read");
    let mut plain = call("lookup", "{}", Extensions::new());
    namespaces.restore((&mut plain).into());
    let response = ModelResponse::builder()
        .id("resp_1".to_owned())
        .model("m".to_owned())
        .content(vec![block, flat, plain])
        .stop_reason(StopReason::ToolUse)
        .build();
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
    let block = call("apply_patch", "", Extensions::new());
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
        .restore_stream(EventStream::from_events(events))
        .into_events()
        .await
        .unwrap();
    let mut accumulator = mpx_model::ResponseAccumulator::new();
    accumulator.extend(events.iter().cloned());
    let response = accumulator.finish().unwrap();
    let expected = "a\"b\n\u{e9}\u{1f600}c";
    assert!(
        matches!(&response.content[0], Block::ToolCall(mpx_model::ToolCallBlock { arguments, .. })
        if arguments.is_text() && arguments.as_str() == expected)
    );
    let events = json_frames(&encode_stream(events));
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

#[test]
fn foreign_thinking_streams_as_summary_and_seals_round_trip() {
    let events = vec![
        start("r"),
        StreamEvent::BlockStart {
            index: 0,
            block: Block::Reasoning(mpx_model::ReasoningBlock::omitted()),
        },
        StreamEvent::BlockDelta {
            index: 0,
            delta: BlockDelta::Reasoning("think".to_owned()),
        },
        StreamEvent::BlockDelta {
            index: 0,
            delta: BlockDelta::Seal(Box::new(ReasoningSeal::new(Protocol::Messages, "sig"))),
        },
        StreamEvent::BlockStop { index: 0 },
        stop(StopReason::EndTurn),
    ];
    let events = json_frames(&encode_stream(events));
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

    let native =
        json!({"type":"reasoning","id":"rs_native","summary":[],"encrypted_content":"native-seal"});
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
            block: call("now", "", Extensions::new()),
        },
        StreamEvent::BlockStop { index: 0 },
        stop(StopReason::ToolUse),
    ];
    let events = json_frames(&encode_stream(events));
    assert_eq!(
        of_type(&events, "response.function_call_arguments.done")[0]["arguments"],
        "{}"
    );
    assert_eq!(
        of_type(&events, "response.output_item.done")[0]["item"]["arguments"],
        "{}"
    );
}

#[test]
fn only_sealed_reasoning_is_replayed_to_a_responses_api() {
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
    let transcoder = Transcoder::default();
    let decoded = decode_request_json(
        &transcoder,
        "/v1/responses",
        &json!({"model":"m","input":[
            {"type":"reasoning","id":"rs_1","summary":[],"content":[{"type":"reasoning_text","text":"raw"}],"encrypted_content":"enc"},
            {"role":"user","content":"x"}
        ]}),
    );
    let mut body = decoded.into_body();
    body.messages[0]
        .content
        .push(Block::Reasoning(mpx_model::ReasoningBlock::visible(
            "unsealed",
        )));
    let encoded = ResponsesCodecRef
        .encode_request(&Protocol::Responses.into(), &body, &CodecContext::default())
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

use super::codec::ResponsesCodec as ResponsesCodecRef;

#[test]
fn provider_web_search_emits_one_search_item() {
    let server =
        Extensions::from_wire_fields(Protocol::Messages, [("type", json!("server_tool_use"))]);
    let provider_call = |args: &str| {
        Block::ToolCall(mpx_model::ToolCallBlock {
            id: "c".into(),
            name: mpx_model::ToolName::new("web_search".to_owned()),
            arguments: args.into(),
            executor: mpx_model::ToolExecutor::Provider,
            seal: None,
            extensions: server.clone(),
        })
    };
    let response = ModelResponse::builder()
        .id("r".to_owned())
        .content(vec![
            provider_call(r#"{"query":"q"}"#),
            Block::WebSearchResult(mpx_model::WebSearchResultBlock {
                call_id: None,
                query: Some("q".to_owned()),
                results: Vec::new(),
                extensions: Extensions::new(),
            }),
        ])
        .build();
    let output = complete_output(&response);
    let [search] = output["output"].as_array().unwrap().as_slice() else {
        panic!("expected one search item, got {output}");
    };
    assert_eq!(search["type"], "web_search_call");
    assert!(search["id"].as_str().unwrap().starts_with("ws_"));
    let events = json_frames(&encode_stream(vec![
        start("r"),
        StreamEvent::BlockStart {
            index: 0,
            block: provider_call(""),
        },
        StreamEvent::BlockDelta {
            index: 0,
            delta: BlockDelta::ToolArguments("{}".to_owned()),
        },
        StreamEvent::BlockStop { index: 0 },
        stop(StopReason::EndTurn),
    ]));
    assert_eq!(of_type(&events, "response.output_item.added").len(), 0);
}

#[test]
fn usage_reports_prompt_totals_and_details() {
    let usage = Usage::builder()
        .input_tokens(10)
        .output_tokens(7)
        .cached_input_tokens(5)
        .cache_writes(vec![mpx_model::CacheWrite::new(3, None)])
        .reasoning_tokens(2)
        .build();
    let value = super::codec::encode_usage(&usage);
    assert_eq!(value["input_tokens"], 18);
    assert_eq!(value["total_tokens"], 25);
    assert_eq!(value["input_tokens_details"]["cached_tokens"], 5);
    assert_eq!(value["input_tokens_details"]["cache_write_tokens"], 3);
    assert_eq!(value["output_tokens_details"]["reasoning_tokens"], 2);
    let decoded = super::codec::decode_usage(serde_json::from_value(value).unwrap());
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
    let usage = super::codec::decode_usage(serde_json::from_value(wire.clone()).unwrap());
    assert_eq!(usage.input_tokens, Some(1000));
    assert_eq!(usage.cached_input_tokens, Some(4000));
    assert_eq!(
        usage.cache_writes,
        [
            mpx_model::CacheWrite::new(3000, Some(1800)),
            mpx_model::CacheWrite::new(4000, Some(43200)),
        ]
    );
    assert_eq!(super::codec::encode_usage(&usage), wire);
}

#[test]
fn keepalives_are_in_progress_events() {
    let frames = encode_stream(vec![
        StreamEvent::Ping,
        start("r"),
        StreamEvent::Ping,
        stop(StopReason::EndTurn),
    ]);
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

#[test]
fn errors_use_openai_types_and_codes() {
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
        let response = crate::encode_api_error(Protocol::Responses, &ApiError::new(kind, "x"));
        assert_eq!(response.status().as_u16(), status);
        let value: Value = serde_json::from_str(response.body().get()).unwrap();
        assert_eq!(value["error"]["type"], kind_name);
        assert_eq!(value["error"]["code"], code);
    }
    let events = json_frames(&encode_stream(vec![
        start("r"),
        StreamEvent::Error {
            error: Box::new(ApiError::new(
                ApiErrorKind::ContextLengthExceeded,
                "too long",
            )),
        },
    ]));
    let failed = of_type(&events, "response.failed")[0];
    assert_eq!(
        failed["response"]["error"]["code"],
        "context_length_exceeded"
    );
    let mut decoder = ResponsesStreamDecoder::new();
    let mut failure = Vec::new();
    decoder
        .decode(
            SseEvent {
                data: json!({"type":"response.failed","response":{"error":{"code":"context_length_exceeded","message":"m"}}}).to_string(),
                ..SseEvent::default()
            },
            &CodecContext::default(),
            &mut failure,
        )
        .unwrap();
    assert!(matches!(&failure[..], [StreamEvent::Error { error }]
        if error.kind == ApiErrorKind::ContextLengthExceeded));
}

#[test]
fn assistant_messages_say_their_phase() {
    let response = ModelResponse::builder()
        .id("r".to_owned())
        .content(vec![
            Block::text("looking"),
            call("f", "{}", Extensions::new()),
        ])
        .stop_reason(StopReason::ToolUse)
        .build();
    assert_eq!(
        complete_output(&response)["output"][0]["phase"],
        "commentary"
    );
    let response = ModelResponse::builder()
        .id("r".to_owned())
        .content(vec![Block::text("answer")])
        .build();
    assert_eq!(
        complete_output(&response)["output"][0]["phase"],
        "final_answer"
    );

    let events = json_frames(&encode_stream(vec![
        start("r"),
        StreamEvent::BlockStart {
            index: 0,
            block: Block::text("looking"),
        },
        StreamEvent::BlockStop { index: 0 },
        StreamEvent::BlockStart {
            index: 1,
            block: call("f", "{}", Extensions::new()),
        },
        StreamEvent::BlockStop { index: 1 },
        StreamEvent::BlockStart {
            index: 2,
            block: Block::text("done"),
        },
        StreamEvent::BlockStop { index: 2 },
        stop(StopReason::EndTurn),
    ]));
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

#[test]
fn translated_requests_default_to_stateless_and_preserve_explicit_includes() {
    let transcoder = Transcoder::default();
    let mut decoded = decode_request_json(
        &transcoder,
        "/v1/chat/completions",
        &json!({"model":"m","reasoning_effort":"high","messages":[{"role":"user","content":"hi"}]}),
    );
    let wire = encode_request_json(&transcoder, &decoded, Protocol::Responses);
    assert_eq!(wire["store"], false);
    assert!(wire.get("include").is_none());

    let include = json!(["file_search_call.results", "reasoning.encrypted_content"]);
    decoded.body_mut().extensions.insert_wire_field(
        Protocol::Responses,
        "include",
        include.clone(),
    );
    let wire = encode_request_json(&transcoder, &decoded, Protocol::Responses);
    assert_eq!(wire["store"], false);
    assert_eq!(wire["include"], include);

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
        assert!(first.get("instructions").is_none());
        let instructions = &first["input"][0];
        assert_eq!(instructions["role"], "developer");
        assert_eq!(instructions, &second["input"][0]);
        let parts = instructions["content"].as_array().unwrap();
        let texts: Vec<_> = parts
            .iter()
            .map(|part| part["text"].as_str().unwrap())
            .collect();
        assert_eq!(
            texts,
            ["First system block", "Stable policy", "Extra instructions"]
        );
        assert_eq!(first["input"][1]["content"][0]["text"], "First transcript");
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
fn responses_request_instructions_use_the_model_input_position() {
    let transcoder = Transcoder::default();
    for (model, index) in [
        ("gpt-5.6-sol", 0),
        ("gpt-6.1-sol", 0),
        ("gpt-6.2-sol", 3),
        ("openai/gpt-6.3-astra", 3),
    ] {
        let mut input = json!([
            {"role":"developer", "content":[{"type":"input_text","text":"Stable policy"}]},
            {"role":"user", "content":[{"type":"input_text","text":"Question"}]},
            {"role":"developer", "content":[{"type":"input_text","text":"In-band update"}]}
        ]);
        let decoded = decode_request_json(
            &transcoder,
            "/v1/responses",
            &json!({"model":model,"instructions":"For this call","input":input}),
        );
        assert!(
            decoded.body().messages[index].is_request_instruction(),
            "{model}"
        );
        let stable = usize::from(index == 0);
        assert_eq!(
            decoded.body().messages[stable].content,
            [Block::text("Stable policy")]
        );
        let wire = encode_request_json(&transcoder, &decoded, Protocol::Responses);
        assert_eq!(wire["instructions"], "For this call", "{model}");
        for item in input.as_array_mut().unwrap() {
            item["type"] = json!("message");
        }
        assert_eq!(wire["input"], input, "{model}");
    }
}

#[test]
fn messages_thinking_modes_already_translated_to_responses_are_not_losses() {
    let transcoder = strict_transcoder();
    for (thinking, output_config, expected) in [
        (
            json!({"type":"adaptive", "display":"summarized"}),
            json!({"effort":"medium"}),
            json!({"effort":"medium", "summary":"auto"}),
        ),
        (
            json!({"type":"adaptive"}),
            json!({"effort":"medium"}),
            json!({"effort":"medium"}),
        ),
        (
            json!({"type":"adaptive", "display":"omitted"}),
            json!({"effort":"medium"}),
            json!({"effort":"medium"}),
        ),
        (
            json!({"type":"disabled"}),
            json!(null),
            json!({"effort":"none"}),
        ),
    ] {
        let decoded = decode_request_json(
            &transcoder,
            "/v1/messages",
            &json!({
                "model":"m", "max_tokens":64, "thinking":thinking, "output_config":output_config,
                "messages":[{"role":"user", "content":"hi"}],
            }),
        );
        let encoded = transcoder
            .encode_request(&decoded, Protocol::Responses)
            .unwrap();
        let wire = wire_json(&encoded);
        assert_eq!(wire["reasoning"], expected);
        assert!(encoded.reply.diagnostics().is_empty());
    }

    let decoded = decode_request_json(
        &transcoder,
        "/v1/messages",
        &json!({
            "model":"m", "max_tokens":64, "thinking":{"type":"adaptive", "vendor_control":true},
            "messages":[{"role":"user", "content":"hi"}],
        }),
    );
    assert!(matches!(
        transcoder.encode_request(&decoded, Protocol::Responses),
        Err(Error::LossPolicy { message }) if message.starts_with("reasoning:")
    ));
}

#[test]
fn chat_reasoning_effort_does_not_request_a_responses_summary() {
    for effort in ["high", "none"] {
        let wire = translate(
            "/v1/chat/completions",
            &json!({"model":"m","reasoning_effort":effort,"messages":[{"role":"user","content":"hi"}]}),
            Protocol::Responses,
        );
        assert_eq!(wire["reasoning"], json!({"effort":effort}));
    }
}

#[test]
fn compaction_items_return_to_their_origin_unchanged() {
    let item = json!({"type":"compaction","id":"cmp_1","encrypted_content":"opaque"});
    let wire = translate(
        "/v1/responses",
        &json!({"model":"m","input":[item, {"role":"user","content":"next"}]}),
        Protocol::Responses,
    );
    assert_eq!(wire["input"][0], item);
}

#[test]
fn tool_search_allowed_tools_and_additional_tools_translate() {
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
    let transcoder = Transcoder::default();
    let decoded = decode_request_json(
        &transcoder,
        "/v1/responses",
        &json!({"model":"m","input":"x","tools":[{"type":"tool_search","execution":"client"}]}),
    );
    let mut body = decoded.into_body();
    let namespaces = ToolAliases::translate(&mut body, Protocol::Messages).unwrap();
    let mut block = call("tool_search", r#"{"query":"files"}"#, Extensions::new());
    namespaces.restore((&mut block).into());
    let response = ModelResponse::builder()
        .id("r".to_owned())
        .content(vec![block])
        .stop_reason(StopReason::ToolUse)
        .build();
    let item = &complete_output(&response)["output"][0];
    assert_eq!(item["type"], "tool_search_call");
    assert_eq!(item["execution"], "client");
    assert_eq!(item["arguments"], json!({"query":"files"}));
    assert!(item["id"].as_str().unwrap().starts_with("tsc"));
}

fn decoded_output(output: &Value) -> ModelResponse {
    let body = json_body(&json!({
        "id":"r", "model":"m", "status":"completed", "output":output,
    }));
    let response = strict_transcoder()
        .decode_reply(http::Response::new(body), Protocol::Responses)
        .unwrap();
    let ModelResponseBody::Complete(response) = response.into_body() else {
        panic!("expected a complete response")
    };
    response
}

fn collect_response(events: &[StreamEvent]) -> ModelResponse {
    events
        .iter()
        .collect::<mpx_model::ResponseAccumulator>()
        .finish()
        .unwrap()
}

fn replayed_output(events: Vec<StreamEvent>) -> Value {
    let frames = json_frames(&encode_stream(events));
    let output = &of_type(&frames, "response.completed")[0]["response"]["output"];
    let items: Vec<_> = of_type(&frames, "response.output_item.done")
        .into_iter()
        .map(|event| &event["item"])
        .collect();
    assert_eq!(json!(items), *output);
    output.clone()
}

#[test]
fn message_fields_and_boundaries_survive_streaming_collection_and_history() {
    let output = json!([
        {"type":"message","role":"assistant","id":"msg_a","status":"completed","phase":"commentary",
         "content":[{"type":"output_text","text":"Working"},{"type":"output_text","text":"..."}]},
        {"type":"message","role":"assistant","id":"msg_b","status":"completed","phase":"final_answer",
         "extra_field":"kept","content":[{"type":"output_text","text":"42"}]}
    ]);
    let t = strict_transcoder();
    let mut history =
        decode_request_json(&t, "/v1/responses", &json!({"model":"m","input":output}));
    assert_eq!(history.body().messages.len(), 2);
    let complete = decoded_output(&output);
    let events = decode_frames(&[
        json!({"type":"response.created","response":{"id":"r","model":"m"}}),
        json!({"type":"response.output_item.added","item":{"type":"message","id":"msg_a","status":"in_progress","content":[]}}),
        json!({"type":"response.content_part.added","part":{"type":"output_text","text":""}}),
        json!({"type":"response.output_text.delta","delta":"Working"}),
        json!({"type":"response.content_part.done","part":output[0]["content"][0]}),
        json!({"type":"response.output_item.done","item":output[0]}),
        json!({"type":"response.completed","response":{"id":"r","status":"completed","output":output}}),
    ]);
    let collected = collect_response(&events);
    assert_eq!(collected.content, complete.content);
    assert_eq!(collected.output_text(), "Working...42");
    let input = encode_request_json(&t, &history, Protocol::Responses);
    history.body_mut().messages = vec![collected.to_message()];
    let replay = encode_request_json(&t, &history, Protocol::Responses);
    for actual in [
        &input["input"],
        &replay["input"],
        &complete_output(&complete)["output"],
        &complete_output(&collected)["output"],
        &replayed_output(events),
        &replayed_output(complete.into_stream_events()),
    ] {
        assert_eq!(actual.as_array().unwrap().len(), 2, "{actual}");
        for index in 0..2 {
            for field in ["id", "status", "phase", "extra_field"] {
                assert_eq!(actual[index][field], output[index][field], "{actual}");
            }
        }
        assert_eq!(actual[0]["content"].as_array().unwrap().len(), 2);
        assert_eq!(actual[1]["content"][0]["text"], "42");
    }
}

#[test]
fn explicit_phase_wins_over_inference_even_when_it_arrives_after_the_part() {
    let output = json!([{"type":"message","id":"m","role":"assistant","phase":"commentary",
        "content":[{"type":"output_text","text":"still working"}]}]);
    let events = decode_frames(&[
        json!({"type":"response.created","response":{"id":"r","model":"m"}}),
        json!({"type":"response.content_part.added","item_id":"m","part":output[0]["content"][0]}),
        json!({"type":"response.content_part.done","item_id":"m","part":output[0]["content"][0]}),
        json!({"type":"response.completed","response":{"status":"completed","output":output}}),
    ]);
    let history = translate(
        "/v1/responses",
        &json!({"model":"m","input":output}),
        Protocol::Responses,
    );
    assert_eq!(history["input"][0]["phase"], "commentary");
    assert_eq!(replayed_output(events)[0]["phase"], "commentary");
    assert_eq!(
        complete_output(&decoded_output(&output))["output"][0]["phase"],
        "commentary"
    );
}

#[test]
fn atomic_results_keep_their_positions_and_use_final_values() {
    let image =
        json!({"type":"image_generation_call","id":"ig","result":"YWJj","status":"completed"});
    let search = json!({"type":"web_search_call","id":"ws","status":"completed","action":{
        "type":"search","query":"food","queries":["food","recipes"],
        "sources":[{"type":"url","url":"https://example.org/","rank":1}]}});
    let text = json!({"type":"message","role":"assistant","id":"m","content":[{"type":"output_text","text":"ok"}]});
    let output = json!([image, search, text]);
    let events = decode_frames(&[
        json!({"type":"response.created","response":{"id":"r","model":"m"}}),
        json!({"type":"response.output_item.added","item":{"type":"image_generation_call","id":"ig","result":null,"status":"in_progress"}}),
        json!({"type":"response.output_item.added","output_index":1,"item":{"type":"web_search_call","id":"ws","status":"in_progress"}}),
        json!({"type":"response.output_item.done","output_index":2,"item":text}),
        json!({"type":"response.output_item.done","output_index":1,"item":search}),
        json!({"type":"response.completed","response":{"status":"completed","output":output}}),
    ]);
    let collected = collect_response(&events);
    assert_eq!(collected.content, decoded_output(&output).content);
    let replay = replayed_output(events);
    assert_eq!(replay[0], image);
    assert_eq!(replay[1], search);
    assert_eq!(complete_output(&collected)["output"][1], search);
    assert_eq!(replay[2]["content"][0]["text"], "ok");
}

#[test]
fn searches_preserve_execution_and_do_not_append_to_placeholder_arguments() {
    let server = json!([
        {"type":"tool_search_call","id":"ts","execution":"server","call_id":null,"arguments":{"query":"files"}},
        {"type":"tool_search_output","id":"out","execution":"server","call_id":null,"tools":[]}
    ]);
    let complete = decoded_output(&server);
    assert!(complete.stop_reason.is(StopReason::EndTurn));
    assert!(
        complete
            .content
            .iter()
            .all(|block| matches!(block, Block::Native(_)))
    );
    assert_eq!(complete_output(&complete)["output"], server);
    let client = json!({"type":"tool_search_call","id":"ts","execution":"client","call_id":"c","arguments":{"query":"files"}});
    let events = decode_frames(&[
        json!({"type":"response.created","response":{"id":"r","model":"m"}}),
        json!({"type":"response.output_item.added","item":{"type":"tool_search_call","execution":"client","call_id":"c","arguments":null}}),
        json!({"type":"response.output_item.done","item":client}),
        json!({"type":"response.completed","response":{"status":"completed"}}),
    ]);
    let response = collect_response(&events);
    assert!(response.stop_reason.is(StopReason::ToolUse));
    assert_eq!(replayed_output(events)[0]["arguments"], client["arguments"]);
}

fn decode_frames(frames: &[Value]) -> Vec<StreamEvent> {
    let cx = CodecContext::default();
    let mut decoder = ResponsesStreamDecoder::new();
    let mut events = Vec::new();
    for frame in frames {
        decoder
            .decode(
                SseEvent {
                    data: frame.to_string(),
                    ..SseEvent::default()
                },
                &cx,
                &mut events,
            )
            .unwrap();
    }
    events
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
fn indexed_summary_parts_survive_stream_encoding_and_decoding() {
    let response = ModelResponse::builder()
        .id("r")
        .model("m")
        .protocol(Protocol::Responses)
        .content(vec![Block::Reasoning(mpx_model::ReasoningBlock::new(
            "raw",
            vec![
                "one".into(),
                mpx_model::ReasoningSummary {
                    text: "two".into(),
                    extensions: Extensions::from_wire_fields(
                        Protocol::Responses,
                        [("provider_tag", json!("keep"))],
                    ),
                },
            ],
        ))])
        .build();
    let frames = encode_stream(response.into_stream_events());
    let values = json_frames(&frames);
    let done = of_type(&values, "response.reasoning_summary_text.done");
    assert_eq!(done.len(), 2);
    assert_eq!(done[1]["summary_index"], 1);
    let mut decoder = ResponsesStreamDecoder::new();
    let mut events = Vec::new();
    for frame in frames {
        decoder
            .decode(frame, &CodecContext::default(), &mut events)
            .unwrap();
    }
    let result = events
        .into_iter()
        .collect::<mpx_model::ResponseAccumulator>()
        .finish()
        .unwrap();
    assert_eq!(result.content.len(), 1);
    let (text, parts) = result.content[0].as_reasoning().unwrap().content().parts();
    assert_eq!(text, "raw");
    assert!(
        parts
            .iter()
            .map(|part| part.text.as_str())
            .eq(["one", "two"])
    );
    assert_eq!(
        parts[1]
            .extensions
            .wire_field(Protocol::Responses, "provider_tag"),
        Some(&json!("keep"))
    );
}

#[test]
fn streamed_reasoning_unknown_fields_stay_on_the_response_and_block() {
    let events = decode_frames(&[
        json!({"type":"response.created","response":{
            "id":"r","model":"m","future_response":{"keep":true}
        }}),
        json!({"type":"response.output_item.added","output_index":0,"item":{
            "type":"reasoning","id":"rs","summary":[],"future_item":[]
        }}),
        json!({"type":"response.reasoning_summary_part.done","output_index":0,
            "summary_index":0,"part":{"type":"summary_text","text":"shown",
                "future_part":false}}),
        json!({"type":"response.output_item.done","output_index":0,"item":{
            "type":"reasoning","id":"rs","summary":[{"type":"summary_text","text":"shown",
                "future_summary":{"x":1}}],"encrypted_content":"seal","future_done":null
        }}),
        json!({"type":"response.completed","response":{"id":"r","model":"m"}}),
    ]);
    let message = events.iter().find_map(|event| match event {
        StreamEvent::MessageStart { extensions, .. } => Some(extensions),
        _ => None,
    });
    assert_eq!(
        message
            .and_then(|extensions| extensions.wire_field(Protocol::Responses, "future_response")),
        Some(&json!({"keep":true}))
    );
    let block = events.iter().find_map(|event| match event {
        StreamEvent::BlockStart {
            block: Block::Reasoning(block),
            ..
        } => Some(block),
        _ => None,
    });
    assert_eq!(
        block.and_then(|block| block
            .extensions
            .wire_field(Protocol::Responses, "future_item")),
        Some(&json!([]))
    );
    assert!(events.iter().any(|event| {
        matches!(
            event,
            StreamEvent::BlockMetadata { extensions, .. }
                if extensions.wire_field(Protocol::Responses, "future_done") == Some(&json!(null))
        )
    }));
}

#[test]
fn reordered_and_done_only_parts_are_reconciled_once() {
    let events = decode_frames(&[
        json!({"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning","id":"rs","summary":[]}}),
        json!({"type":"response.reasoning_summary_text.delta","output_index":0,"summary_index":1,"delta":"se"}),
        json!({"type":"response.reasoning_summary_text.done","output_index":0,"summary_index":1,"text":"second"}),
        json!({"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","id":"rs","summary":[{"type":"summary_text","text":"first"},{"type":"summary_text","text":"second"}]}}),
    ]);
    let result = events
        .into_iter()
        .collect::<mpx_model::ResponseAccumulator>()
        .into_partial();
    let (_, parts) = result.content[0].as_reasoning().unwrap().content().parts();
    assert_eq!(
        parts.iter().map(|p| p.text.as_str()).collect::<Vec<_>>(),
        ["first", "second"]
    );
}

#[test]
fn summary_metadata_survives_an_edit() {
    let transcoder = Transcoder::default();
    let input = json!({
        "model": "m",
        "input": [{
            "type": "reasoning",
            "id": "rs",
            "summary": [{"type": "summary_text", "text": "before", "provider_tag": "keep"}]
        }]
    });
    let mut req = decode_request_json(&transcoder, "/v1/responses", &input);
    let Block::Reasoning(block) = &mut req.body_mut().messages[0].content[0] else {
        panic!("expected reasoning");
    };
    block
        .edit_visible(|_, summary| {
            assert_eq!(
                summary[0]
                    .extensions
                    .wire_field(Protocol::Responses, "provider_tag"),
                Some(&json!("keep"))
            );
            summary[0].text = "after".into();
        })
        .expect("expected visible summary");
    let wire = encode_request_json(&transcoder, &req, Protocol::Responses);
    assert_eq!(
        wire["input"][0]["summary"][0],
        json!({"type":"summary_text","text":"after","provider_tag":"keep"})
    );
}

#[test]
fn summary_part_metadata_survives_without_output_item_done() {
    let events = decode_frames(&[
        json!({"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning","id":"rs","summary":[]}}),
        json!({"type":"response.reasoning_summary_part.added","output_index":0,"summary_index":0,"part":{"type":"summary_text","text":"","initial":1}}),
        json!({"type":"response.reasoning_summary_text.delta","output_index":0,"summary_index":0,"delta":"prefix"}),
        json!({"type":"response.reasoning_summary_part.done","output_index":0,"summary_index":0,"part":{"type":"summary_text","text":"prefix!","final":2}}),
    ]);
    let result = events
        .into_iter()
        .collect::<mpx_model::ResponseAccumulator>()
        .into_partial();
    let (_, parts) = result.content[0].as_reasoning().unwrap().content().parts();
    assert_eq!(parts.len(), 1);
    assert_eq!(parts[0].text, "prefix!");
    let fields = parts[0].extensions.wire(Protocol::Responses).unwrap();
    assert_eq!(fields["initial"], 1);
    assert_eq!(fields["final"], 2);
}

#[test]
fn late_redaction_removes_reasoning_from_completion_frames() {
    let response = ModelResponse::builder()
        .id("r")
        .model("m")
        .protocol(Protocol::Responses)
        .content(vec![Block::Reasoning(mpx_model::ReasoningBlock::new(
            "private_text",
            vec!["private_summary".into()],
        ))])
        .build();
    let mut events = response.into_stream_events();
    let stop = events
        .iter()
        .position(|event| matches!(event, StreamEvent::BlockStop { .. }))
        .unwrap();
    events.insert(
        stop,
        StreamEvent::BlockDelta {
            index: 0,
            delta: BlockDelta::Redacted,
        },
    );
    let frames = encode_stream(events);
    let values = json_frames(&frames);
    assert_eq!(of_type(&values, "response.completed").len(), 1);
    for value in values {
        let kind = value["type"].as_str().unwrap();
        if matches!(kind.rsplit('.').next(), Some("done" | "completed")) {
            assert!(!value.to_string().contains("private_"), "{value}");
        }
    }
}

#[test]
fn streamed_citations_round_trip_before_and_after_their_text() {
    let citation =
        json!({"type":"url_citation","url":"https://example.org","start_index":0,"end_index":2});
    let part = json!({"type":"output_text","text":"🦉!","annotations":[citation]});
    let delta = json!({"type":"response.output_text.delta","delta":"🦉!"});
    let end = json!({"type":"response.completed","response":{"status":"completed"}});
    for frames in [
        vec![
            json!({"type":"response.completed","response":{"status":"completed","output":[
                {"type":"message","role":"assistant","content":[part]}
            ]}}),
        ],
        vec![
            json!({"type":"response.content_part.added","part":{"type":"output_text","text":"","annotations":[citation]}}),
            delta.clone(),
            end.clone(),
        ],
        vec![
            delta,
            json!({"type":"response.output_text.annotation.added","annotation_index":0,"annotation":citation}),
            end,
        ],
    ] {
        let events = decode_frames(&frames);
        let saved = serde_json::to_vec(&events).unwrap();
        let loaded: Vec<StreamEvent> = serde_json::from_slice(&saved).unwrap();
        assert_eq!(loaded, events);
        let collected = collect_response(&loaded);
        let text = collected.content[0].as_text().unwrap();
        assert_eq!(text.annotations().len(), 1);
        assert_eq!(
            text.annotations()[0].span.unwrap().slice(text.text()),
            Some("🦉!")
        );
        let output = replayed_output(loaded);
        assert_eq!(output[0]["content"][0]["text"], "🦉!");
        assert_eq!(output[0]["content"][0]["annotations"], json!([citation]));
    }
}

#[test]
fn replay_keeps_out_of_order_citations_and_replaces_repeated_indices() {
    let first =
        json!({"type":"url_citation","url":"https://example.org/a","start_index":0,"end_index":1});
    let last =
        json!({"type":"url_citation","url":"https://example.org/b","start_index":1,"end_index":2});
    let added = |index: u32, annotation: &Value| {
        json!({
            "type":"response.output_text.annotation.added",
            "annotation_index":index,
            "annotation":annotation
        })
    };
    let events = decode_frames(&[
        json!({"type":"response.output_text.delta","delta":"ab"}),
        added(1, &last),
        added(0, &json!({"title":"temporary"})),
        added(0, &first),
        json!({"type":"response.completed","response":{"status":"completed"}}),
    ]);
    assert!(events.iter().any(|event| matches!(
        event,
        StreamEvent::BlockDelta {
            delta: BlockDelta::Annotation(_),
            ..
        }
    )));
    let collected = collect_response(&events);
    let text = collected.content[0].as_text().unwrap();
    let expected = [first, last];
    assert_eq!(
        crate::annotation_wire::encode_all(text, Protocol::Responses),
        expected
    );
    assert_eq!(
        replayed_output(events)[0]["content"][0]["annotations"],
        json!(expected)
    );
}

#[test]
fn completed_citations_only_keep_spans_that_fit_the_text() {
    let part = json!({"type":"output_text","text":"🦉","annotations":[
        {"url":"https://example.org","start_index":0,"end_index":2},
        {"start_index":0,"end_index":1}
    ]});
    let (start, pending) = super::codec::decode_stream_part(part.clone());
    assert_eq!(start.as_text().unwrap().annotations(), &[]);
    assert_eq!(pending[0].span.unwrap().end, 2);
    let block = super::codec::decode_content_part(part);
    let annotations = block.as_text().unwrap().annotations();
    assert!(annotations[0].span.is_none());
    assert_eq!(
        annotations[0].source,
        mpx_model::AnnotationSource::Url("https://example.org".into())
    );
    assert_eq!(annotations[1].span.unwrap().end, 1);
    assert_eq!(
        serde_json::from_value::<Block>(json!(block)).unwrap(),
        block
    );
}

#[test]
fn item_done_without_content_finishes_the_streamed_message() {
    let events = decode_frames(&[
        json!({"type":"response.created","response":{"id":"r","model":"m"}}),
        json!({"type":"response.output_text.delta","item_id":"a","delta":"Working"}),
        json!({"type":"response.output_item.done","item":{"type":"message","id":"a","phase":"commentary"}}),
        json!({"type":"response.output_item.done","output_index":1,"item":{"type":"message","id":"b","content":"Done"}}),
        json!({"type":"response.completed","response":{"id":"r","status":"completed"}}),
    ]);
    let output = replayed_output(events);
    assert_eq!(output[0]["content"][0]["text"], "Working");
    assert_eq!(output[0]["phase"], "commentary");
    assert_eq!(output[1]["content"][0]["text"], "Done");
    assert_eq!(output[1]["phase"], "final_answer");
}

#[test]
fn missing_part_openings_and_final_suffixes_do_not_duplicate_text() {
    let item = json!({"id":"msg","type":"message","role":"assistant","phase":"commentary","content":[
        {"type":"output_text","text":"hello"},{"type":"refusal","refusal":"no"}
    ]});
    let events = decode_frames(&[
        json!({"type":"response.created","response":{"id":"r","model":"m"}}),
        json!({"type":"response.output_text.delta","item_id":"msg","delta":"hel"}),
        json!({"type":"response.output_text.done","item_id":"msg","text":"hello"}),
        json!({"type":"response.refusal.done","item_id":"msg","content_index":1,"refusal":"no"}),
        json!({"type":"response.completed","response":{"status":"completed","output":[item]}}),
    ]);
    let collected = collect_response(&events);
    assert_eq!(collected.content, decoded_output(&json!([item])).content);
    let output = replayed_output(events);
    assert_eq!(output[0]["content"][0]["text"], "hello");
    assert_eq!(output[0]["content"][1]["refusal"], "no");
    assert_eq!(output[0]["phase"], "commentary");
}

#[test]
fn missing_item_openings_do_not_duplicate_reasoning_or_tool_calls() {
    let cases = [
        (
            json!({"type":"response.reasoning_summary_text.delta","delta":"hel"}),
            json!({"type":"reasoning","id":"rs","summary":[{"type":"summary_text","text":"hello"}],"encrypted_content":"opaque"}),
        ),
        (
            json!({"type":"response.reasoning_text.done","text":"hello"}),
            json!({"type":"reasoning","id":"rs","content":[{"type":"reasoning_text","text":"hello"}]}),
        ),
        (
            json!({"type":"response.function_call_arguments.delta","delta":"{\"x\":"}),
            json!({"type":"function_call","id":"fc","call_id":"c","name":"f","arguments":"{\"x\":1}"}),
        ),
        (
            json!({"type":"response.custom_tool_call_input.delta","delta":"abc"}),
            json!({"type":"custom_tool_call","id":"ct","call_id":"c","name":"f","input":"abcdef"}),
        ),
    ];
    for (fragment, item) in cases {
        let events = decode_frames(&[
            json!({"type":"response.created","response":{"id":"r","model":"m"}}),
            fragment,
            json!({"type":"response.completed","response":{"status":"completed","output":[item]}}),
        ]);
        let collected = collect_response(&events);
        assert_eq!(collected.content, decoded_output(&json!([item])).content);
        assert_eq!(replayed_output(events).as_array().unwrap().len(), 1);
    }
}

#[test]
fn standalone_reasoning_text_output_items_do_not_become_blocks() {
    let reasoning = json!({
        "type":"reasoning","id":"rs_1","status":"completed",
        "summary":[],"content":[{"type":"reasoning_text","text":"thinking"}]
    });
    let reasoning_text = json!({
        "type":"reasoning_text","id":"rs_1_1","text":""
    });
    let message = json!({
        "type":"message","id":"msg_1","role":"assistant","status":"completed",
        "content":[{"type":"output_text","text":"answer","annotations":[]}]
    });
    let output = json!([reasoning, reasoning_text, message]);
    let events = decode_frames(&[
        json!({"type":"response.created","response":{"id":"r","model":"m"}}),
        json!({"type":"response.output_item.added","output_index":0,"item":{
            "type":"reasoning","id":"rs_1","status":"in_progress","summary":[]
        }}),
        json!({"type":"response.reasoning_text.delta","output_index":0,"delta":"thinking"}),
        // Some relays emit the reasoning content part as an output item at
        // the next output index before the real reasoning item closes.
        json!({"type":"response.output_item.added","output_index":1,"item":{
            "type":"reasoning_text","id":"rs_1_1","text":""
        }}),
        json!({"type":"response.output_item.done","output_index":1,"item":reasoning_text}),
        json!({"type":"response.output_item.added","output_index":2,"item":{
            "type":"message","id":"msg_1","role":"assistant","status":"in_progress","content":[]
        }}),
        json!({"type":"response.content_part.added","output_index":2,"content_index":0,
            "part":{"type":"output_text","text":""}}),
        json!({"type":"response.output_text.delta","output_index":2,"content_index":0,"delta":"answer"}),
        json!({"type":"response.output_item.done","output_index":0,"item":reasoning}),
        json!({"type":"response.output_item.done","output_index":2,"item":message}),
        json!({"type":"response.completed","response":{"status":"completed","output":output}}),
    ]);

    let collected = collect_response(&events);
    assert_eq!(collected.content, decoded_output(&output).content);
    assert_eq!(collected.content.len(), 2);
    assert!(matches!(collected.content[0], Block::Reasoning(_)));
    assert!(matches!(collected.content[1], Block::Text(_)));
    let replayed = replayed_output(events);
    assert_eq!(replayed.as_array().unwrap().len(), 2);
    assert_eq!(replayed[0]["type"], "reasoning");
    assert_eq!(replayed[1]["content"][0]["text"], "answer");
}

#[test]
fn nonempty_standalone_reasoning_text_remains_a_native_block() {
    let item = json!({
        "type":"reasoning_text",
        "id":"rt_1",
        "text":"meaningful reasoning text"
    });
    let output = json!([item]);
    let complete = decoded_output(&output);
    let [Block::Native(native)] = complete.content.as_slice() else {
        panic!("expected one native block");
    };
    assert_eq!(native.protocol, Protocol::Responses);
    assert_eq!(native.json["text"], "meaningful reasoning text");

    let events = decode_frames(&[
        json!({"type":"response.created","response":{"id":"r","model":"m"}}),
        json!({
            "type":"response.output_item.added",
            "output_index":0,
            "item":{"type":"reasoning_text","id":"rt_1","text":""}
        }),
        json!({
            "type":"response.output_item.done",
            "output_index":0,
            "item":item
        }),
        json!({"type":"response.completed","response":{"status":"completed","output":output}}),
    ]);
    assert_eq!(collect_response(&events).content, complete.content);
    let replayed = replayed_output(events);
    assert_eq!(replayed[0]["type"], "reasoning_text");
    assert_eq!(replayed[0]["text"], "meaningful reasoning text");
}

#[test]
fn incomplete_tool_opening_uses_the_final_identity_once() {
    let item = json!({"type":"function_call","id":"fc","call_id":"c","name":"read","arguments":"{\"x\":1}"});
    let events = decode_frames(&[
        json!({"type":"response.created","response":{"id":"r","model":"m"}}),
        json!({"type":"response.output_item.added","item":{"type":"function_call","id":"fc","arguments":""}}),
        json!({"type":"response.function_call_arguments.delta","delta":"{\"x\":"}),
        json!({"type":"response.function_call_arguments.delta","delta":"1}"}),
        json!({"type":"response.output_item.done","item":item}),
        json!({"type":"response.completed","response":{"status":"completed","output":[item]}}),
    ]);
    let collected = collect_response(&events);
    assert_eq!(collected.content, decoded_output(&json!([item])).content);
    let output = replayed_output(events);
    assert_eq!(output[0]["call_id"], "c");
    assert_eq!(output[0]["name"], "read");
}

#[test]
fn incomplete_tool_closings_wait_for_the_terminal_identity() {
    let first =
        json!({"type":"function_call","id":"fc","name":"read","call_id":"real","arguments":"{}"});
    let second = json!({"type":"custom_tool_call","id":"ct","name":"write","call_id":"second","input":"hello"});
    let events = decode_frames(&[
        json!({"type":"response.created","response":{"id":"r","model":"m"}}),
        json!({"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","id":"fc","name":"read","arguments":"{}"}}),
        json!({"type":"response.output_item.added","output_index":1,"item":{"type":"custom_tool_call","name":"write","id":"ct"}}),
        json!({"type":"response.custom_tool_call_input.delta","output_index":1,"delta":"hello"}),
        json!({"type":"response.output_item.done","output_index":1,"item":{"type":"custom_tool_call","id":"ct","name":"","input":null}}),
        json!({"type":"response.completed","response":{"status":"completed","output":[
            {"type":"function_call","id":"fc","call_id":"real","name":"read","arguments":""},
            {"type":"custom_tool_call","id":"ct","call_id":"second"}
        ]}}),
    ]);
    let collected = events
        .into_iter()
        .collect::<mpx_model::ResponseAccumulator>()
        .finish()
        .unwrap();
    assert_eq!(
        collected.content,
        decoded_output(&json!([first, second])).content
    );
}

#[test]
fn deferred_argument_deltas_survive_a_placeholder_item_snapshot() {
    let events = decode_frames(&[
        json!({"type":"response.created","response":{"id":"r","model":"m"}}),
        json!({"type":"response.function_call_arguments.delta","item_id":"fc","delta":"{\"x\":1}"}),
        json!({"type":"response.output_item.done","item":{
            "type":"function_call","id":"fc","call_id":"c","name":"read","arguments":"{}"
        }}),
        json!({"type":"response.completed","response":{"status":"completed"}}),
    ]);
    assert_eq!(replayed_output(events)[0]["arguments"], r#"{"x":1}"#);
}

#[test]
fn deferred_calls_keep_argument_fragments_and_generation_order() {
    let events = decode_frames(&[
        json!({"type":"response.created","response":{"id":"r","model":"m"}}),
        json!({"type":"response.function_call_arguments.delta","output_index":0,"item_id":"fc","delta":"{\"x\":"}),
        json!({"type":"response.output_item.added","output_index":1,"item":{"type":"custom_tool_call","id":"ct","name":"write","input":""}}),
        json!({"type":"response.custom_tool_call_input.delta","output_index":1,"delta":"send"}),
        json!({"type":"response.function_call_arguments.delta","output_index":0,"delta":"1}"}),
        json!({"type":"response.output_item.done","output_index":1,"item":{"type":"custom_tool_call","id":"ct","call_id":"b","name":"write"}}),
        json!({"type":"response.output_item.done","output_index":2,"item":{"type":"message","id":"msg","content":"Done"}}),
        json!({"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","id":"fc","call_id":"a","name":"read"}}),
        json!({"type":"response.completed","response":{"status":"completed"}}),
    ]);
    let expected = decoded_output(&json!([
        {"type":"function_call","id":"fc","call_id":"a","name":"read","arguments":"{\"x\":1}"},
        {"type":"custom_tool_call","id":"ct","call_id":"b","name":"write","input":"send"},
        {"type":"message","id":"msg","content":"Done"},
    ]));
    let collected = collect_response(&events);
    assert_eq!(collected.content, expected.content);
    let output = replayed_output(events);
    assert_eq!(output[0]["arguments"], r#"{"x":1}"#);
    assert_eq!(output[1]["input"], "send");
    assert_eq!(output[2]["content"][0]["text"], "Done");
}

#[test]
fn inconsistent_foreign_seal_stays_opaque_on_responses() {
    let mut seal = ReasoningSeal::new(Protocol::Messages, "opaque");
    seal.kind = mpx_model::SealKind::RedactedContent;
    let encrypted = super::codec::wrap_foreign_seal(&seal, "withheld", false, &[]);
    let item = json!({"type":"reasoning","id":"rs_1","encrypted_content":encrypted});
    let blocks = super::codec::decode_item(item).1;
    let part = blocks[0].as_reasoning().unwrap();
    assert_eq!(part.content(), &mpx_model::ReasoningContent::Omitted);
    let native = part.seal().unwrap();
    assert_eq!(native.protocol, Protocol::Responses);
    assert_eq!(native.item_id.as_deref(), Some("rs_1"));
    assert_eq!(native.value, encrypted);
    assert_eq!(
        serde_json::from_value::<Vec<Block>>(json!(blocks)).unwrap(),
        blocks
    );
}
