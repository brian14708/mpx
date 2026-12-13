use http::header;
use rstest::rstest;
use serde_json::{Value, json};

use crate::codec_test_support::json_frames;
use crate::openai_responses::ToolAliases;
use crate::openai_responses::stream::{ResponsesStreamDecoder, ResponsesStreamEncoder};
use crate::test_support::{
    body, collect_body, collect_json, encode_request_json, request, sse_data, sse_frames, sse_json,
    translate, wire_json,
};
use crate::test_transport::HttpTranscoder as _;
use crate::{
    ApiError, ApiErrorKind, BlockDelta, ClientContext, Codec, CodecContext, ContentBlock, Endpoint,
    Error, EventStream, Extensions, LossPolicy, Message, ModelResponse, ModelResponseBody,
    Protocol, ReasoningSeal, RequestExt as _, Role, SseEvent, StopReason, StreamDecoder,
    StreamEvent, Tool, ToolArguments, ToolCallId, Transcoder, UpstreamScope, Usage,
};

#[test]
fn responses_ignores_effort_suggestions_in_upstream_errors() {
    let transcoder = Transcoder::default();
    let input = json!({"model":"gpt-5.6-sol","reasoning":{"effort":"high"},
        "prompt_cache_options":{"mode":"explicit"},
        "input":[{"role":"user","content":[
            {"type":"input_text","text":"prefix","prompt_cache_breakpoint":{"mode":"explicit"}},
            {"type":"input_text","text":"suffix"}]}]});
    let decode = || {
        let mut decoded = transcoder
            .decode_http_request(request("/v1/responses", &input))
            .unwrap();
        "target-model".clone_into(&mut decoded.body_mut().model);
        let mut profile = crate::capability::ModelCapabilities::for_protocol(Protocol::Responses);
        profile
            .reasoning_efforts
            .insert(crate::ReasoningEffort::Medium);
        decoded.context_mut().set_model_capabilities(Some(profile));
        decoded
    };
    let upstream = UpstreamScope {
        protocol: Protocol::Responses,
        base_uri: "https://api.openai.com".parse().unwrap(),
        account_id: None,
    };
    let error = ApiError::new(
        ApiErrorKind::InvalidRequest,
        "Unsupported value: 'medium' is not supported with the selected model. Supported values are: 'low'.",
    );
    let mut retried = decode();
    let encoded = transcoder
        .encode_http_request(&retried, Protocol::Responses)
        .unwrap();
    let original = wire_json(&encoded);
    assert_eq!(original["reasoning"]["effort"], "medium");
    assert!(!transcoder.prepare_codec_retry(
        &mut retried,
        &upstream,
        http::StatusCode::BAD_REQUEST,
        &error
    ));
    let mut cached = decode();
    assert!(!transcoder.apply_cached_repair(&mut cached, &upstream));
    for unchanged in [retried, cached] {
        let encoded = transcoder
            .encode_http_request(&unchanged, Protocol::Responses)
            .unwrap();
        assert_eq!(wire_json(&encoded), original);
    }

    let mut stale = decode();
    stale.body_mut().messages[0].content[0] = ContentBlock::text("caller changed this prefix");
    assert!(!transcoder.apply_cached_repair(&mut stale, &upstream));
    assert!(
        transcoder
            .encode_http_request(&stale, Protocol::Responses)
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
    let transcoder = Transcoder::default();
    let mut input = json!({"model":"gpt-5.6-sol", "input":"hello", "store":store});
    if let Some(id) = previous_response_id {
        input["previous_response_id"] = json!(id);
    }
    let decoded = transcoder
        .decode_http_request(request("/v1/responses", &input))
        .expect("Responses request decodes");
    let encoded = transcoder
        .encode_http_request(&decoded, Protocol::Responses)
        .expect("Responses request encodes");
    let wire: Value =
        serde_json::from_slice(&encoded.wire.into_body()).expect("encoded request is JSON");
    assert_eq!(wire["store"], store);
    assert_eq!(wire["previous_response_id"].as_str(), previous_response_id);
}

#[test]
fn responses_accepts_string_and_array_message_content() {
    let transcoder = Transcoder::default();
    let decoded = transcoder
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
    let encoded = transcoder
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
    let transcoder = Transcoder::default();
    let decoded = transcoder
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
    let decoded = transcoder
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

    let wire = encode_request_json(&transcoder, &decoded, Protocol::Responses);
    assert_eq!(wire["input"], input);
}

#[test]
fn chat_translation_uses_agent_message_fallback_and_skips_unknown_items() {
    let transcoder = Transcoder::default();
    let task = "Message Type: NEW_TASK\nPayload:\nReview the patch.";
    let body = json!({"model":"test", "input":[
        {"role":"user", "content":"Earlier prompt"},
        {"role":"assistant", "content":"Earlier reply"},
        {"type":"unrecognized_item", "id":"opaque_1"},
        {"type":"agent_message", "id":"amsg_1", "author":"/root", "recipient":"/root/worker",
         "content":[{"type":"input_text", "text":task}]}
    ]});
    let decoded = transcoder
        .decode_http_request(request("/v1/responses", &body))
        .unwrap();
    let wire = encode_request_json(&transcoder, &decoded, Protocol::ChatCompletions);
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
    let transcoder = Transcoder::default();
    let mut decoded = transcoder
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
    assert!(body.tools[0].extensions().is_empty());
    assert_eq!(
        body.tools[1]
            .extensions()
            .wire_object(Protocol::Responses, "additional_tools")
            .unwrap()["namespace"],
        "clock"
    );
    assert!(
        body.tools[3]
            .extensions()
            .wire_field(Protocol::Responses, "additional_tools")
            .is_some()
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
    let decoded = transcoder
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
    let decoded = transcoder
        .decode_http_request(request("/v1/responses", &original))
        .unwrap();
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
    let strict = Transcoder::builder()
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
        let decoded = transcoder
            .decode_http_request(request("/v1/chat/completions", &input))
            .expect("Chat request decodes");
        transcoder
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
    let transcoder = Transcoder::default();
    let decoded = transcoder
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
        .protocol(Protocol::Responses)
        .content(vec![ContentBlock::text("hello")])
        .stop_reason(StopReason::EndTurn)
        .extensions(Extensions::from_wire_fields(
            Protocol::Responses,
            [("custom", json!(true))],
        ))
        .build();
    let response = || http::Response::new(ModelResponseBody::Complete(complete.clone()));
    let encoded = transcoder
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
    let encoded = transcoder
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
    let transcoder = Transcoder::default();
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
        let decoded = transcoder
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

        let decoded = transcoder
            .decode_response(wire(), Protocol::Responses)
            .await
            .expect("upstream response decodes");
        let client = ClientContext::new(Protocol::ChatCompletions);
        let encoded = transcoder
            .encode_response(decoded, &client)
            .await
            .expect("response encodes");
        assert_eq!(encoded.status(), http::StatusCode::BAD_GATEWAY);
        let output = collect_json(encoded.into_body()).await;
        assert_eq!(output["error"]["message"], "oops");

        for protocol in [Protocol::ChatCompletions, Protocol::Messages] {
            let decoded = transcoder
                .decode_response(wire(), Protocol::Responses)
                .await
                .expect("upstream response decodes");
            let client = ClientContext::new(Endpoint::from(protocol).with_stream(true));
            let encoded = transcoder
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
    let transcoder = Transcoder::default();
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
        let mut decoded = transcoder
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
        let encoded = transcoder.encode_response(decoded, &client).await.unwrap();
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

fn encode_stream(client: ClientContext, events: Vec<StreamEvent>) -> Vec<SseEvent> {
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
        id: id.to_owned(),
        model: "m".to_owned(),
        protocol: None,
        extensions: Extensions::new(),
    }
}

fn call(name: &str, arguments: &str, extensions: Extensions) -> ContentBlock {
    ContentBlock::ToolCall {
        executor: crate::ToolExecutor::Client,
        id: ToolCallId::new("call_1"),
        name: name.to_owned(),
        arguments: ToolArguments::json(arguments),
        seal: None,
        extensions,
    }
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
fn assistant_history_uses_output_text() {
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
    let decoded = transcoder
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
    let mut block = call("apply_patch", r#"{"input":"line\n"}"#, Extensions::new());
    namespaces.restore(&mut block);
    let mut flat = call("mcp__read", "{}", Extensions::new());
    namespaces.restore(&mut flat);
    assert!(matches!(&flat, ContentBlock::ToolCall { name, .. } if name == "read"));
    let mut plain = call("lookup", "{}", Extensions::new());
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

#[test]
fn foreign_thinking_streams_as_summary_and_seals_round_trip() {
    let events = vec![
        start("r"),
        StreamEvent::BlockStart {
            index: 0,
            block: ContentBlock::Reasoning {
                text: String::new(),
                summary: Vec::new(),
                seal: None,
                redacted: false,
                extensions: Extensions::new(),
            },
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
    let decoded = transcoder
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
        extensions: Extensions::new(),
    });
    let encoded = ResponsesCodecRef
        .encode_request(&body, None, &CodecContext::default())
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
    let provider_call = |args: &str| ContentBlock::ToolCall {
        id: "c".into(),
        name: "web_search".to_owned(),
        arguments: args.into(),
        executor: crate::ToolExecutor::Provider,
        seal: None,
        extensions: server.clone(),
    };
    let response = ModelResponse {
        id: "r".to_owned(),
        content: vec![
            provider_call(r#"{"query":"q"}"#),
            ContentBlock::WebSearchResult {
                query: Some("q".to_owned()),
                results: Vec::new(),
                extensions: Extensions::new(),
            },
        ],
        ..ModelResponse::default()
    };
    let output = complete_output(&response);
    let [search] = output["output"].as_array().unwrap().as_slice() else {
        panic!("expected one search item, got {output}");
    };
    assert_eq!(search["type"], "web_search_call");
    assert!(search["id"].as_str().unwrap().starts_with("ws_"));
    let events = json_frames(&encode_stream(
        ClientContext::new(Protocol::Responses),
        vec![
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
        granular: Vec::new(),
        extensions: Extensions::new(),
    };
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
            crate::CacheWrite::new(3000, Some(1800)),
            crate::CacheWrite::new(4000, Some(43200)),
        ]
    );
    assert_eq!(super::codec::encode_usage(&usage), wire);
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

#[test]
fn errors_use_openai_types_and_codes() {
    let codec = ResponsesCodecRef;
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
        let response = codec.encode_error(&ApiError::new(kind, "x"));
        assert_eq!(response.status().as_u16(), status);
        let value: Value = serde_json::from_str(response.body().get()).unwrap();
        assert_eq!(value["error"]["type"], kind_name);
        assert_eq!(value["error"]["code"], code);
    }
    let events = json_frames(&encode_stream(
        ClientContext::new(Protocol::Responses),
        vec![
            start("r"),
            StreamEvent::Error {
                error: Box::new(ApiError::new(
                    ApiErrorKind::ContextLengthExceeded,
                    "too long",
                )),
            },
        ],
    ));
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
    let response = ModelResponse {
        id: "r".to_owned(),
        content: vec![
            ContentBlock::text("looking"),
            call("f", "{}", Extensions::new()),
        ],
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
                block: call("f", "{}", Extensions::new()),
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

#[test]
fn input_phase_is_preserved() {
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

#[test]
fn translated_requests_default_to_stateless_and_preserve_explicit_includes() {
    let transcoder = Transcoder::default();
    let mut decoded = transcoder
        .decode_http_request(request(
            "/v1/chat/completions",
            &json!({"model":"m","reasoning_effort":"high","messages":[{"role":"user","content":"hi"}]}),
        ))
        .unwrap();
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
        let input = json!([
            {"role":"developer", "content":[{"type":"input_text","text":"Stable policy"}]},
            {"role":"user", "content":[{"type":"input_text","text":"Question"}]},
            {"role":"developer", "content":[{"type":"input_text","text":"In-band update"}]}
        ]);
        let raw = request(
            "/v1/responses",
            &json!({"model":model,"instructions":"For this call","input":input}),
        );
        let decoded = transcoder.decode_http_request(raw).unwrap();
        assert!(
            decoded.body().messages[index].is_request_instruction(),
            "{model}"
        );
        let stable = usize::from(index == 0);
        assert_eq!(
            decoded.body().messages[stable].content,
            [ContentBlock::text("Stable policy")]
        );
        let wire = encode_request_json(&transcoder, &decoded, Protocol::Responses);
        assert_eq!(wire["instructions"], "For this call", "{model}");
        assert_eq!(
            wire["input"],
            json!(
                input
                    .as_array()
                    .unwrap()
                    .iter()
                    .cloned()
                    .map(|mut item| {
                        item["type"] = json!("message");
                        item
                    })
                    .collect::<Vec<_>>()
            ),
            "{model}"
        );
    }
}

#[test]
fn messages_thinking_modes_already_translated_to_responses_are_not_losses() {
    let transcoder = Transcoder::builder()
        .loss_policy(LossPolicy::Reject)
        .build();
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
        let decoded = transcoder.decode_http_request(request("/v1/messages", &json!({
            "model":"m", "max_tokens":64, "thinking":thinking, "output_config":output_config,
            "messages":[{"role":"user", "content":"hi"}],
        }))).unwrap();
        let encoded = transcoder
            .encode_http_request(&decoded, Protocol::Responses)
            .unwrap();
        let wire = wire_json(&encoded);
        assert_eq!(wire["reasoning"], expected);
        assert!(encoded.reply.diagnostics().is_empty());
    }

    let decoded = transcoder
        .decode_http_request(request(
            "/v1/messages",
            &json!({
                "model":"m", "max_tokens":64, "thinking":{"type":"adaptive", "vendor_control":true},
                "messages":[{"role":"user", "content":"hi"}],
            }),
        ))
        .unwrap();
    assert!(matches!(
        transcoder.encode_http_request(&decoded, Protocol::Responses),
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
    let decoded = transcoder
        .decode_http_request(request(
            "/v1/responses",
            &json!({"model":"m","input":"x","tools":[{"type":"tool_search","execution":"client"}]}),
        ))
        .unwrap();
    let mut body = decoded.into_body();
    let namespaces = ToolAliases::translate(&mut body, Protocol::Messages).unwrap();
    let mut block = call("tool_search", r#"{"query":"files"}"#, Extensions::new());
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

fn encode_reasoning_for(
    reasoning: crate::ReasoningParams,
    client: Protocol,
) -> (Value, Vec<crate::Diagnostic>) {
    let request = crate::ModelRequest::builder()
        .model("m")
        .messages(vec![Message::text(Role::User, "hi")])
        .reasoning(reasoning)
        .build();
    let cx = CodecContext::default();
    let encoded = super::ResponsesCodec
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
    assert_eq!(reasoning["effort"], "max");

    // Constrained ModelCapabilities snaps translated effort to nearest supported level.
    let mut profile = crate::capability::ModelCapabilities::for_protocol(Protocol::Responses);
    profile.reasoning_efforts = crate::capability::ReasoningEfforts::EMPTY
        .with(crate::ReasoningEffort::Low)
        .with(crate::ReasoningEffort::Medium)
        .with(crate::ReasoningEffort::High)
        .with(crate::ReasoningEffort::XHigh);
    let mut req = crate::ModelRequest::builder()
        .model("m")
        .messages(vec![Message::text(Role::User, "hi")])
        .build();
    req.reasoning = Some(
        crate::ReasoningParams::builder()
            .effort(crate::ReasoningEffort::Max)
            .build(),
    );
    let client = ClientContext::new(Protocol::ChatCompletions);
    let cx = CodecContext::default().with_model_capabilities(profile);
    let encoded = super::ResponsesCodec
        .encode_request(&req, Some(&client), &cx)
        .expect("request encodes");
    let wire: Value = serde_json::from_str(encoded.body().get()).expect("JSON body");
    assert_eq!(wire["reasoning"]["effort"], "xhigh");
    let (reasoning, _) = encode_reasoning_for(
        crate::ReasoningParams::builder()
            .effort(crate::ReasoningEffort::Off)
            .build(),
        Protocol::Messages,
    );
    assert_eq!(reasoning["effort"], "none");
    let request = Transcoder::default()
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
