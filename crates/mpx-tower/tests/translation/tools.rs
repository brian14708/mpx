use crate::test_support::{encode_request_json, wire_json};
use mpx_tower::transport::{HttpReply as _, HttpTranscoder as _};
use std::{collections::BTreeMap, convert::Infallible, fmt::Write};

use bytes::Bytes;
use eventsource_stream::Eventsource;
use futures_util::{FutureExt, StreamExt, stream};
use http::{Response, header};
use http_body::Frame;
use http_body_util::{BodyDataStream, StreamBody};
use mpx_codec::{
    ClientContext, Endpoint, ModelResponseBody, RequestExt as _, Transcoder, WireResponseBody,
};
use mpx_model::{DiagnosticKind, Protocol};
use rstest::rstest;
use serde_json::{Value, json};

use super::{
    body, collect_body, collect_json, request, sse_data, sse_frames, sse_json, transcode_sse,
};

#[rstest]
#[tokio::test]
async fn messages_tool_id_marks_thinking_replay_without_carrying_the_seal(
    #[values(false, true)] stream: bool,
) {
    let transcoder = Transcoder::default();
    let reasoning = json!({"type":"reasoning","id":"rs_original","summary":[],
        "encrypted_content":"x".repeat(20_000)});
    let function = json!({"type":"function_call","id":"fc_original","call_id":"call_original",
        "name":"lookup","arguments":"{}"});
    let completed = json!({"id":"resp_1","model":"m","status":"completed",
        "output":[reasoning, function]});
    let events = sse_frames(&[
        json!({"type":"response.created","response":{"id":"resp_1","model":"m","output":[]}}),
        json!({"type":"response.output_item.done","output_index":0,"item":reasoning}),
        json!({"type":"response.output_item.done","output_index":1,"item":function}),
        json!({"type":"response.completed","response":completed}),
    ]);
    let upstream = if stream {
        Response::builder()
            .header(header::CONTENT_TYPE, "text/event-stream")
            .body(body(events))
            .unwrap()
    } else {
        Response::new(body(completed.to_string()))
    };
    let normalized = transcoder
        .decode_response(upstream, Protocol::Responses)
        .await
        .unwrap();
    let client = ClientContext::new(Endpoint::from(Protocol::Messages).with_stream(stream));
    let reply = transcoder
        .encode_response(normalized, &client)
        .await
        .unwrap();
    let wire = collect_body(reply.into_body()).await;
    let content = if stream {
        let frames = sse_json(&wire).await;
        let mut blocks: Vec<_> = frames
            .iter()
            .filter_map(|event| event.get("content_block").cloned())
            .collect();
        let delta = frames
            .iter()
            .find(|event| event["delta"]["type"] == "signature_delta")
            .unwrap();
        blocks[0]["signature"] = delta["delta"]["signature"].clone();
        blocks
    } else {
        serde_json::from_slice::<Value>(&wire).unwrap()["content"]
            .as_array()
            .unwrap()
            .clone()
    };
    let call = &content[1];
    assert_eq!(call["type"], "tool_use");
    let id = call["id"].as_str().unwrap();
    assert_eq!(id, "mpxrt_call_original");

    let missing = transcoder
        .decode_http_request(messages_tool_request(&json!([call]), id))
        .unwrap();
    assert!(
        missing
            .context()
            .unwrap()
            .diagnostics()
            .entries()
            .iter()
            .any(|entry| {
                entry.kind == DiagnosticKind::Dropped
                    && entry.message.contains("without its sealed thinking block")
            })
    );
    let encoded = encode_request_json(&transcoder, &missing, Protocol::Responses);
    let items = encoded["input"].as_array().unwrap();
    assert!(items.iter().all(|item| item["type"] != "reasoning"));
    assert_eq!(items[items.len() - 2]["call_id"], "call_original");
    assert_eq!(items[items.len() - 1]["call_id"], "call_original");

    let next_request = replay_messages_tool(&transcoder, &json!(content), id, Protocol::Responses);
    let seals: Vec<_> = next_request["input"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|item| item["type"] == "reasoning")
        .collect();
    assert_eq!(seals, vec![&reasoning]);
}

#[tokio::test]
async fn messages_tool_id_replays_gemini_call_signature() {
    let transcoder = Transcoder::default();
    let signed_call = json!({"functionCall":{"id":"call_original","name":"lookup","args":{}},
        "thoughtSignature":"c2ln"});
    let upstream = Response::new(body(
        json!({"candidates":[{
            "content":{"role":"model","parts":[signed_call]},"finishReason":"STOP"
        }]})
        .to_string(),
    ));
    let response = transcoder
        .decode_response(upstream, Protocol::GenerateContent)
        .await
        .unwrap();
    let reply = transcoder
        .encode_response(response, &ClientContext::new(Protocol::Messages))
        .await
        .unwrap();
    let reply = collect_json(reply.into_body()).await;
    let call = &reply["content"][0];
    assert_ne!(call["id"], "call_original");
    let next_gemini_request = replay_messages_tool(
        &transcoder,
        &json!([call]),
        call["id"].as_str().unwrap(),
        Protocol::GenerateContent,
    );
    assert_eq!(next_gemini_request["contents"][1]["parts"][0], signed_call);
    assert_eq!(
        next_gemini_request["contents"][2]["parts"][0]["functionResponse"]["id"],
        "call_original"
    );
}

fn replay_messages_tool(
    transcoder: &Transcoder,
    content: &Value,
    id: &str,
    protocol: Protocol,
) -> Value {
    let next = transcoder
        .decode_http_request(messages_tool_request(content, id))
        .unwrap();
    assert!(next.context().unwrap().diagnostics().is_empty());
    let replay = transcoder.encode_http_request(&next, protocol).unwrap();
    serde_json::from_slice(replay.wire.body()).unwrap()
}

fn messages_tool_request(content: &Value, id: &str) -> http::Request<Bytes> {
    request(
        "/v1/messages",
        &json!({
            "model":"m","max_tokens":100,
            "tools":[{"name":"lookup","input_schema":{"type":"object"}}],
            "messages":[{"role":"user","content":"hello"},
                {"role":"assistant","content":content},
                {"role":"user","content":[{"type":"tool_result","tool_use_id":id,"content":"found"}]}]
        }),
    )
}

fn interleaved_tools() -> String {
    let mut stream = String::new();
    for (index, id, name, fragment) in [
        (0, Some("call_read"), Some("read_file"), "{\"pa"),
        (1, Some("call_list"), Some("list_dir"), "{\"di"),
        (0, Some("call_read"), Some("read_file"), "th\": \"a/b"),
        (1, None, None, "r\":\"src"),
        (0, None, None, ".rs\"}"),
        (1, None, None, "/x\"}"),
    ] {
        let mut call = json!({"index":index,"function":{"arguments":fragment}});
        if let Some(id) = id {
            call["id"] = json!(id);
            call["type"] = json!("function");
            call["function"]["name"] = json!(name);
        }
        let chunk = json!({"id":"chat_1","model":"m","choices":[{"index":0,"delta":{"tool_calls":[call]}}]});
        write!(stream, "data: {chunk}\n\n").expect("String writes succeed");
    }
    stream.push_str("data: {\"id\":\"chat_1\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n");
    stream
}

#[rstest]
#[case::chat(
    Protocol::ChatCompletions,
    "/choices/0/message/tool_calls",
    "/id",
    "/function/name",
    "/function/arguments"
)]
#[case::responses(Protocol::Responses, "/output", "/call_id", "/name", "/arguments")]
#[case::messages(Protocol::Messages, "/content", "/id", "/name", "/input")]
#[tokio::test]
async fn gemini_chat_tool_calls_keep_identity_without_indexes(
    #[case] protocol: Protocol,
    #[case] calls: &str,
    #[case] id: &str,
    #[case] name: &str,
    #[case] arguments: &str,
) {
    let delta = |call: Value| {
        json!({"id":"chat_gemini","model":"gemini","choices":[{"index":0,
            "delta":{"tool_calls":[call]}}]})
    };
    let frames = [
        delta(
            json!({"id":"call_weather","type":"function","function":{"name":"weather","arguments":"{\"city\":"}}),
        ),
        delta(json!({"id":"call_weather","function":{"arguments":"\"Paris\"}"}})),
        delta(
            json!({"id":"","type":"function","function":{"name":"weather","arguments":"{\"city\":"}}),
        ),
        delta(json!({"function":{"arguments":"\"Lyon\"}"}})),
        delta(
            json!({"type":"function","function":{"name":"weather","arguments":"{\"city\":\"Nice\"}"}}),
        ),
        json!({"id":"chat_gemini","model":"gemini","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}),
    ];
    let fixture = format!("{}data: [DONE]\n\n", sse_frames(&frames));
    let transcoder = Transcoder::default();
    let bytes = transcode_sse(
        &transcoder,
        Protocol::ChatCompletions,
        protocol,
        fixture,
        false,
    )
    .await;
    let response: Value = serde_json::from_slice(&bytes).unwrap();
    let calls = response
        .pointer(calls)
        .and_then(Value::as_array)
        .expect("tool calls");
    assert_eq!(calls.len(), 3, "{protocol}");
    let ids: Vec<_> = calls
        .iter()
        .map(|call| {
            call.pointer(id)
                .and_then(Value::as_str)
                .filter(|id| !id.is_empty())
                .unwrap()
        })
        .collect();
    assert_eq!(ids[0], "call_weather", "{protocol}");
    assert_ne!(ids[1], ids[2], "{protocol}");
    for (call, city) in calls.iter().zip(["Paris", "Lyon", "Nice"]) {
        assert_eq!(call.pointer(name).unwrap(), "weather");
        let expected = json!({"city":city});
        match call.pointer(arguments).unwrap() {
            Value::String(text) => {
                assert_eq!(serde_json::from_str::<Value>(text).unwrap(), expected);
            }
            actual => assert_eq!(actual, &expected),
        }
    }
}

// Magpie's interleaved tool cases check identity and exact deltas before and after buffering.
#[tokio::test]
async fn interleaved_calls_keep_identity_and_exact_arguments() {
    let expected = [
        ("call_read", "read_file", "{\"path\": \"a/b.rs\"}"),
        ("call_list", "list_dir", "{\"dir\":\"src/x\"}"),
    ];
    let transcoder = Transcoder::default();
    for (protocol, streaming) in [
        (Protocol::Responses, true),
        (Protocol::Messages, true),
        (Protocol::ChatCompletions, false),
    ] {
        let bytes = transcode_sse(
            &transcoder,
            Protocol::ChatCompletions,
            protocol,
            interleaved_tools(),
            streaming,
        )
        .await;
        if !streaming {
            let value: Value = serde_json::from_slice(&bytes).expect("response is JSON");
            let choice = &value["choices"][0];
            assert_eq!(choice["finish_reason"], "tool_calls");
            let calls = choice["message"]["tool_calls"]
                .as_array()
                .expect("calls are an array");
            assert_eq!(calls.len(), expected.len());
            for (call, (id, name, args)) in calls.iter().zip(expected) {
                assert_eq!(call["id"], id);
                assert_eq!(call["function"]["name"], name);
                assert_eq!(call["function"]["arguments"], args);
            }
            continue;
        }

        assert_interleaved_tool_events(protocol, &sse_data(&bytes).await, &expected);
    }
}

fn assert_interleaved_tool_events(
    protocol: Protocol,
    events: &[String],
    expected: &[(&str, &str, &str)],
) {
    let mut calls = BTreeMap::<u64, (Value, Value, Value, String, bool)>::new();
    let mut active_anthropic = None;
    let mut anthropic_stop_reason = None;
    for data in events {
        let event: Value = serde_json::from_str(data).expect("event data is JSON");
        match event["type"].as_str() {
            Some("response.output_item.added" | "content_block_start") => {
                let responses = protocol == Protocol::Responses;
                let item = if responses {
                    &event["item"]
                } else {
                    &event["content_block"]
                };
                let index = event[if responses { "output_index" } else { "index" }]
                    .as_u64()
                    .expect("call index");
                if !responses {
                    assert_eq!(item["input"], json!({}));
                    assert!(
                        active_anthropic.replace(index).is_none(),
                        "Messages blocks must be serialized"
                    );
                }
                let call_id = &item[if responses { "call_id" } else { "id" }];
                assert!(
                    calls
                        .insert(
                            index,
                            (
                                item["id"].clone(),
                                call_id.clone(),
                                item["name"].clone(),
                                String::new(),
                                false
                            )
                        )
                        .is_none()
                );
            }
            Some(
                "response.function_call_arguments.delta"
                | "input_json_delta"
                | "content_block_delta",
            ) => {
                let responses = protocol == Protocol::Responses;
                let index = event[if responses { "output_index" } else { "index" }]
                    .as_u64()
                    .expect("delta index");
                let call = calls.get_mut(&index).expect("delta follows a start");
                if responses {
                    assert_eq!(event["item_id"], call.0);
                } else {
                    assert_eq!(Some(index), active_anthropic);
                }
                assert!(!call.4, "delta arrived after the call was closed");
                let delta = if responses {
                    &event["delta"]
                } else {
                    &event["delta"]["partial_json"]
                };
                call.3.push_str(delta.as_str().expect("argument fragment"));
            }
            Some("response.output_item.done" | "content_block_stop") => {
                let responses = protocol == Protocol::Responses;
                let index = event[if responses { "output_index" } else { "index" }]
                    .as_u64()
                    .expect("finished index");
                let call = calls.get_mut(&index).expect("stop follows a start");
                if responses {
                    assert_eq!(event["item"]["id"], call.0);
                    assert_eq!(event["item"]["arguments"], call.3);
                } else {
                    assert_eq!(active_anthropic.take(), Some(index));
                }
                assert!(!std::mem::replace(&mut call.4, true), "call stopped twice");
            }
            Some("message_delta") => {
                anthropic_stop_reason = event["delta"]["stop_reason"].as_str().map(str::to_owned);
            }
            _ => {}
        }
    }
    if protocol == Protocol::Messages {
        assert_eq!(anthropic_stop_reason.as_deref(), Some("tool_use"));
    }
    assert_eq!(calls.len(), expected.len());
    for ((_, call), (id, name, args)) in calls.iter().zip(expected.iter().copied()) {
        assert_eq!(call.1, id);
        assert_eq!(call.2, name);
        assert_eq!(call.3, args);
        assert!(call.4);
    }
}

#[tokio::test]
async fn first_argument_delta_is_visible_before_more_upstream_data_arrives() {
    let call = json!({"id":"chat_1","model":"m","choices":[{"index":0,"delta":{"tool_calls":[
        {"index":0,"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{\"city\":"}}
    ]}}]});
    let upstream = stream::iter([Ok::<_, Infallible>(Frame::data(Bytes::from(format!(
        "data: {call}\n\n"
    ))))])
    .chain(stream::pending());
    let upstream = Response::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .body(StreamBody::new(upstream))
        .expect("upstream is valid");
    let transcoder = Transcoder::default();
    let decoded = transcoder
        .decode_response(upstream, Protocol::ChatCompletions)
        .await
        .expect("upstream decodes");
    let client = ClientContext::new(Endpoint::from(Protocol::Responses).with_stream(true));
    let downstream = transcoder
        .encode_response(decoded, &client)
        .await
        .expect("response encodes");
    let events = BodyDataStream::new(downstream.into_body()).eventsource();
    let mut events = std::pin::pin!(events);
    while let Some(Some(event)) = events.next().now_or_never() {
        let event = event.expect("SSE parses");
        if event.event == "response.function_call_arguments.delta" {
            let data: Value = serde_json::from_str(&event.data).expect("argument event is JSON");
            assert_eq!(data["delta"], "{\"city\":");
            return;
        }
    }
    panic!("argument delta was buffered while the upstream was pending");
}

#[tokio::test]
async fn namespaced_tools_round_trip_through_chat_streams() {
    let transcoder = Transcoder::default();
    let mut input = json!({"model":"m","input":"hi","stream":true,"tools":[
        {"type":"namespace","name":"weather","tools":[{"type":"function","name":"lookup","parameters":{"type":"object"}}]}
    ]});
    let prepared = transcoder
        .translate_http_request(request("/v1/responses", &input), Protocol::ChatCompletions)
        .unwrap();
    let wire = wire_json(&prepared);
    assert_eq!(wire["tools"][0]["function"]["name"], "weather__lookup");

    let frames = sse_frames(&[
        json!({"id":"chat_1","model":"m","choices":[{"index":0,"delta":{"tool_calls":[
            {"index":0,"id":"call_1","type":"function","function":{"name":"weather__lookup","arguments":"{}"}}
        ]},"finish_reason":"tool_calls"}]}),
    ]);
    let upstream = Response::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .body(body(frames))
        .unwrap();
    let response = prepared.reply.translate(upstream).await.unwrap();
    let body = sse_json(&collect_body(response.into_body()).await).await;
    let item = &body.last().unwrap()["response"]["output"][0];
    assert_eq!(item["name"], "lookup");
    assert_eq!(item["namespace"], "weather");
    assert_eq!(item["arguments"], "{}");
    input["tools"]
        .as_array_mut()
        .unwrap()
        .push(json!({"type":"function","name":"weather__lookup"}));
    let request = transcoder
        .decode_http_request(request("/v1/responses", &input))
        .unwrap();
    assert!(
        transcoder
            .encode_http_request(&request, Protocol::ChatCompletions)
            .unwrap_err()
            .to_string()
            .contains("collide")
    );
}

#[test]
fn translated_tools_deduplicate_only_repeated_identities() {
    let transcoder = Transcoder::default();
    let namespaced = json!({"type":"namespace","name":"clock","tools":[
        {"type":"function","name":"lookup","parameters":{"type":"object"}}
    ]});
    let mut input = json!({"model":"m","tools":[namespaced],"input":[
        {"type":"additional_tools","tools":[namespaced]},
        {"role":"user","content":"hi"}
    ],"tool_choice":{"type":"function","namespace":"clock","name":"lookup"}});
    let prepare = |input: &Value| {
        let decoded = transcoder
            .decode_http_request(request("/v1/responses", input))
            .unwrap();
        transcoder.encode_http_request(&decoded, Protocol::ChatCompletions)
    };
    let wire: Value = serde_json::from_slice(prepare(&input).unwrap().wire.body()).unwrap();
    assert_eq!(wire["tools"].as_array().unwrap().len(), 1);
    assert_eq!(wire["tool_choice"]["function"]["name"], "clock__lookup");

    input["tools"][0] = json!({"type":"function","name":"clock__lookup"});
    assert!(prepare(&input).unwrap_err().to_string().contains("collide"));
    input["input"].as_array_mut().unwrap().swap(0, 1);
    assert!(prepare(&input).unwrap_err().to_string().contains("collide"));
}

#[tokio::test]
async fn namespaced_replies_use_the_same_flat_name_when_streamed() {
    let transcoder = Transcoder::default();
    let complete = json!({"id":"resp_1","model":"m","status":"completed","output":[
        {"type":"function_call","id":"fc_1","call_id":"c","name":"lookup","namespace":"clock","arguments":"{}"}
    ]});
    for (protocol, item_path) in [
        (Protocol::Messages, "/content_block/name"),
        (
            Protocol::GenerateContent,
            "/candidates/0/content/parts/0/functionCall/name",
        ),
    ] {
        for stream in [false, true] {
            let upstream = Response::new(body(complete.to_string()));
            let decoded = transcoder
                .decode_response(upstream, Protocol::Responses)
                .await
                .unwrap();
            let client = ClientContext::new(Endpoint::from(protocol).with_stream(stream));
            let reply = transcoder.encode_response(decoded, &client).await.unwrap();
            let bytes = collect_body(reply.into_body()).await;
            let frames = if stream {
                sse_json(&bytes).await
            } else {
                vec![serde_json::from_slice(&bytes).unwrap()]
            };
            let path = if !stream && protocol == Protocol::Messages {
                "/content/0/name"
            } else {
                item_path
            };
            let name = frames.iter().find_map(|frame| frame.pointer(path)).unwrap();
            assert_eq!(name, "clock__lookup", "{protocol} stream={stream}");
        }
    }
}

#[tokio::test]
async fn gemini_restores_the_name_it_actually_received() {
    let local = "r".repeat(55);
    let mut input = json!({"model":"m","input":"hi","tools":[
        {"type":"namespace","name":"_x_test","tools":[
            {"type":"function","name":local,"parameters":{"type":"object"}}
        ]}
    ]});
    let transcoder = Transcoder::default();
    let prepare = |input: &Value| {
        let body = serde_json::value::to_raw_value(input).unwrap();
        let request = http::Request::post("/v1/responses").body(body).unwrap();
        let decoded = transcoder.decode_request(request).unwrap();
        transcoder.encode_request(&decoded, Protocol::GenerateContent)
    };
    let prepared = prepare(&input).unwrap();
    let outbound: Value = serde_json::from_str(prepared.wire.body().get()).unwrap();
    let wire_name = outbound["tools"][0]["functionDeclarations"][0]["name"]
        .as_str()
        .unwrap();
    assert_eq!(wire_name.len(), 64);
    let reply = json!({"candidates":[{"content":{"role":"model","parts":[
        {"functionCall":{"name":wire_name,"args":{}}}
    ]},"finishReason":"STOP"}]});

    for upstream in [
        Response::new(body(reply.to_string())),
        Response::builder()
            .header(header::CONTENT_TYPE, "text/event-stream")
            .body(body(sse_frames(std::slice::from_ref(&reply))))
            .unwrap(),
    ] {
        let translated = prepared.reply.translate(upstream).await.unwrap();
        let translated = collect_json(translated.into_body()).await;
        let item = &translated["output"][0];
        assert_eq!(item["name"], local);
        assert_eq!(item["namespace"], "_x_test");
    }

    let upstream = Response::new(WireResponseBody::Json(
        serde_json::value::to_raw_value(&reply).unwrap(),
    ));
    let ModelResponseBody::Complete(response) =
        prepared.reply.decode_reply(upstream).unwrap().into_body()
    else {
        panic!("expected a complete response");
    };
    assert_eq!(
        response.content[0]
            .as_tool_call()
            .and_then(|call| call.name.qualified()),
        Some(("_x_test", local.as_str()))
    );

    input["tools"][0]["tools"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "type":"function","name":format!("{}z", "r".repeat(54))
        }));
    assert!(prepare(&input).unwrap_err().to_string().contains("collide"));
}

#[tokio::test]
async fn free_form_tool_input_keeps_its_type_and_spelling_across_reply_modes() {
    let transcoder = Transcoder::default();
    let input = "{}\nline two";
    let frames = sse_frames(&[
        json!({"id":"c","model":"m","choices":[{"delta":{"tool_calls":[{"index":0,"id":"custom-1","type":"custom","custom":{"name":"editor","input":"{}"}}]}}]}),
        json!({"id":"c","model":"m","choices":[{"delta":{"tool_calls":[{"index":0,"custom":{"input":"\nline two"}}]},"finish_reason":"tool_calls"}]}),
    ]) + "data: [DONE]\n\n";
    for stream in [false, true] {
        let result = transcode_sse(
            &transcoder,
            Protocol::ChatCompletions,
            Protocol::Responses,
            frames.clone(),
            stream,
        )
        .await;
        let response = if stream {
            sse_json(&result).await.pop().unwrap()["response"].clone()
        } else {
            serde_json::from_slice::<Value>(&result).unwrap()
        };
        let call = &response["output"][0];
        assert_eq!(call["type"], "custom_tool_call");
        assert_eq!(call["call_id"], "custom-1");
        assert_eq!(call["input"], input);
        let next = transcoder.decode_http_request(request("/v1/responses", &json!({"model":"m","input":[call,{"type":"custom_tool_call_output","call_id":"custom-1","output":"ok"}]}))).unwrap();
        assert!(
            matches!(&next.body().messages[0].content[0], mpx_model::Block::ToolCall(call)
                if call.arguments.is_text() && call.arguments.as_str() == input)
        );
    }
}

#[test]
fn discovery_stays_with_the_result_that_introduced_the_tools() {
    let transcoder = Transcoder::default();
    let found = json!([
        {"type":"function","name":"one","parameters":{},"strict":false},
        {"type":"namespace","name":"clock","tools":[
            {"type":"function","name":"two","parameters":{},"strict":true}
        ]}
    ]);
    let decoded = transcoder.decode_http_request(request("/v1/responses", &json!({
        "model":"m", "input":[
            {"type":"tool_search_call","call_id":"search","execution":"client","arguments":{}},
            {"type":"tool_search_output","call_id":"search","execution":"client","tools":found},
            {"role":"user","content":"use it"}
        ]
    }))).unwrap();
    assert!(matches!(&decoded.body().messages[1].content[0],
            mpx_model::Block::ToolResult(mpx_model::ToolResultBlock{output: mpx_model::ToolOutput::Discovery(tools),..})
            if matches!(&tools[..], [_, mpx_model::Tool::Function { name, .. }] if name == "two" && tools[1].namespace() == Some("clock"))));
    let wire = transcoder
        .encode_http_request(&decoded, Protocol::Responses)
        .unwrap()
        .wire;
    let wire: Value = serde_json::from_slice(wire.body()).unwrap();
    assert_eq!(wire["input"][1]["tools"], found);
    assert_eq!(wire["input"][2]["role"], "user");
}

#[test]
fn chat_custom_tool_results_follow_the_type_of_the_preceding_call() {
    let transcoder = Transcoder::default();
    let decoded = transcoder.decode_http_request(request("/v1/chat/completions", &json!({
        "model":"m","messages":[
            {"role":"user","content":"hello"},
            {"role":"assistant","tool_calls":[
                {"id":"editor-1","type":"custom","custom":{"name":"editor","input":"{}\nsecond line"}},
                {"id":"lookup-1","type":"function","function":{"name":"lookup","arguments":"{ \"x\": 1 }"}}
            ]},
            {"role":"tool","tool_call_id":"lookup-1","content":"found"},
            {"role":"tool","tool_call_id":"editor-1","content":"done"}
        ]
    }))).unwrap();
    let wire = encode_request_json(&transcoder, &decoded, Protocol::Responses);
    assert_eq!(wire["input"][1]["input"], "{}\nsecond line");
    assert_eq!(wire["input"][2]["arguments"], "{ \"x\": 1 }");
    assert_eq!(wire["input"][3]["type"], "function_call_output");
    assert_eq!(wire["input"][4]["type"], "custom_tool_call_output");
    assert_eq!(wire["input"][4]["call_id"], "editor-1");
}

#[tokio::test]
async fn gemini_restores_plain_function_names_and_rejects_truncation_collisions() {
    let t = Transcoder::default();
    let prefix = format!("9{}", "a".repeat(60));
    let long = format!("{prefix}b");
    let chat = |names: &[&str]| {
        let tools: Vec<_> = names.iter().map(|name|json!({"type":"function","function":{"name":name,"parameters":{"type":"object"}}})).collect();
        request(
            "/v1/chat/completions",
            &json!({"model":"m","messages":[{"role":"user","content":"hi"}],
            "tools":tools,"tool_choice":{"type":"function","function":{"name":names[0]}}}),
        )
    };
    let collision = t.translate_http_request(chat(&[&long, &prefix]), Protocol::GenerateContent);
    assert!(matches!(
        collision,
        Err(mpx_codec::Error::InvalidRequest { .. })
    ));
    let history = request(
        "/v1/chat/completions",
        &json!({
            "model":"m","tools":[{"type":"function","function":{"name":long}}],
            "messages":[
                {"role":"user","content":"hi"},
                {"role":"assistant","tool_calls":[{"id":"c","type":"function","function":{"name":prefix,"arguments":"{}"}}]},
                {"role":"tool","tool_call_id":"c","content":"done"}
            ]
        }),
    );
    assert!(matches!(
        t.translate_http_request(history, Protocol::GenerateContent),
        Err(mpx_codec::Error::InvalidRequest { .. })
    ));
    for name in [long.as_str(), "default_api.get_weather", "_x_literal"] {
        let native = name != long;
        let input = if native {
            request(
                "/v1beta/models/m:generateContent",
                &json!({
                    "contents":[{"role":"user","parts":[{"text":"hi"}]}],
                    "tools":[{"functionDeclarations":[{"name":name}]}],
                    "toolConfig":{"functionCallingConfig":{"mode":"ANY","allowedFunctionNames":[name]}}
                }),
            )
        } else {
            chat(&[name])
        };
        let prepared = t
            .translate_http_request(input, Protocol::GenerateContent)
            .unwrap();
        let wire = wire_json(&prepared);
        let sent = &wire["tools"][0]["functionDeclarations"][0]["name"];
        assert_eq!(
            wire["toolConfig"]["functionCallingConfig"]["allowedFunctionNames"][0],
            *sent
        );
        let reply = json!({"candidates":[{"content":{"role":"model","parts":[{"functionCall":{
            "id":"c","name":sent,"args":{}
        }}]},"finishReason":"STOP"}]});
        for upstream in [
            Response::new(body(reply.to_string())),
            Response::builder()
                .header(header::CONTENT_TYPE, "text/event-stream")
                .body(body(sse_frames(std::slice::from_ref(&reply))))
                .unwrap(),
        ] {
            let translated = prepared.reply.translate(upstream).await.unwrap();
            let translated = collect_json(translated.into_body()).await;
            let actual = if native {
                &translated["candidates"][0]["content"]["parts"][0]["functionCall"]["name"]
            } else {
                &translated["choices"][0]["message"]["tool_calls"][0]["function"]["name"]
            };
            assert_eq!(actual, name);
        }
    }
}

#[tokio::test]
async fn missing_ids_are_unique_across_reply_items_and_turns() {
    let calls = [
        json!({"type":"function_call","name":"first","arguments":"{}"}),
        json!({"type":"function_call","name":"second","arguments":"{}"}),
    ];
    let tools = [
        json!({"type":"tool_use","name":"first","input":{}}),
        json!({"type":"tool_use","name":"second","input":{}}),
    ];
    let response = json!({"id":"r","model":"m","status":"completed","output":calls});
    let message = json!({"id":"msg","type":"message","role":"assistant","model":"m","stop_reason":"tool_use","content":tools});
    for (protocol, complete, frames) in [
        (
            Protocol::Responses,
            response.clone(),
            vec![json!({"type":"response.completed","response":response})],
        ),
        (
            Protocol::Messages,
            message,
            vec![
                json!({"type":"message_start","message":{"id":"msg","type":"message","role":"assistant","content":[],"model":"m"}}),
                json!({"type":"content_block_start","index":0,"content_block":tools[0]}),
                json!({"type":"content_block_stop","index":0}),
                json!({"type":"content_block_start","index":1,"content_block":tools[1]}),
                json!({"type":"content_block_stop","index":1}),
                json!({"type":"message_delta","delta":{"stop_reason":"tool_use"}}),
                json!({"type":"message_stop"}),
            ],
        ),
    ] {
        let mut ids = std::collections::HashSet::new();
        for stream in [false, true, false, true] {
            let wire = if stream {
                Response::builder()
                    .header(header::CONTENT_TYPE, "text/event-stream")
                    .body(body(sse_frames(&frames)))
                    .unwrap()
            } else {
                Response::new(body(complete.to_string()))
            };
            let response = Transcoder::default()
                .decode_response(wire, protocol)
                .await
                .unwrap()
                .into_body();
            let collected = match response {
                ModelResponseBody::Complete(response) => response,
                ModelResponseBody::Stream(events) => events.into_response().await.unwrap(),
                _ => panic!("expected a model response"),
            };
            assert_eq!(collected.content.len(), 2);
            for block in collected.content {
                let id = block.into_tool_call().unwrap().id;
                assert_ne!(id.as_str(), "");
                assert!(ids.insert(id), "{protocol:?} stream={stream}");
            }
        }
    }
}
