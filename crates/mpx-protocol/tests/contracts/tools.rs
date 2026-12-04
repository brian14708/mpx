use std::{collections::BTreeMap, convert::Infallible, fmt::Write};

use bytes::Bytes;
use eventsource_stream::Eventsource;
use futures_util::{FutureExt, StreamExt, stream};
use http::{Response, header};
use http_body::Frame;
use http_body_util::{BodyDataStream, StreamBody};
use mpx_protocol::{
    ClientContext, DiagnosticKind, Endpoint, Protocol, RequestExt as _, Translator,
};
use serde_json::{Value, json};

use super::{body, collect_body, request, sse_data, sse_frames, sse_json, transcode_sse};

#[tokio::test]
async fn messages_tool_id_marks_thinking_replay_without_carrying_the_seal() {
    let translator = Translator::default();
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
    for stream in [false, true] {
        let upstream = if stream {
            Response::builder()
                .header(header::CONTENT_TYPE, "text/event-stream")
                .body(body(events.clone()))
                .unwrap()
        } else {
            Response::new(body(completed.to_string()))
        };
        let normalized = translator
            .decode_response(upstream, Protocol::Responses)
            .await
            .unwrap();
        let client = ClientContext::new(Endpoint::from(Protocol::Messages).with_stream(stream));
        let reply = translator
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

        let missing = translator
            .decode_request(messages_tool_request(&json!([call]), id))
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
        let encoded = translator
            .encode_request(&missing, Protocol::Responses)
            .unwrap();
        let encoded: Value = serde_json::from_slice(encoded.wire.body()).unwrap();
        let items = encoded["input"].as_array().unwrap();
        assert!(items.iter().all(|item| item["type"] != "reasoning"));
        assert_eq!(items[items.len() - 2]["call_id"], "call_original");
        assert_eq!(items[items.len() - 1]["call_id"], "call_original");

        let next_request =
            replay_messages_tool(&translator, &json!(content), id, Protocol::Responses);
        let seals: Vec<_> = next_request["input"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|item| item["type"] == "reasoning")
            .collect();
        assert_eq!(seals, vec![&reasoning]);
    }
}

#[tokio::test]
async fn messages_tool_id_replays_gemini_call_signature() {
    let translator = Translator::default();
    let signed_call = json!({"functionCall":{"id":"call_original","name":"lookup","args":{}},
        "thoughtSignature":"c2ln"});
    let upstream = Response::new(body(
        json!({"candidates":[{
            "content":{"role":"model","parts":[signed_call]},"finishReason":"STOP"
        }]})
        .to_string(),
    ));
    let response = translator
        .decode_response(upstream, Protocol::GenerateContent)
        .await
        .unwrap();
    let reply = translator
        .encode_response(response, &ClientContext::new(Protocol::Messages))
        .await
        .unwrap();
    let reply: Value = serde_json::from_slice(&collect_body(reply.into_body()).await).unwrap();
    let call = &reply["content"][0];
    assert_ne!(call["id"], "call_original");
    let next_gemini_request = replay_messages_tool(
        &translator,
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
    translator: &Translator,
    content: &Value,
    id: &str,
    protocol: Protocol,
) -> Value {
    let next = translator
        .decode_request(messages_tool_request(content, id))
        .unwrap();
    assert!(next.context().unwrap().diagnostics().is_empty());
    let replay = translator.encode_request(&next, protocol).unwrap();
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

// Magpie's interleaved tool cases check identity and exact deltas before and after buffering.
#[tokio::test]
async fn interleaved_calls_keep_identity_and_exact_arguments() {
    let expected = [
        ("call_read", "read_file", "{\"path\": \"a/b.rs\"}"),
        ("call_list", "list_dir", "{\"dir\":\"src/x\"}"),
    ];
    let translator = Translator::default();
    for (protocol, streaming) in [
        (Protocol::Responses, true),
        (Protocol::Messages, true),
        (Protocol::ChatCompletions, false),
    ] {
        let bytes = transcode_sse(
            &translator,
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
    let translator = Translator::default();
    let decoded = translator
        .decode_response(upstream, Protocol::ChatCompletions)
        .await
        .expect("upstream decodes");
    let client = ClientContext::new(Endpoint::from(Protocol::Responses).with_stream(true));
    let downstream = translator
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
    let translator = Translator::default();
    let mut input = json!({"model":"m","input":"hi","stream":true,"tools":[
        {"type":"namespace","name":"weather","tools":[{"type":"function","name":"lookup","parameters":{"type":"object"}}]}
    ]});
    let decoded = translator
        .decode_request(request("/v1/responses", &input))
        .unwrap();
    let prepared = translator
        .encode_request(&decoded, Protocol::ChatCompletions)
        .unwrap();
    let wire: Value = serde_json::from_slice(prepared.wire.body()).unwrap();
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
    let request = translator
        .decode_request(request("/v1/responses", &input))
        .unwrap();
    assert!(
        translator
            .encode_request(&request, Protocol::ChatCompletions)
            .unwrap_err()
            .to_string()
            .contains("collide")
    );
}
