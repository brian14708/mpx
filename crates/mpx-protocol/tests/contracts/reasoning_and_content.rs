use futures_util::TryStreamExt as _;
use http::{Request, Response};
use mpx_protocol::{
    BlockDelta, ClientContext, ContentBlock, DiagnosticKind, DiagnosticStage, Diagnostics,
    GenerationBody, Message, ModelRequest, ModelResponse, ModelResponseBody, Protocol, Role,
    StreamEvent, ToolArguments, ToolCallId, Translator,
};
use serde_json::json;

use mpx_tower::transport::HttpTranslator as _;
use serde_json::Value;

use super::{
    ALL_PROTOCOLS as TARGETS, request, sse_frames, sse_json, transcode_json, transcode_sse,
};

fn foreign(target: Protocol) -> Protocol {
    if target == Protocol::Responses {
        Protocol::Messages
    } else {
        Protocol::Responses
    }
}

fn native(protocol: Protocol, fallback: &[&str]) -> ContentBlock {
    ContentBlock::native(
        protocol,
        json!({"type":"opaque_fixture"}),
        fallback
            .iter()
            .map(|text| ContentBlock::text(*text))
            .collect(),
    )
}

fn assert_diagnostic(
    diagnostics: &Diagnostics,
    target: Protocol,
    stage: DiagnosticStage,
    kind: DiagnosticKind,
    path: &str,
) {
    assert!(
        diagnostics.entries().iter().any(|entry| {
            entry.protocol == target
                && entry.stage == stage
                && entry.kind == kind
                && entry.path == path
        }),
        "missing {kind:?} diagnostic for {target} {path}: {:?}",
        diagnostics.entries()
    );
}

#[test]
fn native_request_fallbacks_keep_message_roles_and_nested_content() {
    let translator = Translator::default();
    for target in TARGETS {
        let source = foreign(target);
        let request = ModelRequest::builder()
            .model("test")
            .messages(vec![
                Message::builder()
                    .role(Role::System)
                    .content(vec![native(source, &["fallback instructions"])])
                    .build(),
                Message::builder()
                    .role(Role::User)
                    .content(vec![
                        ContentBlock::text("before fallback"),
                        native(source, &["replacement one", "replacement two"]),
                        native(source, &[]),
                        ContentBlock::text("after fallback"),
                    ])
                    .build(),
                Message::builder()
                    .role(Role::Assistant)
                    .content(vec![ContentBlock::tool_call("call_1", "lookup", "{}")])
                    .build(),
                Message::builder()
                    .role(Role::Tool)
                    .content(vec![ContentBlock::ToolResult {
                        call_id: ToolCallId::new("call_1"),
                        name: Some("lookup".to_owned()),
                        content: vec![
                            native(source, &[]),
                            native(source, &["fallback tool result"]),
                        ],
                        discovered_tools: None,
                        is_error: false,
                        extensions: mpx_protocol::Extensions::new(),
                    }])
                    .build(),
            ])
            .build();
        let sent = translator
            .encode_request(&Request::new(request), target)
            .unwrap();
        let wire = sent.wire.body().get();
        assert!(!wire.contains("opaque_fixture"), "{target}: {wire}");
        let mut remaining = wire;
        for text in [
            "before fallback",
            "replacement one",
            "replacement two",
            "after fallback",
            "fallback tool result",
        ] {
            (_, remaining) = remaining
                .split_once(text)
                .unwrap_or_else(|| panic!("{target}: missing {text} in {wire}"));
        }
        let stage = DiagnosticStage::UpstreamRequestEncode;
        let diagnostics = sent.reply.diagnostics();
        assert_diagnostic(
            diagnostics,
            target,
            stage,
            DiagnosticKind::Fallback,
            "messages[0].content[0]",
        );
        assert_diagnostic(
            diagnostics,
            target,
            stage,
            DiagnosticKind::Dropped,
            "messages[1].content[2]",
        );
        assert_diagnostic(
            diagnostics,
            target,
            stage,
            DiagnosticKind::Fallback,
            "messages[3].content[0].content[1]",
        );
        let decoded = translator.decode_request(sent.wire).unwrap();
        let prompt = decoded.body().messages.iter().find(|message| {
            message.content.iter().any(|block| matches!(block, ContentBlock::Text { text, .. } if text.contains("before fallback")))
        }).unwrap();
        assert_eq!(prompt.role.value(), Some(&Role::User), "{target}");
    }
}

#[tokio::test]
async fn native_reply_fallbacks_preserve_order_in_json_and_streams() {
    let translator = Translator::default();
    for target in TARGETS {
        let source = foreign(target);
        let response = ModelResponse::builder()
            .id("reply")
            .model("test")
            .content(vec![
                native(source, &[]),
                native(source, &["replacement one", "replacement two"]),
                ContentBlock::text("following text"),
            ])
            .build();
        for (upstream_stream, client_stream) in
            [(false, false), (false, true), (true, false), (true, true)]
        {
            let body = if upstream_stream {
                let mut events = response.to_stream_events();
                events.splice(
                    1..1,
                    [
                        StreamEvent::BlockDelta {
                            index: 100,
                            delta: BlockDelta::Native {
                                protocol: source,
                                json: json!({"type":"opaque_delta"}),
                            },
                        },
                        StreamEvent::BlockStop { index: 100 },
                    ],
                );
                ModelResponseBody::Stream(events.into_iter().collect())
            } else {
                ModelResponseBody::Complete(response.clone())
            };
            let client = ClientContext::new(target).with_stream(client_stream);
            let buffered = translator
                .buffer_stream(Response::new(body), &client)
                .await
                .unwrap();
            let encoded = translator.encode_generation(buffered, &client).unwrap();
            let diagnostics = encoded.extensions().get::<Diagnostics>().unwrap().clone();
            let wire = match encoded.into_body() {
                GenerationBody::Json(raw) => raw.get().to_owned(),
                GenerationBody::Sse(events) => events
                    .try_collect::<Vec<_>>()
                    .await
                    .unwrap()
                    .into_iter()
                    .map(|frame| frame.data)
                    .collect::<Vec<_>>()
                    .join("\n"),
            };
            assert!(!wire.contains("opaque_"), "{target}: {wire}");
            let mut remaining = wire.as_str();
            for text in ["replacement one", "replacement two", "following text"] {
                (_, remaining) = remaining
                    .split_once(text)
                    .unwrap_or_else(|| panic!("{target}: missing {text} in {wire}"));
            }
            let stage = DiagnosticStage::ClientResponseEncode;
            assert_diagnostic(
                &diagnostics,
                target,
                stage,
                DiagnosticKind::Dropped,
                "response.content[0]",
            );
            assert_diagnostic(
                &diagnostics,
                target,
                stage,
                DiagnosticKind::Fallback,
                "response.content[1]",
            );
            if upstream_stream {
                assert_diagnostic(
                    &diagnostics,
                    target,
                    stage,
                    DiagnosticKind::Dropped,
                    "response.content[100].delta",
                );
            }
        }
    }
}

#[tokio::test]
async fn matching_protocol_keeps_the_native_reply() {
    let target = Protocol::Responses;
    let response = ModelResponse::builder()
        .id("reply")
        .model("test")
        .content(vec![native(target, &["replacement"])])
        .build();
    let encoded = Translator::default()
        .encode_generation(
            Response::new(ModelResponseBody::Complete(response)),
            &ClientContext::new(target),
        )
        .unwrap();
    assert_eq!(
        encoded.extensions().get::<Diagnostics>().unwrap().entries(),
        [] as [mpx_protocol::Diagnostic; 0],
    );
    let GenerationBody::Json(raw) = encoded.into_body() else {
        panic!("expected JSON");
    };
    assert!(raw.get().contains("opaque_fixture"));
    assert!(!raw.get().contains("replacement"));
}

#[test]
fn fallback_custom_tool_calls_are_prepared_for_the_target() {
    let tool_call =
        ContentBlock::tool_call("call_1", "lookup", ToolArguments::text("look up a value"));
    let request = ModelRequest::builder()
        .model("test")
        .messages(vec![
            Message::text(Role::User, "look up a value"),
            Message::builder()
                .role(Role::Assistant)
                .content(vec![ContentBlock::native(
                    Protocol::Responses,
                    json!({"type":"opaque_call"}),
                    vec![tool_call],
                )])
                .build(),
        ])
        .build();
    let sent = Translator::default()
        .encode_request(&Request::new(request), Protocol::Messages)
        .unwrap();
    let wire = sent.wire.body().get();
    assert!(
        wire.contains(r#""input":{"input":"look up a value"}"#),
        "{wire}"
    );
    assert!(!wire.contains("opaque_call"), "{wire}");
}

#[tokio::test]
async fn fragmented_messages_signature_is_reassembled() {
    let wire = transcode_sse(
        &Translator::default(),
        Protocol::Messages,
        Protocol::Messages,
        sse_frames(&[
            json!({"type":"message_start","message":{"id":"msg_1","model":"m","content":[]}}),
            json!({"type":"content_block_start","index":0,
                "content_block":{"type":"thinking","thinking":"plan","signature":""}}),
            json!({"type":"content_block_delta","index":0,
                "delta":{"type":"signature_delta","signature":"c2"}}),
            json!({"type":"content_block_delta","index":0,
                "delta":{"type":"signature_delta","signature":"ln"}}),
            json!({"type":"content_block_stop","index":0}),
            json!({"type":"message_stop"}),
        ]),
        false,
    )
    .await;
    let response: Value = serde_json::from_slice(&wire).unwrap();
    assert_eq!(
        response["content"][0],
        json!({"type":"thinking","thinking":"plan","signature":"c2ln"})
    );
}

#[tokio::test]
async fn responses_reasoning_seal_round_trips_through_messages() {
    let translator = Translator::default();
    let reasoning = json!({
        "id":"rs_original", "type":"reasoning",
        "summary":[{"type":"summary_text","text":"I checked the input."}],
        "encrypted_content":"opaque-openai-state"
    });
    let answer = json!({"id":"msg_original","type":"message","role":"assistant",
        "content":[{"type":"output_text","text":"answer","annotations":[]}]});
    let completed = json!({"id":"r","model":"m","status":"completed","output":[reasoning,answer]});
    let frames = sse_frames(&[
        json!({"type":"response.created","response":{"id":"r","model":"m","output":[]}}),
        json!({"type":"response.output_item.added","output_index":0,
            "item":{"id":"rs_original","type":"reasoning","summary":[]}}),
        json!({"type":"response.reasoning_summary_text.delta","output_index":0,
            "delta":"I checked the input."}),
        json!({"type":"response.output_item.done","output_index":0,"item":reasoning}),
        json!({"type":"response.completed","response":completed}),
    ]);

    for upstream_stream in [false, true] {
        for client_stream in [false, true] {
            let wire = if upstream_stream {
                transcode_sse(
                    &translator,
                    Protocol::Responses,
                    Protocol::Messages,
                    frames.clone(),
                    client_stream,
                )
                .await
            } else {
                transcode_json(
                    &translator,
                    Protocol::Responses,
                    Protocol::Messages,
                    &completed,
                    client_stream,
                )
                .await
            };
            let thinking = if client_stream {
                let frames = sse_json(&wire).await;
                let start = frames
                    .iter()
                    .find(|frame| frame["type"] == "content_block_start")
                    .unwrap();
                let mut block = start["content_block"].clone();
                assert_eq!(start["index"], 0);
                assert_eq!(block["signature"], "");
                let pair = frames
                    .windows(2)
                    .find(|pair| pair[0]["delta"]["type"] == "signature_delta")
                    .expect("signature delta before the thinking block stops");
                assert_eq!(pair[0]["index"], start["index"]);
                assert_eq!(pair[1]["type"], "content_block_stop");
                assert_eq!(pair[1]["index"], start["index"]);
                block["signature"] = pair[0]["delta"]["signature"].clone();
                let mut displayed = block["thinking"].as_str().unwrap().to_owned();
                for frame in &frames {
                    if frame["index"] == start["index"]
                        && frame["delta"]["type"] == "thinking_delta"
                    {
                        displayed.push_str(frame["delta"]["thinking"].as_str().unwrap());
                    }
                }
                block["thinking"] = json!(displayed);
                block
            } else {
                serde_json::from_slice::<Value>(&wire).unwrap()["content"][0].clone()
            };
            assert_eq!(thinking["type"], "thinking");
            assert_ne!(thinking["signature"].as_str().unwrap(), "");

            let next = translator
                .decode_http_request(request(
                    "/v1/messages",
                    &json!({"model":"m","max_tokens":64,"messages":[
                        {"role":"user","content":"hi"},
                        {"role":"assistant","content":[thinking,{"type":"text","text":"answer"}]},
                        {"role":"user","content":"continue"}
                    ]}),
                ))
                .unwrap();
            let to_responses = translator
                .encode_http_request(&next, Protocol::Responses)
                .unwrap();
            let wire: Value = serde_json::from_slice(to_responses.wire.body()).unwrap();
            assert_eq!(wire["input"][1], reasoning);

            let to_anthropic = translator
                .encode_http_request(&next, Protocol::Messages)
                .unwrap();
            let wire: Value = serde_json::from_slice(to_anthropic.wire.body()).unwrap();
            assert_eq!(
                wire["messages"][1]["content"],
                json!([{"type":"text","text":"answer"}])
            );
        }
    }
}

#[tokio::test]
async fn gemini_thinking_signature_round_trips_through_messages() {
    let translator = Translator::default();
    let thought = json!({"text":"check the input","thought":true,"thoughtSignature":"c2ln"});
    let response = transcode_json(
        &translator,
        Protocol::GenerateContent,
        Protocol::Messages,
        &json!({"candidates":[{"content":{"role":"model","parts":[thought,{"text":"answer"}]},
            "finishReason":"STOP"}]}),
        false,
    )
    .await;
    let response: Value = serde_json::from_slice(&response).unwrap();

    let next = translator
        .decode_http_request(request(
            "/v1/messages",
            &json!({"model":"m","max_tokens":64,"messages":[
                {"role":"user","content":"hi"},
                {"role":"assistant","content":response["content"]},
                {"role":"user","content":"continue"}
            ]}),
        ))
        .unwrap();
    let replay = translator
        .encode_http_request(&next, Protocol::GenerateContent)
        .unwrap();
    let replay: Value = serde_json::from_slice(replay.wire.body()).unwrap();
    assert_eq!(replay["contents"][1]["parts"][0], thought);
}
