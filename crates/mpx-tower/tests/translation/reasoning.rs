use crate::test_support::encode_request_json;
use futures_util::TryStreamExt as _;
use http::{Request, Response};
use mpx_codec::{ClientContext, Diagnostics, ModelResponseBody, Transcoder, WireResponseBody};
use mpx_model::{
    Block, BlockDelta, DiagnosticKind, DiagnosticStage, Message, ModelRequest, ModelResponse,
    Protocol, Role, StreamEvent, ToolArguments, ToolCallId,
};
use serde_json::json;

use mpx_tower::transport::HttpTranscoder as _;
use rstest::rstest;
use serde_json::Value;

use crate::{request, sse_frames, sse_json, transcode_json, transcode_sse};

fn foreign(target: Protocol) -> Protocol {
    if target == Protocol::Responses {
        Protocol::Messages
    } else {
        Protocol::Responses
    }
}

fn native(protocol: Protocol, fallback: &[&str]) -> Block {
    Block::native(
        protocol,
        json!({"type":"opaque_fixture"}),
        fallback.iter().map(|text| Block::text(*text)).collect(),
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

#[rstest]
fn native_request_fallbacks_keep_message_roles_and_nested_content(
    #[values(
        Protocol::ChatCompletions,
        Protocol::Responses,
        Protocol::Messages,
        Protocol::GenerateContent,
        Protocol::Interactions
    )]
    target: Protocol,
) {
    let transcoder = Transcoder::default();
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
                    Block::text("before fallback"),
                    native(source, &["replacement one", "replacement two"]),
                    native(source, &[]),
                    Block::text("after fallback"),
                ])
                .build(),
            Message::builder()
                .role(Role::Assistant)
                .content(vec![Block::tool_call("call_1", "lookup", "{}")])
                .build(),
            Message::builder()
                .role(Role::Tool)
                .content(vec![Block::ToolResult(mpx_model::ToolResultBlock {
                    call_id: ToolCallId::new("call_1"),
                    name: Some("lookup".to_owned()),
                    output: mpx_model::ToolOutput::content(vec![
                        native(source, &[]),
                        native(source, &["fallback tool result"]),
                    ])
                    .unwrap(),
                    status: mpx_model::ToolResultStatus::Success,
                    extensions: mpx_model::Extensions::new(),
                })])
                .build(),
        ])
        .build();
    let sent = transcoder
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
    let decoded = transcoder.decode_request(sent.wire).unwrap();
    let prompt = decoded
        .body()
        .messages
        .iter()
        .find(|message| {
            message.content.iter().any(|block| {
                matches!(block, Block::Text(part) if part.text().contains("before fallback"))
            })
        })
        .unwrap();
    assert_eq!(prompt.role.value(), Some(&Role::User), "{target}");
}

#[rstest]
#[tokio::test]
async fn native_reply_fallbacks_preserve_order_in_json_and_streams(
    #[values(
        Protocol::ChatCompletions,
        Protocol::Responses,
        Protocol::Messages,
        Protocol::GenerateContent,
        Protocol::Interactions
    )]
    target: Protocol,
    #[values(false, true)] upstream_stream: bool,
    #[values(false, true)] client_stream: bool,
) {
    let transcoder = Transcoder::default();
    let source = foreign(target);
    let response = ModelResponse::builder()
        .id("reply")
        .model("test")
        .content(vec![
            native(source, &[]),
            native(source, &["replacement one", "replacement two"]),
            Block::text("following text"),
        ])
        .build();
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
        ModelResponseBody::Complete(response)
    };
    let client = ClientContext::new(target).with_stream(client_stream);
    let buffered = transcoder
        .buffer_stream(Response::new(body), &client)
        .await
        .unwrap();
    let encoded = transcoder.encode_reply(buffered, &client).unwrap();
    let diagnostics = encoded.extensions().get::<Diagnostics>().unwrap().clone();
    let wire = match encoded.into_body() {
        WireResponseBody::Json(raw) => raw.get().to_owned(),
        WireResponseBody::Sse(events) => events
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

#[tokio::test]
async fn matching_protocol_keeps_the_native_reply() {
    let target = Protocol::Responses;
    let response = ModelResponse::builder()
        .id("reply")
        .model("test")
        .content(vec![native(target, &["replacement"])])
        .build();
    let encoded = Transcoder::default()
        .encode_reply(
            Response::new(ModelResponseBody::Complete(response)),
            &ClientContext::new(target),
        )
        .unwrap();
    assert_eq!(
        encoded.extensions().get::<Diagnostics>().unwrap().entries(),
        [] as [mpx_model::Diagnostic; 0],
    );
    let WireResponseBody::Json(raw) = encoded.into_body() else {
        panic!("expected JSON");
    };
    assert!(raw.get().contains("opaque_fixture"));
    assert!(!raw.get().contains("replacement"));
}

#[test]
fn fallback_custom_tool_calls_are_prepared_for_the_target() {
    let tool_call = Block::tool_call("call_1", "lookup", ToolArguments::text("look up a value"));
    let request = ModelRequest::builder()
        .model("test")
        .messages(vec![
            Message::text(Role::User, "look up a value"),
            Message::builder()
                .role(Role::Assistant)
                .content(vec![Block::native(
                    Protocol::Responses,
                    json!({"type":"opaque_call"}),
                    vec![tool_call],
                )])
                .build(),
        ])
        .build();
    let sent = Transcoder::default()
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
        &Transcoder::default(),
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

#[rstest]
#[tokio::test]
async fn responses_reasoning_seal_round_trips_through_messages(
    #[values(false, true)] upstream_stream: bool,
    #[values(false, true)] client_stream: bool,
) {
    let transcoder = Transcoder::default();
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

    let wire = if upstream_stream {
        transcode_sse(
            &transcoder,
            Protocol::Responses,
            Protocol::Messages,
            frames,
            client_stream,
        )
        .await
    } else {
        transcode_json(
            &transcoder,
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
            if frame["index"] == start["index"] && frame["delta"]["type"] == "thinking_delta" {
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

    let next = transcoder
        .decode_http_request(request(
            "/v1/messages",
            &json!({"model":"m","max_tokens":64,"messages":[
                {"role":"user","content":"hi"},
                {"role":"assistant","content":[thinking,{"type":"text","text":"answer"}]},
                {"role":"user","content":"continue"}
            ]}),
        ))
        .unwrap();
    let wire = encode_request_json(&transcoder, &next, Protocol::Responses);
    assert_eq!(wire["input"][1], reasoning);

    let wire = encode_request_json(&transcoder, &next, Protocol::Messages);
    assert_eq!(
        wire["messages"][1]["content"],
        json!([{"type":"text","text":"answer"}])
    );
}

#[tokio::test]
async fn gemini_thinking_signature_round_trips_through_messages() {
    let transcoder = Transcoder::default();
    let thought = json!({"text":"check the input","thought":true,"thoughtSignature":"c2ln"});
    let response = transcode_json(
        &transcoder,
        Protocol::GenerateContent,
        Protocol::Messages,
        &json!({"candidates":[{"content":{"role":"model","parts":[thought,{"text":"answer"}]},
            "finishReason":"STOP"}]}),
        false,
    )
    .await;
    let response: Value = serde_json::from_slice(&response).unwrap();

    let next = transcoder
        .decode_http_request(request(
            "/v1/messages",
            &json!({"model":"m","max_tokens":64,"messages":[
                {"role":"user","content":"hi"},
                {"role":"assistant","content":response["content"]},
                {"role":"user","content":"continue"}
            ]}),
        ))
        .unwrap();
    let replay = encode_request_json(&transcoder, &next, Protocol::GenerateContent);
    assert_eq!(replay["contents"][1]["parts"][0], thought);
}

#[rstest]
#[tokio::test]
async fn redacted_payload_never_becomes_visible(
    #[values(
        Protocol::ChatCompletions,
        Protocol::Responses,
        Protocol::Messages,
        Protocol::GenerateContent,
        Protocol::Interactions
    )]
    target: Protocol,
    #[values(false, true)] stream: bool,
) {
    let client = ClientContext::new(target).with_stream(stream);
    let response = ModelResponse::builder()
        .id("reply")
        .model("test")
        .content(vec![
            Block::Reasoning(mpx_model::ReasoningBlock::redacted(Some(
                mpx_model::ReasoningSeal::new(Protocol::Messages, "opaque"),
            ))),
            Block::text("public"),
        ])
        .build();
    let body = if stream {
        let mut events = response.into_stream_events();
        events.insert(
            2,
            StreamEvent::BlockDelta {
                index: 0,
                delta: BlockDelta::Reasoning("private_text".into()),
            },
        );
        events.insert(
            3,
            StreamEvent::BlockDelta {
                index: 0,
                delta: BlockDelta::SummaryPart {
                    extensions: mpx_model::Extensions::new(),
                    index: 0,
                    text: "private_summary".into(),
                },
            },
        );
        ModelResponseBody::Stream(events.into_iter().collect())
    } else {
        ModelResponseBody::Complete(response)
    };
    let encoded = Transcoder::default()
        .encode_reply(Response::new(body), &client)
        .unwrap();
    let diagnostics = encoded.extensions().get::<Diagnostics>().unwrap().clone();
    let wire = match encoded.into_body() {
        WireResponseBody::Json(raw) => raw.get().to_owned(),
        WireResponseBody::Sse(events) => events
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .into_iter()
            .map(|f| f.data)
            .collect::<String>(),
    };
    assert!(!wire.contains("private_"), "{wire}");
    assert!(wire.contains("public"), "{wire}");
    if stream {
        assert!(!diagnostics.is_empty());
    }
}

#[test]
fn projected_tool_result_cannot_introduce_nested_calls() {
    let nested = Block::native(
        Protocol::Messages,
        json!({"type":"unknown"}),
        vec![Block::tool_call("inner", "echo", "{}")],
    );
    let request = ModelRequest::builder()
        .model("test")
        .messages(vec![
            Message::builder()
                .role(Role::Assistant)
                .content(vec![Block::tool_call("outer", "echo", "{}")])
                .build(),
            Message::builder()
                .role(Role::Tool)
                .content(vec![Block::tool_result(
                    "outer",
                    mpx_model::ToolOutput::content(vec![nested]).unwrap(),
                )])
                .build(),
        ])
        .build();
    let err = Transcoder::default()
        .encode_request(&Request::new(request), Protocol::Responses)
        .unwrap_err();
    assert!(err.to_string().contains("nested tool_call"));
}
