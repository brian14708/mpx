use futures_util::TryStreamExt as _;
use http::{Request, Response};
use mpx_protocol::{
    BlockDelta, ClientContext, ContentBlock, DiagnosticKind, DiagnosticStage, Diagnostics,
    GenerationBody, Message, ModelRequest, ModelResponse, ModelResponseBody, Protocol, Role,
    StreamEvent, ToolArguments, ToolCallId, Translator,
};
use serde_json::json;

const TARGETS: [Protocol; 5] = [
    Protocol::ChatCompletions,
    Protocol::Responses,
    Protocol::Messages,
    Protocol::GenerateContent,
    Protocol::Interactions,
];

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
                        extra: None,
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
            let encoded = translator
                .encode_generation(
                    Response::new(body),
                    &ClientContext::new(target).with_stream(client_stream),
                )
                .await
                .unwrap();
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
        .await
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
